import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'
import { defaultPartitionSettings } from '../src/components/trainer/PartitionPlanner'

test('freeze and reuse an unsplit population while excluding the held-out members from training', async ({page},testInfo) => {
  await installMockBackend(page)
  const scope='a'.repeat(64), binding='b'.repeat(64), raw='c'.repeat(64)
  const parent='d'.repeat(64), train='e'.repeat(64), heldout='f'.repeat(64), planId='7'.repeat(64), analysisId='8'.repeat(64)
  const rows=Array.from({length:10},(_,i)=>({
    stable_image_id:(i+1).toString(16).padStart(64,'0'),normalized_rel_path:'images/'+i+'.png',
    image_id:i,annotation_count:1,annotation_mode:'nonempty',current_raw_identity:raw,
    approved_identity:raw,approval_state:'approved_for_training',state:'approved',eligible:true
  }))
  const ids=rows.map(row=>row.stable_image_id)
  const roles=Object.fromEntries(ids.map((id,i)=>[id,i<8?'train':i===8?'validation':'test']))
  const plan={partition_id:planId,population_snapshot_id:parent,training_snapshot_id:train,test_snapshot_id:heldout,
    settings:defaultPartitionSettings,counts:{train:8,validation:1,test:1,excluded:0},
    target_counts:{train:8,validation:1,test:1},train_member_ids:ids.slice(0,8),validation_member_ids:[ids[8]],test_member_ids:[ids[9]],excluded_member_ids:[]}
  const members=rows.map(row=>({id:row.stable_image_id,path:row.normalized_rel_path,image_sha256:row.stable_image_id,group_keys:[],features:{images:1}}))
  const proposal={assignments:roles,groups:ids.map((id,i)=>({id:id,members:[id],role:roles[id],evidence:[],features:{images:1}})),
    counts:plan.counts,target_counts:plan.target_counts,distribution:{train:{images:8},validation:{images:1},test:{images:1}},conflicts:[],warnings:[]}
  const gpu='GPU-12345678-1234-1234-1234-123456789abc'
  const reference='managed:'+'a'.repeat(32)+'.pt'
  let frozen=false,analyses=0,posted=0
  await page.route(url=>url.pathname==='/api/trainer/current-project',route=>route.fulfill({json:{project_scope:scope}}))
  await page.route(url=>['/api/trainer/runs','/api/trainer/submissions'].includes(url.pathname),route=>{
    if(route.request().method()==='POST'){
      const body=route.request().postDataJSON()
      expect(body).toMatchObject({device:gpu,profile:'trusted-local-v1',workload:'local_research',snapshot_id:train,
        checkpoint_reference:reference,batch_size:4,research_settings:{schema_version:3,image_size:640,amp:true}})
      posted++
      return route.fulfill({json:{submission_id:body.submission_id,scope_id:scope,kind:'training',status:'preparing',run_id:null,error:null}})
    }
    return route.fulfill({json:{project_scope:scope,items:[],next_after_run_id:null,next_after_submission_id:null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/capabilities',route=>route.fulfill({json:{
    project_scope:scope,control_token:'1'.repeat(64),framework_available:true,candidate_scan_version:1,reviewed_approval_version:1,partition_planner_version:1,
    local_research_version:1,local_cuda_policy_version:1,research_settings_version:3,research_image_sizes:[96,128,160,320,640],
    hardware:{cpu_threads:16,total_memory_bytes:32*1024**3,available_memory_bytes:20*1024**3},
    profiles:{'trusted-local-v1':['cpu',gpu]},devices:[{id:'cpu',label:'CPU'},{id:gpu,label:'CUDA - RTX 3060',total_mib:6144,free_mib:5994}],
    models:[{resource:'yolov8n.pt',checkpoint_supported:true,
    research_gpu_requirements_by_size:{'320':[[6144,4096],[6315,4096],[6971,4096],[7627,4096]],'640':[[7259,4096]]},
    local_cuda_estimated_mib_by_size:{'320':[1776,1932,2088,2244],'640':[2152,2684,3216,6500]},
    identity:{provider_id:'ultralytics',model_family:'yolov8',model_scale:'n',architecture_head:'detect'}}],checkpoint_model:new URL(route.request().url()).searchParams.get('checkpoint_reference')? 'yolov8n.pt':null,
    checkpoint_assets:[{model:'yolov8n.pt',bytes:6549796,sha256:raw}],
    limits:{local_research_images:10000,local_research_epochs:500,local_research_batch:64,extended_research_images:112}}}))
  await page.route('**/api/trainer/checkpoints/acquire?**',route=>route.fulfill({json:{project_scope:scope,model:'yolov8n.pt',reference}}))
  await page.route(url=>url.pathname==='/api/trainer/training-candidates/scans',route=>route.fulfill({json:{scan_id:'1'.repeat(32),dataset_binding:binding}}))
  await page.route(url=>url.pathname==='/api/trainer/training-candidates/scans/'+ '1'.repeat(32),route=>route.fulfill({json:{
    scan_id:'1'.repeat(32),dataset_binding:binding,state:'complete',phase:'complete',processed:10,checked:10,total:10,candidate_count:10,
    reused:0,workers:1,items:rows,next_after:10,error:null}}))
  await page.route(url=>url.pathname==='/api/trainer/partitions',route=>route.fulfill({json:{project_scope:scope,items:frozen?[plan]:[],roles:frozen?roles:{}}}))
  await page.route('**/api/trainer/selected-snapshot-specifications',route=>{
    expect(route.request().postDataJSON().members.map((m:{stable_image_id:string})=>m.stable_image_id)).toEqual(ids)
    return route.fulfill({json:{fixture:true}})
  })
  await page.route(url=>url.pathname==='/api/trainer/snapshots',route=>route.fulfill({json:{snapshot_id:parent}}))
  await page.route(url=>url.pathname==='/api/trainer/partitions/analyze',route=>{
    const body=route.request().postDataJSON()
    expect(body.snapshot_id).toBe(parent)
    analyses++
    if(analyses>1)expect(body.manual_groups).toEqual({[ids[0]]:'known_session'})
    return route.fulfill({json:{project_scope:scope,snapshot_id:parent,analysis_id:analysisId,settings:body.settings,reused_features:analyses>1,
      members,proposal,screen:{enabled:true,complete:true,complete_within_threshold:true,high_count:0,review_count:0,comparisons:9,pairs:[]},
      review:{manual_groups:body.manual_groups,manual_roles:body.manual_roles,merges:body.merges,dismissed:body.dismissed}}})
  })
  await page.route(url=>url.pathname==='/api/trainer/partitions/freeze',route=>{
    expect(route.request().postDataJSON()).toEqual({analysis_id:analysisId,review_confirmed:true})
    frozen=true
    return route.fulfill({status:201,json:plan})
  })
  await page.route(url=>url.pathname==='/api/trainer/storage',route=>route.fulfill({json:{project_scope:scope,items:[{kind:'snapshot',state:'retained',id:train}]}}))
  await page.route(url=>url.pathname==='/api/trainer/snapshot-library/'+train,route=>route.fulfill({json:{project_scope:scope,snapshot_id:train,class_map:[{class_id:0,label:'crack'}],members:rows.slice(0,9)}}))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button',{name:'Trainer',exact:true}).click()
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await page.getByRole('link',{name:'Start new training'}).click()
  await page.getByLabel('Experiment name').fill('Frozen partition regression')
  const next=page.getByRole('button',{name:'Continue',exact:true})
  await next.click()
  const card=page.getByRole('article',{name:'YOLOv8 Detection',exact:true})
  await card.getByRole('button',{name:'Select YOLOv8 Detection',exact:true}).click()
  await card.getByLabel('Model size',{exact:true}).selectOption('yolov8n.pt')
  await card.getByRole('button',{name:'Confirm YOLOv8 Detection',exact:true}).click()
  await next.click()
  await expect(page.getByText('0 of 10 selected',{exact:true})).toBeVisible()
  await page.getByRole('button',{name:'Apply',exact:true}).click()
  const planner=page.getByRole('region',{name:'Reusable dataset partitions'})
  await planner.getByRole('button',{name:'Open partition planner'}).click()
  await planner.getByRole('button',{name:'Analyze dataset'}).click()
  await expect(planner.getByText('Partition proposal ready for review.')).toBeVisible()
  const freeze=planner.getByRole('button',{name:'Freeze and use split'})
  await expect(freeze).toBeDisabled()
  await planner.getByText('Import known parent / session / location groups',{exact:true}).click()
  await planner.getByLabel('Group mapping JSON').fill(JSON.stringify({'images/0.png':'known_session'}))
  await planner.getByRole('button',{name:'Apply group mapping'}).click()
  await expect(freeze).toBeDisabled()
  await planner.getByRole('button',{name:'Recalculate proposal'}).click()
  await expect(planner.getByText('Proposal updated using cached image features.')).toBeVisible()
  await planner.getByLabel(/I reviewed the groups/).check()
  await freeze.click()
  await expect(page.getByText(/Using frozen partition .* 1 held-out test images reserved/)).toBeVisible()
  await expect(page.getByText('9 of 9 selected',{exact:true})).toBeVisible()
  expect(analyses).toBe(2)
  await page.getByText('Review split membership',{exact:true}).click()
  const membership=page.getByRole('region',{name:'Split membership',exact:true})
  await expect(membership.getByRole('combobox')).toHaveCount(9)
  await expect.poll(async()=>await membership.getByRole('combobox').evaluateAll(nodes=>nodes.every(node=>(node as HTMLSelectElement).disabled))).toBe(true)
  await membership.getByRole('button',{name:'Validation 1',exact:true}).click()
  await expect(membership.getByRole('combobox')).toHaveCount(1)
  await expect(membership.getByRole('combobox')).toHaveValue('validation')
  await page.getByText('Review split membership',{exact:true}).click()

  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device',{exact:true}).selectOption(gpu)
  await page.getByLabel('Batch size',{exact:true}).fill('4')
  await page.getByLabel('Image size',{exact:true}).selectOption('320')
  const precision=page.getByRole('region',{name:'CUDA memory and precision'})
  const amp=precision.getByRole('checkbox',{name:'Automatic mixed precision (AMP)'})
  await expect(amp).not.toBeChecked()
  await expect(precision.getByText('Estimated VRAM: 2.19 GiB / 5.85 GiB free')).toBeVisible()
  await expect(page.getByText(/This configuration needs 7627 MiB/)).toHaveCount(0)
  await expect(next).toBeEnabled()
  await precision.screenshot({path:testInfo.outputPath('cuda-advisory.png')})
  await page.getByLabel('Image size',{exact:true}).selectOption('640')
  await expect(precision.getByText(/Estimated memory exceeds currently free VRAM/)).toBeVisible()
  await expect(next).toBeEnabled()
  await amp.check()
  await next.click()
  await expect(page.getByText('Precision: Automatic mixed precision (AMP)',{exact:true})).toBeVisible()
  await page.getByText('Initialization and dataset details',{exact:true}).click()
  const details=page.getByRole('region',{name:'Training parameter details'})
  for(const heading of ['Optimization','Geometric transformations','Colour transformations','Image mixing']){
    await expect(details.getByRole('heading',{name:heading,exact:true})).toBeVisible()
  }
  await expect(details.getByText('640 px',{exact:true})).toBeVisible()
  await details.screenshot({path:testInfo.outputPath('training-configuration-details.png')})

  await page.getByRole('button',{name:'Prepare training',exact:true}).click()
  await expect.poll(()=>posted).toBe(1)
})
