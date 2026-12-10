import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

const scope='a'.repeat(64)
const sourceId='11111111111141118111111111111111'
const output='b'.repeat(64)
const recovery='c'.repeat(64)
const oldSnapshot='d'.repeat(64)
const newSnapshot='e'.repeat(64)
const hash=(n:number)=>n.toString(16).padStart(64,'0')
const oldTrain=[hash(1),hash(2)]
const validation=[hash(3)]
const newTrain=[...oldTrain,hash(4),hash(5)]
const split=(train:string[])=>({kind:'explicit',policy_version:1,train_member_ids:train,validation_member_ids:validation})

for(const interrupted of [false,true]) {
  test(interrupted?'verified interrupted recovery keeps remaining epoch target':'resume training uses expanded immutable dataset and prepares without launching',async({page},testInfo)=>{
    await installMockBackend(page)
    const captured:any[]=[]
    let intent:any=null
    let launches=0
    const cap={project_scope:scope,control_token:'f'.repeat(64),framework_available:true,
      profiles:{'trusted-local-v1':['cpu']},devices:[{id:'cpu',label:'CPU'}],
      models:[{resource:'yolo11n.pt',checkpoint_supported:true}],checkpoint_assets:[],
      preparation_recovery_version:1,limits:{local_research_epochs:500,local_research_images:10000}}
    const selection=interrupted?{source_run_id:sourceId,source_recovery_sha256:recovery}:{source_run_id:sourceId,source_output_sha256:output}
    const source={...selection,source_epoch:10,checkpoint_sha256:hash(12),checkpoint_bytes:100,
      ...(interrupted?{source_target_epoch:30}:{}),platform:'windows',device:'cpu'}
    const settings={schema_version:1,image_size:160,optimizer:'AdamW',learning_rate_ppm:1000,horizontal_flip_ppm:500000}
    const fixed={model:'yolo11n.pt',profile:'trusted-local-v1',device:'cpu',workload:'local_research',
      batch_size:2,training_seed:7,research_settings:settings}
    const options={project_scope:scope,run_id:sourceId,source,experiment_name:'Original experiment',configuration:fixed,
      original:{snapshot_id:oldSnapshot,split:split(oldTrain)},max_additional_epochs:interrupted?20:490,
      expansions:interrupted?[]:[{source_partition_id:hash(20),target_partition_id:hash(21),snapshot_id:newSnapshot,
        split:split(newTrain),added_train_count:2,test_count:1}]}
    await page.route(u=>u.pathname==='/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
    await page.route(u=>u.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:cap}))
    await page.route(u=>u.pathname==='/api/trainer/runs/'+sourceId+'/resume-options',r=>r.fulfill({json:options}))
    await page.route(u=>u.pathname==='/api/trainer/submissions',async r=>{
      if(r.request().method()!=='POST')return r.fulfill({json:{items:[],next_after_submission_id:null}})
      intent=r.request().postDataJSON();captured.push(intent)
      return r.fulfill({status:202,json:receipt()})
    })
    const receipt=()=>({schema_version:2,kind:'training',scope_id:scope,submission_id:intent?.submission_id,revision:3,
      phase:'preparing',status:'preparation_ready',run_id:null,error:null,prepare_only:true,
      experiment_name:intent?.experiment_name,preparation:{publication_id:hash(90),phase:'ready',completed:6,total:6}})
    await page.route(u=>u.pathname.startsWith('/api/trainer/submissions/'),r=>{
      if(r.request().method()==='POST'){launches++;return r.fulfill({status:409,json:{detail:{code:'test_launch'}}})}
      if(r.request().url().endsWith('/configuration?project_scope='+scope)||new URL(r.request().url()).pathname.endsWith('/configuration'))
        return r.fulfill({json:{project_scope:scope,submission_id:intent?.submission_id,intent}})
      return r.fulfill({json:receipt()})
    })
    await page.goto('/setup')
    await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
    await page.getByRole('button',{name:/Validate Path/i}).click()
    await page.getByRole('button',{name:/Load Dataset/i}).click()
    await page.waitForURL('**/annotate')
    await page.goto('/trainer?view=new&resume='+sourceId)
    await expect(page.getByRole('heading',{name:'Resume training',exact:true})).toBeVisible()
    await expect(page.getByText('Original experiment',{exact:true})).toBeVisible()
    const epochs=page.getByLabel('Additional epochs',{exact:true})
    if(interrupted){
      await expect(epochs).toHaveValue('20')
      await expect(epochs).toBeDisabled()
      await expect(page.getByLabel('Training dataset',{exact:true})).toHaveValue('original')
    }else{
      await epochs.fill('20')
      await page.getByLabel('Training dataset',{exact:true}).selectOption('0')
      await expect(page.getByText('4 training images',{exact:true})).toBeVisible()
    }
    await expect(page.getByText('30 cumulative epochs',{exact:true})).toBeVisible()
    await page.screenshot({path:testInfo.outputPath('resume-desktop.png')})
    await page.setViewportSize({width:390,height:844})
    await expect.poll(()=>page.locator('main').evaluate(e=>e.scrollWidth<=e.clientWidth)).toBeTruthy()
    await page.screenshot({path:testInfo.outputPath('resume-narrow.png')})
    await page.getByRole('button',{name:'Prepare training',exact:true}).click()
    await expect(page).toHaveURL(/submission=/)
    await expect(page.getByRole('button',{name:'Start training',exact:true})).toBeVisible()
    await expect(page.getByText(/Stateful continuation/)).toBeVisible()
    expect(captured).toHaveLength(1)
    expect(launches).toBe(0)
    expect(intent).toMatchObject({...fixed,project_scope:scope,prepare_only:true,epochs:20,
      snapshot_id:interrupted?oldSnapshot:newSnapshot,split:split(interrupted?oldTrain:newTrain),
      resume_source:interrupted?selection:{...selection,source_partition_id:hash(20),target_partition_id:hash(21)}})
    expect(intent.checkpoint_reference).toBeUndefined()
    expect(intent.registered_parent).toBeUndefined()
    await page.reload()
    await expect(page.getByRole('button',{name:'Start training',exact:true})).toBeVisible()
    await expect(page.getByText(/Stateful continuation/)).toBeVisible()
    expect(captured).toHaveLength(1)
    expect(launches).toBe(0)
  })
}

test('cumulative history retains separate verified phases and recovery gaps',async({page},testInfo)=>{
  await installMockBackend(page)
  const child='22222222222242228222222222222222'
  const gap='33333333333343338333333333333333'
  const digest=hash(44),stamp='2026-12-03T08:00:00Z'
  const model={model_family:'yolo11',model_scale:'n',architecture_head:'detect'}
  const parentRows=[{epoch:1,time:5,'metrics/mAP50-95(B)':.2},{epoch:2,time:10,'metrics/mAP50-95(B)':.25}]
  const childRows=[{epoch:1,time:4,'metrics/mAP50-95(B)':.3},{epoch:2,time:9,'metrics/mAP50-95(B)':.35}]
  const native={role:'resume',epoch:5,bytes:1024,sha256:hash(14)}
  const init={kind:'resume_training',source_run_id:gap,source_recovery_sha256:recovery,source_epoch:3,checkpoint_sha256:hash(15)}
  const continuation={source_checkpoint_sha256:init.checkpoint_sha256,source_epoch:3,target_epoch:5,optimizer_entries_restored:5,ema_updates_restored:3,scaler_restored:true,scheduler_policy:'reconstructed_for_total_epochs'}
  const result=(id:string,outputHash:string,rows:typeof parentRows,snapshot:string)=>({
    kind:'training',project_scope:scope,run_id:id,elapsed_seconds:10,output_sha256:outputHash,verification:'verified',
    artifacts:[],final:rows.at(-1),best:rows[0],epochs:rows,checkpoints:{
      best:{role:'best',epoch:1,bytes:100,sha256:hash(17)},last:{role:'last',epoch:2,bytes:100,sha256:hash(18)}
    },provenance:{plan_id:hash(7),snapshot_id:snapshot,split_plan:{train_member_ids:oldTrain,validation_member_ids:validation},
      model_identity:model,training_config:{epochs:2,batch_size:2,training_seed:7},execution_profile:'trusted-local-v1',device:'cpu'}
  })
  const initial=result(sourceId,output,parentRows,oldSnapshot)
  const current={...result(child,digest,childRows,newSnapshot),resume_state:native,continuation,provenance:{...result(child,digest,childRows,newSnapshot).provenance,initialization:init}}
  const run={run_id:child,state:'SUCCEEDED',execution_kind:'ultralytics_train_v1',revision:8,created_at:stamp,
    progress:{completed:2,total:2},result:{kind:'ultralytics_train_v1',output_sha256:digest},error:null}
  const phases=[
    {run_id:sourceId,mode:'initial',state:'SUCCEEDED',from_epoch:1,to_epoch:2,snapshot_id:oldSnapshot,train_count:2,validation_count:1,output_sha256:output},
    {run_id:gap,mode:'same_dataset',state:'INTERRUPTED',from_epoch:3,to_epoch:3,snapshot_id:oldSnapshot,train_count:2,validation_count:1,output_sha256:null},
    {run_id:child,mode:'recovery',state:'SUCCEEDED',from_epoch:4,to_epoch:5,snapshot_id:newSnapshot,train_count:2,validation_count:1,output_sha256:digest}
  ]
  await page.route(u=>u.pathname==='/api/trainer/context',r=>r.fulfill({json:{project_scope:scope,control_token:'f'.repeat(64),history_version:1}}))
  await page.route(u=>u.pathname==='/api/trainer/runs/'+child+'/result-view',r=>{
    const verification=new URL(r.request().url()).searchParams.get('full')==='true'?'verified':'recorded'
    return r.fulfill({json:{project_scope:scope,run,result:{...current,verification},verification,metadata:{experiment_name:'Recovered phase'}}})
  })
  await page.route(u=>u.pathname==='/api/trainer/runs/'+child+'/lineage',r=>r.fulfill({json:{project_scope:scope,run_id:child,phases}}))
  await page.route(u=>u.pathname==='/api/trainer/runs/'+sourceId+'/results',r=>r.fulfill({json:initial}))
  await page.route(u=>u.pathname==='/api/trainer/runs/'+gap+'/results',()=>{throw new Error('Interrupted phase has no verified result')})
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.goto('/trainer?view=results&run='+child)
  await expect(page.getByText('Stored artifacts verified')).toBeVisible()
  await page.getByRole('tab',{name:'Training trends'}).click()
  const history=page.getByRole('region',{name:'Cumulative training history'})
  await expect(history.getByRole('row')).toHaveCount(4)
  await expect(history.getByText('4 - 5',{exact:true})).toBeVisible()
  await expect(history.getByRole('paragraph').filter({hasText:/^Best checkpoint: epoch 4$/})).toBeVisible()
  await expect(history.getByRole('img',{name:/Box validation/}).getByText('Epoch 5',{exact:true})).toBeVisible()
  await history.getByRole('row',{name:/Initial training/}).getByRole('button',{name:'Show phase'}).click()
  await expect(history.getByRole('paragraph').filter({hasText:/^Best checkpoint: epoch 1$/})).toBeVisible()
  await history.getByRole('row',{name:/interrupted/i}).getByRole('button',{name:'Show phase'}).click()
  await expect(history.getByText('Verified epoch metrics are unavailable for this phase.')).toBeVisible()
  await expect(history.getByRole('img')).toHaveCount(0)
  await history.getByRole('row',{name:/Recovered training/}).getByRole('button',{name:'Show phase'}).click()
  await expect(history.getByRole('paragraph').filter({hasText:/^Best checkpoint: epoch 4$/})).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('cumulative-history.png'),fullPage:true})
})
