import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('Model Lake shows pending, loaded preview and failed promotion separately', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 430, height: 900 })
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  await page.route(url => url.pathname === '/api/annotations/review-index', route =>
    route.fulfill({ json: { images: [], total_images: 1, unresolved_images: 0 } }))
  await page.route(url => url.pathname === '/api/annotations/class-counts', route =>
    route.fulfill({ json: { counts: [], total: 0 } }))
  let submissionsUnavailable = true
  let modelResultsUnavailable = true
  await page.route(url=>url.pathname==='/api/trainer/model-library',route=>modelResultsUnavailable?
    route.fulfill({status:409,json:{detail:{code:'storage_busy'}}}):route.fulfill({json:{project_scope:scope,items:[],test_results:[],unavailable_tests:[],next_after_run_id:null}}))
  await page.route(url => url.pathname === '/api/trainer/submissions', route =>
    submissionsUnavailable
      ? route.fulfill({ status: 409, json: { detail: { code: 'storage_busy' } } })
      : route.fulfill({ json: { project_scope: scope, items: [], next_after_submission_id: null } }))
  const active = 'b'.repeat(64)
  const candidate = 'c'.repeat(64)
  const evaluation = 'd'.repeat(64)
  const run = '12345678901240118123456789012345'
  const inventory = {
    scope, revision: 5, active, baseline: { version_id: active, evaluation_id: evaluation },
    policy: { id: 'initial', rules: [{ metric: 'box.map50', direction: 'maximize', minimum: 0.1, required: true }] },
    assessment: null as null | { id: string; candidate: string; evaluation_id: string; eligible: boolean;
      comparability: { classification: string; differences: string[] }; outcomes: object[] },
    runtime: { version_id: active, preview: false, requested_version: '', loading: false, error: null,
      loaded_model: { model: 'YOLOv8', generation: 'generation1', device: 'cpu' },
      requested_model: null as null | { model: string; device: string } },
    capacity: { artifact_bytes: 4096, limit_bytes: 8192, max_versions: 128, registry_bytes: 1024,
      registry_bytes_remaining: 2048, revisions_remaining: 507, max_revisions: 512, max_evaluations_per_version: 8 },
    comparison: { dataset: 'training_validation', member_ids: ['reference'], source_run_id: run, settings: {} },
    versions: [active, candidate].map(id => ({
      id, status: id === active ? 'active' : 'candidate', name: id === active ? 'Road baseline' : 'Road candidate',
      created_at: '2026-12-03T00:00:00Z', run_id: run, role: id === active ? 'best' : 'last', bytes: 2048,
      sha256: (id === active ? 'e' : 'f').repeat(64), task: 'object_detection', family: 'yolov8', scale: 'n',
      epoch: 1, recorded_validation: {box:{map50:.6,map50_95:.4,precision:.7,recall:.5},mask:null},
      compatibility_error: null, evaluation_count: 1,
    })),
  }
  await page.route('**/api/trainer/current-project',route=>route.fulfill({json:{project_scope:scope}}))
  await page.route('**/api/trainer/runs?**',route=>route.fulfill({json:{items:[],next_after_run_id:null}}))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: 'control', profiles: { 'trusted-local-v1': ['cpu'] },
  } }))
  await page.route(url => url.pathname === '/api/model-lake', route => {
    expect(route.request().headers()['x-trainer-control']).toBe('control')
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    return route.fulfill({ json: inventory })
  })
  await page.route(url => [active, candidate].some(id => url.pathname === `/api/model-lake/versions/${id}`), route => {
    const id = new URL(route.request().url()).pathname.split('/').pop()
    return route.fulfill({ json: {
      id, verification: 'verified', source: { classes: ['crack'], run_id: run, role: id === active ? 'best' : 'last',
        epoch: 1, execution_profile: 'trusted-local-v1', plan: { split_plan: { validation_member_ids: ['candidate'] } } },
      history: [], metric_catalog: { schema_version: 1, metrics: [{ id: 'box.map50', label: 'Box AP50',
        policy_eligible: true, direction: 'maximize', availability: 'available' }] },
      evaluations: { [evaluation]: { result: { run_id: run, provenance: {},
        evaluation: { dataset: 'independent_test' } }, observations: { 'box.map50': 0.34 } } },
    } })
  })
  await page.route(url => url.pathname.endsWith('/assessment'), route => {
    expect(route.request().postDataJSON()).toEqual({ revision: 5, evaluation_id: evaluation })
    inventory.revision += 1
    inventory.assessment = { id: 'report', candidate, evaluation_id: evaluation, eligible: false,
      comparability: { classification: 'incompatible', differences: ['training_overlap'] }, outcomes: [] }
    return route.fulfill({ json: inventory.assessment })
  })
  let previewUpdates = 0
  let loads=0
  await page.route(url=>url.pathname==='/api/model-lake/load',route=>{
    expect(route.request().postDataJSON()).toEqual({revision:6,device:'cpu',trust_acknowledged:true})
    loads++
    inventory.runtime={...inventory.runtime,loading:true,requested_version:active,
      requested_model:{model:'YOLOv8',device:'cpu'}}
    return route.fulfill({status:202,json:{version_id:active}})
  })
  await page.route(url=>url.pathname==='/api/trainer/storage',route=>route.fulfill({json:{
    project_scope:scope,items:[],limits:{provider_reservations:4,provider_bytes:4096,workspace_slots:16,project_workspace_bytes:8192}}}))
  await page.route(url => url.pathname.endsWith('/preview'), async route => {
    expect(route.request().postDataJSON()).toEqual({ revision: 6, trust_acknowledged: true, device: 'cpu' })
    inventory.runtime.loading = true
    inventory.runtime.requested_version = candidate
    inventory.runtime.requested_model = { model: 'YOLO11 Segmentation', device: 'cpu' }
    previewUpdates += 1
    await route.fulfill({ status: 202, json: { version_id: candidate } })
  })

  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  const trainer = page.getByRole('button', { name: 'Trainer', exact: true })
  await expect(trainer.locator('svg rect[x="6"][y="8"][width="12"][height="10"]')).toBeVisible()
  await trainer.click()
  const primary = page.getByRole('navigation', { name: 'Primary pages' })
  const annotator = primary.getByRole('link', { name: 'Annotator', exact: true })
  await expect(annotator).toHaveAttribute('href', '/annotate')
  await expect(annotator.locator('svg')).toBeVisible()
  await expect(annotator.locator('svg')).toHaveAttribute('aria-hidden', 'true')
  await expect(annotator.locator('svg')).toHaveAttribute('width', '14')
  await expect(annotator.locator('svg')).toHaveAttribute('height', '14')
  await expect(primary.getByRole('link', { name: 'Collector', exact: true })).toHaveAttribute('href', '/collector')
  await expect.poll(async () => annotator.evaluate(link => {
    const icon = link.querySelector('svg')!.getBoundingClientRect()
    const label = link.querySelector('span')!.getBoundingClientRect()
    return Math.abs(icon.top + icon.height / 2 - label.top - label.height / 2)
  })).toBeLessThan(1)
  await expect(page.getByRole('link', { name: 'Back to project' })).toHaveCount(0)
  await expect(page.getByText('dataset', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('region', { name: 'Trainer library' })).toHaveClass(/\bpanel\b/)
  await expect(page.getByRole('heading', { name: 'Model library',exact:true })).toBeVisible()
  const library=page.getByRole('region',{name:'Trainer library'})
  await expect(library.getByRole('alert')).toContainText('storage busy')
  await expect(library.getByText(/No completed training models yet/)).toHaveCount(0)
  await expect(page.getByRole('region',{name:'Recent experiments'})).toHaveCount(0)
  modelResultsUnavailable=false
  const refresh=library.getByRole('button',{name:'Refresh',exact:true})
  await expect(refresh.locator('svg')).toBeVisible()
  await expect(refresh).toHaveText('')
  await refresh.click()
  await expect(library.getByRole('alert')).toHaveCount(0)
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  const submissions=page.getByRole('region',{name:'Trainer history'})
  await expect(submissions.getByText('Submission history is currently unavailable.',{exact:true})).toBeVisible()
  submissionsUnavailable=false
  await expect(submissions.getByText('Submission history is currently unavailable.',{exact:true})).toHaveCount(0)
  await expect(submissions.getByText('No current experiments to display.')).toBeVisible()
  await page.getByRole('link',{name:'Models',exact:true}).click()
  const card=library.getByRole('article',{name:`YOLOV8n · ${run.slice(0,12)}`,exact:true})
  await expect(library.getByRole('article')).toHaveCount(1)
  await expect(card.getByRole('button',{name:/^Best checkpoint/})).toHaveAttribute('aria-pressed','true')
  await expect(card).toContainText('Road baseline')
  await expect(card).toContainText('0.400')
  await card.getByRole('button',{name:/^Last checkpoint/}).click()
  await expect(card).toContainText('Road candidate')
  await expect(card).toContainText('Validation scores recorded at registration.')
  const annotation = page.getByRole('region',{name:'Annotation model'})
  await expect(card.getByRole('button',{name:'Details',exact:true})).toBeVisible()
  await expect(annotation.getByText('Road baseline',{exact:true})).toBeVisible()
  await expect(page.getByRole('heading',{name:'Model details',exact:true})).toHaveCount(0)
  await expect(page.getByRole('dialog',{name:'Model details'})).toHaveCount(0)
  await expect(page.getByRole('heading',{name:'Annotation runtime',exact:true})).toHaveCount(0)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.screenshot({ path: testInfo.outputPath('trainer-library-desktop.png'), fullPage: true })
  await page.setViewportSize({ width: 430, height: 900 })
  const staged = library.getByText('External weights', {exact:true})
  await staged.focus()
  await page.keyboard.press('Enter')
  const file = library.getByLabel('Checkpoint file')
  await file.setInputFiles({name:'unsafe.txt',mimeType:'application/octet-stream',buffer:Buffer.from('PK')})
  await expect(library.getByText(/Choose a numeric SafeTensors file/)).toBeVisible()
  await file.setInputFiles({name:'road.safetensors',mimeType:'application/octet-stream',buffer:Buffer.from('test')})
  await page.route(url=>url.pathname==='/api/model-lake/weights',route=>{
    expect(route.request().headers()['x-trainer-control']).toBe('control')
    const query=new URL(route.request().url()).searchParams
    expect(query.get('revision')).toBe('5')
    expect(query.get('sha256')).toBe('9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08')
    return route.fulfill({status:409,json:{detail:{code:'unsupported_weights_format'}}})
  })
  await library.getByRole('button',{name:'Store weights'}).click()
  await expect(library.getByText(/Unsupported tensor layout/)).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('external-narrow.png'),fullPage:true})
  await staged.click()
  const candidateCard = card.getByRole('button', { name: 'Details',exact:true })
  await expect(candidateCard).toHaveAttribute('aria-expanded', 'false')
  await candidateCard.click()
  const details = page.getByRole('dialog',{name:'Model details'})
  await expect(details).toBeVisible()
  await expect(details.getByRole('heading',{name:'Road candidate',exact:true})).toBeVisible()
  await expect(details.getByText('Checkpoint bytes verified',{exact:true})).toBeVisible()
  await expect(details.getByRole('button',{name:'Preview model',exact:true})).toHaveCount(0)
  await details.getByText('Evaluation evidence',{exact:true}).click()
  await expect(details.getByText(/different members/)).toBeVisible()
  await details.getByText('Scientific lifecycle',{exact:true}).click()
  await expect(page.getByRole('button', { name: 'Promote', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Compare and assess' }).click()
  await expect(page.getByText('training overlap', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Promote', exact: true })).toBeDisabled()
  await page.keyboard.press('Escape')
  await expect(details).toHaveCount(0)
  await expect(candidateCard).toBeFocused()
  await card.getByRole('button',{name:'Use for annotation',exact:true}).click()
  const controls=page.getByRole('dialog',{name:'Use for annotation',exact:true})
  await expect(controls).toBeVisible()
  await expect(details).toHaveCount(0)
  await expect(controls.getByText(/Preview does not change the active selection/)).toBeVisible()
  await expect(controls.getByRole('button',{name:'Select for annotation',exact:true})).toHaveCount(0)
  await expect(controls.getByText('Evaluation evidence',{exact:true})).toHaveCount(0)
  await expect(controls.getByText('Scientific lifecycle',{exact:true})).toHaveCount(0)
  const compactBounds=await controls.boundingBox()
  expect(compactBounds!.y).toBeGreaterThan(0)
  expect(compactBounds!.height).toBeLessThan(900)
  await page.screenshot({path:testInfo.outputPath('annotation-dialog-narrow.png')})
  await expect(controls.getByRole('button',{name:'Preview model',exact:true})).toBeDisabled()
  await controls.getByRole('checkbox',{name:/I trust the Trainer checkpoint/}).check()
  await controls.getByRole('button',{name:'Preview model',exact:true}).click()
  await expect(controls.getByText(/Loading Road candidate .* YOLO11 Segmentation/)).toBeVisible()
  await expect(controls.getByText(/Currently loaded: Road baseline/)).toBeVisible()
  inventory.runtime = { ...inventory.runtime, loading: false, version_id: candidate, preview: true }
  await expect(controls.getByText(/Currently loaded: Road candidate.*preview/)).toBeVisible()
  await controls.getByRole('button',{name:'Close annotation controls',exact:true}).click()
  await expect(annotation.getByText('Road baseline',{exact:true})).toBeVisible()
  await expect(annotation.getByText(/Road candidate.*preview/)).toBeVisible()
  await expect(annotation.getByRole('button',{name:'Restore active model',exact:true})).toBeVisible()
  expect(previewUpdates).toBe(1)
  await annotation.getByRole('button',{name:'Restore active model',exact:true}).click()
  await expect(controls.getByRole('heading',{name:'Road baseline',exact:true})).toBeVisible()
  const restore=controls.getByRole('button',{name:'Restore active model',exact:true})
  await expect(restore).toBeDisabled()
  await controls.getByRole('checkbox',{name:/I trust the Trainer checkpoint/}).check()
  await controls.getByLabel('Inference device').selectOption('cuda')
  await expect(restore).toBeDisabled()
  await controls.getByLabel('Inference device').selectOption('cpu')
  await expect(restore).toBeDisabled()
  await controls.getByRole('checkbox',{name:/I trust the Trainer checkpoint/}).check()
  await restore.click()
  await expect(controls.getByText(/Loading Road baseline/)).toBeVisible()
  await expect(controls.getByText(/Currently loaded: Road candidate.*preview/)).toBeVisible()
  inventory.runtime={...inventory.runtime,loading:false,version_id:active,preview:false}
  await expect(controls.getByText(/Currently loaded: Road baseline/)).toBeVisible()
  await controls.getByRole('button',{name:'Close annotation controls',exact:true}).click()
  expect(loads).toBe(1)
  // A previously selected version is eligible for a new persistent selection,
  // but selection and loading must remain distinct actions.
  inventory.versions[1].status='superseded'
  inventory.revision=7
  let selections=0
  await page.route(url=>url.pathname.endsWith('/versions/'+candidate+'/select'),route=>{
    expect(route.request().postDataJSON()).toEqual({revision:7,reason:'Return to reviewed checkpoint'})
    selections++
    inventory.active=candidate;inventory.versions[0].status='superseded'
    inventory.versions[1].status='active';inventory.revision=8
    return route.fulfill({json:inventory.versions[1]})
  })
  await library.getByRole('button',{name:'Refresh',exact:true}).click()
  await expect(card).toContainText('superseded')
  await card.getByRole('button',{name:'Use for annotation',exact:true}).click()
  const select=controls.getByRole('button',{name:'Select for annotation',exact:true})
  await expect(select).toBeDisabled()
  await controls.getByLabel('Selection reason').fill('Return to reviewed checkpoint')
  page.once('dialog',dialog=>dialog.dismiss())
  await select.click()
  expect(selections).toBe(0)
  page.once('dialog',dialog=>dialog.accept())
  await select.click()
  await expect(controls.getByRole('button',{name:'Load active model',exact:true})).toBeDisabled()
  await expect(controls.getByText(/Currently loaded: Road baseline/)).toBeVisible()
  await controls.getByRole('button',{name:'Close annotation controls',exact:true}).click()
  await expect(annotation.getByText('Road candidate',{exact:true})).toBeVisible()
  expect(selections).toBe(1);expect(loads).toBe(1)
  const stored = { id:'1'.repeat(64), name:'Long name '.repeat(11).trim(), bytes:4,
    sha256:'9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08',
    kind:'imported', ancestry:[], source_scope:null, source_version:null }
  await page.route(url=>url.pathname==='/api/model-lake/weights',route=>{
    expect(new URL(route.request().url()).searchParams.get('revision')).toBe('8')
    Object.assign(inventory,{revision:9,intake:[stored]})
    return route.fulfill({json:stored})
  })
  await page.route(url=>url.pathname==='/api/model-lake/weights/'+stored.id+'/verify',route=>{
    expect(route.request().postDataJSON()).toEqual({revision:9})
    return route.fulfill({json:stored})
  })
  await staged.click()
  await file.setInputFiles({name:'road.safetensors',mimeType:'application/octet-stream',buffer:Buffer.from('test')})
  await library.getByLabel('Display name').fill(stored.name)
  await library.getByRole('button',{name:'Store weights'}).click()
  await library.getByText(/External weights · 1 stored/).waitFor()
  await library.getByText(/Long name .*Imported/).click()
  await library.getByRole('button',{name:'Verify stored bytes'}).click()
  await expect(library.getByText(/Verified size and SHA-256/)).toBeVisible()
  expect(await library.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await page.screenshot({path:testInfo.outputPath('verified-narrow.png')})
  await library.getByText(/External weights · 1 stored/).click()
  await page.getByRole('button',{name:'Advanced',exact:true}).click()
  await page.getByRole('link',{name:'Model lifecycle settings',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Model lifecycle settings',exact:true})).toBeVisible()
  await expect(page.getByLabel('Metric',{exact:true})).toHaveValue('box.map50')
  await page.getByRole('button',{name:'Advanced',exact:true}).click()
  await page.getByRole('link',{name:'Manage storage',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Manage storage',exact:true})).toBeVisible()
  await page.getByText('Model storage and capacity',{exact:true}).click()
  await expect(page.getByText(/Registry metadata/)).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('manage-storage-narrow.png'),fullPage:true})
  await page.getByRole('link',{name:'Models',exact:true}).click()
  await page.setViewportSize({width:1440,height:900})
  await expect(library.getByRole('article')).toHaveCount(1)
  await card.getByRole('button',{name:/^Last checkpoint/}).click()
  await card.getByRole('button',{name:'Details',exact:true}).click()
  await expect(details.getByRole('heading',{name:'Road candidate',exact:true})).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('model-details-desktop.png'),fullPage:true})
  await page.setViewportSize({width:390,height:844})
  await expect(details).toBeVisible()
  expect(await details.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  const bounds=await details.boundingBox()
  expect(bounds!.y).toBe(0)
  expect(bounds!.height).toBe(844)
  const scrollBody=details.getByTestId('model-details-body')
  await details.getByText('Evaluation evidence',{exact:true}).click()
  await details.getByText('Scientific lifecycle',{exact:true}).click()
  await expect.poll(()=>scrollBody.evaluate(node=>node.scrollHeight>node.clientHeight)).toBe(true)
  await scrollBody.evaluate(node=>node.scrollTop=node.scrollHeight)
  expect(await scrollBody.evaluate(node=>Math.abs(node.scrollHeight-node.clientHeight-node.scrollTop)<=1)).toBe(true)
  const closeBounds=await details.getByRole('button',{name:'Close details',exact:true}).boundingBox()
  expect(closeBounds!.y).toBeGreaterThanOrEqual(0)
  expect(closeBounds!.y+closeBounds!.height).toBeLessThan(57)
  await expect(details.getByRole('button',{name:'Close details',exact:true})).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('model-details-narrow.png'),fullPage:true})
})

test('unified library discovers completed checkpoints without registration and binds test evidence to exact identities', async ({page},testInfo)=>{
  await installMockBackend(page)
  await page.route(url=>url.pathname==='/api/annotations/review-index',r=>r.fulfill({json:{images:[],total_images:1,unresolved_images:0}}))
  await page.route(url=>url.pathname==='/api/annotations/class-counts',r=>r.fulfill({json:{counts:[],total:0}}))
  const scope='a'.repeat(64), source='11111111111141118111111111111111', other='22222222222242228222222222222222'
  const bestHash='b'.repeat(64),lastHash='c'.repeat(64),version='d'.repeat(64)
  const created='2026-12-03T08:00:00Z', model={model_family:'yolov8',model_scale:'n',architecture_head:'detect'}
  const settings={image_size:192,batch_size:1,confidence_ppm:2000,iou_ppm:700000,max_detections:300,seed:9,precision:'fp32'}
  const checkpoint=(role:string,sha256:string,map50_95:number)=>({role,sha256,epoch:role==='best'?1:2,bytes:1024,
    validation:{box:{map50:.8,map50_95,precision:.7,recall:.6},mask:null}})
  const completed=(id:string,name:string,checkpoints:object[])=>({run_id:id,output_sha256:'e'.repeat(64),
    experiment_name:name,model,task:'object_detection',finished_at:created,completed_epochs:2,total_epochs:2,
    result_kind:'training',checkpoints})
  const first=completed(source,'Road experiment',[checkpoint('best',bestHash,.45),checkpoint('last',lastHash,.31)])
  const second=completed(other,'Bridge experiment',[checkpoint('best','f'.repeat(64),.8),{...checkpoint('last','f'.repeat(64),.8),epoch:1}])
  const group='9'.repeat(64), different='8'.repeat(64)
  const evaluation=(id:string,run_id:string,role:string,hash:string,comparison_group:string,ap:number)=>({
    evaluation_run_id:id,source_run_id:run_id,checkpoint_role:role,checkpoint_sha256:hash,comparison_group,
    created_at:created,snapshot_id:'7'.repeat(64),population_digest:'6'.repeat(64),model,task:'object_detection',
    settings,device:'cpu',platform:'windows',images:3,labels:['crack'],validation:null,classes:[],
    box:{map50_95:ap,map50:.8,precision:.7,recall:.6},mask:null})
  const matching=evaluation('33333333333343338333333333333333',source,'best',bestHash,group,.56)
  const wrongHash=evaluation('44444444444444448444444444444444',source,'last',bestHash,group,.99)
  const later=evaluation('55555555555545558555555555555555',other,'best','f'.repeat(64),different,.9)
  const refreshed={...evaluation('66666666666646668666666666666666',source,'best',bestHash,group,.66),created_at:'2026-12-04T08:00:00Z'}
  let registered=false, registeredLast=false, pages=0, writes=0, testsReady=false, evaluations=0, registryRevision=0
  const lastVersion='a'.repeat(64)
  let receipt: object
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'1'.repeat(64),framework_available:true,profiles:{'trusted-local-v1':['cpu']},
    devices:[{id:'cpu',label:'CPU'}],models:[],checkpoint_assets:[],held_out_evaluation_version:1}}))
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  const run={run_id:source,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,created_at:created,
    progress:{completed:2,total:2},result:{kind:'ultralytics_train_v1',output_sha256:'e'.repeat(64)},error:null}
  const bestArtifact={role:'best',epoch:1,bytes:1024,sha256:bestHash}
  const lastArtifact={role:'last',epoch:2,bytes:1024,sha256:lastHash}
  await page.route(url=>url.pathname==='/api/trainer/runs/'+source,r=>r.fulfill({json:{project_scope:scope,run}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+source+'/results',r=>r.fulfill({json:{
    kind:'training',project_scope:scope,run_id:source,elapsed_seconds:2,output_sha256:'e'.repeat(64),verification:'verified',
    artifacts:[bestArtifact,lastArtifact],final:{epoch:2},best:{epoch:1},epochs:[{epoch:1},{epoch:2}],
    checkpoints:{best:bestArtifact,last:lastArtifact},provenance:{plan_id:bestHash,snapshot_id:bestHash,
      split_plan:{train_member_ids:['train'],validation_member_ids:['val']},model_identity:model,
      training_config:{epochs:2,batch_size:1,training_seed:1},execution_profile:'trusted-local-v1',device:'cpu'}}}))
  await page.route(url=>url.pathname==='/api/trainer/evaluations',r=>{
    evaluations++
    expect(r.request().postDataJSON()).toMatchObject({source_run_id:source,checkpoint_role:'best',model_version_id:version,
      dataset:'independent_test',snapshot_id:'7'.repeat(64),settings})
    receipt={kind:'evaluation',scope_id:scope,model_version_id:version,submission_id:r.request().postDataJSON().submission_id,
      status:'finished',run_id:refreshed.evaluation_run_id,error:null}
    return r.fulfill({status:202,json:receipt})
  })
  await page.route(url=>url.pathname.startsWith('/api/trainer/submissions/'),r=>r.fulfill({json:receipt}))
  await page.route(url=>url.pathname==='/api/trainer/model-library',r=>{
    expect(new URL(r.request().url()).searchParams.get('project_scope')).toBe(scope)
    pages++
    const more=new URL(r.request().url()).searchParams.get('after_run_id')===source
    return r.fulfill({json:{project_scope:scope,items:more?[second]:[first],
      test_results:more?[later]:testsReady?[matching,wrongHash,...(evaluations?[refreshed]:[])]:[],unavailable_tests:[],
      next_after_run_id:more?null:source}})
  })
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{
    scope,revision:registryRevision,active:null,baseline:null,policy:null,assessment:null,
    versions:[...(registered?[{id:version,name:'Road registered',status:'candidate',created_at:created,run_id:source,
      role:'best',bytes:1024,sha256:bestHash,family:'yolov8',scale:'n',task:'object_detection',
      compatibility_error:null,evaluation_count:0}]:[]),
      ...(registeredLast?[{id:lastVersion,name:'Last registered',status:'candidate',created_at:created,run_id:source,
        role:'last',bytes:1024,sha256:lastHash,family:'yolov8',scale:'n',task:'object_detection',
        compatibility_error:null,evaluation_count:0}]:[])],
    runtime:{version_id:null,preview:false,loading:false,error:null},capacity:{artifact_bytes:0,limit_bytes:100000,
      max_versions:128,registry_bytes:0,registry_bytes_remaining:4096,max_revisions:512,revisions_remaining:512,max_evaluations_per_version:8}}}))
  await page.route(url=>url.pathname.startsWith('/api/model-lake/versions'),r=>{
    if(r.request().method()==='POST'&&new URL(r.request().url()).pathname==='/api/model-lake/versions'){
      writes++
      const body=r.request().postDataJSON()
      expect(body).toEqual({run_id:source,role:body.role,name:'',description:''})
      registryRevision++
      if(body.role==='last'){registeredLast=true;return r.fulfill({status:201,json:{id:lastVersion}})}
      expect(body.role).toBe('best');registered=true
      return r.fulfill({status:201,json:{id:version}})
    }
    if(r.request().method()==='POST'&&new URL(r.request().url()).pathname===`/api/model-lake/versions/${version}/unregister`){
      expect(r.request().postDataJSON()).toEqual({revision:registryRevision})
      expect(registered).toBe(true)
      writes++;registryRevision++;registered=false
      return r.fulfill({json:{id:version,status:'unregistered'}})
    }
    if(r.request().method()==='POST'&&new URL(r.request().url()).pathname===`/api/model-lake/versions/${version}/evidence`){
      expect(r.request().postDataJSON()).toEqual({revision:registryRevision,run_id:matching.evaluation_run_id})
      expect(registered).toBe(true)
      writes++;registryRevision++
      return r.fulfill({json:{evaluation_id:'e'.repeat(64)}})
    }
    if(r.request().method()==='GET'&&new URL(r.request().url()).pathname.endsWith(lastVersion))
      return r.fulfill({json:{id:lastVersion,verification:'verified',name:'Last registered',description:'',parent:null,
        source:{run_id:source,role:'last',epoch:2,classes:['crack'],execution_profile:'trusted-local-v1',
          plan:{split_plan:{train_member_ids:['train'],validation_member_ids:['val']}}},
        history:[],evaluations:{},metric_catalog:{schema_version:1,metrics:[]}}})
    if(r.request().method()==='GET'&&new URL(r.request().url()).pathname.endsWith(version))
      return r.fulfill({json:{id:version,verification:'verified',name:'Road registered',description:'',parent:null,
        source:{run_id:source,role:'best',epoch:1,classes:['crack'],execution_profile:'trusted-local-v1',
          plan:{split_plan:{train_member_ids:['train'],validation_member_ids:['val']}}},
        history:[],evaluations:{},metric_catalog:{schema_version:1,metrics:[]}}})
    if(r.request().method()==='POST')writes++
    return r.fulfill({status:409,json:{detail:{code:'unexpected_write'}}})
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button',{name:'Trainer',exact:true}).click()
  const library=page.getByRole('region',{name:'Trainer library'})
  await expect(library.getByRole('heading',{name:'Model library',exact:true})).toBeVisible()
  const road=library.getByRole('article',{name:'Road experiment',exact:true})
  const best=road.getByRole('button',{name:/^Best checkpoint/})
  const last=road.getByRole('button',{name:/^Last checkpoint/})
  await expect(library.getByRole('article')).toHaveCount(1)
  await expect(best).toHaveAttribute('aria-pressed','true')
  await expect(road).toContainText('0.450')
  const recordedMetrics=road.getByRole('table',{name:'Checkpoint metrics'})
  await expect(recordedMetrics.getByRole('row',{name:/^Val results/}).getByRole('cell')).toHaveText(['0.700','0.600','0.800','0.450'])
  await expect(recordedMetrics.getByRole('row',{name:/^Val results/}).getByRole('cell').first()).toHaveCSS('font-size','12px')
  await expect(recordedMetrics.getByRole('row',{name:/^Test results/})).toHaveCount(0)
  await expect(road).not.toContainText('0.310')
  await expect(road).toContainText('Not registered')
  // Keep the common detection card compact without shrinking control targets.
  await page.setViewportSize({width:1440,height:900})
  await expect(road.getByRole('link',{name:'View results',exact:true})).toBeVisible()
  await road.screenshot({path:testInfo.outputPath('compact-model-card-desktop.png')})
  const cardLayout=await road.evaluate(node=>{
    const rect=node.getBoundingClientRect()
    const toggle=node.querySelector('[aria-pressed="true"]')!.getBoundingClientRect()
    const action=[...node.querySelectorAll('a')].find(link=>link.textContent==='View results')!.getBoundingClientRect()
    return {width:rect.width,height:rect.height,toggleHeight:toggle.height,actionHeight:action.height}
  })
  console.log('Compact detection card (CSS px):',JSON.stringify(cardLayout))
  expect.soft(cardLayout.height).toBeLessThanOrEqual(230)
  expect.soft(cardLayout.toggleHeight).toBeGreaterThanOrEqual(32)
  expect.soft(cardLayout.toggleHeight).toBeLessThanOrEqual(36)
  expect.soft(cardLayout.actionHeight).toBeGreaterThanOrEqual(32)
  expect.soft(cardLayout.actionHeight).toBeLessThanOrEqual(36)
  await page.setViewportSize({width:390,height:844})
  expect.soft(await road.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await road.screenshot({path:testInfo.outputPath('compact-model-card-narrow.png')})
  await page.setViewportSize({width:1440,height:900})
  await expect(road.getByRole('link',{name:'Use for annotation',exact:true})).toHaveAttribute('href',`/trainer?view=results&run=${source}&section=checkpoints&checkpoint=best&annotation=1`)
  await last.click()
  await expect(last).toHaveAttribute('aria-pressed','true')
  await expect(road).toContainText('0.310')
  await expect(road).not.toContainText('0.450')
  await expect(road.getByRole('link',{name:'Use for annotation',exact:true})).toHaveAttribute('href',`/trainer?view=results&run=${source}&section=checkpoints&checkpoint=last&annotation=1`)
  await best.click()
  await expect(page.getByRole('region',{name:'Recent experiments'})).toHaveCount(0)
  expect(writes).toBe(0)
  testsReady=true; registered=true; registryRevision++
  await library.getByRole('button',{name:'Refresh',exact:true}).click()
  await expect(library.getByRole('article')).toHaveCount(1)
  await expect(road).toContainText('Road registered')
  await expect(road).toContainText('0.560')
  await last.click()
  await expect(road).not.toContainText('0.990')
  await expect(road).not.toContainText('0.560')
  await expect(road).toContainText('No verified test result')
  const filters=library.getByRole('group',{name:'Filter models'})
  await filters.getByRole('button',{name:'Candidates',exact:true}).click()
  await expect(library.getByRole('article')).toHaveCount(1)
  await expect(road).toContainText('0.560')
  await expect(best).toHaveAttribute('aria-pressed','true')
  await expect(last).toHaveCount(0)
  await filters.getByRole('button',{name:'Not registered',exact:true}).click()
  await expect(last).toHaveAttribute('aria-pressed','true')
  await expect(road).toContainText('0.310')
  await filters.getByRole('button',{name:'All',exact:true}).click()
  await best.click()
  await library.getByRole('button',{name:'Load more history'}).click()
  const bridge=library.getByRole('article',{name:'Bridge experiment',exact:true})
  await expect(library.getByRole('article')).toHaveCount(2)
  await expect(bridge).toBeVisible()
  const comparison=page.getByRole('region',{name:'Test performance comparison'})
  await comparison.getByLabel('Comparable test group').selectOption(different)
  await expect(bridge).toContainText('0.900')
  await bridge.getByRole('button',{name:/^Last checkpoint/}).click()
  await expect(bridge).toContainText('0.800')
  await expect(bridge).not.toContainText('0.900')
  await expect(bridge).toContainText('No verified test result')
  await bridge.getByRole('button',{name:/^Best checkpoint/}).click()
  await expect(bridge).toContainText('0.900')
  // Changing the comparison group must not hide a model's own latest test.
  await expect(road).toContainText('0.560')
  await expect(road).toContainText('Other test group')
  await expect(comparison.getByRole('row',{name:/Road experiment/})).toHaveCount(0)
  expect(pages).toBe(3)
  expect(writes).toBe(0)
  await page.setViewportSize({width:1440,height:900})
  await library.screenshot({path:testInfo.outputPath('unified-library-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  expect(await library.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await library.screenshot({path:testInfo.outputPath('unified-library-narrow.png')})
  await last.click()
  await road.getByRole('link',{name:'Evaluate on test set',exact:true}).click()
  await expect(page).toHaveURL(/view=results&run=.*checkpoint=last/)
  await expect(page.getByLabel('Checkpoint',{exact:true})).toHaveValue('last')
  await expect(page.getByLabel('Evaluation dataset',{exact:true})).toHaveValue('independent_test')
  await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue('7'.repeat(64))
  await expect(page.getByLabel('Image size (px)')).toHaveValue('192')
  await page.getByRole('link',{name:'Models',exact:true}).click()
  await expect(best).toHaveAttribute('aria-pressed','true')
  await expect(road).toContainText('0.560')
  await road.getByRole('link',{name:'Evaluate on test set',exact:true}).click()
  await expect(page.getByLabel('Evaluation dataset',{exact:true})).toHaveValue('independent_test')
  await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue('7'.repeat(64))
  await expect(page.getByLabel('Image size (px)')).toHaveValue('192')
  expect(evaluations).toBe(0)
  await page.getByRole('button',{name:'Start test evaluation',exact:true}).click()
  await page.getByRole('dialog',{name:'Model details'}).getByRole('button',{name:'Close details',exact:true}).click()
  await expect(road).toContainText('0.660')
  await expect(library.getByRole('article')).toHaveCount(1)
  expect(evaluations).toBe(1)
  expect(writes).toBe(0)
  await last.click()
  await road.getByRole('link',{name:'Use for annotation',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Register checkpoint for annotation',exact:true})).toBeVisible()
  await expect(page.getByRole('button',{name:'Register best',exact:true})).toHaveCount(0)
  await expect(page.getByRole('button',{name:'Register last',exact:true})).toBeVisible()
  expect(writes).toBe(0)
  await page.getByRole('button',{name:'Register last',exact:true}).click()
  await page.getByRole('link',{name:'Continue to annotation controls',exact:true}).click()
  const drawer=page.getByRole('dialog',{name:'Use for annotation',exact:true})
  await expect(drawer.getByRole('heading',{name:'Last registered',exact:true})).toBeVisible()
  await expect(drawer.getByRole('button',{name:'Preview model',exact:true})).toBeDisabled()
  await expect(drawer.getByRole('button',{name:'Select for annotation',exact:true})).toHaveCount(0)
  expect(writes).toBe(1)
  await drawer.getByRole('button',{name:'Close annotation controls',exact:true}).click()
  await expect(library.getByRole('article')).toHaveCount(1)
  await expect(best).toHaveAttribute('aria-pressed','true')
  await expect(road).toContainText('Road registered')
  await last.click()
  await expect(road).toContainText('Last registered')
  await expect(road).toContainText('0.310')
  await expect(road.getByRole('button',{name:'Details',exact:true})).toBeVisible()
  await expect(last).toHaveText('Last')
  await expect(best).toHaveText('Best')
  await expect(road.getByText('Attached evaluations',{exact:true})).toHaveCount(0)
  const train=road.getByRole('link',{name:'Train from checkpoint',exact:true})
  await expect(train).toHaveAttribute('href',`/trainer?view=new&parent=${lastVersion}`)
  expect(await train.evaluate(node=>!!(node.compareDocumentPosition(node.parentElement!.querySelector('button[aria-haspopup="dialog"]')!)&Node.DOCUMENT_POSITION_FOLLOWING))).toBe(true)
  expect(writes).toBe(1)
  // Registration must be derived from authoritative inventory on every row,
  // including after remounting the page. Confirming unregister is explicit.
  const annotation=page.getByRole('region',{name:'Annotation model'})
  await annotation.getByLabel('Registered checkpoint').selectOption(lastVersion)
  await annotation.getByRole('button',{name:'Use for annotation',exact:true}).click()
  await expect(drawer.getByRole('heading',{name:'Last registered',exact:true})).toBeVisible()
  await drawer.getByRole('button',{name:'Close annotation controls',exact:true}).click()
  await comparison.getByLabel('Comparable test group').selectOption(group)
  const compared=comparison.getByRole('row').filter({has:page.locator('a[href="/trainer?view=results&run='+matching.evaluation_run_id+'"]')})
  const unregister=compared.getByRole('button',{name:'Unregister model',exact:true})
  const register=compared.getByRole('button',{name:'Register model',exact:true})
  await expect(unregister).toBeEnabled()
  await expect(unregister).toHaveClass(/btn-danger/)
  await expect(compared.getByRole('link',{name:'View evaluation',exact:true})).toHaveText('View')
  await page.setViewportSize({width:1440,height:900})
  await comparison.screenshot({path:testInfo.outputPath('registered-test-comparison.png')})
  page.once('dialog',dialog=>dialog.dismiss())
  await unregister.click()
  expect(writes).toBe(1)
  page.once('dialog',dialog=>dialog.accept())
  await unregister.click()
  await expect(register).toBeEnabled()
  expect(writes).toBe(2)
  await best.click()
  await expect(road).toContainText('Not registered')
  await expect(road).not.toContainText('Road registered')
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await page.getByRole('link',{name:'Models',exact:true}).click()
  await expect(register).toBeEnabled()
  await register.click()
  await expect(unregister).toBeEnabled()
  await expect(road).toContainText('Road registered')
  expect(writes).toBe(4)
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await page.getByRole('link',{name:'Models',exact:true}).click()
  await expect(unregister).toBeEnabled()
})

test('retains imported evidence and reports non-adoptable parent assessment', async ({page})=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), intake='1'.repeat(64), child='2'.repeat(64)
  const parentEvidence='3'.repeat(64), childEvidence='4'.repeat(64)
  const parentRun='12345678901240118123456789012345', childRun='22345678901240118123456789012345'
  let revision=1, attached=false, assessments=0
  const campaignId='8'.repeat(64)
  const settings={image_size:320,batch_size:2,confidence_ppm:1000,iou_ppm:450000,max_detections:32,seed:19,precision:'fp32',inference_profile:'square_letterbox_v1'}
  const campaign={id:campaignId,anchor:{id:intake,sha256:'5'.repeat(64)},test_snapshot_id:'9'.repeat(64),settings}
  let operationalChecks=0
  const stored={id:intake,name:'Original A',bytes:1024,sha256:'5'.repeat(64),kind:'imported',
    ancestry:[],source_scope:null,source_version:null,tensor_training:true}
  const version={id:child,status:'candidate',name:'Adapted V1',created_at:'2026-12-03T00:00:00Z',
    run_id:childRun,role:'last',bytes:2048,sha256:'6'.repeat(64),task:'object_detection',family:'yolov8',scale:'n',
    compatibility_error:null,evaluation_count:1}
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'control',profiles:{'trusted-local-v1':['cpu']}
  }}))
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{
    scope,revision,active:null,baseline:null,policy:null,assessment:null,comparison:null,
    versions:[version],intake:[stored],operational_campaigns:[campaign],runtime:{version_id:null,preview:false,loading:false,error:null},
    capacity:{artifact_bytes:3072,pending_bytes:0,limit_bytes:8192,max_versions:128,registry_bytes:1024,
      registry_bytes_remaining:4096,max_registry_bytes:5120,max_revisions:512,revisions_remaining:511,max_evaluations_per_version:8}
  }}))
  await page.route(url=>url.pathname==='/api/model-lake/weights/'+intake+'/evidence',r=>{
    expect(r.request().headers()['x-trainer-control']).toBe('control')
    if(r.request().method()==='POST'){
      expect(r.request().postDataJSON()).toEqual({revision:1,run_id:parentRun})
      attached=true;revision++
      return r.fulfill({json:{evaluation_id:parentEvidence}})
    }
    return r.fulfill({json:{evaluations:attached?{[parentEvidence]:{
      result:{run_id:parentRun,evaluation:{dataset:'independent_test',intake_id:intake}},observations:{'box.map50':.3}
    }}:{}}})
  })
  await page.route(url=>url.pathname==='/api/model-lake/versions/'+child,r=>r.fulfill({json:{
    id:child,verification:'verified',name:version.name,description:'',parent:null,
    source:{classes:['crack'],run_id:childRun,role:'last',epoch:1,execution_profile:'trusted-local-v1',
      plan:{initialization:{kind:'imported_safetensors',version_id:intake},split_plan:{validation_member_ids:[]}}},
    history:[],metric_catalog:{schema_version:1,metrics:[]},
    evaluations:{[childEvidence]:{result:{run_id:childRun,provenance:{},evaluation:{dataset:'independent_test'}},observations:{}}}
  }}))
  await page.route(url=>url.pathname==='/api/model-lake/versions/'+child+'/imported-assessment',r=>{
    expect(r.request().postDataJSON()).toEqual({revision:2,intake_id:intake,intake_evaluation_id:parentEvidence,evaluation_id:childEvidence})
    assessments++
    return r.fulfill({json:{id:'7'.repeat(64),revision:2,
      baseline:{kind:'intake',version_id:intake,evaluation_id:parentEvidence},
      candidate:{kind:'registered',version_id:child,evaluation_id:childEvidence},
      policy_id:null,comparability:{classification:'strict',differences:[]},outcomes:[],
      conflicts:[],missing:['programme_history','upstream_membership'],local_exclusions:'verified_direct_parent',
      independence:'unknown',retention:'unknown',eligible:false,adopted:false,activated:false}})
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button',{name:'Trainer',exact:true}).click()
  const library=page.getByRole('region',{name:'Trainer library'})
  await expect(library.getByRole('heading',{name:'Model library',exact:true})).toBeVisible()
  await library.getByText(/External weights.*1 stored/).click()
  await library.getByText(/Original A.*Imported/).click()
  await library.getByRole('button',{name:'Show evaluation evidence',exact:true}).click()
  await library.getByLabel('Imported evaluation run ID').fill(parentRun)
  await library.getByRole('button',{name:'Attach imported evaluation',exact:true}).click()
  await expect.poll(()=>attached).toBe(true)
  await expect(library.getByRole('button',{name:'Show evaluation evidence',exact:true})).toBeVisible()
  await library.getByRole('button',{name:'Show evaluation evidence',exact:true}).click()
  await expect(library.getByText('1 retained evaluations',{exact:true})).toBeVisible()
  await library.getByRole('button',{name:'Details',exact:true}).click()
  const panel=page.getByRole('region',{name:'Imported parent assessment'})
  await panel.getByRole('button',{name:'Show parent evaluation evidence',exact:true}).click()
  await panel.getByRole('button',{name:'Assess imported parent and child',exact:true}).click()
  await expect(panel.getByText('Operational adoption unavailable',{exact:true})).toBeVisible()
  await expect(panel.getByText('verified direct parent',{exact:true})).toBeVisible()
  await expect(panel.getByText(/Missing evidence:.*programme history/)).toBeVisible()
  expect(assessments).toBe(1)
  await page.route(url=>url.pathname==='/api/model-lake/versions/'+child+'/operational-assessment',r=>{
    expect(r.request().postDataJSON()).toEqual({revision:2,campaign_id:campaignId,intake_evaluation_id:parentEvidence,evaluation_id:childEvidence})
    operationalChecks++
    return r.fulfill({json:{id:'b'.repeat(64),revision:2,campaign_id:campaignId,
      baseline:{id:intake,evaluation_id:parentEvidence},candidate:{id:child,evaluation_id:childEvidence},
      comparability:{classification:'strict',differences:[]},outcomes:[],coverage:{images:2},
      independence:'conflict',upstream_membership:'known_overlap',conflicts:['upstream_training_overlap'],
      adequacy:'meets_declared_policy',evaluation_settings:settings,eligible:false,retention:'unknown'}})
  })
  await panel.getByRole('button',{name:'Assess reserved operational campaign'}).click()
  await expect(panel.getByText('Operational adoption blocked',{exact:true})).toBeVisible()
  await expect(panel.getByText(/upstream training overlap/)).toBeVisible()
  await expect(panel.getByText(/Bound annotation settings: 320 px/)).toBeVisible()
  await expect(panel.getByRole('button',{name:'Adopt for annotation'})).toHaveCount(0)
  expect(operationalChecks).toBe(1)
})

test('active campaign is closed explicitly and then reports its final state', async ({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), campaignId='8'.repeat(64), intake='1'.repeat(64)
  const settings={image_size:320,batch_size:2,confidence_ppm:1000,iou_ppm:450000,max_detections:32,seed:19,precision:'fp32',inference_profile:'square_letterbox_v1'}
  const campaign={id:campaignId,anchor:{id:intake,sha256:'5'.repeat(64)},test_snapshot_id:'9'.repeat(64),settings,
    status:'active',closure:null as null|{revision:number;at:string;reason:string}}
  let revision=6
  const closures:unknown[]=[]
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'control',profiles:{'trusted-local-v1':['cpu']}
  }}))
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{
    scope,revision,active:null,baseline:null,policy:null,assessment:null,comparison:null,
    versions:[],intake:[{id:intake,name:'Original A',bytes:1024,sha256:'5'.repeat(64),kind:'imported',
      ancestry:[],source_scope:null,source_version:null,tensor_training:true}],
    operational_campaigns:[campaign],runtime:{version_id:null,preview:false,loading:false,error:null},
    capacity:{artifact_bytes:3072,pending_bytes:0,limit_bytes:8192,max_versions:128,registry_bytes:1024,
      registry_bytes_remaining:4096,max_registry_bytes:5120,max_revisions:512,revisions_remaining:506,max_evaluations_per_version:8}
  }}))
  await page.route(url=>url.pathname==='/api/model-lake/operational/preconditions',r=>r.fulfill({json:{
    revision,phase:campaign.status==='closed'?'closed':'blocked',can_declare:false,ready_preparation_id:null,run_count:3,receipt_count:3,
    reasons:campaign.status==='closed'?[]:['Extra, failed or interrupted submissions prevent this first-cycle qualification.']
  }}))
  await page.route(url=>url.pathname==='/api/model-lake/operational/close',r=>{
    expect(r.request().headers()['x-trainer-control']).toBe('control')
    closures.push(r.request().postDataJSON())
    if(closures.length===1)return r.fulfill({status:409,json:{detail:{code:'submission_busy'}}})
    if(closures.length===2)return r.fulfill({status:409,json:{detail:{code:'campaign_operation_pending'}}})
    revision++;campaign.status='closed'
    campaign.closure={revision,at:'2026-12-16T00:00:00+00:00',reason:'Candidate evaluation failed'}
    return r.fulfill({json:{revision,campaign_id:campaignId,status:'closed'}})
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button',{name:'Trainer',exact:true}).click()
  const panel=page.locator('details').filter({has:page.getByText('Operational adoption and rollback',{exact:true})}).last()
  const open=async()=>{
    if(await panel.getAttribute('open')===null)await panel.getByText('Operational adoption and rollback',{exact:true}).click()
  }
  await open()
  await expect(panel.getByText(/Campaign stage: blocked/)).toBeVisible()
  await expect(panel.getByText(/only its reserved evaluations are accepted/)).toBeVisible()
  const close=panel.getByRole('button',{name:'Close campaign',exact:true})
  await expect(close).toBeDisabled()
  await panel.getByLabel('Closure reason').fill('Candidate evaluation failed')
  await page.screenshot({path:testInfo.outputPath('campaign-active.png'),fullPage:true})
  page.once('dialog',dialog=>dialog.dismiss())
  await close.click()
  expect(closures).toHaveLength(0)
  page.on('dialog',dialog=>{expect(dialog.message()).toContain('permanently');return dialog.accept()})
  await close.click()
  await expect(page.getByText('A Trainer operation holds the project lock. Try again after it completes.').first()).toBeVisible()
  await open()
  await close.click()
  await expect(page.getByText(/Finish or cancel the pending evaluation or training/).first()).toBeVisible()
  await open()
  await expect(close).toBeEnabled()
  await close.click()
  await expect.poll(()=>closures.length).toBe(3)
  expect(closures[2]).toEqual({campaign_id:campaignId,reason:'Candidate evaluation failed',revision:6})
  await expect(panel.getByText(`(closed)`)).toHaveCount(1)
  await open()
  await expect(panel.getByText(/Campaign closed: Candidate evaluation failed\./)).toBeVisible()
  await expect(panel.getByText(/Campaign stage: closed/)).toBeVisible()
  await expect(panel.getByText(/Ordinary evaluations are available/)).toBeVisible()
  await expect(panel.getByRole('button',{name:'Close campaign',exact:true})).toHaveCount(0)
  await page.screenshot({path:testInfo.outputPath('campaign-closed.png'),fullPage:true})
})
