import { test, expect, type Page, type Locator } from '@playwright/test'
import { createHash } from 'node:crypto'
import { installMockBackend } from './mock-backend'

// Measure the actual circle against the title, status and any progress bar,
// excluding the expandable diagnostic panel below the phase summary.
async function expectPhaseBadgeCentered(row: Locator) {
  await expect(row).toBeVisible()
  const offset=await row.evaluate(node=>{
    const badge=node.querySelector('span[aria-hidden="true"].rounded-full')!
    const circle=badge.getBoundingClientRect()
    const content=badge.nextElementSibling!.getBoundingClientRect()
    const progress=node.querySelector('progress,[role="progressbar"]')?.getBoundingClientRect()
    const top=Math.min(content.top,progress?.top??content.top)
    const bottom=Math.max(content.bottom,progress?.bottom??content.bottom)
    return Math.abs(circle.top+circle.height/2-(top+bottom)/2)
  })
  expect(offset,'Phase circle must be centered against the complete phase summary').toBeLessThanOrEqual(1)
}

async function openTrainingHistory(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
}

test('name and model stages do not depend on dataset inventory', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  await page.route(url => url.pathname === '/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route =>
    route.fulfill({ json: { project_scope: scope, control_token: 'f'.repeat(64), framework_available: true,
      profiles: { 'trusted-local-v1': ['cpu', 'GPU-12345678-1234-1234-1234-123456789abc'], 'strict-linux-cpu-v1': [] },
      devices: [{ id: 'cpu', label: 'CPU' }, { id: 'GPU-12345678-1234-1234-1234-123456789abc',
        label: 'CUDA \u00b7 6 GiB VRAM \u00b7 RTX 3060 Laptop GPU', total_mib: 6144, free_mib: 6000 }],
      models: [{ resource: 'yolov8n.pt', checkpoint_supported: true },
        { resource: 'yolov8s.pt', checkpoint_supported: true },
        { resource: 'yolo11n.pt', checkpoint_supported: true }],
      checkpoint_assets: [], limits: {} } }))
  await page.route(url => url.pathname === '/api/trainer/runs' || url.pathname === '/api/trainer/submissions', route =>
    route.fulfill({ json: { project_scope: scope, items: [], next_after_run_id: null, next_after_submission_id: null } }))
  await openTrainingHistory(page)
  await page.evaluate(scope => localStorage.setItem('ctl:trainer:guided:' + scope,
    JSON.stringify({ name: 'Previous draft', description: 'Old description' })), scope)

  let releaseCapabilities!: () => void
  const gate = new Promise<void>(resolve => { releaseCapabilities = resolve })
  let capabilitiesFail = true
  let inventoryCalls = 0
  let inventoryFails = true
  await page.route(url => url.pathname === '/api/trainer/capabilities', async route => {
    await gate
    if (capabilitiesFail) return route.fulfill({ status: 503, json: { detail: { code: 'trainer_unavailable' } } })
    return route.fulfill({ json: { project_scope: scope, control_token: 'f'.repeat(64), framework_available: true,
      profiles: { 'trusted-local-v1': ['cpu', 'GPU-12345678-1234-1234-1234-123456789abc'], 'strict-linux-cpu-v1': [] },
      devices: [{ id: 'cpu', label: 'CPU' }, { id: 'GPU-12345678-1234-1234-1234-123456789abc',
        label: 'CUDA \u00b7 6 GiB VRAM \u00b7 RTX 3060 Laptop GPU', total_mib: 6144, free_mib: 6000 }],
      models: [{ resource: 'yolov8n.pt', checkpoint_supported: true },
        { resource: 'yolov8s.pt', checkpoint_supported: true },
        { resource: 'yolo11n.pt', checkpoint_supported: true }],
      checkpoint_assets: [], limits: {} } })
  })
  await page.route(url => url.pathname === '/api/ai/models', route =>
    route.fulfill({ json: [{ name: 'YOLOv8', backend: 'ultralytics', description: '', sizes: ['n'],
      default_size: 'n', size_labels: {}, supported_devices: ['cpu'] },
      ...Array.from({ length: 24 }, (_, i) => ({ name: 'Inspectable model ' + i, backend: 'hf',
        description: '', sizes: ['base'], default_size: 'base', size_labels: {}, supported_devices: ['cpu'] }))] }))
  await page.route(url => url.pathname === '/api/trainer/training-candidates', route => {
    inventoryCalls++
    return inventoryFails
      ? route.fulfill({ status: 409, json: { detail: { code: 'dataset_changed' } } })
      : route.fulfill({ json: { inventory_token: '0'.repeat(64), matched_count: 0, items: [] } })
  })

  try {
    await page.getByRole('link', { name: 'Start new training' }).click()
    const next = page.getByRole('button', { name: 'Continue', exact: true })
    await expect(next).toBeDisabled()
    await page.getByLabel('Experiment name').fill('Current experiment')
    await page.getByLabel('Description').fill('Current description')
    await expect(next).toBeEnabled({ timeout: 2000 })
    expect(await next.evaluate(button => {
      const panel = button.parentElement!
      const mainPanel = button.closest('form')?.querySelector('h2')?.closest('.panel')
      const row = getComputedStyle(panel)
      return { position: row.position, border: row.borderTopWidth,
        separatePanel: panel.classList.contains('panel') && mainPanel?.nextElementSibling === panel }
    })).toEqual({ position: 'sticky', border: '1px', separatePanel: true })
    await next.click()
    await expect(page.getByRole('heading', { name: 'Choose model', exact: true })).toBeVisible()
    await expect(next).toBeDisabled()
    await expect(page.getByText('Loading training capabilities...', { exact: true })).toBeVisible()
    await expect(page.getByText('Training unavailable', { exact: true })).toHaveCount(0)
    await expect(page.getByText('Experiment', { exact: true })).toHaveCount(0)
    expect(inventoryCalls).toBe(0)
  } finally {
    releaseCapabilities()
  }
  await expect(page.getByText(/Could not load training capabilities.*HTTP 503/)).toBeVisible()
  await expect(page.getByText('Training unavailable', { exact: true })).toHaveCount(0)
  capabilitiesFail = false
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'YOLOv8 Detection', exact: true })).toBeVisible()
  const modelCard = page.getByRole('article', { name: 'YOLOv8 Detection', exact: true })
  const confirm = modelCard.getByRole('button', { name: 'Confirm YOLOv8 Detection', exact: true })
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  const otherCard = page.getByRole('article', { name: 'YOLO11 Detection', exact: true })
  await expect(modelCard.getByLabel('Model size', { exact: true })).toHaveCount(0)
  await expect(otherCard.getByLabel('Model size', { exact: true })).toHaveCount(0)
  await expect(confirm).toHaveCount(0)
  await modelCard.getByRole('button', { name: 'Select YOLOv8 Detection', exact: true }).click()
  await expect(modelCard.getByRole('button', { name: 'Select YOLOv8 Detection', exact: true })).toHaveCount(0)
  await expect(otherCard.getByLabel('Model size', { exact: true })).toHaveCount(0)
  await expect(confirm).toBeDisabled()
  await expect(next).toBeDisabled()
  await expect(confirm.locator('svg')).toBeVisible()
  await expect(confirm).toHaveText('')
  await modelCard.getByLabel('Model size', { exact: true }).selectOption('yolov8n.pt')
  await expect(confirm).toBeEnabled()
  await expect(confirm).toHaveAttribute('aria-pressed', 'false')
  await expect(next).toBeDisabled()
  await confirm.click()
  await expect(confirm).toHaveAttribute('aria-pressed', 'true')
  await expect(next).toBeEnabled()
  // Opening another architecture hides the previous variant controls and
  // prevents accidental continuation with a different, unconfirmed choice.
  await otherCard.getByRole('button', { name: 'Select YOLO11 Detection', exact: true }).click()
  await expect(modelCard.getByLabel('Model size', { exact: true })).toHaveCount(0)
  await expect(otherCard.getByLabel('Model size', { exact: true })).toHaveValue('')
  await expect(otherCard.getByRole('button', { name: 'Confirm YOLO11 Detection', exact: true })).toBeDisabled()
  await expect(next).toBeDisabled()
  await modelCard.getByRole('button', { name: 'Select YOLOv8 Detection', exact: true }).click()
  await expect(confirm).toHaveAttribute('aria-pressed', 'true')
  await expect(otherCard.getByLabel('Model size', { exact: true })).toHaveCount(0)
  await expect(next).toBeEnabled()
  await modelCard.getByLabel('Model size', { exact: true }).selectOption('yolov8s.pt')
  await expect(confirm).toHaveAttribute('aria-pressed', 'false')
  await expect(next).toBeDisabled()
  await confirm.click()
  await expect(confirm).toHaveAttribute('aria-pressed', 'true')
  await expect(next).toBeEnabled()

  await expect(page.getByRole('heading', { name: 'Inspectable model 23', exact: true })).toBeVisible()
  const main = page.locator('main')
  for (const viewport of [{ width: 1440, height: 720 }, { width: 390, height: 844 }]) {
    await page.setViewportSize(viewport)
    await main.evaluate(element => { element.scrollTop = (element.scrollHeight - element.clientHeight) / 2 })
    await expect.poll(() => main.evaluate(element => {
      const rail = element.querySelector<HTMLElement>('nav[aria-label="Training stages"]')!
      const footer = Array.from(element.querySelectorAll('button')).find(button => button.textContent === 'Continue')!.parentElement!
      const box = element.getBoundingClientRect()
      const top = rail.getBoundingClientRect()
      const bottom = footer.getBoundingClientRect()
      return { top: Math.round(top.top - box.top), bottom: Math.round(box.bottom - bottom.bottom),
        topCovered: rail.contains(document.elementFromPoint(box.left + box.width / 2, box.top + 1)),
        footerVisible: bottom.bottom <= box.bottom + 1 && bottom.top >= top.bottom }
    })).toEqual({ top: 0, bottom: 16, topCovered: true, footerVisible: true })
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  expect(inventoryCalls).toBe(0)
  await next.click()
  await expect(page.getByRole('heading', { name: 'Data & settings', exact: true })).toBeVisible()
  const profile = page.getByLabel('Execution profile', { exact: true })
  await expect(profile.getByRole('option', { name: 'Local', exact: true })).toHaveCount(1)
  await expect(profile.locator('option[value="strict-linux-cpu-v1"]')).toHaveCount(0)
  await profile.selectOption('trusted-local-v1')
  await expect(page.getByLabel('Device', { exact: true }).getByRole('option', {
    name: 'CUDA \u00b7 6 GiB VRAM \u00b7 RTX 3060 Laptop GPU', exact: true,
  })).toHaveCount(1)
  await expect(page.getByText('Managed checkpoint reference', { exact: true })).toHaveCount(0)
  await expect(page.getByText(/Saved annotations must be approved for training/)).toBeVisible()
  await expect(page.getByText(/Could not load approved images.*HTTP 409/)).toBeVisible()
  await expect(page.getByText('No approved images are available.', { exact: true })).toHaveCount(0)
  await expect(next).toBeDisabled()
  inventoryFails = false
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect(page.getByText('No Saved App Output annotations are available for training.', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await expect(page.getByLabel('Experiment name')).toHaveValue('Current experiment')
  await expect(page.getByLabel('Description')).toHaveValue('Current description')
})

test('storage cleanup binds confirmation to the reviewed resource and reports reclamation', async ({ page },testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const id = '11111111111141118111111111111111'
  const token = 'b'.repeat(64)
  let state = 'retained'
  let confirms = 0
  const protectedId='c'.repeat(64)
  const datasetId='d'.repeat(64), dataset2='e'.repeat(64), frozen='7'.repeat(64)
  const cleared=new Set<string>()
  let datasetConfirms=0, blockSecond=false, snapshotState='retained', snapshotEligible=false, snapshotConfirms=0
  let releaseFirstPreview!:()=>void,releaseSecondPreview!:()=>void
  let releaseFirstRemoval!:()=>void,releaseSecondRemoval!:()=>void
  const firstPreview=new Promise<void>(resolve=>{releaseFirstPreview=resolve})
  const secondPreview=new Promise<void>(resolve=>{releaseSecondPreview=resolve})
  const firstRemoval=new Promise<void>(resolve=>{releaseFirstRemoval=resolve})
  const secondRemoval=new Promise<void>(resolve=>{releaseSecondRemoval=resolve})
  const datasetDetails={name:'Road survey',member_count:200,class_count:8,train_count:160,validation_count:40,
    experiment_names:['Road survey','Second comparison'],last_used_at:'2026-12-09T10:00:00Z'}
  await page.route(url => url.pathname === '/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route =>
    route.fulfill({ json: { project_scope: scope, control_token: token, models: [], profiles: {},
      checkpoint_assets: [], devices: [], limits: {}, framework_available: false } }))
  await page.route(url => url.pathname === '/api/trainer/runs' || url.pathname === '/api/trainer/submissions', route =>
    route.fulfill({ json: { project_scope: scope, items: [], next_after_run_id: null, next_after_submission_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/storage', route => route.fulfill({ json: {
    project_scope: scope, items: [{ kind: 'workspace', id, state, files: 4, logical_bytes: 4096,
      allocated_bytes: null, reserved_bytes: state === 'reclaimed' ? 0 : 4096, retained_bytes: 64,
      blocking_reasons: [], references: [], reclaimable: state === 'retained' },
      {kind:'provider_publication',id:protectedId,state:'retained',files:8,logical_bytes:8192,allocated_bytes:null,
        reserved_bytes:8192,retained_bytes:8192,blocking_reasons:['registered_evaluation_dataset'],
        references:[{kind:'model_version',id:'d'.repeat(64),name:'Retained baseline',reason:'registered_evaluation_dataset',live:true}],reclaimable:false,
        details:{name:'Protected benchmark',member_count:60}},
      {kind:'snapshot',id:frozen,state:snapshotState,logical_bytes:4096,files:5,allocated_bytes:null,reserved_bytes:0,retained_bytes:4096,
        references:[],blocking_reasons:snapshotEligible?[]:['snapshot_reclamation_unavailable'],reclaimable:snapshotEligible&&snapshotState==='retained',
        details:{name:'Road survey snapshot',member_count:200,class_count:8,created_at:'2026-12-08T10:00:00Z'}},
      ...[datasetId,dataset2].map((id,index)=>({kind:'provider_publication',id,state:cleared.has(id)?'reclaimed':'retained',
        logical_bytes:8192,files:8,allocated_bytes:null,reserved_bytes:8192,retained_bytes:8192,blocking_reasons:[],
        references:[],reclaimable:!cleared.has(id),details:{...datasetDetails,name:index?'Comparison dataset':'Road survey'}}))],
    limits: { provider_reservations: 4, provider_bytes: 4096, workspace_slots: 16, project_workspace_bytes: 8192 },
  } }))
  await page.route(url=>url.pathname.startsWith('/api/trainer/storage/')&&url.pathname.endsWith(protectedId+'/reclaim'),route=>{
    expect(route.request().method()).toBe('GET')
    return route.fulfill({json:{project_scope:scope,kind:'provider_publication',resource_id:protectedId,preview_token:null,
      state:'retained',blocking_reasons:['registered_evaluation_dataset'],reclaimable_bytes:0,
      references:[{kind:'model_version',id:'d'.repeat(64),reason:'registered_evaluation_dataset',live:true}]}})
  })
  await page.route(url => url.pathname === `/api/trainer/storage/workspaces/${id}/reclaim`, route => {
    expect(route.request().headers()['x-trainer-control']).toBe(token)
    if (route.request().method() === 'GET') return route.fulfill({ json: {
      project_scope: scope, kind: 'workspace', resource_id: id, preview_token: token,
      state, blocking_reasons: [], references: [], reclaimable_bytes: 4032,
    } })
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, preview_token: token })
    confirms++
    state = 'reclaimed'
    return route.fulfill({ json: { project_scope: scope, kind: 'workspace', resource_id: id, state, reclaimed_bytes: 4032 } })
  })
  await page.route(url=>[datasetId,dataset2].some(id=>url.pathname==='/api/trainer/storage/publications/'+id+'/reclaim'),async route=>{
    const id=new URL(route.request().url()).pathname.split('/').at(-2)!
    if(route.request().method()==='GET'){
      await (id===datasetId?firstPreview:secondPreview)
      return route.fulfill({json:{project_scope:scope,kind:'provider_publication',resource_id:id,
        state:'retained',preview_token:token,reclaimable_bytes:8000,blocking_reasons:[],references:[]}})
    }
    await (id===datasetId?firstRemoval:secondRemoval)
    expect(route.request().postDataJSON()).toEqual({project_scope:scope,preview_token:token})
    datasetConfirms++
    if(blockSecond&&id===dataset2)return route.fulfill({status:409,json:{detail:{code:'reclamation_preview_stale'}}})
    cleared.add(id)
    return route.fulfill({json:{project_scope:scope,kind:'provider_publication',resource_id:id,state:'reclaimed',reclaimed_bytes:8000}})
  })
  await page.route(url=>url.pathname==='/api/trainer/storage/snapshots/'+frozen+'/reclaim',route=>{
    expect(route.request().headers()['x-trainer-control']).toBe(token)
    if(route.request().method()==='GET')return route.fulfill({json:{project_scope:scope,kind:'snapshot',resource_id:frozen,
      state:snapshotState,preview_token:token,reclaimable_bytes:4000,blocking_reasons:[],references:[]}})
    expect(route.request().postDataJSON()).toEqual({project_scope:scope,preview_token:token})
    snapshotConfirms++
    snapshotState='reclaimed'
    return route.fulfill({json:{project_scope:scope,kind:'snapshot',resource_id:frozen,state:snapshotState,reclaimed_bytes:4000}})
  })
  await openTrainingHistory(page)
  await expect(page.getByRole('navigation',{name:'Trainer workspace'}).getByRole('link',{name:'Data & storage'})).toHaveCount(0)
  await page.getByRole('button',{name:'Advanced',exact:true}).click()
  await page.getByRole('link',{name:'Manage storage',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Manage storage',exact:true})).toBeVisible()
  await expect(page.getByRole('group',{name:'Storage categories'}).getByText('Training & evaluation workspaces',{exact:true})).toBeVisible()
  const resources=page.getByRole('region',{name:'Storage resources'})
  await expect(resources.getByText('Road survey',{exact:true})).toBeVisible()
  await expect(resources.getByText('Road survey snapshot',{exact:true})).toBeVisible()
  await expect(resources.getByText('160 train / 40 validation',{exact:true})).toHaveCount(2)
  await expect(resources.getByText(datasetId.slice(0,12),{exact:true})).toHaveCount(0)
  await expect(resources.getByText('Frozen snapshots are protected',{exact:true})).toBeVisible()
  // On a desktop viewport, the filters and search form one horizontal toolbar.
  const typeControl=resources.getByRole('combobox',{name:'Type',exact:true})
  const controls=[typeControl,resources.getByLabel('Cleanup candidates only'),
    resources.getByLabel('Show reclaimed records'),resources.getByRole('button',{name:'Select all unused datasets',exact:true}),
    resources.getByRole('textbox',{name:'Search storage resources'})]
  await expect(typeControl).toBeVisible()
  const boxes=await Promise.all(controls.map(control=>control.boundingBox()))
  const typeBox=boxes[0]!
  for(let i=1;i<boxes.length;i++){
    const current=boxes[i]!
    expect(Math.abs(current.y+current.height/2-(typeBox.y+typeBox.height/2))).toBeLessThanOrEqual(2)
    expect(current.x).toBeGreaterThanOrEqual(boxes[i-1]!.x+boxes[i-1]!.width)
  }
  const typeLabel=await typeControl.locator('..').boundingBox()
  expect(typeLabel!.height).toBeLessThanOrEqual(typeBox.height+2)
  await resources.getByRole('table').scrollIntoViewIfNeeded()
  await page.screenshot({path:testInfo.outputPath('dataset-storage-desktop.png'),fullPage:true})
  await page.getByRole('button',{name:'Select all unused datasets'}).click()
  await expect(page.getByRole('button',{name:'Preview cleanup of 2 selected datasets'})).toBeEnabled()
  await page.getByRole('button',{name:'Preview cleanup of 2 selected datasets'}).click()
  const progress=page.getByRole('region',{name:'Cleanup progress',exact:true})
  try{
    await expect(progress).toBeInViewport()
    await expect(progress).toContainText('Verifying cleanup preview')
    await expect(progress).toContainText('Road survey')
    await expect(progress.getByRole('progressbar',{name:'Resources checked'})).toHaveAttribute('value','0')
    await expect(progress.getByRole('progressbar',{name:'Current resource activity'})).not.toHaveAttribute('value',/.+/)
    await expect(progress).toContainText('0 of 2 resources checked')
    await expect(progress).toContainText('Elapsed')
    await expect(page.getByRole('button',{name:'Confirm cleanup',exact:true})).toHaveCount(0)
    releaseFirstPreview()
    await expect(progress).toContainText('Comparison dataset')
    await expect(progress.getByRole('progressbar',{name:'Resources checked'})).toHaveAttribute('value','1')
    await expect(progress).toContainText('1 of 2 resources checked')
    await page.screenshot({path:testInfo.outputPath('dataset-preview-progress.png'),fullPage:true})
  }finally{releaseFirstPreview();releaseSecondPreview()}
  const batch=page.getByRole('region',{name:'Cleanup preview'})
  await expect(batch).toContainText('Road survey')
  await expect(batch).toContainText('Comparison dataset')
  await expect(batch).toContainText('15.6 KiB')
  expect(datasetConfirms).toBe(0)
  await batch.getByRole('button',{name:'Cancel preview'}).click()
  expect(datasetConfirms).toBe(0)
  await page.getByRole('button',{name:'Preview cleanup of 2 selected datasets'}).click()
  blockSecond=true
  await batch.getByRole('button',{name:'Confirm cleanup'}).click()
  try{
    await expect(progress).toBeInViewport()
    await expect(progress).toContainText('Cleaning up resources')
    await expect(progress).toContainText('Road survey')
    await expect(progress.getByRole('progressbar',{name:'Resources reclaimed'})).toHaveAttribute('value','0')
    expect(datasetConfirms).toBe(0)
    releaseFirstRemoval()
    await expect(progress).toContainText('Comparison dataset')
    await expect(progress.getByRole('progressbar',{name:'Resources reclaimed'})).toHaveAttribute('value','1')
    await expect(progress).toContainText('1 of 2 resources reclaimed')
    await expect(progress).toContainText('7.8 KiB reclaimed')
    expect(datasetConfirms).toBe(1)
    await page.screenshot({path:testInfo.outputPath('dataset-cleanup-progress.png'),fullPage:true})
  }finally{releaseFirstRemoval();releaseSecondRemoval()}
  await expect(progress).toHaveCount(0)
  await expect(page.getByRole('status').filter({hasText:'1 of 2'})).toBeVisible()
  expect(datasetConfirms).toBe(2)
  expect(cleared.size).toBe(1)
  snapshotEligible=true
  await page.reload()
  await expect(resources.getByText('Road survey snapshot',{exact:true})).toBeVisible()
  await page.getByRole('row').filter({hasText:'Road survey snapshot'}).getByRole('checkbox').check()
  await page.getByRole('button',{name:'Preview cleanup of 1 selected dataset'}).click()
  await expect(batch).toContainText('Road survey snapshot')
  expect(snapshotConfirms).toBe(0)
  await batch.getByRole('button',{name:'Confirm cleanup'}).click()
  await expect(page.getByRole('status').filter({hasText:'from this frozen snapshot'})).toBeVisible()
  await expect(resources.getByText('Road survey snapshot',{exact:true})).toHaveCount(0)
  expect(snapshotConfirms).toBe(1)
  await page.getByLabel('Show reclaimed records').check()
  await expect(resources.getByText('Road survey snapshot',{exact:true})).toBeVisible()
  await page.getByLabel('Show reclaimed records').uncheck()
  await page.getByRole('button',{name:'All resources',exact:true}).click()
  await expect(page.getByText('Eligible for cleanup preview',{exact:true}).first()).toBeVisible()
  const protectedRow=page.getByRole('row').filter({hasText:'Needed for registered model evaluation'})
  await protectedRow.getByRole('button',{name:'Preview cleanup',exact:true}).click()
  const preview=page.getByRole('region',{name:'Cleanup preview'})
  await expect(preview).toContainText('Needed for registered model evaluation')
  await expect(preview.getByRole('button',{name:'Confirm cleanup'})).toHaveCount(0)
  await preview.getByRole('button',{name:'Cancel preview'}).click()
  await page.getByRole('button',{name:'Training & evaluation workspaces',exact:false}).click()
  await page.getByLabel('Cleanup candidates only').check()
  await expect(protectedRow).toHaveCount(0)
  await page.getByRole('button', { name: 'Preview cleanup' }).click()
  await expect(page.getByRole('region', { name: 'Cleanup preview' })).toContainText(id)
  expect(confirms).toBe(0)
  await page.getByRole('button', { name: 'Cancel preview' }).click()
  expect(confirms).toBe(0)
  await page.getByRole('button', { name: 'Preview cleanup' }).click()
  await page.getByRole('button', { name: 'Confirm cleanup' }).click()
  await page.getByLabel('Cleanup candidates only').uncheck()
  await page.getByLabel('Show reclaimed records').check()
  await expect(page.getByRole('cell', { name: 'reclaimed', exact: true })).toBeVisible()
  expect(confirms).toBe(1)
})

test('training history polls a registered project and reloads its recorded outcome', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  let completed = false, historyReads=0, receiptReads=0
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,profiles:{},devices:[],models:[],checkpoint_assets:[]}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions',r=>{
    receiptReads++
    return r.fulfill({json:{project_scope:scope,items:[],next_after_submission_id:null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-archive',r=>r.fulfill({json:{project_scope:scope,revision:0,entries:[]}}))
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => {
    expect(route.request().method()).toBe('GET')
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    historyReads++
    return route.fulfill({ json: {
      items: [{
        run_id: '11111111111141118111111111111111',
        execution_kind: 'ultralytics_train_v1',
        state: completed ? 'SUCCEEDED' : 'RUNNING',
        revision: completed ? 8 : 5,
        created_at: '2026-12-02T09:00:00Z',
        progress: { completed: completed ? 2 : 1, total: 2 },
        result: completed ? { kind: 'ultralytics_train_v1', output_sha256: 'b'.repeat(64) } : null,
        error: null,
      }],
      next_after_run_id: null,
    } })
  })
  await openTrainingHistory(page)
  await expect(page.getByText('Running', { exact: true })).toBeVisible()
  await expect(page.getByText('1 / 2 epochs')).toBeVisible()
  completed = true
  await expect(page.getByRole('cell', { name: 'Succeeded', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'View verified results' })).toBeVisible()
  const history=page.getByRole('region',{name:'Trainer history'})
  const refresh=history.getByRole('button',{name:'Refresh',exact:true})
  const settled=historyReads
  const receiptsSettled=receiptReads
  await page.waitForTimeout(11000)
  expect(historyReads).toBe(settled)
  expect(receiptReads).toBe(receiptsSettled)
  await expect(refresh).toBeEnabled()
  await refresh.click()
  await expect.poll(()=>historyReads).toBe(settled+1)
  await page.evaluate(()=>window.dispatchEvent(new Event('focus')))
  await expect.poll(()=>historyReads).toBe(settled+2)
  await page.getByRole('link', { name: /Annotator/ }).click()
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await expect(page.getByRole('button', { name: 'View verified results' })).toBeVisible()
})

test('cancellation sends the displayed revision and waits for a durable terminal state', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const runId = '11111111111141118111111111111111'
  const run = {
    run_id: runId, execution_kind: 'ultralytics_train_v1', state: 'RUNNING',
    revision: 5, created_at: '2026-12-02T09:00:00Z', progress: { completed: 0, total: 2 },
    result: null, error: null,
  }
  let terminal = false
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: {
    items: [terminal ? { ...run, state: 'CANCELLED', revision: 7 } : run],
    next_after_run_id: null,
  } }))
  await page.route(`**/api/trainer/runs/${runId}/cancel`, route => {
    expect(route.request().method()).toBe('POST')
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 5 })
    return route.fulfill({ json: { run: { ...run, state: 'CANCEL_REQUESTED', revision: 6 } } })
  })
  await openTrainingHistory(page)
  await page.getByRole('button', { name: 'Cancel run' }).click()
  await expect(page.getByText('Cancellation requested', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Cancel run' })).toHaveCount(0)
  terminal = true
  await expect(page.getByText('Cancelled', { exact: true })).toBeVisible()
})

test('recovery checks use the displayed revision and require an explicit action after reopening', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const runId = '11111111111141118111111111111111'
  let checks = 0
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: {
    items: [{
      run_id: runId, execution_kind: 'ultralytics_train_v1', state: 'INTERRUPTED',
      revision: 6, created_at: '2026-12-02T09:00:00Z', progress: { completed: 0, total: 2 },
      result: null, error: { code: 'cancellation_requires_intervention' },
    }],
    next_after_run_id: null,
  } }))
  await page.route(`**/api/trainer/runs/${runId}/reconcile`, route => {
    checks++
    expect(route.request().method()).toBe('POST')
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 6 })
    return route.fulfill({ json: {
      project_scope: scope, run_id: runId, revision: 6, status: 'requires_intervention',
      code: 'runtime_missing', requires_intervention: true,
    } })
  })
  await openTrainingHistory(page)
  const check = page.getByRole('button', { name: 'Check recovery', exact: true })
  const message = page.getByText('Runtime or output evidence is incomplete. Manual intervention is required.')
  await expect(check).toBeVisible()
  expect(checks).toBe(0)
  await check.click()
  await expect(message).toBeVisible()
  await page.getByRole('link', { name: /Annotator/ }).click()
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await expect(check).toBeVisible()
  await expect(message).toHaveCount(0)
  expect(checks).toBe(1)
  await check.click()
  await expect(message).toBeVisible()
  expect(checks).toBe(2)
})

test('submission history refreshes the backend token and retry creates a linked receipt after confirmation', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const runId = '11111111111141118111111111111111'
  const originalId = '22222222222242228222222222222222'
  const initial = {
    scope_id: scope, kind: 'training', status: 'cancelled', submission_id: originalId,
    created_at: '2026-12-04T01:00:00Z', updated_at: '2026-12-04T01:01:00Z',
    run_id: runId, revision: 3, run_revision: 7, error: null, retry_of: null,
  }
  let token = 'initial'
  let requests = 0
  let attempts = [initial]
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route =>
    route.fulfill({ json: { project_scope: scope, control_token: token, models: [], profiles: {},
      limits: {}, devices: [], framework_available: false } }))
  await page.route(url => url.pathname === '/api/trainer/submissions', route => {
    if (route.request().headers()['x-trainer-control'] !== token) return route.fulfill({ status: 403 })
    return route.fulfill({ json: { project_scope: scope, items: attempts, next_after_submission_id: null } })
  })
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: {
    items: [{ run_id: runId, execution_kind: 'ultralytics_train_v1', state: 'CANCELLED', revision: 7,
      submission_id: originalId, plan_id: 'b'.repeat(64), created_at: initial.created_at,
      progress: { completed: 0, total: 1 }, result: null, error: null }],
    next_after_run_id: null,
  } }))
  await page.route(`**/api/trainer/runs/${runId}/retry`, route => {
    requests++
    expect(route.request().headers()['x-trainer-control']).toBe(token)
    const body = route.request().postDataJSON()
    expect(body).toMatchObject({ project_scope: scope, source_run_id: runId, expected_revision: 7 })
    expect(body.submission_id).toMatch(/^[a-f0-9]{32}$/)
    const receipt = { ...initial, status: 'preparing', kind: 'retry', submission_id: body.submission_id,
      run_id: null, revision: 1, run_revision: null, retry_of: runId }
    attempts = [receipt, initial]
    return route.fulfill({ status: 202, json: receipt })
  })
  await openTrainingHistory(page)
  const region = page.getByRole('region', { name: 'Trainer history' })
  await expect(region.getByText('Cancelled',{exact:true})).toBeVisible()
  token = 'replacement'
  await page.getByRole('button', { name: 'Retry training', exact: true }).click()
  await expect(page.getByText('Retry training from its original initialization. Optimizer-state continuation is unavailable.')).toBeVisible()
  expect(requests).toBe(0)
  await page.getByRole('button', { name: 'Confirm retry', exact: true }).click()
  await expect(region.getByText('Preparing',{exact:true})).toBeVisible({ timeout: 18000 })
  expect(requests).toBe(1)
  await page.getByRole('link', { name: /Annotator/ }).click()
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await expect(region.getByText('Preparing',{exact:true})).toBeVisible()
  expect(requests).toBe(1)
})

test('resuming a reopened preparation requires a separate training action', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const submissionId = '22222222222242228222222222222222'
  let state = 'preparation_unverified'
  let starts = 0
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route =>
    route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route =>
    route.fulfill({ json: { project_scope: scope, control_token: 'f'.repeat(64), framework_available: false,
      models: [], profiles: {}, limits: {}, devices: [] } }))
  const receipt = () => ({
    scope_id: scope, kind: 'training', status: state, submission_id: submissionId,
    created_at: '2026-12-04T01:00:00Z', updated_at: '2026-12-04T01:00:00Z',
    run_id: null, revision: 2, run_revision: null, error: null, retry_of: null,
    preparation: { publication_id: 'b'.repeat(64), total: 14, completed: state === 'preparation_unverified' ? 8 : 14 },
  })
  await page.route(url => url.pathname === '/api/trainer/submissions', route => route.fulfill({ json: {
    project_scope: scope, items: [receipt()], next_after_submission_id: null,
  } }))
  await page.route(`**/api/trainer/submissions/${submissionId}/resume-preparation`, route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 2 })
    state = 'preparation_ready'
    return route.fulfill({ status: 202, json: receipt() })
  })
  await page.route(`**/api/trainer/submissions/${submissionId}/launch-prepared`, route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 2 })
    starts++
    state = 'preparing'
    return route.fulfill({ status: 202, json: receipt() })
  })
  await openTrainingHistory(page)
  await expect(page.getByText('8 of 14 dataset files processed')).toBeVisible()
  await page.getByRole('button', { name: 'Resume dataset preparation' }).click()
  await expect(page.getByText('14 of 14 dataset files processed')).toBeVisible()
  expect(starts).toBe(0)
  await openTrainingHistory(page)
  await page.getByRole('button', { name: 'Start prepared training' }).click()
  await expect.poll(() => starts).toBe(1)
})

test('training resends the same project-bound intent after losing both responses and reopening', async ({ page }, testInfo) => {
  await installMockBackend(page)
  await page.route(url => url.pathname === '/api/ai/models', route => {
    const category = new URL(route.request().url()).searchParams.get('category')
    return route.fulfill({ json: category === 'Semantic Segmentation'
      ? [{ name: 'SegFormer (Transformers)', backend: 'hf', provider: 'NVIDIA',
        description: '', sizes: ['b0'], default_size: 'b0', size_labels: {}, supported_devices: ['cpu'] }]
      : [] })
  })
  const scope = 'a'.repeat(64)
  const train = 'b'.repeat(64)
  const validation = 'c'.repeat(64)
  const snapshot = 'd'.repeat(64)
  const reference = 'managed:' + 'e'.repeat(32) + '.pt'
  const fixture = Buffer.from('browser contract fixture')
  const sha = createHash('sha256').update(fixture).digest('hex')
  let token = 'f'.repeat(64)
  let posted: Record<string, unknown> | undefined
  let posts = 0
  let receiptReads = 0
  let acquisitions = 0
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: token, framework_available: true, candidate_scan_version: 1, reviewed_approval_version: 1, profiles: { 'trusted-local-v1': ['cpu', 'GPU-12345678-1234-1234-1234-123456789abc'] },
    hardware: { cpu_threads: 12, total_memory_bytes: 32 * 1024**3, available_memory_bytes: 16 * 1024**3 },
    devices: [{ id: 'cpu', label: 'CPU' }, { id: 'GPU-12345678-1234-1234-1234-123456789abc',
      label: 'CUDA \u00b7 6 GiB VRAM \u00b7 RTX 3060 Laptop GPU', total_mib: 6144, free_mib: 6000 }], models: [
      { resource: 'yolov8n.pt', checkpoint_supported: true,
        research_cpu_requirements_by_size: { '160': [true,true,true,true], '320': [true,true,true,true] },
        research_cpu_memory_mib_by_size: { '160': [2000,2100,2200,2300], '320': [2300,2600,2900,3200] },
        research_gpu_requirements_by_size: { '320': [[4096,3072],[5120,4096]], '640': [[7227,4096],[9483,4096]] },
        identity: { provider_id: 'ultralytics', model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' } },
      { resource: 'yolov8s.pt', checkpoint_supported: false, identity: { provider_id: 'ultralytics', model_family: 'yolov8', model_scale: 's', architecture_head: 'detect' } },
      { resource: 'yolov8n-seg.pt', checkpoint_supported: true, identity: { provider_id: 'ultralytics', model_family: 'yolov8', model_scale: 'n', architecture_head: 'instance_segment' } },
    ],
    checkpoint_model: new URL(route.request().url()).searchParams.get('checkpoint_reference') ? 'yolov8n.pt' : null,
    checkpoint_assets: [{ model: 'yolov8n.pt', bytes: fixture.length, sha256: sha }],
    research_settings_version: 2, research_image_sizes: [96, 128, 160, 320, 640, 720, 960, 1080, 1280],
    research_pixel_epoch_limit: 49152000,
    limits: { smoke_epochs: 3, smoke_batch: 2, strict_research_epochs: 3, strict_research_batch: 2,
      trusted_research_epochs: 20, cpu_research_batch: 4, cuda_research_batch: 2, max_images: 62 },
  } }))
  await page.route(url => /^\/api\/(?:trainer\/)?images\/\d+\/thumbnail$/.test(url.pathname), route =>
    route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="224" height="128"><rect width="224" height="128" fill="#96999b"/><path d="M25 0 L58 26 L49 45 L85 62 L100 91 L144 105 L155 128 M85 62 L124 45 L155 50" fill="none" stroke="#484b4f" stroke-width="2"/></svg>' }))
  let pendingApproved = false
  let pendingLegacy = true
  let adoptions = 0
  let approvals = 0
  let revocations = 0
  const pendingId = '8'.repeat(64)
  const raw = 'e'.repeat(64)
  const ready = { eligible: true, state: 'approved', approval_state: 'approved_for_training',
    annotation_mode: 'nonempty', current_raw_identity: raw, annotation_count: 1 }
  const binding = '7'.repeat(64)
  let scanStarts = 0
  const scanForces: boolean[] = []
  let scanCancels = 0
  let holdScan = true
  const getRows = () => [
      { ...ready, stable_image_id: train, normalized_rel_path: 'train/images/training.png', image_id: 0 },
      { ...ready, stable_image_id: '9'.repeat(64), normalized_rel_path: 'test/images/held-out.png', image_id: 2 },
      { ...ready, eligible: pendingApproved, state: pendingApproved ? 'approved' : pendingLegacy ? 'requires_adoption' : 'awaiting_approval',
        reason_code: pendingLegacy ? 'legacy_content_reapproval_required' : null,
        approval_state: pendingApproved ? 'approved_for_training' : null,
        stable_image_id: pendingId, normalized_rel_path: 'pending.png', image_id: 3 },
      ...Array.from({ length: 25 }, (_, i) => ({ stable_image_id: (100 + i).toString(16).padStart(64,'0'),
        normalized_rel_path: 'unreviewed/' + i + '.png', image_id: 4+i, eligible: false, state: 'invalid',
        annotation_mode: 'unknown', current_raw_identity: null, reason_code: 'review_required' })),
      { ...ready, stable_image_id: validation, normalized_rel_path: 'val/images/validation.png', image_id: 1 },
  ]
  await page.route(url => url.pathname === '/api/trainer/training-candidates/scans', route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    scanStarts++
    scanForces.push(new URL(route.request().url()).searchParams.get('force') === 'true')
    return route.fulfill({ json: { scan_id: String(scanStarts).padStart(32,'0'), dataset_binding: binding } })
  })
  await page.route(url => /^\/api\/trainer\/training-candidates\/scans\/[0-9]+$/.test(url.pathname), route => {
    const url = new URL(route.request().url())
    const scanId = url.pathname.split('/').at(-1)
    expect(url.searchParams.get('project_scope')).toBe(scope)
    if (route.request().method() === 'DELETE') {
      scanCancels++
      return route.fulfill({ status: 204 })
    }
    const after = Number(url.searchParams.get('after'))
    const rows = getRows()
    const count = holdScan ? 3 : rows.length
    const items = rows.slice(after, count)
    return route.fulfill({ json: { scan_id: scanId, dataset_binding: binding,
      state: holdScan ? 'running' : 'complete', processed: holdScan ? 3 : 2000, total: 2000,
      checked: holdScan ? 17 : 2000, phase: holdScan ? 'parallel' : 'complete',
      candidate_count: count, reused: scanStarts > 1 && !scanForces.at(-1) ? count : 0, workers: 4, items, next_after: after + items.length, error: null } })
  })
  await page.route(url => url.pathname === '/api/trainer/training-candidates', route => {
    throw new Error('Modern backend must not use the blocking inventory endpoint')
  })
  await page.route('**/api/trainer/reviewed-approvals', route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, dataset_binding: binding,
      members: [{ stable_image_id: pendingId, expected_raw_identity: raw, state: 'approved_for_training' }] })
    adoptions++; approvals++; pendingLegacy = false; pendingApproved = true
    return route.fulfill({ json: { items: [{ ...ready, stable_image_id: pendingId,
      approved_identity: raw, adopted_identity: raw }], failed: [] } })
  })
  await page.route('**/api/trainer/images/3/approval?**', route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    expect(route.request().postDataJSON().expected_raw_identity).toBe(raw)
    if (route.request().method() === 'PUT') { approvals++; pendingApproved = true }
    else if (route.request().method() === 'DELETE') { revocations++; pendingApproved = false }
    else throw new Error('Unexpected approval method')
    return route.fulfill({ json: { stable_image_id: pendingId, eligible: pendingApproved, state: pendingApproved ? 'approved' : 'awaiting_approval',
      current_raw_identity: raw, approved_identity: pendingApproved ? raw : null, approval_state: pendingApproved ? 'approved_for_training' : null } })
  })
  await page.route('**/api/trainer/checkpoints/acquire?**', route => {
    acquisitions++
    expect(route.request().headers()['x-trainer-control']).toBe(token)
    const params = new URL(route.request().url()).searchParams
    expect(params.get('project_scope')).toBe(scope)
    expect(params.get('model')).toBe('yolov8n.pt')
    return route.fulfill({ json: { project_scope: scope, model: 'yolov8n.pt', reference } })
  })
  await page.route('**/api/ai/weights/upload', route => route.fulfill({ json: { ok: true, path: reference } }))
  await page.route('**/api/trainer/selected-snapshot-specifications', route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, dataset_binding: binding, members: [
      { stable_image_id: train, current_raw_identity: raw, approval_state: 'approved_for_training' },
      { stable_image_id: validation, current_raw_identity: raw, approval_state: 'approved_for_training' },
    ] })
    return route.fulfill({ json: { spec_digest: snapshot } })
  })
  await page.route(url => url.pathname === '/api/trainer/snapshots', route => {
    const params = new URL(route.request().url()).searchParams
    expect(params.get('project_scope')).toBe(scope)
    expect(params.get('dataset_binding')).toBe(binding)
    return route.fulfill({ json: { snapshot_id: snapshot } })
  })
  await page.route(/\/api\/trainer\/submissions\/[a-f0-9]{32}\?/, route => {
    receiptReads++
    return route.abort()
  })
  await page.route('**/api/trainer/submissions', route => {
    if (route.request().method() === 'GET') return route.fulfill({ json: {
      project_scope: scope, items: [], next_after_submission_id: null,
    } })
    posts++
    expect(route.request().headers()['x-trainer-control']).toBe(token)
    const body = route.request().postDataJSON()
    expect(body).toMatchObject({
      project_scope: scope, snapshot_id: snapshot, checkpoint_reference: reference, device: 'cpu',
      profile: 'trusted-local-v1', model: 'yolov8n.pt', workload: 'research',
      research_settings: { schema_version: 2, image_size: 720, optimizer: 'AdamW', learning_rate_ppm: 1000,
        horizontal_flip_ppm: 500000, vertical_flip_ppm: 200000, degrees_ppm: 15000000,
        translate_ppm: 100000, scale_ppm: 500000, mosaic_ppm: 1000000, mixup_ppm: 0,
        hsv_h_ppm: 15000, hsv_s_ppm: 700000, hsv_v_ppm: 400000, momentum_ppm: 937000, weight_decay_ppm: 500 },
      split: { train_member_ids: [train], validation_member_ids: [validation] },
    })
    if (posts === 1) {
      posted = body
      return route.abort()
    }
    expect(body).toEqual(posted)
    return route.fulfill({ json: {
      kind: 'training', scope_id: scope, submission_id: body.submission_id,
      status: 'preparing', run_id: null, error: null,
    } })
  })
  await openTrainingHistory(page)
  await page.getByRole('link', { name: 'Start new training' }).click()
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  await expect(next).toBeDisabled()
  await expect(page.getByText('Scientific baseline and model lifecycle decisions remain explicit after training and evaluation.')).toHaveCount(0)
  await page.getByLabel('Experiment name').fill('Lost response experiment')
  await next.click()
  const modelCatalog = page.getByRole('region', { name: 'Model and task' })
  await expect(modelCatalog.getByRole('heading', { name: 'YOLOv8 Detection', exact: true })).toBeVisible()
  await expect(page.getByLabel('Official checkpoint', { exact: true })).not.toBeVisible()
  await expect(page.getByLabel('Initialization', { exact: true })).not.toBeVisible()
  await modelCatalog.getByRole('button', { name: 'Semantic Segmentation', exact: true }).click()
  await expect(modelCatalog.getByRole('heading', { name: 'SegFormer (Transformers)', exact: true })).toBeVisible()
  await expect(modelCatalog.getByRole('button', { name: /Confirm SegFormer/ })).toHaveCount(0)
  await expect(next).toBeDisabled()
  await modelCatalog.getByRole('button', { name: 'Instance Segmentation', exact: true }).click()
  await expect(modelCatalog.getByRole('heading', { name: 'YOLOv8 Segmentation', exact: true })).toBeVisible()
  await modelCatalog.getByRole('button', { name: 'Object Detection', exact: true }).click()
  const modelCard = modelCatalog.getByRole('article', { name: 'YOLOv8 Detection', exact: true })
  const confirm = modelCard.getByRole('button', { name: 'Confirm YOLOv8 Detection', exact: true })
  const size = modelCard.getByLabel('Model size', { exact: true })
  await expect(size).toHaveCount(0)
  await modelCard.getByRole('button', { name: 'Select YOLOv8 Detection', exact: true }).click()
  await expect(size).toHaveValue('')
  await expect(confirm).toBeDisabled()
  await size.selectOption('yolov8n.pt')
  await expect(next).toBeDisabled()
  await confirm.click()
  await expect(confirm).toHaveAttribute('aria-pressed', 'true')
  await expect(size).toHaveValue('yolov8n.pt')
  await expect.poll(() => size.locator('option[value="yolov8s.pt"]').evaluate(option => (option as HTMLOptionElement).disabled)).toBe(true)
  await expect(next).toBeEnabled()
  await page.screenshot({ path: testInfo.outputPath('trainer-model-catalog-desktop.png'), fullPage: true })
  await next.click()
  await expect(page.getByRole('heading', { name: 'Data & settings', exact: true })).toBeVisible()
  await expect(page.getByLabel('Workload', { exact: true })).toHaveCount(0)
  const sections = await page.locator('form section > div > h3').allTextContents()
  expect(sections.indexOf('Training settings')).toBeGreaterThanOrEqual(0)
  expect(sections.indexOf('Training data')).toBeGreaterThan(sections.indexOf('Training settings'))
  await expect(page.getByText('Experiment', { exact: true })).toHaveCount(0)
  await expect(page.getByText(/Current execution limits:/)).toHaveCount(0)
  await expect(page.getByLabel('Initialization', { exact: true }).getByRole('option', { name: 'Pretrained weights (COCO)', exact: true })).toHaveCount(1)
  await expect(page.getByLabel('Initialization', { exact: true }).getByRole('option', { name: 'Previously trained model', exact: true })).toHaveCount(1)
  await expect(page.getByLabel('Image size', { exact: true })).toHaveValue('160')
  await expect(page.getByText('Official checkpoint verified.', { exact: true }).first()).toBeVisible()
  expect(acquisitions).toBe(1)
  await page.route(url=>url.pathname==='/api/model-lake',route=>route.fulfill({json:{
    scope, revision:1, versions:[], intake:[{id:train, sha256:sha, kind:'imported', name:'Road tensors',
      bytes:1234, tensor_training:true},{id:validation, kind:'transfer', name:'Copied checkpoint', tensor_training:false}],
  }}), {times:1})
  await expect(page.getByLabel('Initialization', { exact: true }).locator('option[value="tensor"]')).toHaveCount(1)
  await page.getByLabel('Initialization', { exact: true }).selectOption('tensor')
  const tensor = page.getByLabel('Imported tensor weights', {exact:true})
  await tensor.selectOption(train)
  await expect(tensor.locator('option')).toHaveCount(2)
  await expect(page.getByText(sha,{exact:true})).toBeVisible()
  await expect(page.getByLabel('Customize advanced settings')).toBeHidden()
  const trustTensor=page.getByRole('checkbox',{name:/I trust these exact weights/})
  await expect(trustTensor).not.toBeChecked()
  await trustTensor.check()
  await page.screenshot({path:testInfo.outputPath('tensor-initialization.png'),fullPage:true})
  await tensor.selectOption('')
  await tensor.selectOption(train)
  await expect(trustTensor).not.toBeChecked()
  await page.getByLabel('Initialization', { exact: true }).selectOption('upload')
  await expect(next).toBeDisabled()
  await page.getByLabel('Checkpoint file', { exact: true }).setInputFiles({ name: 'test.pt', mimeType: 'application/octet-stream', buffer: fixture })
  await expect(page.getByText('Official checkpoint verified.', { exact: true }).first()).toBeVisible()
  await page.getByLabel('Customize advanced settings', { exact: true }).check()
  const optimization = page.getByRole('group', { name: 'Optimization', exact: true })
  const augmentation = page.getByRole('group', { name: 'Data augmentation', exact: true })
  await expect(optimization.getByLabel('Optimizer', { exact: true })).toBeVisible()
  await expect(augmentation.getByLabel('Horizontal flip probability', { exact: true })).toBeVisible()
  await expect(optimization.getByLabel('Horizontal flip probability', { exact: true })).toHaveCount(0)
  await expect(augmentation.getByLabel('Weight decay', { exact: true })).toHaveCount(0)
  await expect(augmentation.getByText('Applied to training images, not validation images.', { exact: true })).toHaveCount(0)
  expect(await augmentation.getByRole('heading', { level: 4 }).allTextContents()).toEqual(
    ['Geometric transformations', 'Colour and lighting', 'Image mixing'])
  for (const heading of await augmentation.getByRole('heading', { level: 4 }).all()) {
    expect(await heading.evaluate(el => parseFloat(getComputedStyle(el).borderLeftWidth))).toBe(0)
    expect(await heading.evaluate(el => parseFloat(getComputedStyle(el).paddingLeft))).toBe(0)
    await expect(heading).toHaveCSS('color', 'rgb(94, 234, 212)')
  }
  for (const group of [optimization, augmentation]) {
    expect(await group.locator('legend').evaluate(el => parseFloat(getComputedStyle(el).paddingRight))).toBeGreaterThanOrEqual(8)
    expect(await group.locator('legend').evaluate(el => parseFloat(getComputedStyle(el).fontSize))).toBe(16)
    await expect(group.locator('legend')).toHaveCSS('color', 'rgb(147, 197, 253)')
  }
  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  const data = page.getByRole('region', { name: 'Training data', exact: true })
  const candidates = data.getByTestId('training-candidate-grid')
  await expect(data.getByRole('button', { name: /^Saved App Output/ })).toHaveAttribute('aria-pressed', 'true')
  await expect(data.getByRole('button', { name: /^Source dataset/ })).toBeVisible()
  await expect(candidates.getByRole('checkbox', { name: 'Select test/images/held-out.png', exact: true })).toBeDisabled()
  await expect(candidates.getByRole('combobox')).toHaveCount(0)
  const loading = data.getByRole('region', { name: 'Dataset loading progress', exact: true })
  await expect(loading.getByText('17 / 2,000 images checked', { exact: true })).toBeVisible()
  await expect(loading.getByRole('status')).toContainText('Checking dataset with 4 workers')
  await expect(loading.getByText(/Publishing checked candidates in order/)).toBeVisible()
  await expect(loading.getByText(/3 candidates found/)).toBeVisible()
  await expect(data.getByRole('button', { name: 'Select all', exact: true })).toBeDisabled()
  await candidates.getByRole('checkbox', { name: 'Select train/images/training.png', exact: true }).check()
  await expect(data.getByRole('region',{name:'Training image selection'}).getByText(/^1 of \d+ selected$/)).toBeVisible()
  await data.screenshot({ path: testInfo.outputPath('trainer-progressive-gallery.png') })
  await page.getByRole('button', { name: 'Back', exact: true }).click()
  await next.click()
  await expect(candidates.getByRole('checkbox', { name: 'Select train/images/training.png', exact: true })).toBeChecked()
  expect(scanStarts).toBe(1)
  await loading.getByRole('button', { name: 'Cancel scan', exact: true }).click()
  await expect(data.getByRole('alert')).toContainText('Dataset scan cancelled')
  await expect.poll(() => scanCancels).toBe(1)
  holdScan = false
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect(data.getByRole('button', { name: 'Select all', exact: true })).toBeEnabled()
  expect(scanStarts).toBe(2)
  expect(scanForces).toEqual([false, false])
  await expect(data.getByText(/4 workers/)).toBeVisible()
  await data.getByRole('button', { name: 'Full rescan', exact: true }).click()
  await expect.poll(() => scanStarts).toBe(3)
  await expect(data.getByRole('button', { name: 'Select all', exact: true })).toBeEnabled()
  expect(scanForces).toEqual([false, false, true])
  await expect(candidates.getByRole('checkbox', { name: 'Select train/images/training.png', exact: true })).toBeChecked()
  const pendingCard = candidates.getByRole('article', { name: 'pending.png', exact: true })
  await expect(pendingCard.getByRole('checkbox')).toBeDisabled()
  await expect(data.getByText('1 images need reapproval', { exact: true })).toBeVisible()
  await expect(data.getByLabel('Number of candidates to select')).toHaveValue('20')
  await data.getByLabel('Number of candidates to select').fill('100')
  // Approval and selection count inputs are separate. The approval quantity
  // is capped by the available reviewed candidates.
  const approval = data.getByRole('region',{name:'Annotation approval'})
  await approval.getByLabel('Number of candidates to approve').fill('100')
  await approval.getByRole('button', { name: 'Approve', exact: true }).click()
  await expect(data.getByRole('alertdialog').getByText(/Approve 1 reviewed/)).toBeVisible()
  expect(approvals).toBe(0)
  expect(adoptions).toBe(0)
  await data.getByRole('button', { name: 'Confirm approval', exact: true }).click()
  await expect(pendingCard.getByRole('checkbox')).toBeEnabled()
  expect(adoptions).toBe(1)
  expect(approvals).toBe(1)
  await expect(approval.getByText('1 newly approved', { exact: true })).toBeVisible()
  await expect(data.getByRole('button', { name: 'Apply', exact: true })).toBeEnabled()
  await data.getByRole('button', { name: 'Apply', exact: true }).click()
  await expect(data.getByText('3 of 3 selected', { exact: true })).toBeVisible()
  await expect(data.getByText('1 images need reapproval', { exact: true })).toHaveCount(0)
  await pendingCard.getByRole('button', { name: 'Revoke', exact: true }).click()
  expect(revocations).toBe(0)
  await data.getByRole('button', { name: 'Confirm revocation', exact: true }).click()
  await expect(pendingCard.getByRole('checkbox')).toBeDisabled()
  expect(revocations).toBe(1)
  await data.getByRole('button', { name: 'Select all', exact: true }).click()
  await expect(data.getByText('2 of 2 selected', { exact: true })).toBeVisible()
  await data.getByRole('button', { name: 'Next page', exact: true }).click()
  await expect(candidates.getByRole('checkbox', { name: 'Select val/images/validation.png', exact: true })).toBeChecked()
  await data.getByRole('button', { name: 'Previous page', exact: true }).click()
  await expect(next).toBeDisabled()
  const completedScans = scanStarts
  await data.getByRole('button', { name: /^Source dataset/ }).click()
  await expect(data.getByText(/Direct source training is not yet available/)).toBeVisible()
  await expect(next).toBeDisabled()
  await data.getByRole('button', { name: /^Saved App Output/ }).click()
  await data.getByRole('button', { name: 'Select all', exact: true }).click()
  expect(scanStarts).toBe(completedScans)
  await expect(data.getByText('2 of 2 selected', { exact: true })).toBeVisible()
  await data.screenshot({ path: testInfo.outputPath('trainer-data-gallery.png') })
  await page.getByLabel('Split policy', { exact: true }).selectOption('generated')
  await page.getByLabel('Validation (%)', { exact: true }).fill('50')
  await page.getByRole('button', { name: 'Create split', exact: true }).click()
  await page.getByText('Review split membership', { exact: true }).click()
  const firstAssignment = await page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'train/images/training.png', exact: true }).inputValue()
  expect(['train', 'validation']).toContain(firstAssignment)
  await page.getByRole('button', { name: 'Create split', exact: true }).click()
  await expect(page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'train/images/training.png', exact: true })).toHaveValue(firstAssignment)
  await page.getByLabel('Split policy', { exact: true }).selectOption('existing')
  await page.getByRole('button', { name: 'Create split', exact: true }).click()
  await expect(page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'train/images/training.png', exact: true })).toHaveValue('train')
  await expect(page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'val/images/validation.png', exact: true })).toHaveValue('validation')
  await page.getByRole('region', { name: 'Split plan', exact: true }).screenshot({ path: testInfo.outputPath('trainer-split-plan.png') })
  const rec = page.getByRole('region', { name: 'System-aware recommendation', exact: true })
  await expect(rec.getByText('12', { exact: true })).toBeVisible()
  const suggested = rec.getByRole('region', { name: 'Suggested training settings', exact: true })
  await expect(suggested.getByText('CPU', { exact: true })).toBeVisible()
  await expect(suggested.getByText('1', { exact: true })).toBeVisible()
  await expect(suggested.getByText('320 px', { exact: true })).toBeVisible()
  await page.getByLabel('Device', { exact: true }).selectOption('GPU-12345678-1234-1234-1234-123456789abc')
  await expect(suggested.getByText('CUDA', { exact: true })).toBeVisible()
  await expect(suggested.getByText(/RTX 3060|VRAM/)).toHaveCount(0)
  await expect(rec.getByText(/RTX 3060 Laptop GPU/)).toHaveCount(1)
  await rec.screenshot({ path: testInfo.outputPath('trainer-recommendation.png') })
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  await expect(suggested.getByText('CPU', { exact: true })).toBeVisible()
  const originalEpochs = await page.getByLabel('Epochs', { exact: true }).inputValue()
  await rec.getByRole('button', { name: 'Apply recommendation', exact: true }).click()
  await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue(originalEpochs)
  await expect(page.getByLabel('Batch size', { exact: true })).toHaveValue('1')
  await expect(page.getByLabel('Image size', { exact: true })).toHaveValue('320')
  for (const size of ['160', '320', '640', '720', '960', '1080', '1280'])
    await expect(page.getByLabel('Image size', { exact: true }).locator('option[value="' + size + '"]')).toHaveCount(1)
  await page.getByLabel('Image size', { exact: true }).selectOption('720')
  await expect(page.getByText('The model uses a stride-aligned size of 736px.')).toBeVisible()
  await page.getByLabel('Vertical flip probability', { exact: true }).fill('0.2')
  await page.getByLabel('Rotation (degrees)', { exact: true }).fill('15')
  await augmentation.screenshot({ path: testInfo.outputPath('trainer-augmentation.png') })
  await page.screenshot({ path: testInfo.outputPath('trainer-configure-expanded-desktop.png'), fullPage: true })
  await expect(next).toBeEnabled()
  await next.click()
  await page.getByRole('button', { name: 'Prepare training', exact: true }).click()
  await expect.poll(() => receiptReads).toBe(1)
  token = '0'.repeat(64)
  await openTrainingHistory(page)
  const resend = page.getByRole('button', { name: 'Resend original request' })
  await expect(resend).toBeVisible()
  expect(posts).toBe(1)
  await page.getByRole('button', { name: 'Check saved receipt' }).click()
  await expect.poll(() => receiptReads).toBe(2)
  expect(posts).toBe(1)
  await resend.click()
  await expect(resend).toHaveCount(0)
  expect(posts).toBe(2)
})

test('registered initialization submits only the explicitly selected version and role', async ({ page }, testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  await page.route(url => url.pathname === '/api/annotations/review-index', route =>
    route.fulfill({ json: { images: [], total_images: 1, unresolved_images: 0 } }))
  await page.route(url => url.pathname === '/api/annotations/class-counts', route =>
    route.fulfill({ json: { counts: [], total: 0 } }))
  const parent = 'b'.repeat(64)
  const active = 'c'.repeat(64)
  const snapshot = 'd'.repeat(64)
  let submissions = 0
  let launches = 0
  let prepared: Record<string, unknown> | null = null
  let releaseSnapshot!: () => void
  const snapshotGate = new Promise<void>(resolve => { releaseSnapshot = resolve })
  let releaseLaunch!: () => void
  const launchGate = new Promise<void>(resolve => { releaseLaunch = resolve })
  const runId = '33333333333343338333333333333333'
  let releaseMonitor!: () => void
  const monitorGate = new Promise<void>(resolve => { releaseMonitor = resolve })
  let runState = 'STARTING'
  let livePhase:'initializing'|'training'|null=null
  let liveReads = 0
  await page.route(url => url.pathname === '/api/trainer/runs/' + runId + '/live', async route => {
    liveReads++
    await monitorGate
    return route.fulfill({ json: { project_scope: scope, run: {
      run_id: runId, submission_id: prepared?.submission_id, execution_kind: 'ultralytics_train_v1',
      state: runState, revision: runState === 'STARTING' ? 2 : 7, created_at: '2026-12-03T08:01:00Z',
      progress: { completed: 0, total: 1 }, result: null,
      error: runState === 'FAILED' ? { code: 'cuda_out_of_memory' } : null,
    }, live: livePhase?{latest:{phase:livePhase,epoch:livePhase==='training'?1:0,batch:livePhase==='training'?1:0,batches:livePhase==='training'?4:0,elapsed_ms:1000,metrics:{}},epochs:[],activity:[],age_ms:0}:null } })
  })
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route =>
    route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: 'f'.repeat(64), framework_available: true, candidate_scan_version: 1,
    profiles: { 'trusted-local-v1': ['cpu'] }, devices: [{ id: 'cpu', label: 'CPU' }],
    models: [{ resource: 'yolov8n-seg.pt', checkpoint_supported: true }], checkpoint_assets: [],
    limits: { smoke_epochs: 3, smoke_batch: 2 },
  } }))
  await page.route(url => url.pathname === '/api/model-lake', route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    const model = { family: 'yolov8', scale: 'n', task: 'instance_segmentation', compatibility_error: null,
      created_at: '2026-12-03T08:00:00Z', bytes: 1024, evaluation_count: 0 }
    return route.fulfill({ json: { scope, active, runtime: { loading: false, version_id: null },
      capacity: { artifact_bytes: 2048, limit_bytes: 8192, registry_bytes: 0, registry_bytes_remaining: 2048 }, versions: [
      { ...model, id: parent, name: 'Selected candidate', status: 'candidate', role: 'last',
        run_id: '11111111111141118111111111111111', sha256: '1'.repeat(64) },
      { ...model, id: active, name: 'Current active version', status: 'active', role: 'best',
        run_id: '22222222222242228222222222222222', sha256: '2'.repeat(64) },
    ] } })
  })
  const binding = '4'.repeat(64)
  const scanId = '5'.repeat(32)
  const raw = '6'.repeat(64)
  let cancelledScan = false
  const selectedRows = [
    { stable_image_id: '1'.repeat(64), normalized_rel_path: 'training.png', image_id: 0, eligible: true, state: 'approved',
      annotation_mode: 'nonempty', approval_state: 'approved_for_training', current_raw_identity: raw },
    { stable_image_id: '2'.repeat(64), normalized_rel_path: 'validation.png', image_id: 1, eligible: true, state: 'approved',
      annotation_mode: 'nonempty', approval_state: 'approved_for_training', current_raw_identity: raw },
  ]
  await page.route(url => url.pathname === '/api/trainer/training-candidates/scans', route =>
    route.fulfill({ json: { scan_id: scanId, dataset_binding: binding } }))
  await page.route(url => url.pathname === '/api/trainer/training-candidates/scans/' + scanId, route => {
    if (route.request().method() === 'DELETE') {
      cancelledScan = true
      return route.fulfill({ status: 204 })
    }
    const after = Number(new URL(route.request().url()).searchParams.get('after'))
    const items = selectedRows.slice(after)
    return route.fulfill({ json: { scan_id: scanId, dataset_binding: binding, state: 'running',
      processed: 2, total: 10000, candidate_count: 2, reused: 0, items, next_after: after + items.length, error: null } })
  })
  await page.route('**/api/trainer/selected-snapshot-specifications', route => {
    expect(cancelledScan).toBe(true)
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, dataset_binding: binding,
      members: selectedRows.map(row => ({ stable_image_id: row.stable_image_id,
        current_raw_identity: raw, approval_state: 'approved_for_training' })) })
    return route.fulfill({ json: { spec_digest: snapshot } })
  })
  await page.route(url => url.pathname === '/api/trainer/snapshots', async route => {
    await snapshotGate
    return route.fulfill({ json: { snapshot_id: snapshot } })
  })
  await page.route(url => url.pathname === '/api/trainer/submissions', route => {
    if (route.request().method() === 'GET') return route.fulfill({ json: {
      project_scope: scope, items: prepared ? [prepared] : [], next_after_submission_id: null,
    } })
    const body = route.request().postDataJSON()
    submissions++
    expect(body).toMatchObject({ project_scope: scope, model: 'yolov8n-seg.pt', snapshot_id: snapshot,
      registered_parent: { version_id: parent, role: 'last' } })
    expect(body).not.toHaveProperty('checkpoint_reference')
    prepared = {
      kind: 'training', scope_id: scope, submission_id: body.submission_id,
      experiment_name: body.experiment_name, experiment_description: body.experiment_description,
      prepare_only: true, status: 'preparing', revision: 2, run_id: null, error: null,
      created_at: '2026-12-03T08:00:00Z', updated_at: '2026-12-03T08:01:00Z',
      preparation: null,
      preparation_activity: { mode: 'prepare', stage: 'configuration', completed: null, total: null, reused: false, started_at: new Date().toISOString() },
    }
    return route.fulfill({ status: 202, json: prepared })
  })
  await page.route(url => /^\/api\/trainer\/submissions\/[0-9a-f]{32}$/.test(url.pathname),
    route => route.fulfill({ json: prepared }))
  await page.route('**/api/trainer/submissions/*/launch-prepared', async route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 2 })
    launches++
    await launchGate
    prepared = { ...prepared, status: 'preparing', revision: 3, preparation_activity: { mode:'launch',stage:'reuse',completed:null,total:null,reused:false,started_at:new Date().toISOString() } }
    return route.fulfill({ status: 202, json: prepared })
  })
  await openTrainingHistory(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('link', { name: 'Start new training' }).click()
  await expect(page.getByRole('heading', { name: 'Name your model' })).toBeFocused()
  const rail = page.getByRole('navigation', { name: 'Training stages' })
  await expect(rail.getByRole('button', { name: /Train model/ })).toBeDisabled()
  await page.screenshot({ path: testInfo.outputPath('trainer-name-mobile.png') })
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  await page.getByLabel('Experiment name').fill('Candidate experiment')
  await next.click()
  await expect(rail.getByRole('button', { name: /Name your model/ })).toBeEnabled()
  await rail.getByRole('button', { name: /Name your model/ }).click()
  await expect(page.getByLabel('Experiment name')).toHaveValue('Candidate experiment')
  await next.click()
  const catalog = page.getByRole('region', { name: 'Model and task' })
  await catalog.getByRole('button', { name: 'Instance Segmentation', exact: true }).click()
  const segmentation = catalog.getByRole('article', { name: 'YOLOv8 Segmentation', exact: true })
  await segmentation.getByRole('button', { name: 'Select YOLOv8 Segmentation', exact: true }).click()
  await segmentation.getByLabel('Model size', { exact: true }).selectOption('yolov8n-seg.pt')
  await expect(next).toBeDisabled()
  await segmentation.getByRole('button', { name: 'Confirm YOLOv8 Segmentation', exact: true }).click()
  await expect(next).toBeEnabled()
  await next.click()
  await page.getByLabel('Initialization', { exact: true }).selectOption('registered')
  await expect(next).toBeDisabled()
  await page.getByLabel('Previously trained checkpoint', { exact: true }).selectOption(parent)
  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  await expect(page.getByRole('region', { name: 'Dataset loading progress' })).toContainText('2 / 10,000 images')
  await expect(page.getByRole('button', { name: 'Select all', exact: true })).toBeDisabled()
  await page.getByRole('checkbox', { name: 'Select training.png', exact: true }).check()
  await page.getByRole('checkbox', { name: 'Select validation.png', exact: true }).check()
  await page.getByText('Review split membership', { exact: true }).click()
  await page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'training.png', exact: true }).selectOption('train')
  await page.getByRole('region', { name: 'Split plan', exact: true }).getByRole('combobox', { name: 'validation.png', exact: true }).selectOption('validation')
  await next.click()
  expect(submissions).toBe(0)
  await page.getByRole('button', { name: 'Prepare training', exact: true }).click()
  try {
    const status = page.getByRole('region', {name:'Preparation status'})
    await expect(status.getByText('Create dataset snapshot',{exact:true})).toBeVisible()
    await expect(status.getByRole('progressbar',{name:'Create dataset snapshot'})).not.toHaveAttribute('value', /.+/)
    await expect(page.getByRole('button',{name:'Start training',exact:true})).toHaveCount(0)
  } finally { releaseSnapshot() }
  const status = page.getByRole('region', {name:'Preparation status'})
  const expectCenteredPhase = async (label:string) => {
    const row=status.getByRole('listitem').filter({has:page.getByText(label,{exact:true})})
    await expectPhaseBadgeCentered(row)
  }
  await expect(status.getByRole('progressbar',{name:'Verify checkpoint and training configuration'})).toBeVisible()
  await expectCenteredPhase('Verify checkpoint and training configuration')
  await page.setViewportSize({width:1440,height:900})
  await expectCenteredPhase('Verify checkpoint and training configuration')
  await page.setViewportSize({width:390,height:844})
  prepared = {...prepared, preparation_activity:{mode:'prepare',stage:'convert',completed:1,total:2,reused:false,started_at:new Date().toISOString()}}
  await expect(status.getByRole('progressbar',{name:'Prepare images and annotations'})).toHaveAttribute('value','1')
  await expectCenteredPhase('Prepare images and annotations')
  await expect(status).toContainText('1 of 2 images')
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toHaveCount(0)
  await page.screenshot({path:testInfo.outputPath('prepare-conversion-narrow.png'),fullPage:true})
  prepared = {...prepared, preparation_activity:{mode:'prepare',stage:'publish',completed:3,total:7,reused:false,started_at:new Date().toISOString()}, preparation:{phase:'publishing',publication_id:snapshot,completed:3,total:7}}
  await expect(status.getByRole('progressbar',{name:'Dataset preparation'})).toHaveAttribute('value','3')
  prepared = {...prepared, preparation_activity:{mode:'prepare',stage:'verify',completed:null,total:null,reused:false,started_at:new Date().toISOString()}, preparation:{phase:'publishing',publication_id:snapshot,completed:7,total:7}}
  await expect(status.getByRole('progressbar',{name:'Verify dataset integrity'})).not.toHaveAttribute('value', /.+/)
  await expect(status.getByRole('progressbar',{name:'Dataset preparation'})).toHaveCount(0)
  await expect(status).toContainText('7 of 7 dataset files processed')
  await expectCenteredPhase('Verify dataset integrity')
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toHaveCount(0)
  prepared = {...prepared, status:'preparation_ready', preparation_activity:{mode:'prepare',stage:'ready',completed:null,total:null,reused:false,started_at:new Date().toISOString()}, preparation:{phase:'ready',publication_id:snapshot,completed:7,total:7}}
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toBeEnabled()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Prepare training', exact: true })).toBeVisible()
  expect(submissions).toBe(1)
  expect(launches).toBe(0)
  const review = page.getByRole('region', { name: 'Prepared experiment' })
  await expect(review).toContainText('Candidate experiment')
  await expect(review).toContainText('yolov8n-seg.pt')
  await expect(review).toContainText('last')
  await expect(rail.getByRole('button', { name: /Name your model/ })).toBeDisabled()
  await expect(status.getByRole('progressbar')).toHaveCount(0)
  await expect(status).toContainText('7 of 7 dataset files processed')
  await expectCenteredPhase('Publish prepared dataset')
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.screenshot({ path: testInfo.outputPath('trainer-ready-desktop.png'), fullPage: true })
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await page.evaluate(scope => {
    localStorage.setItem('ctl:trainer:guided:' + scope, JSON.stringify({
      name: 'Unrelated local draft', model: 'yolov11s.pt', epochs: 24,
    }))
  }, scope)
  await page.getByRole('link', { name: /Candidate experiment/ }).click()
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toBeEnabled()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Prepare training', exact: true })).toBeVisible()
  await expect(review).toContainText('Candidate experiment')
  await expect(review).not.toContainText('Unrelated local draft')
  await expect(review).not.toContainText('yolov11s.pt')
  await expect(review).toContainText('Saved configuration is locked')
  expect(launches).toBe(0)
  await page.getByRole('button', { name: 'Start training', exact: true }).click()
  try {
    await expect.poll(() => launches).toBe(1)
    await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
    await expect(page.getByRole('button', { name: /Starting training/ })).toBeDisabled()
    await expect(review).toBeVisible()
    await expect(page.getByRole('region', { name: 'Live training monitor' })).toHaveCount(0)
  } finally { releaseLaunch() }
  // A confirmed launch request without a run must still expose preparation
  // and never invent execution progress or allow another launch.
  await expect(page.getByRole('region', { name: 'Preparation status' })).toContainText('Verifying existing prepared dataset')
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await expect(review).toBeVisible()
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toHaveCount(0)
  await page.screenshot({ path: testInfo.outputPath('prepare-awaiting-run.png'), fullPage: true })
  await page.reload()
  await expect(page.getByRole('region', { name: 'Preparation status' })).toContainText('Verifying existing prepared dataset')
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await expect(review).toBeVisible()
  await expect(page.getByRole('button', { name: 'Start training', exact: true })).toHaveCount(0)
  const monitor = page.getByRole('region', { name: 'Live training monitor' })
  await expect(monitor).toHaveCount(0)
  prepared = { ...prepared, status: 'running', run_id: runId, run_revision: 2 }
  try {
    await expect(monitor).toContainText('Loading training monitor')
    await expect(rail.getByText(/Viewing step 5 of 5/)).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Train model', exact: true })).toBeVisible()
    await page.screenshot({ path: testInfo.outputPath('train-handoff-loading.png'), fullPage: true })
    await expect(review).not.toBeVisible({ timeout: 2000 })
    await expect(page.getByRole('region', { name: 'Preparation status' })).not.toBeVisible()
    await expect(page.getByRole('button', { name: 'Cancel preparation' })).toHaveCount(0)
    await expect.poll(() => liveReads).toBeGreaterThan(0)
  } finally { releaseMonitor() }
  await expect(monitor.getByText('Starting training', { exact: true })).toBeVisible()
  await expect(monitor.getByRole('region',{name:'Training startup progress'})).toContainText('Initialize training worker')
  await expect(monitor.getByRole('button', { name: 'Cancel run', exact: true })).toBeEnabled()
  await expect(page.getByText('Candidate experiment', { exact: true }).first()).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('train-handoff-desktop.png'), fullPage: true })
  await page.getByText('Accepted configuration and submission', { exact: true }).click()
  await expect(review).toContainText('Candidate experiment')
  await expect(review).not.toContainText('Unrelated local draft')
  await page.getByText('Accepted configuration and submission', { exact: true }).click()
  await page.setViewportSize({ width: 390, height: 844 })
  await expect(monitor).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true)
  await page.screenshot({ path: testInfo.outputPath('train-handoff-narrow.png'), fullPage: true })
  runState='RUNNING'
  livePhase='initializing'
  await expect(monitor.getByRole('region',{name:'Training startup progress'})).toContainText('Load model and initialize training')
  await expect(monitor.getByRole('progressbar',{name:'Load model and initialize training'})).toBeVisible()
  livePhase='training'
  await expect(monitor.getByRole('progressbar',{name:'Training batch progress'})).toHaveAttribute('value','0.25')
  await expect(monitor.getByRole('region',{name:'Training startup progress'})).toHaveCount(0)
  livePhase=null
  const observed=liveReads
  await expect.poll(()=>liveReads).toBeGreaterThan(observed)
  await expect(monitor.getByRole('region',{name:'Training startup progress'})).toHaveCount(0)
  await expect(monitor.getByRole('progressbar',{name:'Training batch progress'})).toBeVisible()
  runState = 'FAILED'
  prepared = { ...prepared, status: 'failed', run_revision: 7, error: 'cuda_out_of_memory' }
  await expect(monitor.getByText('Failed', { exact: true })).toBeVisible()
  await expect(rail.getByText(/Viewing step 5 of 5/)).toBeVisible()
  await expect(page.getByText(/CUDA ran out of memory/).filter({ visible: true })).toBeVisible()
  expect(launches).toBe(1)
})

test('verified results show persisted curves and submit the selected checkpoint for evaluation', async ({ page }, testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const runId = '11111111111141118111111111111111'
  const digest = '2'.repeat(64)
  const run = { run_id: runId, execution_kind: 'ultralytics_train_v1', state: 'SUCCEEDED',
    revision: 8, created_at: '2026-12-03T08:00:00Z', progress: { completed: 3, total: 3 },
    result: { kind: 'ultralytics_train_v1', output_sha256: digest }, error: null }
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: [run], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: 'f'.repeat(64), framework_available: true, profiles: { 'trusted-local-v1': ['cpu'] },
    devices: [{ id: 'cpu', label: 'CPU' }], models: [], checkpoint_assets: [],
  } }))
  const best = { role: 'best', epoch: 1, bytes: 6400000, sha256: 'd'.repeat(64) }
  const last = { role: 'last', epoch: 3, bytes: 6400000, sha256: 'e'.repeat(64) }
  const key = 'metrics/mAP50-95(B)'
  const epochs = [{ epoch: 1, time: 7, [key]: .35, 'train/box_loss': 1.3, 'val/box_loss': 1.5, 'lr/pg0': .001 },
    { epoch: 2, time: 17, [key]: null, 'train/box_loss': .9, 'val/box_loss': 1.1, 'lr/pg0': .0005 },
    { epoch: 3, time: 29, [key]: .18, 'train/box_loss': .7, 'val/box_loss': .8, 'lr/pg0': .0001 }]
  await page.route(url => url.pathname === '/api/trainer/runs/'+runId, route =>
    route.fulfill({json:{project_scope:scope,run}}))
  await page.route(`**/api/trainer/runs/${runId}/results?**`, route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    if (new URL(route.request().url()).searchParams.get('format') === 'csv')
      return route.fulfill({body:'epoch,metric\n1,0.35\n',contentType:'text/csv'})
    return route.fulfill({ json: {
    kind: 'training', project_scope: scope, run_id: runId, elapsed_seconds: 30, output_sha256: digest, verification: 'verified',
    artifacts: [best, last], final: epochs[2], best: epochs[0], epochs, checkpoints: { best, last },
    class_validation: {schema_version:1,checkpoints:{best:{epoch:1,images:1,classes:[{class_id:0,label:'crack',instances:2,box:{precision:.6,recall:.5,map50:.7,map50_95:.35},mask:null},{class_id:1,label:'joint',instances:0,box:null,mask:null}]},last:{epoch:3,images:1,classes:[{class_id:0,label:'crack',instances:2,box:{precision:.4,recall:.3,map50:.5,map50_95:.18},mask:null},{class_id:1,label:'joint',instances:0,box:null,mask:null}]}}},
    provenance: { plan_id: 'c'.repeat(64), snapshot_id: '9'.repeat(64),
      split_plan: { train_member_ids: ['train'], validation_member_ids: ['val'] },
      model_identity: { model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' },
      training_config: { epochs: 3, batch_size: 2, training_seed: 7 }, execution_profile: 'trusted-local-v1', device: 'cpu' },
  } }) })
  await page.route('**/api/trainer/evaluations', route => {
    expect(route.request().headers()['x-trainer-control']).toBe('f'.repeat(64))
    const body = route.request().postDataJSON()
    expect(body).toMatchObject({
      project_scope: scope, source_run_id: runId, checkpoint_role: 'last', dataset: 'training_validation',
      device: 'cpu', profile: 'trusted-local-v1', settings: { confidence_ppm: 2000, precision: 'fp32' },
    })
    return route.fulfill({ status: 202, json: {
      kind: 'evaluation', scope_id: scope, submission_id: body.submission_id,
      status: 'finished', run_id: null, error: null,
    } })
  })
  await openTrainingHistory(page)
  await page.getByRole('button', { name: 'View verified results' }).click()
  await expect(page.getByText('Stored artifacts verified')).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('results-entry.png'), fullPage: true })
  await expect(page).toHaveURL(/view=results/)
  const dashboard = page.getByRole('region', {name:'Training results workspace'})
  await expect(dashboard).toBeVisible()
  await expect(page.getByRole('heading',{name:'Training & evaluation history'})).toHaveCount(0)
  await expect(dashboard.getByText('Best checkpoint epoch',{exact:true})).toBeVisible()
  const classResults=dashboard.getByRole('region',{name:'Per-class training validation'})
  await expect(classResults.getByRole('row',{name:/crack/})).toContainText('0.35')
  await expect(classResults.getByRole('row',{name:/joint/})).toContainText('Unavailable')
  await expect(classResults.getByRole('columnheader',{name:'AP',exact:true})).toBeVisible()
  await classResults.getByRole('button',{name:/Last checkpoint/}).click()
  await expect(classResults.getByRole('row',{name:/crack/})).toContainText('0.18')
  await classResults.getByRole('button',{name:/Best checkpoint/}).click()
  await page.screenshot({path:testInfo.outputPath('class-validation.png'),fullPage:true})
  const tabs = dashboard.getByRole('tablist',{name:'Training result sections'})
  await tabs.getByRole('tab',{name:'Training trends'}).click()
  await expect(dashboard.getByRole('img', { name: /Box validation.*AP/ })).toBeVisible()
  await expect(dashboard.getByText(/mAP50/)).toHaveCount(0)
  await expect(dashboard.getByRole('img',{name:/Training losses/})).toBeVisible()
  await expect(dashboard.getByRole('img',{name:/Validation losses/})).toBeVisible()
  await expect(dashboard.getByRole('img',{name:/Learning rate/})).toBeVisible()
  await expect(dashboard.getByRole('img',{name:/Epoch duration/})).toBeVisible()
  const chart = dashboard.getByRole('img',{name:/Box validation.*AP/})
  const path = chart.locator('path').first()
  expect((await path.getAttribute('d'))?.match(/M /g)?.length).toBe(2)
  await page.getByText('Epoch values', { exact: true }).click()
  await expect(page.getByRole('cell', { name: 'Unavailable',exact:true })).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('results-trends-desktop.png'),fullPage:true})
  await page.reload()
  await expect(tabs.getByRole('tab',{name:'Training trends'})).toHaveAttribute('aria-selected','true')
  await expect(chart).toBeVisible()
  await page.setViewportSize({width:390,height:844})
  expect(await dashboard.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await page.screenshot({path:testInfo.outputPath('results-trends-narrow.png'),fullPage:true})
  await page.setViewportSize({width:1280,height:800})
  await tabs.getByRole('tab',{name:'Checkpoints'}).click()
  await expect(dashboard.getByRole('button',{name:'Register best',exact:true})).toBeVisible()
  await expect(dashboard.getByRole('button',{name:'Register last',exact:true})).toBeVisible()
  await tabs.getByRole('tab',{name:'Configuration'}).click()
  await expect(dashboard.getByText('Dataset and training configuration',{exact:true})).toBeVisible()
  const jsonDownload=page.waitForEvent('download')
  await dashboard.getByRole('button',{name:'Export JSON'}).click()
  expect((await jsonDownload).suggestedFilename()).toBe(`trainer-${runId}.json`)
  const csvDownload=page.waitForEvent('download')
  await dashboard.getByRole('button',{name:'Export CSV'}).click()
  expect((await csvDownload).suggestedFilename()).toBe(`trainer-${runId}.csv`)
  await tabs.getByRole('tab',{name:'Evaluation',exact:true}).click()
  await page.getByLabel('Checkpoint', { exact: true }).selectOption('last')
  await page.getByLabel('Confidence (0–1)').fill('0.002')
  await page.getByRole('button', { name: 'Start validation evaluation' }).click()
  await expect(page.getByText('Evaluation finished')).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('verified-results.png'), fullPage: true })
  await tabs.getByRole('tab',{name:'Overview',exact:true}).click()
  await tabs.getByRole('tab',{name:'Evaluation',exact:true}).click()
  await expect(page.getByLabel('Checkpoint',{exact:true})).toHaveValue('last')
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Training & evaluation history'})).toBeVisible()
})

test('per-class validation separates box and mask metrics and explains missing historical evidence', async ({page}, testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), id='11111111111141118111111111111111', digest='b'.repeat(64)
  let mode:'segmentation'|'legacy'='segmentation'
  const run={run_id:id,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,
    created_at:'2026-12-03T08:00:00Z',progress:{completed:2,total:2},
    result:{kind:'ultralytics_train_v1',output_sha256:digest},error:null}
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route('**/api/trainer/runs?**',r=>r.fulfill({json:{items:[run],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id,r=>r.fulfill({json:{project_scope:scope,run}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,profiles:{'trusted-local-v1':['cpu']},
    devices:[{id:'cpu',label:'CPU'}],models:[],checkpoint_assets:[]}}))
  const best={role:'best',epoch:1,bytes:1024,sha256:'d'.repeat(64)}
  const last={role:'last',epoch:2,bytes:1024,sha256:'e'.repeat(64)}
  const observations=[{epoch:1,'metrics/mAP50-95(B)':.4,'metrics/mAP50-95(M)':.2},
    {epoch:2,'metrics/mAP50-95(B)':.3,'metrics/mAP50-95(M)':.15}]
  const record=(epoch:number,box:number,mask:number)=>({epoch,images:1,classes:[
    {class_id:0,label:'crack',instances:2,box:{precision:.7,recall:.6,map50:.8,map50_95:box},
      mask:{precision:.5,recall:.4,map50:.6,map50_95:mask}},
    {class_id:1,label:'joint',instances:0,box:null,mask:null}]})
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id+'/results',r=>r.fulfill({json:{
    kind:'training',project_scope:scope,run_id:id,elapsed_seconds:30,output_sha256:digest,verification:'verified',
    artifacts:[best,last],final:observations[1],best:observations[0],epochs:observations,checkpoints:{best,last},
    ...(mode==='segmentation'?{class_validation:{schema_version:1,checkpoints:{best:record(1,.4,.2),last:record(2,.3,.15)}}}:{}),
    provenance:{plan_id:digest,snapshot_id:digest,split_plan:{train_member_ids:['train'],validation_member_ids:['val']},
      model_identity:{model_family:'yolov8',model_scale:'n',architecture_head:'instance_segment'},
      training_config:{epochs:2,batch_size:2,training_seed:7},execution_profile:'trusted-local-v1',device:'cpu'}
  }}))
  await openTrainingHistory(page)
  const url='/trainer?view=results&run='+id
  await page.goto(url)
  const workspace=page.getByRole('region',{name:'Training results workspace'})
  const region=workspace.getByRole('region',{name:'Per-class training validation'})
  const boxes=region.getByRole('table',{name:'Bounding boxes per-class validation'})
  const masks=region.getByRole('table',{name:'Instance masks per-class validation'})
  await expect(boxes.getByRole('row',{name:/crack/}).getByRole('cell',{name:'0.4',exact:true})).toBeVisible()
  await expect(masks.getByRole('row',{name:/crack/}).getByRole('cell',{name:'0.2',exact:true})).toBeVisible()
  await expect(masks.getByRole('row',{name:/joint/})).toContainText('Unavailable')
  await region.getByRole('button',{name:/Last checkpoint/}).click()
  await expect(masks.getByRole('row',{name:/crack/})).toContainText('0.15')
  await page.setViewportSize({width:390,height:844})
  expect(await workspace.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await page.screenshot({path:testInfo.outputPath('segmentation-classes-narrow.png'),fullPage:true})
  mode='legacy'
  await page.reload()
  await expect(region.getByText(/Per-class epoch metrics were not retained/)).toBeVisible()
  await expect(region.getByRole('table')).toHaveCount(0)
  await region.getByRole('button',{name:'Evaluate checkpoint for per-class results'}).click()
  await expect(workspace.getByRole('tab',{name:'Evaluation',exact:true})).toHaveAttribute('aria-selected','true')
})

test('a late comparison never replaces the latest selection', async ({ page },testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const main = '1'.repeat(32)
  const first = '2'.repeat(32)
  const second = '3'.repeat(32)
  const source = '4'.repeat(32)
  const digest = '5'.repeat(64)
  const peers = [main, first, second].map(run_id => ({
    run_id, execution_kind: 'ultralytics_train_v1', state: 'SUCCEEDED',
    revision: 8, created_at: '2026-12-03T08:00:00Z', progress: { completed: 3, total: 3 },
    evaluation_source_run_id: source, result: { kind: 'ultralytics_train_v1', output_sha256: digest },
  }))
  const scores = { precision: .5, recall: .5, map50: .5, map50_95: .5 }
  const result = {
    kind: 'evaluation', project_scope: scope, run_id: main, elapsed_seconds: 1, output_sha256: digest, verification: 'verified',
    artifacts: [], evaluation: { source_run_id: source, checkpoint_role: 'best', checkpoint_sha256: digest,
      dataset: 'training_validation', settings: { image_size: 96, batch_size: 2, confidence_ppm: 1000,
        iou_ppm: 700000, max_detections: 300, seed: 0, precision: 'fp32' } },
    metrics: { images: 2, instances: 2, duration_ms: 1000, box: scores, mask: null,
      classes: [{class_id:0,label:'Crack',instances:2,box:scores,mask:null}],
      charts: {curves:{
        box_f1_confidence:[[0,0],[.25,.4],[.5,.5],[1,0]],
        box_precision_recall:[[0,1],[.5,.5],[1,0]],
        box_precision_confidence:[[0,0],[.5,.5],[1,1]],
        box_recall_confidence:[[0,1],[.5,.5],[1,0]],
      },confusion_counts:[[1,2],[1,0]]} },
    population:{labels:['Crack'],source_counts:[2],evaluated_counts:[2],digest},
    pixel_metrics: { classes: [{
      class_id: 0, label: 'Crack', image_count: 2, mean_iou: .4, median_iou: .4, global_iou: .3,
      mean_dice: .5, median_dice: .5, global_dice: .4, zero_prediction_count: 0,
      mean_precision: .5, mean_recall: .75, global_precision: .25, global_recall: .6,
      precision_image_count: 2, recall_image_count: 1,
      foreground_positive: { image_count: 1, mean_iou: .8, mean_precision: 1, mean_recall: .75,
        precision_image_count: 1, recall_image_count: 1 },
      background_only: { image_count: 1, mean_iou: 0, mean_precision: 0, mean_recall: null,
        precision_image_count: 1, recall_image_count: 0 },
      per_image: [
        {member_id:'a'.repeat(64),shape:[10,10],truth:20,predicted:20,intersection:16,union:24,iou:16/24,dice:.8,precision:.8,recall:.8},
        {member_id:'b'.repeat(64),shape:[10,10],truth:0,predicted:10,intersection:0,union:10,iou:0,dice:0,precision:0,recall:null},
      ],
    }] },
    provenance: { plan_id: digest, snapshot_id: digest, split_plan: { train_member_ids: [], validation_member_ids: [] },
      model_identity: { model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' },
      training_config: { epochs: 1, batch_size: 2, training_seed: 7 }, execution_profile: 'trusted-local-v1', device: 'cpu' },
  }
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: peers, next_after_run_id: null } }))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+main,route=>route.fulfill({json:{project_scope:scope,run:peers[0]}}))
  await page.route(`**/api/trainer/runs/${main}/results?**`, route => route.fulfill({ json: result }))
  let releaseFirst!: () => void
  const gate = new Promise<void>(resolve => { releaseFirst = resolve })
  await page.route(`**/api/trainer/runs/${main}/comparison?**`, async route => {
    const id = new URL(route.request().url()).searchParams.get('other_run_id')
    if (id === first) await gate
    await route.fulfill({json: { classification: 'environment_differences',
      differences: [id === first ? 'obsolete_device' : 'current_device'],
      other: { ...result, run_id: id, evaluation: { ...result.evaluation, checkpoint_role: 'last' } },
    }}).catch(() => undefined)
  })
  await openTrainingHistory(page)
  await page.getByRole('row').filter({ hasText: main }).getByRole('button', { name: 'View verified results' }).click()
  await page.getByRole('tab',{name:'Evaluation',exact:true}).click()
  await expect(page.getByText('Macro (mean across images) · precision 0.5 (2/2 images), recall 0.75 (1/2 images)'))
    .toBeVisible()
  await expect(page.getByText('Micro (pooled pixels) · precision 0.25, recall 0.6')).toBeVisible()
  await page.getByRole('tab',{name:'Configuration',exact:true}).click()
  const config=page.getByRole('region',{name:'Evaluation configuration'})
  await expect(config.getByText('Training validation set',{exact:true})).toBeVisible()
  await expect(config.getByText('96',{exact:true})).toBeVisible()
  await expect(config.getByText('0.001',{exact:true})).toBeVisible()
  await expect(config.getByText('FP32',{exact:true})).toBeVisible()
  await page.setViewportSize({width:1440,height:900})
  await page.getByRole('tabpanel').filter({has:config}).screenshot({path:testInfo.outputPath('evaluation-configuration-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  expect(await config.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await config.screenshot({path:testInfo.outputPath('evaluation-configuration-narrow.png')})
  await page.setViewportSize({width:1440,height:900})
  const sourceConfig=page.locator('details').filter({has:page.getByText('Source training configuration',{exact:true})})
  await expect(sourceConfig).not.toHaveAttribute('open','')
  await sourceConfig.locator('summary').click()
  await expect(sourceConfig.getByText('Epochs',{exact:true})).toBeVisible()
  await page.getByRole('tab',{name:'Evaluation',exact:true}).click()
  const distributions=page.getByRole('region',{name:'Per-image overlap distributions'})
  await expect(distributions.getByRole('img',{name:'IoU distribution'})).toBeVisible()
  await expect(distributions.getByText('1 / 1 images defined',{exact:true})).toHaveCount(2)
  await distributions.getByLabel('Distribution subset').selectOption('all_images')
  await expect(distributions.getByText('2 / 2 images defined',{exact:true})).toHaveCount(2)
  const evidencePanel=page.getByRole('tabpanel',{name:'Evaluation',exact:true})
  await page.setViewportSize({width:1440,height:900})
  await evidencePanel.screenshot({path:testInfo.outputPath('evaluation-evidence-desktop.png')})
  await expect(evidencePanel.getByRole('region',{name:'Evaluation summary',exact:true})).toContainText('Training validation set')
  await expect(evidencePanel.getByRole('heading',{name:'Bounding-box performance',exact:true})).toBeVisible()
  const charts=evidencePanel.getByRole('region',{name:'Verified evaluation charts',exact:true})
  await expect(charts).toBeVisible()
  const chart=charts.getByRole('img',{name:'Box · F1 by confidence',exact:true})
  await expect(chart).toBeVisible()
  const chartBounds=await chart.boundingBox(),panelBounds=await charts.boundingBox()
  expect(chartBounds!.width/panelBounds!.width).toBeGreaterThan(.9)
  await expect(chart.locator('text').filter({hasText:/^0[.]5$/})).toHaveCount(2)
  await charts.getByLabel('Evaluation curve').selectOption('box_precision_recall')
  await expect(charts.getByRole('img',{name:'Box · Precision by recall',exact:true})).toBeVisible()
  await charts.getByText('Curve observations',{exact:true}).click()
  const observations=charts.getByRole('table',{name:'Curve observations',exact:true})
  await expect(observations.getByRole('columnheader',{name:'Recall',exact:true})).toBeVisible()
  await expect(observations.getByRole('row')).toHaveCount(4)
  await expect(observations.getByRole('cell',{name:'0.5',exact:true})).toHaveCount(2)
  await charts.getByText('Confusion matrix',{exact:true}).click()
  const matrix=charts.getByRole('table',{name:'Confusion matrix',exact:true})
  await expect(matrix.getByRole('row',{name:/^Crack/})).toContainText('1')
  await charts.getByLabel('Normalize by true class').check()
  await expect(matrix.getByRole('row',{name:/^Crack/})).toContainText('0.5')
  const perClass=evidencePanel.getByRole('region',{name:'Per-class metrics',exact:true})
  const classTable=perClass.getByRole('table',{name:'Bounding boxes per-class evaluation',exact:true})
  await expect(classTable.getByRole('row',{name:/Crack/})).toContainText('0.5')
  await expect(classTable.getByRole('columnheader',{name:'AP',exact:true})).toBeVisible()
  await expect(classTable.getByRole('row')).toHaveCount(2)
  await evidencePanel.getByText('Evaluation settings',{exact:true}).click()
  await expect(evidencePanel.getByText('Confidence (0–1)',{exact:true})).toBeVisible()
  await expect(evidencePanel.getByRole('link',{name:'Attach in Model Lake',exact:true})).toHaveAttribute('href','/model-lake?evaluation='+main)
  await page.setViewportSize({width:390,height:844})
  expect(await evidencePanel.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await charts.screenshot({path:testInfo.outputPath('evaluation-evidence-narrow.png')})
  await page.setViewportSize({width:1440,height:900})
  await page.getByText('Macro precision and recall by subset', { exact: true }).click()
  await expect(page.getByText('Background-only · precision 0 (1/1 images), recall Unavailable (0/1 images)')).toBeVisible()
  const selector = page.getByLabel('Compare with')
  const request = page.waitForRequest(url => url.url().includes(`other_run_id=${first}`))
  await selector.selectOption(first)
  await request
  await selector.selectOption(second)
  await expect(page.getByText('Environment differences: current device.')).toBeVisible()
  releaseFirst()
  await expect(page.getByText('Environment differences: current device.')).toBeVisible()
  await expect(page.getByText(/obsolete device/)).toHaveCount(0)
})


test('imported anchor exposes held-out child comparison with an explicit unverified warning', async ({page})=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), anchor='1'.repeat(32), child='2'.repeat(32), source='3'.repeat(32)
  const intake='b'.repeat(64), digest='c'.repeat(64), childDigest='d'.repeat(64), snapshot='e'.repeat(64)
  const common={execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,
    created_at:'2026-12-03T08:00:00Z',progress:{completed:3,total:3},evaluation_dataset:'independent_test'}
  const peers=[
    {...common,run_id:anchor,evaluation_intake_id:intake,result:{kind:'ultralytics_train_v1',output_sha256:digest}},
    {...common,run_id:child,evaluation_source_run_id:source,result:{kind:'ultralytics_train_v1',output_sha256:childDigest}},
  ]
  const scores={precision:.5,recall:.5,map50:.5,map50_95:.5}
  const result={
    kind:'evaluation',project_scope:scope,run_id:anchor,elapsed_seconds:1,output_sha256:digest,verification:'verified',
    artifacts:[],evaluation:{intake_id:intake,checkpoint_sha256:digest,dataset:'independent_test',
      selection:{snapshot_id:snapshot,member_ids:['f'.repeat(64)]},
      settings:{image_size:96,batch_size:2,confidence_ppm:1000,iou_ppm:450000,max_detections:32,seed:19,precision:'fp32'}},
    metrics:{images:1,instances:1,duration_ms:1000,box:scores,mask:null,
      classes:[{class_id:0,label:'crack',instances:1,box:scores,mask:null}]},
    population:{labels:['crack'],source_counts:[1],evaluated_counts:[1],digest},
    provenance:{plan_id:digest,snapshot_id:snapshot,split_plan:{train_member_ids:[],validation_member_ids:[]},
      model_identity:{model_family:'yolov8',model_scale:'n',architecture_head:'detect'},
      training_config:{epochs:1,batch_size:2,training_seed:19},execution_profile:'trusted-local-v1',device:'cpu',
      initialization:{kind:'imported_safetensors',version_id:intake,checkpoint_sha256:digest}},
  }
  const {intake_id:unused,...commonIntent}=result.evaluation
  const adapted={...result,run_id:child,output_sha256:childDigest,
    evaluation:{...commonIntent,source_run_id:source,checkpoint_role:'last',checkpoint_sha256:childDigest}}
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route('**/api/trainer/runs?**',r=>r.fulfill({json:{items:peers,next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+anchor,r=>r.fulfill({json:{project_scope:scope,run:peers[0]}}))
  await page.route(`**/api/trainer/runs/${anchor}/results?**`,r=>r.fulfill({json:result}))
  await page.route(`**/api/trainer/runs/${anchor}/comparison?**`,r=>{
    expect(new URL(r.request().url()).searchParams.get('other_run_id')).toBe(child)
    return r.fulfill({json:{classification:'strict',differences:[],comparison_kind:'adaptation',
      independence:'unknown',retention:'unknown',eligible:false,other:adapted}})
  })
  await openTrainingHistory(page)
  await page.getByRole('row').filter({hasText:anchor}).getByRole('button',{name:'View verified results'}).click()
  await page.getByRole('tab',{name:'Evaluation',exact:true}).click()
  await page.getByLabel('Compare with').selectOption(child)
  await expect(page.getByText('Technical comparison only. Acquisition independence and original-domain retention remain unverified. Not eligible for adoption or promotion.')).toBeVisible()
  const panel=page.getByRole('region',{name:'Compare evaluations'})
  await expect(panel.getByRole('columnheader',{name:'Imported box'})).toBeVisible()
  await expect(panel.getByRole('columnheader',{name:'last box'})).toBeVisible()
})


test('frozen test selection, crack metric settings and comparable result sorting', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64), snapshot = 'b'.repeat(64), binding = 'c'.repeat(64)
  const source = '11111111111141118111111111111111', other = '22222222222242228222222222222222'
  const testId = 'd'.repeat(64), raw = 'e'.repeat(64), digest = 'f'.repeat(64)
  const run = { run_id: source, execution_kind: 'ultralytics_train_v1', state: 'SUCCEEDED',
    revision: 8, created_at: '2026-12-03T08:00:00Z', progress: { completed: 1, total: 1 },
    result: {kind: 'ultralytics_train_v1', output_sha256: digest}, error: null }
  const settings = {image_size: 192, batch_size: 1, confidence_ppm: 2000, iou_ppm: 700000,
    max_detections: 20, seed: 1, precision: 'fp32', shape_metrics: {
      schema_version: 1, boundary_tolerance_pixels: 2, cldice_labels: ['crack']}}
  const stats = (mean: number) => ({mean,median: mean,image_count: 1,defined_count:1,status_counts:{defined:1}})
  const group = '9'.repeat(64)
  const row = (id: string, ap: number, cldice: number, distance: number) => ({
    evaluation_run_id: id === source ? '33333333333343338333333333333333' : '44444444444444448444444444444444',
    source_run_id:id, created_at:run.created_at,checkpoint_role:'best',checkpoint_sha256:digest,
    snapshot_id:snapshot,population_digest:'8'.repeat(64),comparison_group:group,task:'instance_segmentation',
    model:{model_family:'yolov8',model_scale:'n',architecture_head:'instance_segment'},
    device:'cpu',platform:'windows',settings,images:1,labels:['crack'],validation:{box:.5,mask:.4},
    box:{map50_95:ap,map50:.8,precision:ap,recall:.4},mask:{map50_95:ap,map50:.7,precision:1-ap,recall:.3},classes:[{class_id:0,label:'crack',foreground_positive:{mean_dice:.6,mean_iou:.5},
      shape:{cldice:stats(cldice),boundary_fscore:stats(.5),boundary_fscore_sensitivity:stats(.6),
        assd_pixels:id===other?{...stats(distance),image_count:2}:stats(distance),hd95_pixels:stats(distance)}}]})
  await page.route('**/api/trainer/current-project', r=>r.fulfill({json:{project_scope:scope}}))
  await page.route('**/api/trainer/runs?**', r=>r.fulfill({json:{items:[run],next_after_run_id:null}}))
  await page.route('**/api/trainer/model-library?**', r=>r.fulfill({json:{project_scope:scope,
    items:[{run_id:source,output_sha256:digest,experiment_name:'Frozen segmentation experiment',
      model:{model_family:'yolov8',model_scale:'n',architecture_head:'instance_segment'},task:'instance_segmentation',
      finished_at:run.created_at,completed_epochs:1,total_epochs:1,result_kind:'training',
      checkpoints:[{role:'best',epoch:1,bytes:1000,sha256:digest,validation:null}]}],
    test_results:[row(source,.6,.4,4),row(other,.5,.9,1)],unavailable_tests:[],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{scope,revision:0,active:null,baseline:null,policy:null,assessment:null,versions:[],
    runtime:{version_id:null,preview:false,loading:false,error:null},capacity:{artifact_bytes:0,limit_bytes:100000,max_versions:128,
      registry_bytes:0,registry_bytes_remaining:4096,max_revisions:512,revisions_remaining:512,max_evaluations_per_version:8}}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'1'.repeat(64),framework_available:true,profiles:{'trusted-local-v1':['cpu']},
    devices:[{id:'cpu',label:'CPU'}],models:[],checkpoint_assets:[],held_out_evaluation_version:1,held_out_approval_batch_limit:95,held_out_freeze_version:1,shape_evaluation_version:1,partition_planner_version:1,evaluation_geometry_version:1}}))
  const checkpoint={role:'best',epoch:1,bytes:1000,sha256:digest}
  await page.route(url=>url.pathname==='/api/trainer/runs/'+source,r=>r.fulfill({json:{project_scope:scope,run}}))
  await page.route('**/api/trainer/runs/'+source+'/results?**',r=>r.fulfill({json:{
    kind:'training',project_scope:scope,run_id:source,elapsed_seconds:1,output_sha256:digest,verification:'verified',
    artifacts:[checkpoint],final:{epoch:1},best:{epoch:1},epochs:[{epoch:1}],checkpoints:{best:checkpoint,last:null},
    provenance:{plan_id:digest,snapshot_id:digest,split_plan:{train_member_ids:['train'],validation_member_ids:['val']},
      model_identity:{model_family:'yolov8',model_scale:'n',architecture_head:'instance_segment'},
      training_config:{epochs:1,batch_size:1,training_seed:1},execution_profile:'trusted-local-v1',device:'cpu'}}}))
  await page.route(url=>url.pathname==='/api/trainer/partitions',r=>r.fulfill({json:{project_scope:scope,items:[
    {partition_id:'7'.repeat(64),population_snapshot_id:digest,training_snapshot_id:digest,test_snapshot_id:snapshot,counts:{train:1,validation:1,test:1,excluded:0},test_member_ids:[testId]}],roles:{[testId]:'test'}}}))
  const candidate={stable_image_id:testId,normalized_rel_path:'test/images/crack.png',state:'requires_adoption',
    eligible:false,current_raw_identity:raw,annotation_mode:'nonempty'}
  const approvedCandidate={...candidate,state:'approved',eligible:true,approved_identity:raw,approval_state:'approved_for_training'}
  let approved=false, approvals=0, releaseApproval!:()=>void
  const approvalGate=new Promise<void>(resolve=>{releaseApproval=resolve})
  await page.route('**/api/trainer/held-out-candidates?**',r=>r.fulfill({json:{
    dataset_binding:binding,total_test_images:1,items:[approved?approvedCandidate:candidate]}}))
  await page.route('**/api/trainer/reviewed-approvals',async r=>{
    const body=r.request().postDataJSON()
    expect(body.purpose).toBe('held_out_evaluation')
    approvals++
    await approvalGate
    approved=true
    await r.fulfill({json:{failed:[],items:[approvedCandidate]}}).catch(()=>undefined)
  })
  let freezes=0
  await page.route('**/api/trainer/selected-snapshot-specifications',()=>{throw new Error('Redundant specification request')})
  await page.route('**/api/trainer/snapshots?**',()=>{throw new Error('Redundant snapshot request')})
  await page.route('**/api/trainer/held-out-snapshots',r=>{
    expect(r.request().postDataJSON()).toEqual({project_scope:scope,dataset_binding:binding,
      members:[{stable_image_id:testId,current_raw_identity:raw,approval_state:'approved_for_training'}]})
    freezes++
    return r.fulfill({headers:{'X-Crack-To-Label-Project-Scope':scope},json:{snapshot_id:snapshot,
      verified:true,materialized:true,summary:{member_count:1}}})
  })
  let submitted=false, geometryChecks=0
  await page.route('**/api/trainer/evaluation-geometry?**',r=>{
    const query=new URL(r.request().url()).searchParams
    expect(query.get('source_run_id')).toBe(source)
    expect(query.get('snapshot_id')).toBe(snapshot)
    geometryChecks++
    return r.fulfill({json:{project_scope:scope,source_run_id:source,snapshot_id:snapshot,images:1,
      issues:geometryChecks===1?[{image:candidate.normalized_rel_path,code:'ambiguous_training_geometry_representations'}]:[]}})
  })
  await page.route('**/api/trainer/evaluations',r=>{
    expect(r.request().postDataJSON()).toMatchObject({source_run_id:source,dataset:'independent_test',snapshot_id:snapshot,
      settings:{...settings,pixel_confidence_ppm:340000}})
    submitted=true
    return r.fulfill({status:202,json:{kind:'evaluation',scope_id:scope,submission_id:r.request().postDataJSON().submission_id,status:'finished',run_id:null,error:null,evaluation_source_run_id:source,evaluation_dataset:'independent_test',evaluation_checkpoint_role:'best'}})
  })
  await openTrainingHistory(page)
  await expect(page.getByRole('region',{name:'Test performance comparison'})).toHaveCount(0)
  await page.getByRole('link',{name:'Models',exact:true}).click()
  const comparison=page.getByRole('region',{name:'Test performance comparison'})
  await expect(comparison).toHaveCount(1)
  await expect(comparison.getByText('Frozen segmentation experiment',{exact:true})).toBeVisible()
  const segmentationCard=page.getByRole('article',{name:'Frozen segmentation experiment'})
  const segMetrics=segmentationCard.getByRole('table',{name:'Checkpoint metrics'})
  await expect(segMetrics.getByRole('row',{name:/^Test results/}).getByRole('cell')).toHaveText(['0.600','0.400','0.400','0.300','0.800','0.700','0.600','0.600'])
  await expect(comparison.getByRole('button',{name:'Validation AP seg',exact:true})).toBeVisible()
  expect(await comparison.locator('thead button').evaluateAll(buttons=>buttons.map(button=>button.getAttribute('aria-label')))).toEqual(['Validation AP seg','Precision box','Precision seg','Recall box','Recall seg','AP50 box','AP50 seg','AP box','AP seg'])
  await comparison.getByRole('button',{name:'Precision seg',exact:true}).click()
  await expect(comparison.locator('tbody tr').first()).toContainText(other.slice(0,12))
  await comparison.getByRole('button',{name:'Precision box',exact:true}).click()
  await expect(comparison.locator('tbody tr').first()).toContainText(source.slice(0,12))
  await comparison.getByRole('button',{name:'Mask quality'}).click()
  await expect(comparison.locator('tbody tr').first()).toContainText(other.slice(0,12))
  await comparison.getByRole('button',{name:/ASSD/}).click()
  await expect(comparison.locator('tbody tr').first()).toContainText(source.slice(0,12))
  await expect(comparison.locator('tbody tr').last()).toContainText('1 of 2 defined')
  await comparison.getByRole('button',{name:/HD95/}).click()
  await expect(comparison.locator('tbody tr').first()).toContainText(other.slice(0,12))
  await page.getByRole('link',{name:'Evaluate on test set',exact:true}).click()
  await expect(page).toHaveURL(/view=results/)
  await expect(page.getByRole('tab',{name:'Evaluation',exact:true})).toHaveAttribute('aria-selected','true')
  await expect(page.getByLabel('Evaluation dataset',{exact:true})).toHaveValue('independent_test')
  await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue(snapshot)
  await expect(page.getByLabel('Image size (px)')).toHaveValue('192')
  await expect(page.getByLabel('Boundary tolerance (pixels)')).toHaveValue('2')
  await page.getByLabel('Use a separate operating threshold').check()
  await page.getByLabel('Pixel confidence (0–1)').fill('0.34')
  await expect(page.getByLabel('Frozen dataset partition')).toHaveValue(snapshot)
  await page.getByLabel('Frozen dataset partition').selectOption('')
  await page.getByLabel('Frozen dataset partition').selectOption(snapshot)
  await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue(snapshot)
  await page.getByRole('button',{name:'Load test-folder images'}).click()
  const freeze=page.getByRole('button',{name:'Freeze selected test set'})
  await expect(freeze).toBeDisabled()
  await page.getByText('I confirm the current saved annotations',{exact:false}).click()
  await expect(freeze).toBeEnabled()
  await freeze.click()
  await expect.poll(()=>approvals).toBe(1)
  const evaluationUrl=page.url()
  // Leave before the approval response arrives. The backend still commits
  // the approved image; the reopened draft must not approve it twice.
  await page.getByRole('link',{name:'Models',exact:true}).click()
  releaseApproval()
  await expect.poll(()=>approved).toBe(true)
  await page.goto(evaluationUrl)
  await expect(page.getByText('Saved selection restored.',{exact:false})).toBeVisible()
  await expect(page.getByLabel('Evaluation dataset',{exact:true})).toHaveValue('independent_test')
  await expect(page.getByLabel('Image size (px)')).toHaveValue('192')
  await expect(page.getByLabel('Boundary tolerance (pixels)')).toHaveValue('2')
  await expect(freeze).toBeEnabled()
  expect(approvals).toBe(1)
  await freeze.click()
  await expect(page.getByText('Frozen test snapshot: 1 images.',{exact:false})).toBeVisible()
  expect(freezes).toBe(1)
  await page.reload()
  await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue(snapshot)
  await expect(page.getByRole('button',{name:'Start test evaluation'})).toBeEnabled()
  expect(submitted).toBe(false)
  await page.getByRole('button',{name:'Start test evaluation'}).click()
  await expect(page.getByRole('alert',{name:'Held-out geometry issues'})).toContainText('test/images/crack.png')
  expect(submitted).toBe(false)
  await page.getByRole('button',{name:'Start test evaluation'}).click()
  await expect.poll(()=>submitted).toBe(true)
  expect(geometryChecks).toBe(2)
  expect(approvals).toBe(1)
})

for(const failureCase of ['legacy','ram','composition'] as const)test('failed preparation restores the saved configuration and retries without restarting the experiment ('+failureCase+')', async ({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), snapshot='b'.repeat(64)
  const oldId='11111111111141118111111111111111', retryId='22222222222242228222222222222222'
  const reference='managed:'+'c'.repeat(32)+'.pt'
  const members=Array.from({length:5},(_,i)=>({stable_image_id:(i+1).toString(16).padStart(64,'0'),
    normalized_rel_path:'train/images/'+i+'.png',annotation_count:1,annotation_mode:'nonempty'}))
  const intent={project_scope:scope,submission_id:oldId,experiment_name:'Recovered crack experiment',
    experiment_description:'Original description',prepare_only:true,snapshot_id:snapshot,model:'yolov8n.pt',
    profile:'trusted-local-v1',device:'cpu',workload:'local_research',checkpoint_reference:reference,
    epochs:30,batch_size:4,training_seed:42,research_settings:{schema_version:2,image_size:320,optimizer:'SGD',
      learning_rate_ppm:2500,horizontal_flip_ppm:200000,momentum_ppm:900000,weight_decay_ppm:500,
      vertical_flip_ppm:100000,degrees_ppm:0,translate_ppm:100000,scale_ppm:500000,mosaic_ppm:1000000,
      mixup_ppm:0,hsv_h_ppm:15000,hsv_s_ppm:700000,hsv_v_ppm:400000},
    split:{kind:'explicit',policy_version:1,train_member_ids:members.slice(0,4).map(m=>m.stable_image_id),
      validation_member_ids:[members[4].stable_image_id]}}
  const original={scope_id:scope,submission_id:oldId,kind:'training',status:'failed',run_id:null,revision:3,
    run_revision:null,retry_of:null,prepare_only:true,experiment_name:intent.experiment_name,
    experiment_description:intent.experiment_description,error:failureCase==='ram'?'local_insufficient_memory':
      failureCase==='composition'?'composition_eligibility_changed':'unsupported_preparation_geometry',
    created_at:'2026-12-04T01:00:00Z',updated_at:'2026-12-04T01:01:00Z',
    preparation_activity:{mode:'prepare',stage:failureCase==='ram'?'resources':'convert',completed:failureCase==='ram'?null:1,total:failureCase==='ram'?null:5,reused:false,started_at:'2026-12-04T01:00:00Z'},
    preparation_failure:failureCase==='ram'?{schema_version:1,code:'local_insufficient_memory',kind:'ram',
      dataset_bytes:2**29,worker_bytes:6*2**30,reserve_bytes:2*2**30,available_bytes:4*2**30}:
      failureCase==='composition'?{schema_version:1,code:'composition_eligibility_changed',kind:'composition_input',
        source_scope:'4'.repeat(64),image_name:'train/images/revoked.jpg',contribution:'new'}:undefined}
  const child={...original,submission_id:retryId,preparation_retry_of:oldId,status:'preparation_ready',
    revision:2,error:null,preparation_failure:undefined,preparation_activity:undefined,preparation:{phase:'ready',publication_id:'d'.repeat(64),completed:14,total:14}}
  let retryReady=false
  const childReceipt=()=>retryReady?child:{...child,status:'preparing',revision:1,
    preparation:{...child.preparation,phase:'preparing',completed:3}}
  let attempts=0,launches=0,newSubmissions=0,preparedSnapshots=0,created=false
  // Observe every rendered wizard stage, not only the eventual destination.
  await page.addInitScript(()=>{
    const stages: number[]=[]
    Object.defineProperty(window,'__trainerStageHistory',{value:stages})
    const record=()=>{
      const current=document.querySelector('[aria-label="Training stages"] [aria-current="step"]')
      const match=current?.getAttribute('aria-label')?.match(/^Step (\d+):/)
      if(match && stages[stages.length-1]!==Number(match[1])) stages.push(Number(match[1]))
    }
    new MutationObserver(record).observe(document,{subtree:true,childList:true,attributes:true,attributeFilter:['aria-current']})
    record()
  })
  const renderedStages=()=>page.evaluate(()=>(window as unknown as {__trainerStageHistory:number[]}).__trainerStageHistory.slice())
  const clearStages=()=>page.evaluate(()=>{(window as unknown as {__trainerStageHistory:number[]}).__trainerStageHistory.length=0})
  await page.route(url=>url.pathname==='/api/trainer/current-project',route=>route.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',route=>route.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,preparation_recovery_version:1,
    local_research_version:1,research_settings_version:3,research_image_sizes:[96,128,160,320,640],
    profiles:{'trusted-local-v1':['cpu']},devices:[{id:'cpu',label:'CPU'}],
    models:[{resource:'yolov8n.pt',checkpoint_supported:true}],checkpoint_assets:[],
    checkpoint_model:new URL(route.request().url()).searchParams.get('checkpoint_reference')===reference?'yolov8n.pt':null,
    limits:{local_research_images:10000,local_research_epochs:500,local_research_batch:64}}}))
  await page.route(url=>url.pathname==='/api/trainer/runs',route=>route.fulfill({json:{project_scope:scope,items:[],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions',route=>{
    if(route.request().method()==='POST')newSubmissions++
    return route.fulfill({json:{project_scope:scope,items:created?[childReceipt(),original]:[original],next_after_submission_id:null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+oldId,route=>route.fulfill({json:original}))
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+retryId,route=>route.fulfill({json:childReceipt()}))
  for(const id of [oldId,retryId])await page.route(url=>url.pathname==='/api/trainer/submissions/'+id+'/configuration',route=>
    route.fulfill({json:{project_scope:scope,submission_id:id,intent:{...intent,submission_id:id}}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+oldId+'/retry-preparation',route=>{
    expect(route.request().postDataJSON()).toEqual({project_scope:scope,expected_revision:3})
    attempts++;created=true
    // Simulate a lost response after the retry has been durably created.
    return attempts===1?route.abort('failed'):route.fulfill({status:202,json:childReceipt()})
  })
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+retryId+'/launch-prepared',route=>{
    launches++
    return route.fulfill({status:202,json:{...child,status:'preparing'}})
  })
  await page.route(url=>url.pathname==='/api/trainer/storage',route=>route.fulfill({json:{project_scope:scope,
    items:[{kind:'snapshot',state:'retained',id:snapshot,logical_bytes:1024,references:[],blocking_reasons:['snapshot_reclamation_unavailable'],reclaimable:false,
      details:{name:'Saved baseline dataset',member_count:5,class_count:1,created_at:'2026-12-01T09:00:00Z',experiment_names:['Saved baseline dataset','Old experiment'],prepared_publications:1}}],
    limits:{}}}))
  await page.route(url=>url.pathname==='/api/trainer/snapshot-library/'+snapshot,route=>route.fulfill({json:{
    project_scope:scope,snapshot_id:snapshot,class_map:[{class_id:0,label:'crack'}],members,
    previous_splits:[{id:oldId,name:'Saved baseline dataset',created_at:'2026-12-01T09:00:00Z',
      train_member_ids:members.slice(1).map(row=>row.stable_image_id),validation_member_ids:[members[0].stable_image_id]}]}}))
  await page.route(url=>url.pathname==='/api/trainer/selected-snapshot-specifications'||url.pathname==='/api/trainer/snapshots',route=>{
    preparedSnapshots++
    return route.fulfill({status:500,json:{detail:{code:'unexpected_snapshot'}}})
  })
  await openTrainingHistory(page)
  // A stale local draft must never substitute for the recorded configuration.
  await page.evaluate(scope=>localStorage.setItem('ctl:trainer:guided:'+scope,JSON.stringify({name:'Wrong draft',epochs:1,batch:1})),scope)
  await page.getByRole('link',{name:intent.experiment_name,exact:true}).click()
  const rail=page.getByRole('navigation',{name:'Training stages'})
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  const review=page.getByRole('region',{name:'Prepared experiment'})
  await expect(review.getByText('30 / 4',{exact:true})).toBeVisible()
  await expect(review.getByText('4 / 1 images',{exact:true})).toBeVisible()
  const preparationStatus=page.getByRole('region',{name:'Preparation status'})
  if(failureCase==='legacy')await expect(preparationStatus).toContainText('Failed - 1 of 5 images')
  const failureRow=preparationStatus.getByRole('button',{name:failureCase==='ram'?/Check compute and storage resources.*Failed/:/Prepare images and annotations.*Failed/})
  await expect(failureRow).toHaveAttribute('aria-expanded','false')
  const phaseRow=failureRow.locator('xpath=ancestor::li[1]')
  await expectPhaseBadgeCentered(phaseRow)
  await failureRow.focus()
  await page.keyboard.press('Enter')
  await expect(failureRow).toHaveAttribute('aria-expanded','true')
  const diagnostics=preparationStatus.getByRole('region',{name:'Failure details'})
  await expect(diagnostics.getByText(original.error,{exact:true})).toBeVisible()
  await expectPhaseBadgeCentered(phaseRow)
  if(failureCase==='ram'){
    await expect(diagnostics.getByText('9.00 GiB',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText('4.00 GiB',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText('5.00 GiB',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText('Dataset allowance (2 x size)',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText(/Recorded at failure/)).toBeVisible()
    await expect(diagnostics.getByText(/Detailed measurements were not recorded/)).toHaveCount(0)
    await page.context().grantPermissions(['clipboard-read','clipboard-write'])
    await diagnostics.getByRole('button',{name:'Copy diagnostic details'}).click()
    await expect(diagnostics.getByText('Diagnostic details copied.')).toBeVisible()
    expect(await page.evaluate(()=>navigator.clipboard.readText())).toContain('Shortfall: 5.00 GiB')
    await page.screenshot({path:testInfo.outputPath('preparation-failure.png')})
  }else if(failureCase==='composition'){
    await expect(diagnostics.getByText('train/images/revoked.jpg',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText('New source',{exact:true})).toBeVisible()
    await expect(diagnostics.getByText(/Freeze a new eligible composition/)).toBeVisible()
    await page.screenshot({path:testInfo.outputPath('composition-eligibility-failure.png')})
    expect(launches).toBe(0)
    return
  }else await expect(diagnostics.getByText(/Detailed measurements were not recorded/)).toBeVisible()
  await failureRow.click()
  await expect(failureRow).toHaveAttribute('aria-expanded','false')
  expect.soft(await renderedStages(), 'Reopening a failed receipt must not show earlier steps').toEqual([4])
  await clearStages()
  await page.getByRole('button',{name:'Edit configuration',exact:true}).click()
  await expect(rail.getByText(/Viewing step 3 of 5/)).toBeVisible()
  await expect(page.getByLabel('Epochs',{exact:true})).toHaveValue('30')
  await expect(page.getByLabel('Batch size',{exact:true})).toHaveValue('4')
  await expect(page.getByLabel('Image size',{exact:true})).toHaveValue('320')
  await expect(page.getByLabel('Seed',{exact:true})).toHaveValue('42')
  await expect(page.getByLabel('Optimizer',{exact:true})).toHaveValue('SGD')
  await expect(page.getByLabel('Learning rate',{exact:true})).toHaveValue('0.0025')
  await expect(page.getByLabel('Prepared dataset snapshot',{exact:true})).toHaveValue(snapshot)
  await expect(page.getByRole('option',{name:/Saved baseline dataset.*5 images/})).toHaveCount(1)
  await expect(page.getByText('5 of 5 selected',{exact:true})).toBeVisible()
  const previous=page.getByRole('button',{name:'Reuse previous split',exact:true})
  await expect(previous).toBeEnabled()
  await previous.click()
  await page.getByText('Review split membership',{exact:true}).click()
  const restored=page.getByRole('region',{name:'Split membership'})
  await expect(restored.getByRole('combobox',{name:'train/images/0.png',exact:true})).toHaveValue('validation')
  await restored.getByRole('combobox',{name:'train/images/0.png',exact:true}).selectOption('train')
  await restored.getByRole('combobox',{name:'train/images/4.png',exact:true}).selectOption('validation')
  await page.getByText('Review split membership',{exact:true}).click()
  await page.getByText('Review split membership',{exact:true}).click()
  const membership=page.getByRole('region',{name:'Split membership'})
  await expect(membership.getByRole('combobox',{name:'train/images/4.png',exact:true})).toHaveValue('validation')
  for(let i=0;i<4;i++)await expect(membership.getByRole('combobox',{name:'train/images/'+i+'.png',exact:true})).toHaveValue('train')

  await expect(page.getByRole('button',{name:'Continue',exact:true})).toBeEnabled()
  expect.soft((await renderedStages()).filter(step=>step!==4), 'Editing must open Configure directly').toEqual([3])
  await page.reload()
  await expect(rail.getByText(/Viewing step 3 of 5/)).toBeVisible()
  expect.soft(await renderedStages(), 'Reloading an edited draft must restore Configure directly').toEqual([3])
  await expect(page.getByLabel('Epochs',{exact:true})).toHaveValue('30')
  await expect(page.getByLabel('Prepared dataset snapshot',{exact:true})).toHaveValue(snapshot)
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await page.getByRole('link',{name:intent.experiment_name,exact:true}).click()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await page.getByRole('button',{name:'Retry preparation',exact:true}).click()
  await expect(page.getByText(/Retry could not be confirmed/)).toBeVisible()
  await clearStages()
  const previousRail=await rail.elementHandle()
  await page.getByRole('button',{name:'Retry preparation',exact:true}).click()
  await expect(page).toHaveURL(new RegExp('submission='+retryId))
  await expect(page.getByText('3 of 14 dataset files processed')).toBeVisible()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  expect.soft(await previousRail?.evaluate(node=>node.isConnected), 'Retry must preserve the mounted wizard').toBe(true)
  expect.soft((await renderedStages()).filter(step=>step!==4), 'Retry must not regress to an earlier step').toEqual([])
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toHaveCount(0)
  retryReady=true
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toBeEnabled()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  expect.soft(await renderedStages(), 'Preparation readiness must not enter Train').toEqual([4])
  await expect(page.getByRole('region',{name:'Prepared experiment'}).getByText('30 / 4',{exact:true})).toBeVisible()
  await expect(page.getByText(/Linked preparation retry/)).toBeVisible()
  await page.reload()
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toBeEnabled()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  expect.soft(await renderedStages(), 'Reopening a ready receipt must open Prepare directly').toEqual([4])
  await page.getByRole('link',{name:'Open previous attempt'}).click()
  await expect(rail.getByText(/Viewing step 4 of 5/)).toBeVisible()
  await expect(page.getByRole('button',{name:'Retry preparation',exact:true})).toBeVisible()
  await expect(page.getByText(failureCase==='ram'?/Insufficient available RAM/:/unsupported_preparation_geometry|could not safely reconcile/)).toBeVisible()
  if(failureCase==='ram'){
    await page.getByRole('button',{name:/Check compute and storage resources.*Failed/}).click()
    await expect(page.getByRole('region',{name:'Failure details'}).getByText('9.00 GiB',{exact:true})).toBeVisible()
  }
  await page.getByRole('button',{name:'New experiment',exact:true}).click()
  await expect(rail.getByText(/Viewing step 1 of 5/)).toBeVisible()
  await expect(page.getByLabel('Experiment name')).toHaveValue('')
  await expect(page.getByRole('button',{name:'Continue',exact:true})).toBeDisabled()
  await expect(page.getByRole('button',{name:'Retry preparation',exact:true})).toHaveCount(0)
  expect(attempts).toBe(2)
  expect(launches).toBe(0)
  expect(newSubmissions).toBe(0)
  expect(preparedSnapshots).toBe(0)
})

test('live monitor preserves observed batches, task metrics and durable completion authority', async ({ page }, testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64), id = '11111111111141118111111111111111'
  let state = 'RUNNING', phase = 'training', completed = 1, revision = 6
  let unavailable = false, cancelled = false, cancelRequests = 0
  const run = () => ({
    run_id: id, execution_kind: 'ultralytics_train_v1', state, revision,
    created_at: '2026-12-02T09:00:00Z', started_at: '2026-12-02T09:00:05Z',
    progress: { completed, total: 2 },
    result: state === 'SUCCEEDED' ? { kind: 'ultralytics_train_v1', output_sha256: 'b'.repeat(64) } : null,
    error: null,
  })
  const rows = [{ epoch: 1, elapsed_ms: 10000, metrics: {
    box_loss: 600000, seg_loss: 800000, box_map50: 700000, mask_map50: 550000,
  } }]
  const sample = () => ({
    latest: { phase, epoch: 2, batch: phase === 'training' ? 2 : 0,
      batches: phase === 'training' ? 4 : 0, elapsed_ms: 15000, metrics: {} },
    epochs: rows, activity: [{ phase: 'epoch_complete', epoch: 1, elapsed_ms: 10000 }],
    age_ms: 0,
  })
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: {
    items: [run()], next_after_run_id: null,
  } }))
  await page.route(url => url.pathname === '/api/trainer/runs/'+id, route =>
    route.fulfill({ json: { project_scope: scope, run: run() } }))
  await page.route(url => url.pathname === '/api/trainer/runs/'+id+'/live', route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    return unavailable ? route.fulfill({status: 503, json:{detail:{code:'unavailable'}}}) :
      route.fulfill({json:{project_scope:scope,run:run(),live:state==='RUNNING'?sample():null}})
  })
  await page.route('**/api/trainer/runs/'+id+'/cancel', route => {
    cancelRequests++
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: revision })
    cancelled = true
    state = 'CANCEL_REQUESTED'; revision++
    return route.fulfill({json:{run:run()}})
  })
  await openTrainingHistory(page)
  await page.getByRole('button', {name:'Open live monitor',exact:true}).click()
  const panel = page.getByRole('region',{name:'Live training monitor'})
  await expect(panel.getByText('2 / 4',{exact:true})).toBeVisible()
  await expect(panel.getByText('2 / 2',{exact:true})).toBeVisible()
  await expect(panel.getByText('75.0%',{exact:true})).toBeVisible()
  await expect(panel.getByRole('img',{name:/Training losses/})).toBeVisible()
  await expect(panel.getByRole('img',{name:/Mask validation/})).toBeVisible()
  await expect(panel.getByText(/not verified scientific results/i)).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('live-monitor-desktop.png'),fullPage:true})
  await page.setViewportSize({width:390,height:844})
  await expect(panel.getByRole('img',{name:/Mask validation/})).toBeVisible()
  expect(await panel.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await panel.screenshot({path:testInfo.outputPath('live-monitor-narrow.png')})
  await page.setViewportSize({width:1280,height:800})
  await page.reload()
  await expect(panel.getByText('2 / 4',{exact:true})).toBeVisible()
  unavailable=true
  await expect(panel.getByText(/Live updates unavailable/i)).toBeVisible()
  unavailable=false
  phase='validation'; completed=2; revision++
  await expect(panel.getByText('Validating epoch',{exact:true})).toBeVisible()
  await expect(panel.getByRole('button',{name:'Open verified results'})).toHaveCount(0)
  phase='verifying'
  await expect(panel.getByText('Verifying retained outputs',{exact:true})).toBeVisible()
  await expect(panel.getByRole('button',{name:'Open verified results'})).toHaveCount(0)
  await panel.getByRole('button',{name:'Cancel run',exact:true}).click()
  await expect(panel.getByText('Cancellation requested',{exact:true})).toBeVisible()
  expect(cancelled).toBe(true)
  expect(cancelRequests).toBe(1)
  state='CANCELLED'; revision++
  await expect(panel.getByText('Cancelled',{exact:true})).toBeVisible()
  await expect(panel.getByRole('button',{name:'Cancel run',exact:true})).toHaveCount(0)
  expect(cancelRequests).toBe(1)
})

for (const scenario of ['validation','held-out evaluation','reserved operational evaluation','unavailable reservation lookup'] as const) test(`prepared tensor ${scenario} uses the exact saved source without launching training`, async ({page},testInfo)=>{
  const heldOut=scenario==='held-out evaluation'
  const reserved=scenario==='reserved operational evaluation'
  const unavailable=scenario==='unavailable reservation lookup'
  await installMockBackend(page)
  const scope='a'.repeat(64), submission='22222222222242228222222222222222'
  const name='Original weights validation'
  const intent={project_scope:scope,submission_id:submission,prepare_only:true,experiment_name:name,
    model:'yolov8n.pt',epochs:1,batch_size:2,training_seed:19,profile:'trusted-local-v1',device:'cpu',
    workload:'smoke',snapshot_id:'b'.repeat(64),tensor_parent:{version_id:'c'.repeat(64),sha256:'d'.repeat(64),trust_acknowledged:true},
    split:{kind:'explicit',policy_version:1,train_member_ids:['1'.repeat(64)],validation_member_ids:['2'.repeat(64)]}}
  const receipt={scope_id:scope,submission_id:submission,kind:'training',prepare_only:true,experiment_name:name,
    status:'preparation_ready',run_id:null,revision:3,run_revision:null,retry_of:null,error:null,
    created_at:'2026-12-02T09:00:00Z',updated_at:'2026-12-02T09:00:00Z',
    preparation:{phase:'ready',publication_id:'3'.repeat(64),completed:7,total:7}}
  await page.route('**/api/trainer/current-project', r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,preparation_recovery_version:1,held_out_evaluation_version:1,partition_planner_version:1,
    models:[{resource:'yolov8n.pt',checkpoint_supported:true}],profiles:{'trusted-local-v1':['cpu']},
    devices:[{id:'cpu',label:'CPU'}],checkpoint_assets:[],limits:{}}}))
  await page.route('**/api/trainer/runs?**', r=>r.fulfill({json:{items:[],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions',r=>r.fulfill({json:{
    project_scope:scope,items:[receipt],next_after_submission_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/partitions',r=>r.fulfill({json:{project_scope:scope,items:[],roles:{}}}))
  await page.route(url=>url.pathname==='/api/trainer/storage',r=>r.fulfill({json:{project_scope:scope,items:[
    {kind:'snapshot',id:'e'.repeat(64),state:'retained',details:{composition_kind:'independent_test',member_count:3}},
    {kind:'snapshot',id:'d'.repeat(64),state:'retained',details:{composition_kind:'adaptation',member_count:4}},
  ]}}))
  const path='/api/trainer/submissions/'+submission
  await page.route(url=>url.pathname===path,r=>r.fulfill({json:receipt}))
  await page.route(url=>url.pathname===path+'/configuration',r=>r.fulfill({json:{project_scope:scope,submission_id:submission,intent}}))
  let starts=0, lakeReads=0
  const requests: Record<string,unknown>[]=[]
  const reservedSettings={image_size:160,batch_size:1,confidence_ppm:2500,iou_ppm:350000,max_detections:24,seed:27,precision:'fp32',inference_profile:'square_letterbox_v1'}
  const campaign={id:'8'.repeat(64),anchor:{id:intent.tensor_parent.version_id,sha256:intent.tensor_parent.sha256},
    revision:2,role:'target_operational',criteria:{min_images:2,min_groups:1,min_instances_per_class:1,min_ap_ppm:100000},
    settings:reservedSettings,policy:{id:'9'.repeat(64),rules:[]},partition_id:'7'.repeat(64),
    test_snapshot_id:'6'.repeat(64),preparation_id:submission}
  await page.route(url=>url.pathname==='/api/model-lake',r=>{
    lakeReads++
    expect(new URL(r.request().url()).searchParams.get('project_scope')).toBe(scope)
    expect(r.request().headers()['x-trainer-control']).toBe('f'.repeat(64))
    if(unavailable)return r.fulfill({status:503,json:{detail:{code:'unavailable'}}})
    return r.fulfill({json:{scope,revision:2,active:null,baseline:null,policy:null,assessment:null,versions:[],intake:[],
      operational_campaigns:reserved?[campaign]:[],runtime:{version_id:null,preview:false,loading:false,error:null},
      capacity:{artifact_bytes:0,limit_bytes:100000,max_versions:128,registry_bytes:0,registry_bytes_remaining:4096,
        max_revisions:512,revisions_remaining:512,max_evaluations_per_version:8}}})
  })
  await page.route(url=>url.pathname===path+'/launch-prepared',r=>{starts++;return r.abort()})
  await page.route(url=>url.pathname==='/api/trainer/evaluations',r=>{
    const body=r.request().postDataJSON()
    requests.push(body)
    return r.fulfill({status:202,json:{scope_id:scope,submission_id:body.submission_id,kind:'evaluation',
      evaluation_intake_id:intent.tensor_parent.version_id,evaluation_dataset:(heldOut||reserved)?'independent_test':'training_validation',status:'preparing'}})
  })
  await openTrainingHistory(page)
  await page.getByRole('link',{name,exact:true}).click()
  const evaluate=page.getByRole('button',{name:'Evaluate original weights'})
  if(reserved)await expect(page.getByText('Reserved operational target: '+campaign.test_snapshot_id.slice(0,12))).toBeVisible()
  if(heldOut){
    await page.getByLabel('Original weights evaluation dataset').selectOption('independent_test')
    await expect(evaluate).toBeDisabled()
    await page.getByLabel('Reuse frozen snapshot ID').fill('bad')
    await expect(evaluate).toBeDisabled()
    const picker = page.getByLabel(/composition test snapshot/i)
    await expect(picker.locator('option', { hasText: /eeeeeeeeeeee.*3 images/ })).toHaveCount(1)
    await expect(picker.locator('option', { hasText: /dddddddddddd/ })).toHaveCount(0)
    await picker.selectOption('e'.repeat(64))
    await expect(page.getByLabel('Reuse frozen snapshot ID')).toHaveValue('e'.repeat(64))
  }
  await expect(evaluate).toBeEnabled()
  await evaluate.scrollIntoViewIfNeeded()
  await page.screenshot({path:testInfo.outputPath('tensor-validation.png')})
  await evaluate.click()
  if(unavailable){
    await expect(page.getByText('Evaluation could not be confirmed. Check Training runs for the saved request before retrying.')).toBeVisible()
    expect(requests).toHaveLength(0)
    expect(starts).toBe(0)
    expect(lakeReads).toBeGreaterThan(0)
    return
  }
  await expect.poll(()=>requests.length).toBe(1)
  expect(lakeReads).toBeGreaterThan(0)
  expect(requests[0].preparation).toEqual(intent)
  expect(requests[0].dataset).toBe((heldOut||reserved)?'independent_test':'training_validation')
  if(reserved){
    expect(requests[0].snapshot_id).toBe(campaign.test_snapshot_id)
    expect(requests[0].settings).toEqual(reservedSettings)
  }else if(heldOut)expect(requests[0].snapshot_id).toBe('e'.repeat(64))
  else expect(requests[0]).not.toHaveProperty('snapshot_id')
  if(!reserved)expect(requests[0].settings).toEqual({image_size:96,batch_size:2,confidence_ppm:1000,iou_ppm:450000,max_detections:32,seed:19,precision:'fp32'})
  expect(requests[0]).not.toHaveProperty('source_run_id')
  expect(requests[0]).not.toHaveProperty('checkpoint_role')
  await expect(page).toHaveURL(/view=runs/)
  expect(starts).toBe(0)
})

test('reopened Step 5 monitor waits for the durable successful run before offering results', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64), id = '11111111111141118111111111111111'
  const submission = '22222222222242228222222222222222'
  const name = 'Live monitoring experiment'
  let terminal = false
  const run = () => ({
    run_id: id, submission_id: submission, execution_kind: 'ultralytics_train_v1',
    state: terminal ? 'SUCCEEDED' : 'RUNNING', revision: terminal ? 8 : 6,
    created_at: '2026-12-02T09:00:00Z', progress: { completed: 2, total: 2 },
    result: terminal ? { kind: 'ultralytics_train_v1', output_sha256: 'b'.repeat(64) } : null,
    error: null,
  })
  const receipt = () => ({
    scope_id: scope, submission_id: submission, kind: 'training', prepare_only: true,
    experiment_name: name, status: terminal ? 'finished' : 'running', run_id: id,
    revision: terminal ? 5 : 4, run_revision: run().revision, retry_of: null, error: null,
    created_at: '2026-12-02T09:00:00Z', updated_at: '2026-12-02T09:00:00Z',
  })
  await page.route('**/api/trainer/current-project', route => route.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities', route=>route.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,preparation_recovery_version:1,
    models:[{resource:'yolov8n.pt',checkpoint_supported:true}],profiles:{'trusted-local-v1':['cpu']},
    devices:[{id:'cpu',label:'CPU'}],checkpoint_assets:[],limits:{},
  }}))
  await page.route('**/api/trainer/runs?**', route=>route.fulfill({json:{items:[run()],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions', route=>route.fulfill({json:{
    project_scope:scope,items:[receipt()],next_after_submission_id:null,
  }}))
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+submission, route=>route.fulfill({json:receipt()}))
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+submission+'/configuration', route=>route.fulfill({json:{
    project_scope:scope,submission_id:submission,intent:{project_scope:scope,submission_id:submission,
      prepare_only:true,experiment_name:name,model:'yolov8n.pt',epochs:2,batch_size:2,training_seed:7,
      profile:'trusted-local-v1',device:'cpu',workload:'local_research',snapshot_id:'b'.repeat(64),
      checkpoint_reference:'managed:'+'c'.repeat(32)+'.pt',
      split:{train_member_ids:['1'.repeat(64)],validation_member_ids:['2'.repeat(64)]}},
  }}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id, route=>route.fulfill({json:{project_scope:scope,run:run()}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id+'/live', route=>route.fulfill({json:{
    project_scope:scope,run:run(),live:terminal?null:{
      latest:{phase:'verifying',epoch:2,batch:0,batches:0,elapsed_ms:15000,metrics:{}},
      epochs:[{epoch:2,elapsed_ms:14000,metrics:{box_loss:450000,box_map50:760000}}],
      activity:[],age_ms:0,
    },
  }}))
  await openTrainingHistory(page)
  await page.getByRole('link',{name,exact:true}).click()
  const rail=page.getByRole('navigation',{name:'Training stages'})
  const monitor=page.getByRole('region',{name:'Live training monitor'})
  await expect(rail.getByText(/Viewing step 5 of 5/)).toBeVisible()
  await expect(monitor.getByText('Verifying retained outputs',{exact:true})).toBeVisible()
  await expect(page.getByRole('region',{name:'Prepared experiment'})).not.toBeVisible()
  await expect(page.getByRole('region',{name:'Preparation status'})).not.toBeVisible()
  await expect(page.getByRole('button',{name:'Open verified results',exact:true})).toHaveCount(0)
  await page.reload()
  await expect(rail.getByText(/Viewing step 5 of 5/)).toBeVisible()
  await expect(monitor.getByText('Verifying retained outputs',{exact:true})).toBeVisible()
  await expect(page.getByRole('region',{name:'Prepared experiment'})).not.toBeVisible()
  await expect(page.getByRole('region',{name:'Preparation status'})).not.toBeVisible()
  terminal=true
  await expect(monitor.getByText('Completed',{exact:true})).toBeVisible()
  await expect(page.getByRole('button',{name:'Open verified results',exact:true})).toBeVisible()
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id+'/results',route=>route.fulfill({json:{
    kind:'training',project_scope:scope,run_id:id,elapsed_seconds:15,output_sha256:'b'.repeat(64),verification:'verified',
    artifacts:[],epochs:[{epoch:1},{epoch:2}],final:{epoch:2},best:null,checkpoints:{best:null,last:null},
    provenance:{plan_id:'c'.repeat(64),snapshot_id:'b'.repeat(64),split_plan:{train_member_ids:['train'],validation_member_ids:['val']},
      model_identity:{model_family:'yolov8',model_scale:'n',architecture_head:'detect'},
      training_config:{epochs:2,batch_size:2,training_seed:7},device:'cpu'},
  }}))
  await page.getByRole('button',{name:'Open verified results',exact:true}).click()
  await expect(page).toHaveURL(/view=results/)
  await expect(page.getByRole('heading',{name,exact:true})).toBeVisible()
})


test('dedicated results fail closed on mismatched identity and preserve historical and reclaimed evidence', async ({page})=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), id='11111111111141118111111111111111', digest='b'.repeat(64)
  let mode:'running'|'foreign'|'wrong-output'|'historical'|'reclaimed'='running'
  let reads=0
  const provenance={plan_id:digest,snapshot_id:digest,split_plan:{train_member_ids:['train'],validation_member_ids:['val']},
    model_identity:{model_family:'yolov8',model_scale:'n',architecture_head:'detect'},
    training_config:{epochs:2,batch_size:2,training_seed:7},execution_profile:'trusted-local-v1',device:'cpu'}
  await page.route('**/api/trainer/current-project',route=>route.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id,route=>route.fulfill({json:{project_scope:scope,run:{
    run_id:id,execution_kind:'ultralytics_train_v1',state:mode==='running'?'RUNNING':'SUCCEEDED',
    revision:8,created_at:'2026-12-03T08:00:00Z',progress:{completed:2,total:2},
    result:mode==='running'?null:{kind:'ultralytics_train_v1',output_sha256:digest},error:null,
  }}}))
  await page.route(url=>url.pathname==='/api/trainer/runs/'+id+'/results',route=>{
    reads++
    const base={run_id:id,project_scope:mode==='foreign'?'c'.repeat(64):scope,elapsed_seconds:30,
      output_sha256:mode==='wrong-output'?'d'.repeat(64):digest,verification:'verified',provenance}
    return route.fulfill({json:mode==='reclaimed'?{...base,kind:'training',workspace_state:'reclaimed',
      artifacts:[{role:'best',bytes:1024,sha256:digest,availability:'reclaimed'}],
      final:{epoch:2},best:{epoch:1},epochs:[{epoch:1},{epoch:2}],
      checkpoints:{best:{role:'best',epoch:1,bytes:1024,sha256:digest,availability:'reclaimed'},last:null}}:
      {...base,kind:'historical_training',artifacts:[{role:'checkpoint',bytes:1024,sha256:digest}]}})
  })
  await openTrainingHistory(page)
  const url='/trainer?view=results&run='+id
  await page.goto(url)
  const workspace=page.getByRole('region',{name:'Training results workspace'})
  await expect(workspace.getByRole('alert')).toContainText('successfully completed')
  expect(reads).toBe(0)
  for(const invalid of ['foreign','wrong-output'] as const){
    mode=invalid
    const previousReads=reads
    await Promise.all([
      page.waitForResponse(response=>new URL(response.url()).pathname==='/api/trainer/runs/'+id+'/results'),
      workspace.getByRole('button',{name:'Retry results'}).click(),
    ])
    await expect.poll(()=>reads).toBe(previousReads+1)
    await expect(workspace.getByRole('alert')).toContainText('does not match')
    await expect(workspace.getByRole('button',{name:'Export JSON'})).toHaveCount(0)
  }
  mode='historical'
  await workspace.getByRole('button',{name:'Retry results'}).click()
  await expect(workspace.getByText('Stored artifacts verified')).toBeVisible()
  await expect(workspace.getByText(/Historical run/)).toBeVisible()
  await workspace.getByRole('tab',{name:'Training trends'}).click()
  await expect(workspace.getByText('Detailed epoch metrics unavailable.',{exact:true})).toBeVisible()
  await workspace.getByRole('tab',{name:'Checkpoints'}).click()
  await expect(workspace.getByText(/Best\/last roles are unavailable/)).toBeVisible()
  await expect(workspace.getByRole('button',{name:/Register (best|last)/})).toHaveCount(0)
  mode='reclaimed'
  await page.reload()
  await expect(workspace.getByText('Workspace copy reclaimed.',{exact:true})).toBeVisible()
  await expect(workspace.getByRole('button',{name:/Register (best|last)/})).toHaveCount(0)
  await workspace.getByRole('tab',{name:'Evaluation'}).click()
  await expect(workspace.getByText(/Registered models can be evaluated from Model Lake/)).toBeVisible()
  await expect(workspace.getByRole('button',{name:/Start (test|validation) evaluation/})).toHaveCount(0)
})

test('experiment history groups reciprocal runs and linked attempts and archives only reviewed eligible attempts',async({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), stamp='2026-12-03T08:00:00Z'
  await page.route(url=>url.pathname==='/api/annotations/review-index',r=>r.fulfill({json:{images:[],total_images:1,unresolved_images:0}}))
  await page.route(url=>url.pathname==='/api/annotations/class-counts',r=>r.fulfill({json:{counts:[],total:0}}))
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{
    scope,revision:0,active:null,baseline:null,policy:null,assessment:null,comparison:null,versions:[],
    runtime:{version_id:null,preview:false,requested_version:'',loading:false,error:null,loaded_model:null,requested_model:null},
    capacity:{artifact_bytes:0,limit_bytes:8192,max_versions:128,registry_bytes:0,registry_bytes_remaining:4096,
      revisions_remaining:512,max_revisions:512,max_evaluations_per_version:8}}}))
  const id=(n:number)=>String(n).padStart(8,'0')+'11114111811111111111'
  const original=id(1),retry=id(2),failed=id(3),ready=id(4),active=id(5),success=id(6)
  const firstRun=id(11),childRun=id(12),liveRun=id(13),successRun=id(14)
  const run=(run_id:string,submission_id:string,state:string,revision:number,extra:object={})=>({
    run_id,submission_id,state,revision,execution_kind:'ultralytics_train_v1',created_at:stamp,
    started_at:state==='CANCELLED'?null:stamp,progress:{completed:state==='SUCCEEDED'?2:0,total:2},
    result:state==='SUCCEEDED'?{kind:'ultralytics_train_v1',output_sha256:'b'.repeat(64)}:null,error:null,...extra})
  const r1=run(firstRun,original,'CANCELLED',2),r2=run(childRun,retry,'CANCELLED',2,{retry_of:firstRun})
  const r3=run(liveRun,active,'RUNNING',5),r4=run(successRun,success,'SUCCEEDED',8,{archive_eligible:true})
  const receipt=(submission_id:string,name:string,status:string,associated_run:ReturnType<typeof run>|null,extra:object={})=>({
    scope_id:scope,submission_id,experiment_id:submission_id,experiment_name:name,model:'yolov8n.pt',epochs:2,
    kind:'training',status,created_at:stamp,updated_at:stamp,revision:associated_run?3:2,run_id:associated_run?.run_id??null,
    run_revision:associated_run?.revision??null,associated_run,prepare_only:true,retry_of:null,error:null,...extra})
  const source=receipt(original,'Road training','cancelled',r1)
  const child=receipt(retry,'Road training','cancelled',r2,{kind:'retry',experiment_id:original,retry_of:firstRun,
    created_at:'2026-12-04T08:00:00Z',updated_at:'2026-12-04T08:00:00Z'})
  const failedSetup=receipt(failed,'Failed dataset setup','failed',null,{error:'unsupported_preparation_geometry'})
  let readySetup=receipt(ready,'Prepared but not started','preparation_ready',null,{preparation:{total:14,completed:14,phase:'ready'}})
  const activeSetup=receipt(active,'Live training','running',r3), completedSetup=receipt(success,'Completed training','finished',r4)
  type Entry={kind:'submission'|'run';id:string;revision:number;run_id:string|null;run_revision:number|null}
  let entries:Entry[]=[],revision=0,archiveWrites=0,discards=0,starts=0
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{project_scope:scope,control_token:'f'.repeat(64),
    framework_available:true,profiles:{'trusted-local-v1':['cpu']},devices:[],models:[],checkpoint_assets:[]}}))
  await page.route('**/api/trainer/runs?**',r=>{
    expect(new URL(r.request().url()).searchParams.get('order')).toBe('recent')
    return r.fulfill({json:{project_scope:scope,items:[r4,r3,r2,r1],next_after_run_id:null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/submissions',r=>{
    expect(new URL(r.request().url()).searchParams.get('history')).toBe('true')
    const after=new URL(r.request().url()).searchParams.get('after_submission_id')
    return r.fulfill({json:{project_scope:scope,items:after===retry?[source]:[completedSetup,activeSetup,readySetup,failedSetup,child],
      next_after_submission_id:after===retry?null:retry}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-archive',r=>{
    if(r.request().method()==='POST'){
      archiveWrites++
      const body=r.request().postDataJSON()
      expect(body.project_scope).toBe(scope)
      expect(body.expected_revision).toBe(revision)
      const selected:Entry[]=body.entries
      expect(selected.every(row=>![active,success].includes(row.id))).toBe(true)
      if(body.operation==='archive')entries=[...entries,...selected]
      else entries=entries.filter(row=>!selected.some(item=>item.kind===row.kind&&item.id===row.id))
      revision++
    }
    return r.fulfill({json:{project_scope:scope,entries,revision}})
  })
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+ready+'/discard',r=>{
    discards++
    expect(r.request().postDataJSON()).toEqual({project_scope:scope,expected_revision:2,expected_updated_at:stamp,expected_status:'preparation_ready'})
    readySetup={...readySetup,status:'cancelled',revision:3}
    return r.fulfill({json:readySetup})
  })
  await page.route(url=>url.pathname.endsWith('/launch-prepared'),r=>{starts++;return r.fulfill({status:409,json:{}})})
  await openTrainingHistory(page)
  const history=page.getByRole('region',{name:'Trainer history'})
  await expect(history.getByRole('heading',{name:'Training & evaluation history'})).toBeVisible()
  await expect(history.getByRole('row',{name:'Road training',exact:true})).toHaveCount(1)
  await history.getByRole('button',{name:'Load more history'}).click()
  const road=history.getByRole('row',{name:'Road training',exact:true})
  await expect(road.getByRole('button',{name:'Show 1 previous attempt'})).toBeVisible()
  await road.getByRole('button',{name:'Show 1 previous attempt'}).click()
  await expect(history.getByRole('row',{name:'Road training · previous attempt'})).toHaveCount(1)
  await expect(history.getByRole('row',{name:'Completed training',exact:true}).getByRole('checkbox')).toBeEnabled()
  await expect(history.getByRole('row',{name:'Live training',exact:true}).getByRole('checkbox')).toBeDisabled()
  await history.getByRole('row',{name:'Failed dataset setup',exact:true}).getByRole('checkbox').check()
  await history.getByRole('row',{name:'Prepared but not started',exact:true}).getByRole('checkbox').check()
  await history.getByRole('row',{name:'Road training · previous attempt'}).getByRole('checkbox').check()
  await history.getByRole('button',{name:'Archive selected (3)',exact:true}).click()
  const confirm=history.getByRole('region',{name:'Confirm history cleanup'})
  await page.evaluate(({scope,ready,source})=>localStorage.setItem('ctl:trainer:guided:'+scope,JSON.stringify({name:'Prepared but not started',savedId:ready,editingFrom:source})),{scope,ready,source})
  await expect(confirm).toContainText('1 unstarted setup')
  await expect(confirm).toContainText('No files will be deleted')
  expect(archiveWrites).toBe(0);expect(discards).toBe(0)
  await confirm.getByRole('button',{name:'Confirm archive'}).click()
  await expect(history.getByRole('row',{name:'Failed dataset setup',exact:true})).toHaveCount(0)
  await expect(history.getByRole('row',{name:'Prepared but not started',exact:true})).toHaveCount(0)
  await expect(history.getByRole('row',{name:'Road training',exact:true})).toHaveCount(1)
  await expect(history.getByRole('row',{name:'Completed training',exact:true})).toBeVisible()
  expect(archiveWrites).toBe(1);expect(discards).toBe(1);expect(starts).toBe(0)
  expect(await page.evaluate(scope=>JSON.parse(localStorage.getItem('ctl:trainer:guided:'+scope)??'{}').savedId,scope)).toBe('')
  await page.reload()
  await expect(history.getByRole('row',{name:'Road training',exact:true})).toBeVisible()
  await expect(history.getByRole('row',{name:'Failed dataset setup',exact:true})).toHaveCount(0)
  await history.getByRole('button',{name:'Archived (3)',exact:true}).click()
  const archived=history.getByRole('row',{name:'Failed dataset setup',exact:true})
  await archived.getByRole('checkbox').check()
  await history.getByRole('button',{name:'Restore selected (1)'}).click()
  await history.getByRole('region',{name:'Confirm history cleanup'}).getByRole('button',{name:'Confirm restore'}).click()
  await expect(history.getByRole('button',{name:'Archived (2)'})).toBeVisible()
  await history.getByRole('button',{name:'Current',exact:true}).click()
  await expect(history.getByRole('row',{name:'Failed dataset setup',exact:true})).toBeVisible()
  expect(archiveWrites).toBe(2)
  await page.evaluate(scope=>localStorage.setItem('ctl:trainer:guided:'+scope,JSON.stringify({name:'Unsent trial',savedId:''})),scope)
  await history.getByRole('button',{name:'Refresh',exact:true}).click()
  await expect(history.getByText('Unsent trial',{exact:true})).toBeVisible()
  page.once('dialog',dialog=>dialog.dismiss())
  await history.getByRole('button',{name:'Delete draft',exact:true}).click()
  await expect(history.getByText('Unsent trial',{exact:true})).toBeVisible()
  page.once('dialog',dialog=>dialog.accept())
  await history.getByRole('button',{name:'Delete draft',exact:true}).click()
  await expect(history.getByText('Unsent trial',{exact:true})).toHaveCount(0)
  expect(await page.evaluate(scope=>localStorage.getItem('ctl:trainer:guided:'+scope),scope)).toBeNull()
  expect(archiveWrites).toBe(2);expect(discards).toBe(1);expect(starts).toBe(0)
  await expect(history.getByRole('row',{name:'Road training',exact:true}).getByRole('button',{name:'Check recovery',exact:true})).toHaveCount(1)
  await page.setViewportSize({width:1440,height:900})
  await history.scrollIntoViewIfNeeded()
  await history.screenshot({path:testInfo.outputPath('experiment-history-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  expect(await history.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await history.screenshot({path:testInfo.outputPath('experiment-history-narrow.png')})
})

test('a deleted saved training receipt no longer locks Start new training at Prepare',async({page})=>{
  await installMockBackend(page)
  const scope='a'.repeat(64), submission='11111111111141118111111111111111', run='22222222222242228222222222222222'
  const entry={kind:'submission',id:submission,revision:8,run_id:run,run_revision:9}
  let tombstoned=false, receiptReads=0, writes=0
  await page.route(url=>url.pathname==='/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,
    profiles:{'trusted-local-v1':['cpu']},devices:[{id:'cpu',label:'CPU'}],
    models:[{resource:'yolo11n.pt',checkpoint_supported:true}],checkpoint_assets:[],limits:{}}}))
  await page.route(url=>url.pathname==='/api/trainer/runs'||url.pathname==='/api/trainer/submissions',r=>{
    if(r.request().method()!=='GET')writes++
    return r.fulfill({json:{project_scope:scope,items:[],next_after_run_id:null,next_after_submission_id:null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-archive',r=>r.fulfill({json:{
    project_scope:scope,revision:tombstoned?2:0,entries:[],deleted:tombstoned?[entry]:[],pending_deletion:[]}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions/'+submission,r=>{
    receiptReads++
    return r.fulfill({status:409,json:{detail:{code:'run_not_found'}}})
  })
  await openTrainingHistory(page)
  await page.evaluate(({scope,submission})=>localStorage.setItem('ctl:trainer:guided:'+scope,JSON.stringify({
    name:'Deleted failed experiment',description:'Old settings',savedId:submission,editingFrom:'33333333333343338333333333333333',epochs:20,batch:4})),{scope,submission})
  // A failed receipt read alone is not authority to discard an unresolved request.
  await page.getByRole('link',{name:'Start new training'}).click()
  await expect(page.getByText('Check or resend the saved preparation request.',{exact:true})).toBeVisible()
  await expect(page.getByRole('button',{name:'Check saved request'})).toBeVisible()
  expect(await page.evaluate(scope=>JSON.parse(localStorage.getItem('ctl:trainer:guided:'+scope)!).savedId,scope)).toBe(submission)
  // Now the durable deletion record proves that this exact request cannot be resumed.
  tombstoned=true
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await page.getByRole('link',{name:'Start new training'}).click()
  await expect(page.getByRole('heading',{name:'Name your model',exact:true})).toBeVisible()
  await expect(page.getByLabel('Experiment name')).toHaveValue('')
  await expect(page.getByLabel('Description')).toHaveValue('')
  await expect(page.getByRole('button',{name:'Check saved request'})).toHaveCount(0)
  await expect(page.getByRole('button',{name:'Start training',exact:true})).toHaveCount(0)
  await expect.poll(()=>page.evaluate(scope=>{
    const draft=JSON.parse(localStorage.getItem('ctl:trainer:guided:'+scope)!)
    return [draft.savedId,draft.editingFrom,draft.name,draft.description]
  },scope)).toEqual(['','','',''])
  await page.reload()
  await expect(page.getByRole('heading',{name:'Name your model',exact:true})).toBeVisible()
  await expect(page.getByLabel('Experiment name')).toHaveValue('')
  expect(receiptReads).toBe(2)
  expect(writes).toBe(0)
})

test('completed attempt deletion previews blockers, requires confirmation, and survives reload',async({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64),runId='11111111111141118111111111111111'
  const stamp='2026-12-03T08:00:00Z'
  const entry={kind:'run',id:runId,revision:8,run_id:null,run_revision:null}
  const run={run_id:runId,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,archive_eligible:true,
    created_at:stamp,progress:{completed:2,total:2},result:{kind:'ultralytics_train_v1',output_sha256:'b'.repeat(64)},error:null}
  let revision=0,deleted=false,blocked=true,previews=0,confirmations=0,archived=false
  const snapshot=()=>({project_scope:scope,revision,entries:archived?[entry]:[],deleted:deleted?[entry]:[],pending_deletion:[]})
  await page.route('**/api/trainer/current-project',r=>r.fulfill({json:{project_scope:scope}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>r.fulfill({json:{
    project_scope:scope,control_token:'f'.repeat(64),framework_available:true,profiles:{},devices:[],models:[],checkpoint_assets:[]}}))
  await page.route('**/api/trainer/runs?**',r=>r.fulfill({json:{project_scope:scope,items:deleted?[]:[run],next_after_run_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/submissions',r=>r.fulfill({json:{project_scope:scope,items:[],next_after_submission_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/history-archive',r=>{
    if(r.request().method()==='POST'){
      const body=r.request().postDataJSON();expect(body.entries).toEqual([entry]);expect(body.expected_revision).toBe(revision)
      archived=body.operation==='archive';revision++
    }
    return r.fulfill({json:snapshot()})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-deletion/preview',r=>{
    previews++
    expect(r.request().postDataJSON()).toEqual({project_scope:scope,expected_revision:revision,entries:[entry]})
    return r.fulfill({json:{project_scope:scope,expected_revision:revision,entries:[entry],
      blockers:blocked?[{code:'registered_checkpoint',id:'c'.repeat(64)}]:[],preview_token:blocked?null:'d'.repeat(64),
      reclaimable_bytes:blocked?0:2048,resources:blocked?[]:[{run_id:runId,files:4,checkpoint_files:2,logical_bytes:2048}]}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-deletion/confirm',r=>{
    confirmations++
    expect(r.request().postDataJSON()).toEqual({project_scope:scope,expected_revision:revision,entries:[entry],preview_token:'d'.repeat(64)})
    deleted=true;archived=false;revision+=2
    return r.fulfill({json:{archive:snapshot(),reclaimed_bytes:2048}})
  })
  await openTrainingHistory(page)
  const history=page.getByRole('region',{name:'Trainer history'})
  const row=history.getByRole('row',{name:/Ultralytics training/})
  await expect(row.getByRole('checkbox')).toBeEnabled()
  await row.getByRole('checkbox').check()
  await history.getByRole('button',{name:'Archive selected (1)'}).click()
  await history.getByRole('region',{name:'Confirm history cleanup'}).getByRole('button',{name:'Confirm archive'}).click()
  await expect(row).toHaveCount(0)
  const archiveToast=page.getByLabel('Notifications').locator('.toast-success').filter({hasText:'1 attempt archived.'})
  await expect(archiveToast).toBeVisible()
  await expect(history.getByText('1 attempt archived.',{exact:true})).toHaveCount(0)
  await archiveToast.getByRole('button',{name:'Dismiss'}).click()
  await expect(archiveToast).toHaveCount(0)
  await history.getByRole('button',{name:'Archived (1)'}).click()
  await row.getByRole('checkbox').check()
  await history.getByRole('button',{name:'Delete selected (1)'}).click()
  const deletion=history.getByRole('region',{name:'Confirm permanent deletion'})
  await expect(deletion).toContainText('Registered checkpoint')
  await expect(deletion.getByRole('button',{name:'Permanently delete'})).toBeDisabled()
  await deletion.getByRole('button',{name:'Cancel'}).click()
  expect(confirmations).toBe(0)
  blocked=false
  await history.getByRole('button',{name:'Delete selected (1)'}).click()
  await expect(deletion).toContainText('2.0 KiB')
  await expect(deletion).toContainText('2 checkpoint files')
  await history.screenshot({path:testInfo.outputPath('deletion-preview-desktop.png')})
  expect(confirmations).toBe(0)
  await deletion.getByRole('button',{name:'Permanently delete'}).click()
  await expect(row).toHaveCount(0)
  await expect(history.getByRole('button',{name:'Archived (0)'})).toBeVisible()
  expect(previews).toBe(2);expect(confirmations).toBe(1)
  const deletionToast=page.getByLabel('Notifications').locator('.toast-success').filter({hasText:'1 attempt permanently deleted.'})
  await expect(deletionToast).toBeVisible()
  await expect(history.getByText(/1 attempt permanently deleted/)).toHaveCount(0)
  await expect(deletionToast).toHaveCount(0,{timeout:10000})
  await history.getByRole('button',{name:'Current',exact:true}).click()
  await expect(row).toHaveCount(0)
  await page.reload()
  await expect(history.getByText('No current experiments to display.')).toBeVisible()
  const toolbar=history.getByRole('group',{name:'History toolbar'})
  await page.setViewportSize({width:1440,height:900})
  const layout=await toolbar.evaluate(node=>{
    const status=node.querySelector('select')!.getBoundingClientRect()
    const search=node.querySelector('input[type=search]')!.getBoundingClientRect()
    const views=node.querySelector('[aria-label="History view"]')!.getBoundingClientRect()
    const deleteButton=[...node.querySelectorAll('button')].find(button=>button.textContent?.startsWith('Delete selected'))!.getBoundingClientRect()
    return {status:status.x,search:search.x,views:views.x,delete:deleteButton.x}
  })
  expect(layout.delete).toBeLessThan(layout.views)
  expect(layout.views).toBeLessThan(layout.search)
  expect(layout.search).toBeLessThan(layout.status)
  await history.screenshot({path:testInfo.outputPath('compact-history-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  expect(await history.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await history.screenshot({path:testInfo.outputPath('compact-history-narrow.png')})
})



test('clear artifacts previews individual and bulk cleanup without deleting experiments',async({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64),ids=['11111111111141118111111111111111','22222222222242228222222222222222']
  const stamp='2026-12-03T08:00:00Z'
  const runs=ids.map(run_id=>({run_id,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,archive_eligible:true,
    created_at:stamp,progress:{completed:2,total:2},result:{kind:'ultralytics_train_v1',output_sha256:'b'.repeat(64)},error:null}))
  const entries=ids.map(id=>({kind:'run',id,revision:8,run_id:null,run_revision:null}))
  const cleared=new Set<string>()
  let confirmations=0,previews=0
  await page.route(url=>url.pathname==='/api/trainer/context',r=>r.fulfill({json:{
    project_scope:scope,control_token:'1'.repeat(64),history_version:1,artifact_cleanup_version:1}}))
  await page.route(url=>url.pathname==='/api/trainer/history',r=>r.fulfill({json:{
    project_scope:scope,runs,submissions:[],archive:{project_scope:scope,revision:0,entries:[],deleted:[],pending_deletion:[]},
    next_after_run_id:null,next_after_submission_id:null}}))
  await page.route(url=>url.pathname==='/api/trainer/artifact-cleanup/preview',r=>{
    previews++
    const body=r.request().postDataJSON()
    expect(body.project_scope).toBe(scope);expect(body.expected_revision).toBe(0)
    expect(body.entries.every((entry:typeof entries[number])=>entries.some(item=>JSON.stringify(item)===JSON.stringify(entry)))).toBeTruthy()
    const resources=body.entries.map((entry:typeof entries[number])=>({run_id:entry.id,files:cleared.has(entry.id)?0:3,
      logical_bytes:cleared.has(entry.id)?0:1024,state:cleared.has(entry.id)?'cleared':'retained'}))
    const reclaimable_bytes=resources.reduce((sum:number,row:{logical_bytes:number})=>sum+row.logical_bytes,0)
    return r.fulfill({json:{...body,blockers:[],resources,reclaimable_bytes,preview_token:reclaimable_bytes?'d'.repeat(64):null}})
  })
  await page.route(url=>url.pathname==='/api/trainer/artifact-cleanup/confirm',r=>{
    confirmations++
    const body=r.request().postDataJSON()
    expect(body.preview_token).toBe('d'.repeat(64))
    const run_ids=body.entries.map((entry:typeof entries[number])=>entry.id).filter((id:string)=>!cleared.has(id))
    run_ids.forEach((id:string)=>cleared.add(id))
    return r.fulfill({json:{project_scope:scope,entries:body.entries,run_ids,reclaimed_bytes:run_ids.length*1024}})
  })
  await openTrainingHistory(page)
  const history=page.getByRole('region',{name:'Trainer history'})
  const rows=history.getByRole('row',{name:/Ultralytics training/})
  const review=history.getByRole('region',{name:'Confirm artifact cleanup'})
  await expect(rows).toHaveCount(2)
  await rows.first().getByRole('button',{name:'Clear artifacts',exact:true}).click()
  await expect(review).toContainText('1.0 KiB')
  await expect(review).toContainText('best and last weights')
  await review.getByRole('button',{name:'Cancel',exact:true}).click()
  expect(confirmations).toBe(0)
  for(const row of await rows.all())await row.getByRole('checkbox').check()
  await history.getByRole('button',{name:'Clear artifacts (2)',exact:true}).click()
  await expect(review).toContainText('2.0 KiB')
  expect(confirmations).toBe(0)
  await page.setViewportSize({width:1440,height:900})
  await history.screenshot({path:testInfo.outputPath('artifact-cleanup-preview.png')})
  await review.getByRole('button',{name:'Clear artifacts',exact:true}).click()
  const cleanupToast=page.getByLabel('Notifications').locator('.toast-success').filter({hasText:'Artifacts cleared from 2 run'})
  await expect(cleanupToast).toBeVisible()
  await expect(history.getByText(/Artifacts cleared from 2 run/)).toHaveCount(0)
  await cleanupToast.getByRole('button',{name:'Dismiss'}).click()
  await expect(cleanupToast).toHaveCount(0)
  expect(confirmations).toBe(1)
  await expect(rows).toHaveCount(2)
  for(const row of await rows.all())await expect(row.getByRole('button',{name:'View verified results'})).toBeVisible()
  await page.reload()
  await expect(rows).toHaveCount(2)
  await rows.first().getByRole('button',{name:'Clear artifacts',exact:true}).click()
  await expect(review).toContainText('No redundant artifacts remain.')
  await expect(review.getByRole('button',{name:'Clear artifacts',exact:true})).toBeDisabled()
  expect(previews).toBe(3)
  expect(confirmations).toBe(1)
})

test('fast Trainer reads retain warm navigation and fence recorded results and deletion',async({page},testInfo)=>{
  await installMockBackend(page)
  const scope='a'.repeat(64),runId='11111111111141118111111111111111',digest='b'.repeat(64)
  const stamp='2026-12-03T08:00:00Z'
  const run={run_id:runId,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,archive_eligible:true,
    created_at:stamp,progress:{completed:2,total:2},result:{kind:'ultralytics_train_v1',output_sha256:digest},error:null}
  const entry={kind:'run',id:runId,revision:8,run_id:null,run_revision:null}
  const model={model_family:'yolov8',model_scale:'n',architecture_head:'detect'}
  const best={role:'best',epoch:1,bytes:1024,sha256:'c'.repeat(64),validation:{box:{map50_95:.25,map50:.4,recall:.5},mask:null}}
  const last={...best,role:'last',epoch:2,sha256:'d'.repeat(64)}
  const metrics=[{epoch:1,time:7,'metrics/mAP50-95(B)':.25},{epoch:2,time:12,'metrics/mAP50-95(B)':.2}]
  const libraryRow={run_id:runId,experiment_name:'Fast demo',model,task:'object_detection',finished_at:stamp,
    completed_epochs:2,total_epochs:2,result_kind:'training',verification:'recorded',checkpoints:[best,last]}
  const result={kind:'training',project_scope:scope,run_id:runId,elapsed_seconds:12,output_sha256:digest,
    artifacts:[best,last],final:metrics[1],best:metrics[0],epochs:metrics,checkpoints:{best,last},
    provenance:{plan_id:'e'.repeat(64),snapshot_id:'9'.repeat(64),split_plan:{train_member_ids:['train'],validation_member_ids:['val']},
      model_identity:model,training_config:{epochs:2,batch_size:1,training_seed:1},execution_profile:'trusted-local-v1',device:'cpu'}}
  let token='f'.repeat(64),deleted=false,revision=0,indexed=false,backfills=0,compute=0,legacy=0
  let historyGate:Promise<void>|null=null,libraryGate:Promise<void>|null=null,summaryGate:Promise<void>|null=null,fullGate:Promise<void>|null=null
  const deferred=()=>{let release!:()=>void;const promise=new Promise<void>(resolve=>{release=resolve});return {promise,release}}
  const archive=()=>({project_scope:scope,revision,entries:[],deleted:deleted?[entry]:[],pending_deletion:[]})
  await page.route(url=>url.pathname==='/api/trainer/context',r=>r.fulfill({json:{project_scope:scope,control_token:token,history_version:1}}))
  await page.route(url=>url.pathname==='/api/trainer/capabilities',r=>{compute++;return r.fulfill({status:503,json:{detail:{code:'compute_unavailable'}}})})
  await page.route(url=>['/api/trainer/runs','/api/trainer/submissions','/api/trainer/current-project'].includes(url.pathname),r=>{
    legacy++;return r.fulfill({status:503,json:{detail:{code:'legacy_read_unexpected'}}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history',async r=>{
    if(historyGate)await historyGate
    expect(r.request().headers()['x-trainer-control']).toBe(token)
    return r.fulfill({json:{project_scope:scope,runs:deleted?[]:[run],submissions:[],archive:archive(),
      next_after_run_id:null,next_after_submission_id:null}})
  })
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{
    scope,revision:0,active:null,baseline:null,policy:null,assessment:null,versions:[],
    runtime:{version_id:null,preview:false,loading:false,error:null},
    capacity:{artifact_bytes:0,limit_bytes:100000,max_versions:128,registry_bytes:0,registry_bytes_remaining:4096,
      max_revisions:512,revisions_remaining:512,max_evaluations_per_version:8}}}))
  await page.route(url=>url.pathname==='/api/trainer/model-library',async r=>{
    if(libraryGate)await libraryGate
    const params=new URL(r.request().url()).searchParams
    expect(params.get('summary')).toBe('true')
    if(params.get('backfill')==='true'){indexed=true;backfills++}
    return r.fulfill({json:{project_scope:scope,items:deleted?[]:[indexed?libraryRow:{...libraryRow,result_kind:'pending',checkpoints:[]}],
      test_results:[],unavailable_tests:[],next_after_run_id:null,pending_summaries:!deleted&&!indexed?1:0}})
  })
  await page.route(url=>url.pathname==='/api/trainer/runs/'+runId+'/result-view',async r=>{
    const full=new URL(r.request().url()).searchParams.get('full')==='true'
    const gate=full?fullGate:summaryGate
    if(gate)await gate
    if(deleted)return r.fulfill({status:404,json:{detail:{code:'run_not_found'}}})
    const verification=full?'verified':'recorded'
    return r.fulfill({json:{project_scope:scope,run,result:{...result,verification},verification,
      metadata:{experiment_name:'Fast demo',experiment_description:'Synthetic retained result'}}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history-deletion/preview',r=>r.fulfill({json:{
    project_scope:scope,expected_revision:revision,entries:[entry],blockers:[],preview_token:'1'.repeat(64),
    reclaimable_bytes:2048,resources:[{run_id:runId,files:4,checkpoint_files:2,logical_bytes:2048}]}}))
  await page.route(url=>url.pathname==='/api/trainer/history-deletion/confirm',r=>{
    expect(r.request().postDataJSON().entries).toEqual([entry]);deleted=true;revision+=2
    return r.fulfill({json:{archive:archive(),reclaimed_bytes:2048}})
  })
  await openTrainingHistory(page)
  const history=page.getByRole('region',{name:'Trainer history'})
  const row=history.getByRole('row',{name:/Ultralytics training/})
  await expect(row.getByRole('checkbox')).toBeEnabled()
  await history.getByRole('searchbox',{name:'Search history'}).fill(runId.slice(0,12))
  await page.getByRole('link',{name:'Models',exact:true}).click()
  const library=page.getByRole('region',{name:'Trainer library'})
  const card=library.getByRole('article',{name:'Fast demo'})
  await expect(card).toContainText('Recorded output')
  await library.getByRole('textbox',{name:'Search loaded models'}).fill('Fast demo')
  await card.getByRole('button',{name:'Last checkpoint',exact:true}).click()
  const delayedHistory=deferred();historyGate=delayedHistory.promise
  try{
    const started=Date.now()
    await page.getByRole('link',{name:'Training runs',exact:true}).click()
    await expect(row).toBeVisible({timeout:2000})
    console.log('Warm history visible with server response withheld: '+(Date.now()-started)+' ms')
    await expect(history.getByRole('searchbox',{name:'Search history'})).toHaveValue(runId.slice(0,12))
    await expect(row.getByRole('checkbox')).toBeDisabled()
  }finally{historyGate=null;delayedHistory.release()}
  await expect(row.getByRole('checkbox')).toBeEnabled()
  const delayedFull=deferred();fullGate=delayedFull.promise
  try{
    await row.getByRole('button',{name:'View verified results'}).click()
    await expect(page.getByText('Recorded results · verifying retained artifacts…',{exact:true})).toBeVisible()
    await page.getByRole('tab',{name:'Configuration',exact:true}).click()
    await expect(page.getByRole('button',{name:'Export JSON'})).toBeDisabled()
  }finally{fullGate=null;delayedFull.release()}
  await expect(page.getByText('Stored artifacts verified',{exact:true})).toBeVisible()
  await expect(page.getByRole('button',{name:'Export JSON'})).toBeEnabled()
  const delayedLibrary=deferred();libraryGate=delayedLibrary.promise
  try{
    const started=Date.now()
    await page.getByRole('link',{name:'Models',exact:true}).click()
    await expect(card).toBeVisible({timeout:2000})
    console.log('Warm library visible with server response withheld: '+(Date.now()-started)+' ms')
    await expect(library.getByRole('textbox',{name:'Search loaded models'})).toHaveValue('Fast demo')
    await expect(card.getByRole('button',{name:'Last checkpoint',exact:true})).toHaveAttribute('aria-pressed','true')
    await page.screenshot({path:testInfo.outputPath('trainer-warm-library.png'),fullPage:true})
  }finally{libraryGate=null;delayedLibrary.release()}
  const delayedSummary=deferred();summaryGate=delayedSummary.promise
  try{
    const started=Date.now()
    await card.getByRole('link',{name:'View results',exact:true}).click()
    await expect(page.getByText('Recorded results · verifying retained artifacts…',{exact:true})).toBeVisible({timeout:2000})
    console.log('Warm results visible with server response withheld: '+(Date.now()-started)+' ms')
    await expect(page.getByRole('button',{name:'Export JSON'})).toBeDisabled()
  }finally{summaryGate=null;delayedSummary.release()}
  await expect(page.getByText('Stored artifacts verified',{exact:true})).toBeVisible()
  // A backend restart changes the control token; no old card may be rendered.
  const delayedRestart=deferred();libraryGate=delayedRestart.promise;token='2'.repeat(64)
  try{
    await page.getByRole('link',{name:'Models',exact:true}).click()
    await expect(library).toBeVisible()
    await expect(card).toHaveCount(0)
  }finally{libraryGate=null;delayedRestart.release()}
  await expect(card).toBeVisible()
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  await expect(row.getByRole('checkbox')).toBeEnabled()
  await row.getByRole('checkbox').check()
  await history.getByRole('button',{name:'Delete selected (1)'}).click()
  await history.getByRole('region',{name:'Confirm permanent deletion'}).getByRole('button',{name:'Permanently delete'}).click()
  await expect(row).toHaveCount(0)
  const delayedAfterDeletion=deferred();libraryGate=delayedAfterDeletion.promise
  try{
    await page.getByRole('link',{name:'Models',exact:true}).click()
    await expect(library).toBeVisible()
    await expect(card).toHaveCount(0)
  }finally{libraryGate=null;delayedAfterDeletion.release()}
  await expect(library.getByText(/No completed training models yet/)).toBeVisible()
  expect(backfills).toBeGreaterThan(0);expect(compute).toBe(0);expect(legacy).toBe(0)
})

test('Trainer display cache deduplicates reads and rejects invalidated responses',async({page})=>{
  await installMockBackend(page)
  await page.goto('/setup')
  const outcome=await page.evaluate(async()=>{
    const modulePath='/src/api/trainerReadCache.ts'
    const cache=await import(/* @vite-ignore */ modulePath)
    const scope='a'.repeat(64)
    cache.bindTrainerCache('fixture-a',scope,'instance-a')
    cache.saveTrainerUi(scope,'filter','completed')
    let calls=0
    let finish!:(value:unknown)=>void
    const gate=new Promise(resolve=>{finish=resolve})
    const reader=()=>{calls++;return gate}
    const first=new AbortController(),second=new AbortController()
    const a=cache.readTrainerDisplay(scope,'shared',first.signal,reader).catch((e:Error)=>e.name)
    const b=cache.readTrainerDisplay(scope,'shared',second.signal,reader)
    first.abort();finish('fresh')
    const results=[await a,await b]
    let finishLate!:(value:unknown)=>void
    const late=new Promise(resolve=>{finishLate=resolve})
    const old=cache.readTrainerDisplay(scope,'late',new AbortController().signal,()=>late).catch((e:Error)=>e.name)
    cache.forgetTrainerCache(scope);finishLate('stale')
    const rejected=await old
    const invalidated=cache.peekTrainerDisplay(scope,'late')===undefined&&cache.peekTrainerDisplay(scope,'shared')===undefined
    const preserved=cache.peekTrainerUi('fixture-a','filter')==='completed'
    cache.saveTrainerDisplay(scope,'shared','old')
    cache.bindTrainerCache('fixture-b','b'.repeat(64),'instance-a')
    const isolated=cache.peekTrainerDisplay(scope,'shared')===undefined&&cache.peekTrainerUi('fixture-a','filter')===undefined
    return {calls,results,rejected,invalidated,preserved,isolated}
  })
  expect(outcome).toEqual({calls:1,results:['AbortError','fresh'],rejected:'AbortError',invalidated:true,preserved:true,isolated:true})
})

test('evaluation jobs nest under the exact training run and update source results and library',async({page},testInfo)=>{
  const duplicateKeys:string[]=[]
  page.on('console',message=>{if(/same key|unique.*key/i.test(message.text()))duplicateKeys.push(message.text())})
  await installMockBackend(page)
  const scope='a'.repeat(64), source='11111111111141118111111111111111', other='22222222222242228222222222222222'
  const evaluation='33333333333343338333333333333333', receiptId='44444444444444448444444444444444'
  const bestHash='b'.repeat(64), lastHash='c'.repeat(64), digest='d'.repeat(64), stamp='2026-12-03T08:00:00Z'
  const model={model_family:'yolo11',model_scale:'n',architecture_head:'detect'}
  const gpuId='GPU-12345678-1234-1234-1234-123456789abc', gpuName='CUDA · 6 GiB VRAM · RTX 3060 Laptop GPU'
  const settings={image_size:192,batch_size:1,confidence_ppm:2000,iou_ppm:700000,max_detections:300,seed:9,precision:'fp32'}
  const run={run_id:source,execution_kind:'ultralytics_train_v1',state:'SUCCEEDED',revision:8,archive_eligible:true,
    created_at:stamp,progress:{completed:10,total:10},result:{kind:'ultralytics_train_v1',output_sha256:digest},error:null}
  const sibling={...run,run_id:other}
  const best={role:'best',epoch:7,bytes:1024,sha256:bestHash,validation:{box:{map50_95:.25,map50:.4,recall:.5},mask:null}}
  const last={...best,role:'last',epoch:10,sha256:lastHash}
  const completed=(id:string)=>({run_id:id,experiment_name:'YOLO11n test',output_sha256:digest,model,task:'object_detection',
    finished_at:stamp,completed_epochs:10,total_epochs:10,result_kind:'training',verification:'recorded',checkpoints:[best,last]})
  const result={kind:'training',project_scope:scope,run_id:source,elapsed_seconds:12,output_sha256:digest,
    artifacts:[best,last],final:{epoch:10,'metrics/mAP50-95(B)':.2},best:{epoch:7,'metrics/mAP50-95(B)':.25},
    epochs:[{epoch:7},{epoch:10}],checkpoints:{best,last},provenance:{plan_id:bestHash,snapshot_id:bestHash,
      split_plan:{train_member_ids:['train'],validation_member_ids:['val']},model_identity:model,
      training_config:{epochs:10,batch_size:1,training_seed:1},execution_profile:'trusted-local-v1',device:gpuId}}
  let done=false,libraryReads=0,linkedReads=0,statusReads=0
  const evidence={evaluation_run_id:evaluation,source_run_id:source,checkpoint_role:'last',checkpoint_sha256:lastHash,
    source_output_sha256:digest,verification:'recorded',comparison_group:'e'.repeat(64),created_at:'2026-12-04T08:00:00Z',
    snapshot_id:'7'.repeat(64),population_digest:'6'.repeat(64),model,task:'object_detection',settings,device:gpuId,execution_profile:'trusted-local-v1',
    platform:'windows',images:21,labels:['crack'],validation:null,classes:[],box:{map50_95:.456,map50:.8,precision:.7,recall:.6},mask:null}
  const classRows=(ap:number)=>[
    {class_id:0,label:'crack',instances:2,box:{precision:.7,recall:.6,map50:.8,map50_95:ap},mask:null},
    {class_id:1,label:'joint',instances:0,box:null,mask:null}]
  const validation={...evidence,dataset:'training_validation',evaluation_run_id:'77777777777747778777777777777777',box:{...evidence.box,map50_95:.321}}
  const wrongHash={...evidence,evaluation_run_id:'55555555555545558555555555555555',checkpoint_sha256:bestHash,box:{...evidence.box,map50_95:.999}}
  const wrongRun={...evidence,evaluation_run_id:'66666666666646668666666666666666',source_run_id:other}
  const evalRun=()=>({...run,run_id:evaluation,submission_id:receiptId,evaluation_source_run_id:source,
    evaluation_dataset:'independent_test',evaluation_checkpoint_role:'last',state:done?'SUCCEEDED':'RUNNING',
    created_at:evidence.created_at,progress:{completed:done?21:1,total:21},result:done?run.result:null})
  await page.route(url=>url.pathname==='/api/trainer/context',r=>r.fulfill({json:{project_scope:scope,control_token:'1'.repeat(64),history_version:1,linked_evaluations_version:1,evaluation_status_version:1,compute_labels_version:1}}))
  await page.route(url=>url.pathname==='/api/trainer/compute-labels',r=>{
    expect(r.request().headers()['x-trainer-control']).toBe('1'.repeat(64))
    return r.fulfill({json:{project_scope:scope,devices:[{id:'cpu',label:'CPU'},{id:gpuId,label:gpuName}]}})
  })
  await page.route(url=>url.pathname==='/api/trainer/history',r=>r.fulfill({json:{project_scope:scope,runs:[evalRun(),sibling,run],
    submissions:[{scope_id:scope,submission_id:receiptId,kind:'evaluation',experiment_id:receiptId,
      evaluation_source_run_id:source,evaluation_dataset:'independent_test',evaluation_checkpoint_role:'last',
      status:done?'finished':'running',revision:3,run_revision:8,run_id:evaluation,associated_run:evalRun(),
      created_at:evidence.created_at,updated_at:evidence.created_at,retry_of:null,error:null}],
    archive:{project_scope:scope,revision:0,entries:[],deleted:[],pending_deletion:[]},next_after_run_id:null,next_after_submission_id:null}}))
  await page.route(url=>url.pathname==='/api/model-lake',r=>r.fulfill({json:{scope,revision:0,active:null,baseline:null,policy:null,assessment:null,versions:[],
    runtime:{version_id:null,preview:false,loading:false,error:null},capacity:{artifact_bytes:0,limit_bytes:100000,max_versions:128,
      registry_bytes:0,registry_bytes_remaining:4096,max_revisions:512,revisions_remaining:512,max_evaluations_per_version:8}}}))
  await page.route(url=>url.pathname==='/api/trainer/model-library',r=>{
    libraryReads++
    return r.fulfill({json:{project_scope:scope,items:[completed(source),completed(other)],test_results:done?[evidence,wrongHash]:[],
      validation_results:[validation],unavailable_tests:[],next_after_run_id:null,pending_summaries:0,evaluation_pending:!done}})
  })
  await page.route(url=>url.pathname==='/api/trainer/evaluation-status',r=>{
    statusReads++
    expect(r.request().headers()['x-trainer-control']).toBe('1'.repeat(64))
    return r.fulfill({json:{project_scope:scope,evaluation_pending:!done,evaluation:done?null:{
      source_run_id:source,checkpoint_role:'last',dataset:'independent_test',submission_id:receiptId}}})
  })
  await page.route(url=>url.pathname==='/api/trainer/runs/'+source+'/result-view',r=>{
    const verification=new URL(r.request().url()).searchParams.get('full')==='true'?'verified':'recorded'
    return r.fulfill({json:{project_scope:scope,run,result:{...result,verification},verification,metadata:{experiment_name:'YOLO11n test'}}})
  })
  await page.route(url=>url.pathname==='/api/trainer/test-evaluations',r=>{
    linkedReads++
    const params=new URL(r.request().url()).searchParams
    expect(params.get('source_run_id')).toBe(source)
    expect(r.request().headers()['x-trainer-control']).toBe('1'.repeat(64))
    expect(params.get('include_validation')).toBe('true')
    return r.fulfill({json:{project_scope:scope,items:done?[
      {...evidence,instance_classes:classRows(.456)},
      {...wrongHash,instance_classes:classRows(.999)},{...wrongRun,instance_classes:classRows(.888)}]:[],
      validation_items:[{...validation,instance_classes:classRows(.321)}],unavailable:[],
      next_after_run_id:null,pending_summaries:0,evaluation_pending:!done}})
  })
  await openTrainingHistory(page)
  const history=page.getByRole('region',{name:'Trainer history'})
  const parent=history.getByRole('row',{name:'Ultralytics training · '+source.slice(0,12),exact:true})
  const child=history.getByRole('row',{name:/Held-out test evaluation · Last checkpoint/})
  await expect(parent).toBeVisible()
  const disclosure=parent.getByRole('button',{name:/^(Show|Hide) 1 evaluation$/})
  const nested=history.getByRole('table',{name:'Evaluations for Ultralytics training · '+source.slice(0,12),exact:true})
  await expect(disclosure).toHaveAttribute('aria-expanded','false')
  await expect(child).toHaveCount(0)
  await expect(parent).toContainText('Succeeded')
  await page.setViewportSize({width:1440,height:900})
  const identifiers=parent.locator('summary').filter({hasText:'Identifiers'})
  const identifiersBounds=await identifiers.boundingBox(),disclosureBounds=await disclosure.boundingBox()
  expect(identifiersBounds&&disclosureBounds&&identifiersBounds.y+identifiersBounds.height<=disclosureBounds.y).toBeTruthy()
  const identifiersArrow=await identifiers.locator('svg').boundingBox(),disclosureArrow=await disclosure.locator('svg').boundingBox()
  expect(Math.abs(identifiersArrow!.x-disclosureArrow!.x)).toBeLessThanOrEqual(1)
  await history.screenshot({path:testInfo.outputPath('collapsed-evaluation-history-desktop.png')})
  // Keyboard activation must expose a genuine, inset child table.
  await disclosure.focus()
  await disclosure.press('Enter')
  await expect(disclosure).toHaveAttribute('aria-expanded','true')
  await expect(nested.getByRole('row',{name:/Held-out test evaluation · Last checkpoint/})).toContainText('Running')
  await expect(child).toContainText('1 / 21 evaluation steps')
  await expect(history.getByRole('row',{name:'Checkpoint evaluation',exact:true})).toHaveCount(0)
  await expect(parent.locator('xpath=following-sibling::tr[1]').getByRole('table',{name:/Evaluations for/})).toBeVisible()
  const outerBounds=await parent.boundingBox(),innerBounds=await nested.boundingBox()
  expect(outerBounds&&innerBounds&&innerBounds.x>=outerBounds.x+48).toBeTruthy()
  expect(outerBounds&&innerBounds&&innerBounds.x+innerBounds.width<=outerBounds.x+outerBounds.width-12).toBeTruthy()
  async function checkColumnAlignment(){
    const parentCells=parent.locator(':scope > :is(td,th)'),childCells=child.locator(':scope > :is(td,th)')
    for(const column of [2,3,4]){
      const outer=await parentCells.nth(column).boundingBox(),inner=await childCells.nth(column).boundingBox()
      expect(Math.abs(outer!.x-inner!.x),'Column '+column+' should align with its parent').toBeLessThanOrEqual(1)
    }
  }
  await checkColumnAlignment()
  await expect(history.getByText('Experiments',{exact:true}).locator('..')).toContainText('2')
  await expect(history.getByText('Evaluations',{exact:true}).locator('..')).toContainText('1')
  await parent.getByRole('button',{name:'Hide 1 evaluation'}).click()
  await expect(child).toHaveCount(0)
  await parent.getByRole('button',{name:'Show 1 evaluation'}).click()
  await expect(child).toBeVisible()
  await history.getByLabel('Filter history status').selectOption('execution')
  await expect(parent).toContainText('Source training · outside current filter')
  await expect(parent.getByRole('checkbox')).toBeDisabled()
  await expect(child).toBeVisible()
  await history.getByLabel('Filter history status').selectOption('')
  await page.getByRole('link',{name:'Models',exact:true}).click()
  const library=page.getByRole('region',{name:'Trainer library'})
  const card=library.getByRole('article',{name:'YOLO11n test',exact:true}).filter({has:page.getByRole('link',{name:'View results',exact:true}).and(page.locator('a[href="/trainer?view=results&run='+source+'"]'))})
  await expect(card).toBeVisible()
  await card.getByRole('button',{name:'Last checkpoint',exact:true}).click()
  await expect(card).not.toContainText('0.456')
  await expect(card).toContainText('0.321')
  const metrics=card.getByRole('table',{name:'Checkpoint metrics'})
  await expect(metrics.getByRole('row',{name:/^Val results/})).toContainText('0.321')
  await expect(metrics.getByRole('row',{name:/^Val results/})).not.toContainText('0.250')
  await expect(metrics.getByRole('row',{name:/^Val results/}).getByRole('cell')).toHaveText(['0.700','0.600','0.800','0.321'])
  expect(await metrics.getByRole('columnheader').allTextContents()).toEqual(['','Precisionbox','Recallbox','AP50box','APbox'])
  const validationNote=card.getByText(/Separate checkpoint validation ·/)
  const validationLink=validationNote.getByRole('link',{name:'View validation evidence',exact:true})
  await expect(validationLink).toHaveText('View')
  await expect(validationLink).toHaveAttribute('href','/trainer?view=results&run='+validation.evaluation_run_id)
  await expect(card.getByRole('link',{name:'View validation evidence',exact:true})).toHaveCount(1)
  await card.screenshot({path:testInfo.outputPath('inline-validation-model-card.png')})
  const before=libraryReads
  await expect.poll(()=>statusReads).toBeGreaterThan(0)
  expect(libraryReads).toBe(before)
  await expect(library.getByText('Updating recorded results…')).toHaveCount(0)
  await expect(library.getByText('Previously loaded results · not freshly verified.')).toHaveCount(0)
  const comparison=page.getByRole('region',{name:'Test performance comparison'})
  await expect(comparison.getByRole('button',{name:'Refresh test results',exact:true}).locator('svg')).toHaveCount(1)
  await expect(comparison).not.toContainText('0.321')
  done=true
  await expect(card).toContainText('0.456')
  expect(libraryReads).toBeGreaterThan(before)
  await expect(comparison.getByText('windows · Local · '+gpuName)).toHaveCount(0)
  await expect(comparison).not.toContainText(gpuId)
  await expect(metrics.getByRole('row',{name:/^Test results/}).getByRole('cell')).toHaveText(['0.700','0.600','0.800','0.456'])
  const testNote=card.getByText(/Latest recorded evaluation ·/)
  await expect(testNote).not.toContainText('group '+evidence.comparison_group.slice(0,12))
  const testLink=testNote.getByRole('link',{name:'View test evidence',exact:true})
  await expect(testLink).toHaveText('View')
  await expect(testLink).toHaveAttribute('href','/trainer?view=results&run='+evaluation)
  const row=comparison.getByRole('row').filter({has:page.locator('a[href="/trainer?view=results&run='+evaluation+'"]')})
  await expect(row.getByRole('button',{name:'Register model',exact:true})).toBeVisible()
  await expect(comparison.getByRole('columnheader',{name:'View evaluation',exact:true})).toBeVisible()
  await expect(comparison.getByRole('columnheader',{name:'Registration',exact:true})).toBeVisible()
  await expect(row.getByRole('link',{name:'View evaluation',exact:true})).toHaveText('View')
  await expect(row.getByRole('cell').filter({has:page.getByRole('link',{name:'View evaluation',exact:true})})).toHaveCount(1)
  const viewCell=row.getByRole('link',{name:'View evaluation'}).locator('xpath=ancestor::td')
  const registerCell=row.getByRole('button',{name:'Register model',exact:true}).locator('xpath=ancestor::td')
  expect(await viewCell.evaluate(node=>node.cellIndex)).toBeLessThan(await registerCell.evaluate(node=>node.cellIndex))
  const linkBounds=await row.getByRole('link',{name:'View evaluation'}).boundingBox()
  const registerBounds=await row.getByRole('button',{name:'Register model',exact:true}).boundingBox()
  expect(Math.abs((linkBounds!.y+linkBounds!.height/2)-(registerBounds!.y+registerBounds!.height/2))).toBeLessThanOrEqual(1)
  await expect(comparison.getByRole('columnheader',{name:/Runtime \/ actions/})).toHaveCount(0)
  await expect(card).not.toContainText('0.999')
  await card.getByRole('link',{name:'View results',exact:true}).click()
  await expect(page.getByText('YOLO11n · Object detection · Local · '+gpuName,{exact:true})).toBeVisible()
  const overview=page.getByRole('region',{name:'Linked held-out evaluations'})
  await expect(overview).toContainText('0.456')
  await expect(overview).toContainText('Last checkpoint')
  const validationPanel=page.getByRole('region',{name:'Linked validation evaluations'})
  await expect(validationPanel).toContainText('0.321')
  await expect(validationPanel).not.toContainText('0.456')
  await expect(overview).not.toContainText('0.321')
  await expect(overview).not.toContainText('0.999')
  const testClasses=overview.getByRole('table',{name:'Bounding boxes per-class evaluation'})
  const valClasses=validationPanel.getByRole('table',{name:'Bounding boxes per-class evaluation'})
  await expect(testClasses.getByRole('row',{name:/crack/})).toContainText('0.456')
  await expect(valClasses.getByRole('row',{name:/crack/})).toContainText('0.321')
  await expect(valClasses.getByRole('row',{name:/joint/})).toContainText('Unavailable')
  await expect(page.getByRole('region',{name:'Per-class training validation',exact:true})).toHaveCount(0)
  for(let index=0;index<3;index++){
    const previous=linkedReads
    await overview.getByRole('button',{name:'Refresh test results',exact:true}).click()
    await expect.poll(()=>linkedReads).toBeGreaterThan(previous)
    await expect(testClasses).toHaveCount(1)
    await expect(valClasses).toHaveCount(1)
    await expect(page.getByText('Per-class epoch metrics were not retained for this run.',{exact:false})).toHaveCount(0)
  }
  expect(duplicateKeys).toEqual([])
  await expect(overview.getByRole('link',{name:'View evaluation evidence',exact:true})).toHaveAttribute('href','/trainer?view=results&run='+evaluation)
  expect(linkedReads).toBeGreaterThan(0)
  await overview.screenshot({path:testInfo.outputPath('linked-test-overview-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  await expect(overview).toBeVisible()
  expect(await overview.evaluate(node=>node.scrollWidth<=node.clientWidth+1)).toBe(true)
  await overview.screenshot({path:testInfo.outputPath('linked-test-overview-narrow.png')})
  await page.getByRole('link',{name:'Training runs',exact:true}).click()
  // Revisiting the history starts collapsed, even after manual expansion.
  await expect(disclosure).toHaveAttribute('aria-expanded','false')
  await expect(child).toHaveCount(0)
  await disclosure.click()
  await expect(child).toContainText('Succeeded')
  await child.getByRole('checkbox').check()
  await expect(parent.getByRole('checkbox')).not.toBeChecked()
  await disclosure.click()
  await expect(child).toHaveCount(0)
  await expect(history.getByRole('button',{name:'Delete selected (0)'})).toBeDisabled()
  await disclosure.click()
  await expect(child.getByRole('checkbox')).not.toBeChecked()
  for(const width of [1440,900,390]){
    await page.setViewportSize({width,height:900})
    await expect(nested).toBeVisible()
    await checkColumnAlignment()
    const parentAction=await parent.getByRole('button',{name:'View verified results',exact:true}).boundingBox()
    const childAction=await child.getByRole('button',{name:'View verified results',exact:true}).boundingBox()
    expect(Math.abs(parentAction!.x-childAction!.x)).toBeLessThanOrEqual(1)
    if(width!==390)await history.screenshot({path:testInfo.outputPath(width===1440?'nested-evaluation-history-desktop.png':'nested-evaluation-history-narrow.png')})
  }
})
