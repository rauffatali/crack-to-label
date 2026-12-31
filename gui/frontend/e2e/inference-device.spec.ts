import { expect, test, type Page, type Route } from '@playwright/test'
import { installMockBackend } from './mock-backend'

async function open(page: Page, catalog?: (route: Route) => Promise<void>) {
  await installMockBackend(page)
  await page.route('**/api/ai/devices', route => route.fulfill({json: {
    available: ['cpu', 'cuda'], cuda_name: 'Example GPU' }}))
  await page.route('**/api/ai/categories?*', route => route.fulfill({json:[{name:'Object Detection',available:true}]}))
  await page.route('**/api/ai/models?*', route => route.fulfill({json:[
    {name:'Study', sizes:['n','s'], default_size:'n', supported_devices:['cpu','cuda']},
    {name:'CPU only', sizes:['n'], default_size:'n', supported_devices:['cpu']},
  ]}))
  await page.route('**/api/trainer/context', route => route.fulfill({json:{project_scope:'a'.repeat(64),control_token:'token'}}))
  await page.route('**/api/model-lake/catalog?*', catalog ?? (route => route.fulfill({json:{
    destination_scope:'a'.repeat(64),dataset_generation:1,issues:[],versions:[],devices:['cpu','cuda'] }})))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:/fixture')
  await page.getByRole('button',{name:/Validate Path/}).click()
  await page.getByRole('button',{name:/Load Dataset/}).click()
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  return page.getByRole('dialog').first()
}

test('one fixed device selector persists an unavailable explicit choice and never starts a load', async ({page}) => {
  let submits = 0
  page.on('request', req => {
    if (req.method() === 'POST' && /ai\/config|catalog\/load/.test(req.url())) submits++
  })
  const dialog = await open(page)
  const device = dialog.getByRole('radiogroup',{name:'Inference device'})
  const load = dialog.getByRole('button',{name:'Load model',exact:true})
  await expect(device.getByRole('radio',{name:'Auto',exact:true})).toBeChecked()
  await expect(dialog.getByText('Example GPU',{exact:true})).toBeVisible()
  await device.getByRole('radio',{name:'GPU (CUDA)',exact:true}).check()
  await dialog.getByLabel('Model',{exact:true}).selectOption('CPU only')
  await expect(device.getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeChecked()
  await expect(device.getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeDisabled()
  await expect(load).toBeDisabled()
  await dialog.getByLabel('Model',{exact:true}).selectOption('Study')
  await page.setViewportSize({width:390,height:550})
  for (const source of ['Pretrained','Custom File','My Models']) {
    await dialog.getByRole('button',{name:source,exact:true}).click()
    await expect(device).toHaveCount(1)
    await expect(device).toBeInViewport({ratio:1})
    await expect(load).toBeInViewport({ratio:1})
    await expect(device.getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeChecked()
    if (source === 'Custom File') {
      await dialog.getByLabel('Checkpoint path').fill('fixture.pt')
      const consent = dialog.getByRole('checkbox',{name:/I trust/})
      await consent.check()
      await expect(load).toBeEnabled()
      await device.getByRole('radio',{name:'CPU',exact:true}).check()
      await expect(consent).not.toBeChecked()
      await device.getByRole('radio',{name:'GPU (CUDA)',exact:true}).check()
    }
  }
  await expect(dialog.getByText(/No registered models yet/)).toBeVisible()
  await expect(load).toBeDisabled()
  await page.keyboard.press('Escape')
  await page.route('**/api/ai/devices',route=>route.fulfill({json:{available:['cpu'],cuda_name:null}}))
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  await expect(device.getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeChecked()
  await expect(device.getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeDisabled()
  await expect(load).toBeDisabled()
  expect(submits).toBe(0)
})

test('the footer stays visible through a slow catalog, errors and incompatibility', async ({page}) => {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  const dialog = await open(page, async route => {
    await gate
    await route.fulfill({status:409,json:{detail:{code:'registry_invalid'}}})
  })
  const device = dialog.getByRole('radiogroup',{name:'Inference device'})
  const load = dialog.getByRole('button',{name:/^(Load|Preview) model$/})
  await dialog.getByRole('button',{name:'My Models'}).click()
  await expect(dialog.getByText(/Checking registered/)).toBeVisible()
  await expect(device).toBeInViewport()
  await expect(load).toBeDisabled()
  release()
  await expect(dialog.getByRole('alert')).toContainText(/registry failed validation/)
  await expect(device).toBeInViewport()
  await expect(load).toBeDisabled()
  await page.route('**/api/model-lake/catalog?*',route=>route.fulfill({json:{
    destination_scope:'a'.repeat(64), dataset_generation:1, issues:[], devices:['cpu'], versions:[{
      id:'d'.repeat(64),source_scope:'b'.repeat(64),name:'Bridge',source_label:'Survey',role:'last',
      status:'candidate', classes:['pothole'],family:'yolo11',scale:'n',task:'object_detection',
      supported_devices:[],compatibility_error:'annotation_class_mapping_changed',evaluations:[],
    }]}}))
  await dialog.getByRole('button',{name:'Refresh'}).click()
  await expect(dialog.getByText(/labels no longer match/)).toBeVisible()
  await expect(device).toBeInViewport()
  await expect(load).toBeDisabled()
  const selectedDevice = device.getByRole('radio',{name:'Auto',exact:true})
  await selectedDevice.focus()
  await expect(selectedDevice).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(dialog.getByRole('button',{name:'Cancel'})).toBeFocused()
})

test('a failed CUDA replacement still shows the actual CPU model and failure reason', async ({page}) => {
  const dialog = await open(page)
  const previous = {model:'Survey',scale:'s',device:'cpu',generation:'previous',source_type:'built_in'}
  let pending = true
  await page.route('**/api/ai/config',route=>route.fulfill({json:{success:true,load_attempt_id:'new'}}))
  await page.route('**/api/ai/status',route=>route.fulfill({json:{
    loaded:true,loading:pending,load_attempt_id:'new',loaded_model:previous,
    requested_model:{model:'Study',requested_device:'cuda',generation:'new'},
    error_code:pending ? null : 'annotation_device_mismatch',message:'Could not confirm device'
  }}))
  await dialog.getByRole('radiogroup',{name:'Inference device'}).getByRole('radio',{name:'GPU (CUDA)',exact:true}).check()
  await dialog.getByRole('button',{name:'Load model',exact:true}).click()
  await expect(dialog.getByText(/Loading · Study · CUDA/)).toBeVisible()
  await expect(dialog.getByRole('radiogroup',{name:'Inference device'}).getByRole('radio',{name:'GPU (CUDA)',exact:true})).toBeDisabled()
  await expect(dialog.getByRole('button',{name:'My Models'})).toBeDisabled()
  pending = false
  await expect(dialog.getByText(/Load failed · Study · CUDA/)).toBeVisible()
  await expect(dialog.getByText(/Loaded · Survey/)).toBeVisible()
  await expect(dialog.getByText(/Pretrained · s · CPU/)).toBeVisible()
  await expect(dialog.getByText(/runner changed devices/)).toBeVisible()
})

test('authentication retry is bound to the same device and attempt', async ({page}) => {
  const dialog=await open(page)
  const requests: Record<string,string>[]=[]
  await page.route('**/api/ai/config',route=>{
    if (route.request().method() !== 'POST') return route.fulfill({json:{config:null}})
    requests.push(route.request().postDataJSON())
    return route.fulfill({json:{success:true,load_attempt_id:String(requests.length)}})
  })
  await page.route('**/api/ai/status',route=>route.fulfill({json: requests.length === 1
    ? {loaded:false,loading:false,load_attempt_id:'1',auth_required:true,error_code:'missing_token'}
    : {loaded:true,loading:false,load_attempt_id:'2',loaded_model:{
      generation:'2',device:'cpu',requested_device:'cpu',model:'Study',scale:'n',source_type:'built_in'}}}))
  await page.route('**/api/ai/auth/**',route=>route.fulfill({json:{valid:true,persistence_confirmed:true}}))
  await dialog.getByRole('radiogroup',{name:'Inference device'}).getByRole('radio',{name:'CPU',exact:true}).check()
  await dialog.getByRole('button',{name:'Load model',exact:true}).click()
  await page.locator('input[type=password]').fill('controlled-fixture')
  await page.getByRole('button',{name:/Validate & retry/}).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(requests.map(req=>req.device)).toEqual(['cpu','cpu'])
  expect(requests[1].load_attempt_id).toBe('1')
})


test('inference devices are visible keyboard-operable choices with separate hardware details', async ({page}) => {
  const dialog = await open(page)
  const group = dialog.getByRole('radiogroup', {name:'Inference device'})
  const auto = group.getByRole('radio', {name:'Auto',exact:true})
  const cpu = group.getByRole('radio', {name:'CPU',exact:true})
  const cuda = group.getByRole('radio', {name:'GPU (CUDA)',exact:true})
  await expect(auto).toBeChecked()
  await expect(cpu).toBeEnabled()
  await expect(cuda).toBeEnabled()
  await expect(dialog.getByText('Example GPU', {exact:true})).toBeVisible()
  await auto.focus()
  await page.keyboard.press('ArrowRight')
  await expect(cpu).toBeChecked()
  await page.keyboard.press('ArrowRight')
  await expect(cuda).toBeChecked()
  await expect(dialog.getByText('Example GPU', {exact:true})).toBeVisible()
  await dialog.getByLabel('Model',{exact:true}).selectOption('CPU only')
  await expect(cuda).toBeChecked()
  await expect(cuda).toBeDisabled()
  await expect(dialog.locator('#device-detail').getByText('Unsupported by this model',{exact:true})).toBeVisible()
  await expect(dialog.getByRole('button',{name:'Load model',exact:true})).toBeDisabled()
  await cpu.check()
  await expect(cpu).toBeChecked()
  await page.setViewportSize({width:390,height:550})
  await expect(group).toBeInViewport({ratio:1})
  await expect(dialog.getByRole('button',{name:'Load model',exact:true})).toBeInViewport({ratio:1})
  expect(await dialog.evaluate(element => element.scrollWidth <= element.clientWidth + 1)).toBe(true)
})


test('the device footer stays compact without hiding choices, device details or load action', async ({page}) => {
  const dialog = await open(page)
  const group = dialog.getByRole('radiogroup',{name:'Inference device'})
  const footer = group.locator('..')
  const detail = dialog.locator('#device-detail')
  const action = dialog.getByRole('button',{name:'Load model',exact:true})
  const radio = (name: string) => group.getByRole('radio',{name,exact:true})
  await expect(detail.getByText('Example GPU',{exact:true})).toBeVisible()
  for (const size of [{width:1280,height:800},{width:390,height:550}]) {
    await page.setViewportSize(size)
    for (const choice of ['Auto','GPU (CUDA)','CPU']) {
      await radio(choice).check()
      await expect(group).toBeInViewport({ratio:1})
      await expect(detail).toBeInViewport({ratio:1})
      await expect(action).toBeInViewport({ratio:1})
      const height = await footer.evaluate(element => element.getBoundingClientRect().height)
      console.log('Device footer (CSS px)', size.width, choice, height)
      expect(height).toBeLessThanOrEqual(size.width === 390 ? 144 : 120)
      expect(await dialog.evaluate(element => element.scrollWidth <= element.clientWidth + 1)).toBe(true)
    }
  }
  await radio('GPU (CUDA)').check()
  await dialog.getByLabel('Model',{exact:true}).selectOption('CPU only')
  await expect(detail.getByText('Unsupported by this model',{exact:true})).toBeVisible()
  await expect(radio('GPU (CUDA)')).toBeDisabled()
  await expect(action).toBeDisabled()
  await expect(action).toBeInViewport({ratio:1})
})

test('My Models prefetches once per dialog and keeps the dialog anchored through delayed catalog and tab changes', async ({page}) => {
  let reads = 0
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  const row = {name:'Pavement study',id:'c'.repeat(64),source_scope:'b'.repeat(64),source_label:'Roads',
    status:'candidate',family:'yolo11',scale:'n',task:'detect',role:'best',classes:['crack'],
    backend:'ultralytics',supported_devices:['cpu','cuda'],revision:3,sha256:'d'.repeat(64),
    evaluations:[],created_at:'2026-01-01'}
  const dialog = await open(page, async route => {
    reads++
    await gate
    await route.fulfill({json:{destination_scope:'a'.repeat(64),dataset_generation:1,
      issues:[],devices:['cpu','cuda'],versions:[row]}})
  })
  await expect.poll(() => reads).toBe(1)
  await expect(dialog.getByLabel('Model',{exact:true})).toHaveValue('Study')
  const tabs = dialog.getByRole('group',{name:'Model source'})
  const position = async () => {
    const box = await dialog.boundingBox()
    const tab = await tabs.boundingBox()
    const action = await dialog.getByRole('button',{name:'Cancel',exact:true}).boundingBox()
    return [box!.x,box!.y,box!.width,box!.height,tab!.x,tab!.y,tab!.width,action!.y + action!.height]
  }
  const anchored = async (start: number[]) => {
    const current = await position()
    expect(Math.max(...current.map((value,index) => Math.abs(value-start[index])))).toBeLessThanOrEqual(1)
  }
  await page.setViewportSize({width:1280,height:800})
  await dialog.evaluate(el => Promise.all(el.getAnimations().map(animation => animation.finished)))
  const start = await position()
  try {
    await tabs.getByRole('button',{name:'My Models'}).click()
    await expect(dialog.getByText(/Checking registered/)).toBeVisible()
    await anchored(start)
    await expect(dialog.getByRole('button',{name:'Load model',exact:true})).toBeDisabled()
    await tabs.getByRole('button',{name:'Custom File'}).click()
    await anchored(start)
    await tabs.getByRole('button',{name:'My Models'}).click()
    await anchored(start)
  } finally { release() }
  await expect(dialog.getByRole('button',{name:/Pavement study/})).toBeVisible()
  await anchored(start)
  for (const size of [{width:1280,height:800},{width:390,height:550}]) {
    await page.setViewportSize(size)
    const baseline = await position()
    for (const name of ['Pretrained','Custom File','My Models','Pretrained','My Models']) {
      await tabs.getByRole('button',{name,exact:true}).click()
      await anchored(baseline)
      await expect(tabs).toBeInViewport({ratio:1})
      await expect(dialog.getByRole('button',{name:'Cancel'})).toBeInViewport({ratio:1})
      if (name === 'My Models') {
        await expect(dialog.getByRole('button',{name:/Pavement study/})).toBeAttached()
        await expect(dialog.getByText(/Checking registered/)).toHaveCount(0)
      }
    }
  }
  expect(reads).toBe(1)
  await page.keyboard.press('Escape')
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  await expect.poll(() => reads).toBe(2)
})

test('catalog refresh retains the visible list but blocks stale consent and failed refresh loads', async ({page}) => {
  const row = {name:'Pavement study',id:'c'.repeat(64),source_scope:'b'.repeat(64),source_label:'Roads',
    status:'candidate',family:'yolo11',scale:'n',task:'detect',role:'best',classes:['crack'],
    backend:'ultralytics',supported_devices:['cpu','cuda'],revision:3,sha256:'d'.repeat(64),
    evaluations:[],created_at:'2026-01-01'}
  let reads = 0
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  const dialog = await open(page, async route => {
    const request = ++reads
    if (request === 2) {
      await gate
      await route.fulfill({status:409,json:{detail:{code:'registry_invalid'}}})
    } else {
      await route.fulfill({json:{destination_scope:'a'.repeat(64),dataset_generation:1,
        issues:[],devices:['cpu','cuda'],versions:[{...row,revision:request === 1 ? 3 : 4}]}})
    }
  })
  await dialog.getByRole('button',{name:'My Models',exact:true}).click()
  const search = dialog.getByLabel('Search models')
  const model = dialog.getByRole('button',{name:/Pavement study/})
  const trust = dialog.getByRole('checkbox',{name:/I trust/})
  const preview = dialog.getByRole('button',{name:'Preview model',exact:true})
  await search.fill('Pavement')
  await trust.check()
  await expect(preview).toBeEnabled()
  await dialog.getByRole('button',{name:'Refresh',exact:true}).click()
  try {
    await expect.poll(() => reads).toBe(2)
    await expect(model).toBeVisible()
    await expect(search).toHaveValue('Pavement')
    await expect(trust).not.toBeChecked()
    await expect(preview).toBeDisabled()
  } finally { release() }
  await expect(dialog.getByRole('alert')).toContainText(/registry failed validation/)
  await expect(model).toBeVisible()
  await expect(trust).toBeDisabled()
  await expect(preview).toBeDisabled()
  await dialog.getByRole('button',{name:'Refresh',exact:true}).click()
  await expect.poll(() => reads).toBe(3)
  await expect(dialog.getByRole('alert')).toHaveCount(0)
  await expect(search).toHaveValue('Pavement')
  await expect(trust).toBeEnabled()
  await expect(trust).not.toBeChecked()
  await expect(preview).toBeDisabled()
  await trust.check()
  await expect(preview).toBeEnabled()
})
