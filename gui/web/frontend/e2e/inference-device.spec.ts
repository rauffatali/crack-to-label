import { expect, test, type Page } from '@playwright/test'
import { installMockBackend } from './mock-backend'

async function open(page: Page) {
  await installMockBackend(page)
  await page.route('**/api/ai/devices', route => route.fulfill({json: {
    available: ['cpu', 'cuda'], cuda_name: 'Example GPU' }}))
  await page.route('**/api/ai/categories?*', route => route.fulfill({json:[{name:'Object Detection',available:true}]}))
  await page.route('**/api/ai/models?*', route => route.fulfill({json:[
    {name:'Study', sizes:['n','s'], default_size:'n', supported_devices:['cpu','cuda']},
    {name:'CPU only', sizes:['n'], default_size:'n', supported_devices:['cpu']},
  ]}))
  await page.route('**/api/trainer/context', route => route.fulfill({json:{project_scope:'a'.repeat(64),control_token:'token'}}))
  await page.route('**/api/model-lake/catalog?*', route => route.fulfill({json:{
    destination_scope:'a'.repeat(64),dataset_generation:1,issues:[],versions:[],devices:['cpu','cuda'] }}))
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
  const device = dialog.getByLabel('Inference device')
  const load = dialog.getByRole('button',{name:'Load model',exact:true})
  await expect(device).toHaveValue('auto')
  await expect(device).toContainText('Example GPU')
  await device.selectOption('cuda')
  await dialog.getByLabel('Model',{exact:true}).selectOption('CPU only')
  await expect(device).toHaveValue('cuda')
  await expect(device.locator('option[value=cuda]')).toHaveJSProperty('disabled', true)
  await expect(load).toBeDisabled()
  await dialog.getByLabel('Model',{exact:true}).selectOption('Study')
  await page.setViewportSize({width:390,height:550})
  for (const source of ['Pretrained','Custom File','My Models']) {
    await dialog.getByRole('button',{name:source,exact:true}).click()
    await expect(device).toHaveCount(1)
    await expect(device).toBeInViewport({ratio:1})
    await expect(load).toBeInViewport({ratio:1})
    await expect(device).toHaveValue('cuda')
    if (source === 'Custom File') {
      await dialog.getByLabel('Checkpoint path').fill('fixture.pt')
      const consent = dialog.getByRole('checkbox',{name:/I trust/})
      await consent.check()
      await expect(load).toBeEnabled()
      await device.selectOption('cpu')
      await expect(consent).not.toBeChecked()
      await device.selectOption('cuda')
    }
  }
  await expect(dialog.getByText(/No registered models yet/)).toBeVisible()
  await expect(load).toBeDisabled()
  await page.keyboard.press('Escape')
  await page.route('**/api/ai/devices',route=>route.fulfill({json:{available:['cpu'],cuda_name:null}}))
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  await expect(device).toHaveValue('cuda')
  await expect(device.locator('option[value=cuda]')).toHaveJSProperty('disabled', true)
  await expect(load).toBeDisabled()
  expect(submits).toBe(0)
})

test('the footer stays visible through a slow catalog, errors and incompatibility', async ({page}) => {
  const dialog = await open(page)
  const device = dialog.getByLabel('Inference device')
  const load = dialog.getByRole('button',{name:/^(Load|Preview) model$/})
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/model-lake/catalog?*',async route=>{
    await gate
    await route.fulfill({status:409,json:{detail:{code:'registry_invalid'}}})
  })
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
  await device.focus()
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
  await dialog.getByLabel('Inference device').selectOption('cuda')
  await dialog.getByRole('button',{name:'Load model',exact:true}).click()
  await expect(dialog.getByText(/Loading · Study · CUDA/)).toBeVisible()
  await expect(dialog.getByLabel('Inference device')).toBeDisabled()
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
  await dialog.getByLabel('Inference device').selectOption('cpu')
  await dialog.getByRole('button',{name:'Load model',exact:true}).click()
  await page.locator('input[type=password]').fill('controlled-fixture')
  await page.getByRole('button',{name:/Validate & retry/}).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(requests.map(req=>req.device)).toEqual(['cpu','cpu'])
  expect(requests[1].load_attempt_id).toBe('1')
})
