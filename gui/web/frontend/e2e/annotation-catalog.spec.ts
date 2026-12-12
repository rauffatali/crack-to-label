import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('the Annotator binds trust to the selected project and verifies the actual generation', async ({page}) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const source = 'b'.repeat(64)
  const row = { name: 'Pavement study', id: 'c'.repeat(64), source_scope: source, source_label: 'Roads',
    status: 'candidate', family: 'yolo11', scale: 'n', task: 'detect', role: 'best', classes: ['crack'],
    backend: 'ultralytics', supported_devices: ['cpu'], revision: 3, sha256: 'd'.repeat(64), evaluations: [], created_at: '2026-01-01' }
  const other = { ...row, source_label: 'Bridges', source_scope: 'e'.repeat(64), task: 'segment',
    status: 'superseded', id: 'f'.repeat(64) }
  const versions = [row, other]
  let loads = 0
  let status: object = { loaded: false, loading: false }
  await page.route('**/api/ai/status', route => route.fulfill({json: status}))
  await page.route('**/api/trainer/context', route => route.fulfill({json:{project_scope:scope,control_token:'token'}}))
  await page.route('**/api/model-lake/catalog?*', route => route.fulfill({json:{
    destination_scope:scope, dataset_generation:5, devices:['cpu'], issues:[], versions }}))
  await page.route('**/api/model-lake/catalog/load?*', async route => {
    expect(route.request().headers()['x-trainer-control']).toBe('token')
    expect(route.request().postDataJSON()).toEqual({source_scope:source, version_id:row.id, revision:3,
      sha256:row.sha256, mode:'preview', device:'auto', dataset_generation:5, trust_acknowledged:true})
    loads++
    status={loaded:true,loading:false,load_attempt_id:'attempt',loaded_model:{model:'Other', generation:'prior'}}
    await route.fulfill({status:202,json:{attempt_id:'attempt',version_id:row.id}})
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByRole('button',{name:'My Models',exact:true}).click()
  await expect(dialog.getByText('Pavement study',{exact:true})).toHaveCount(2)
  await dialog.getByLabel('Filter by project').selectOption(source)
  await expect(dialog.getByText('Pavement study',{exact:true})).toHaveCount(1)
  await dialog.getByLabel('Filter by project').selectOption('')
  await dialog.getByLabel('Filter by task').selectOption('segment')
  await dialog.getByRole('button',{name:/Bridges/}).click()
  await dialog.getByRole('checkbox').check()
  await expect(dialog.getByRole('button',{name:'Load model',exact:true})).toBeEnabled()
  await dialog.getByLabel('Filter by task').selectOption('')
  await dialog.getByPlaceholder('Search models').fill('roads')
  await dialog.getByRole('button',{name:/Roads/}).click()
  const preview=dialog.getByRole('button',{name:'Preview model',exact:true})
  await expect(preview).toBeDisabled()
  await dialog.getByRole('checkbox').check()
  await preview.click()
  await expect(dialog.getByText(/could not confirm/i)).toBeVisible()
  expect(loads).toBe(1)
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  await expect(page.getByRole('checkbox',{name:/I trust/})).not.toBeChecked()
  expect(loads).toBe(1)
})

test('late configuration cannot overwrite a provider choice or carry file trust across sources', async ({ page }) => {
  await installMockBackend(page)
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', {name:/Validate Path/i}).click()
  await page.getByRole('button', {name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  const models = ['YOLO26', 'YOLO11'].map(name => ({name, default_size:'n', sizes:['n'], supported_devices:['cpu']}))
  await page.route('**/api/ai/categories?*', route => route.fulfill({json:[{name:'Object Detection',available:true}]}))
  await page.route('**/api/ai/models?*', route => route.fulfill({json:models}))
  let reads = 0
  await page.route('**/api/ai/config', async route => {
    if (++reads > 1) await new Promise(resolve => setTimeout(resolve, 800))
    await route.fulfill({json:{config:null}})
  })
  await page.getByTitle('AI Model configuration',{exact:true}).click()
  const dialog = page.getByRole('dialog')
  const model = dialog.getByLabel('Model',{exact:true})
  await model.selectOption('YOLO11')
  const custom = dialog.getByRole('button',{name:'Custom File'})
  await custom.click()
  await dialog.getByLabel('Checkpoint path').fill('fixture.pt')
  await dialog.getByRole('checkbox',{name:/I trust/}).check()
  await expect(dialog.getByRole('button',{name:'Load model'})).toBeEnabled()
  await dialog.getByRole('button',{name:'My Models'}).click()
  await custom.click()
  await expect(dialog.getByRole('checkbox',{name:/I trust/})).not.toBeChecked()
  await page.waitForTimeout(950)
  await expect(model).toHaveValue('YOLO11')
})
