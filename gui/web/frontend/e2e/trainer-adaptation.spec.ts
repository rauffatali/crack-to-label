import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('Trainer freezes and displays the registered parent, replay and independent test membership', async ({ page }, testInfo) => {
  await installMockBackend(page)
  const id = (key: string) => key.repeat(64)
  const scope = id('a'), source = id('b'), partition = id('c'), parent = id('d'), frozen = id('e'), heldOut = id('f')
  const members = [
    { stable_image_id: id('1'), normalized_rel_path: 'images/first.png', annotation_count: 1 },
    { stable_image_id: id('2'), normalized_rel_path: 'images/second.png', annotation_count: 1 },
  ]
  const composition = {
    kind: 'adaptation', parent: { version_id: parent, role: 'last' },
    replay: { count: 1, seed: 17 },
    contributions: [{ scope, kind: 'replay', role: 'train', source_members: 1 }],
    independent_tests: [{ scope: source, partition_id: partition, snapshot_id: heldOut }],
    members: {
      [id('1')]: { role: 'train', origins: [{ scope, member_id: id('1'), snapshot_id: id('4'),
        source_path: 'train/previous-domain.png', contribution: 'replay', feedback: [] }] },
      [id('2')]: { role: 'validation', origins: [{ scope: source, member_id: id('2'), snapshot_id: id('5'),
        source_path: 'validation/new-domain.png', contribution: 'new', feedback: [{ observation_id: id('6') }] }] },
    },
  }
  let composed = false
  const route = (name: string) => (url: URL) => url.pathname === '/api/' + name
  await page.route(route('trainer/current-project'), r => r.fulfill({ json: { project_scope: scope } }))
  await page.route(route('trainer/capabilities'), r => r.fulfill({ json: {
    project_scope: scope, control_token: id('7'), framework_available: true, partition_planner_version: 1,
    profiles: { 'trusted-local-v1': ['cpu'] }, devices: [{ id: 'cpu', label: 'CPU' }],
    models: [{ resource: 'yolov8n.pt', checkpoint_supported: true, identity: {
      provider_id: 'ultralytics', model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect',
    } }], checkpoint_assets: [], limits: { local_research_images: 3000, local_research_epochs: 100, local_research_batch: 8 },
  } }))
  await page.route(route('trainer/partitions'), r => r.fulfill({ json: { project_scope: scope, items: [], roles: {} } }))
  await page.route(route('trainer/storage'), r => r.fulfill({ json: {
    project_scope: scope, items: composed ? [{ kind: 'snapshot', id: frozen, state: 'retained' }] : [],
  } }))
  await page.route(route('model-lake'), r => r.fulfill({ json: { scope, versions: [{
    id: parent, name: 'V1 road checkpoint', status: 'candidate', role: 'last', family: 'yolov8', scale: 'n',
    task: 'object_detection', compatibility_error: null,
  }] } }))
  await page.route(route('trainer/adaptation-sources'), r => r.fulfill({ json: {
    project_scope: scope, sources: [{ scope: source, dataset: 'New road survey', partition_id: partition,
      counts: { train: 1, validation: 1, test: 1 } }],
  } }))
  await page.route(route('trainer/adaptation-compositions'), r => {
    expect(r.request().postDataJSON()).toEqual({
      version_id: parent, role: 'last', replay_count: 1, replay_seed: 17,
      sources: [{ scope: source, partition_id: partition, require_feedback: true }],
    })
    composed = true
    return r.fulfill({ json: { snapshot_id: frozen, composition } })
  })
  await page.route(route('trainer/snapshot-library/' + frozen), r => r.fulfill({ json: {
    project_scope: scope, snapshot_id: frozen, composition, members, class_map: [{ class_id: 0, label: 'crack' }],
  } }))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.goto('/trainer?view=new&parent=' + parent)
  await page.getByLabel('Experiment name').fill('Adapt new road survey')
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  await next.click()
  await expect(page.getByLabel('Previously trained checkpoint')).toHaveValue(parent)
  await next.click()
  await page.getByText('Compose data for fine-tuning', { exact: true }).click()
  await page.getByRole('button', { name: 'Load source partitions' }).click()
  await page.getByRole('checkbox', { name: /New road survey/ }).check()
  await page.getByRole('checkbox', { name: /Require eligible reviewed feedback/ }).check()
  await page.getByLabel('Replay training images').fill('1')
  await page.getByLabel('Replay seed').fill('17')
  await page.getByRole('button', { name: 'Freeze composed dataset' }).click()
  await page.getByText('Composed dataset membership', { exact: true }).click()
  await expect(page.getByText(/train\/previous-domain.png/)).toBeVisible()
  await expect(page.getByText(/validation\/new-domain.png/)).toBeVisible()
  await expect(page.getByText(heldOut, { exact: true })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Split plan' })).toHaveCount(0)
  await page.screenshot({ path: testInfo.outputPath('composed-membership.png'), fullPage: true })
})

