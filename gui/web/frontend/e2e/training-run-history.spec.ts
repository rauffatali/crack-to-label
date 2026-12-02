import { test, expect, type Page } from '@playwright/test'
import { createHash } from 'node:crypto'
import { installMockBackend } from './mock-backend'

async function openTrainingHistory(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button', { name: 'Training runs' }).click()
}

test('training history polls a registered project and reloads its recorded outcome', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const output = 'b'.repeat(64)
  let completed = false
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => {
    expect(route.request().method()).toBe('GET')
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    return route.fulfill({ json: {
      items: [{
        run_id: '11111111111141118111111111111111',
        execution_kind: 'ultralytics_train_v1',
        state: completed ? 'SUCCEEDED' : 'RUNNING',
        revision: completed ? 8 : 5,
        created_at: '2026-12-02T09:00:00Z',
        progress: { completed: completed ? 2 : 1, total: 2 },
        result: completed ? { kind: 'ultralytics_train_v1', output_sha256: output } : null,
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
  await expect(page.getByText(output)).toBeVisible()
  await page.getByRole('link', { name: 'Back to project' }).click()
  await page.getByRole('button', { name: 'Training runs' }).click()
  await expect(page.getByText(output)).toBeVisible()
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

test('start materializes the selected split and submits project-bound intent', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const train = 'b'.repeat(64)
  const validation = 'c'.repeat(64)
  const snapshot = 'd'.repeat(64)
  const reference = 'managed:' + 'e'.repeat(32) + '.pt'
  const fixture = Buffer.from('browser contract fixture')
  const sha = createHash('sha256').update(fixture).digest('hex')
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: 'f'.repeat(64), framework_available: true, profiles: { 'trusted-local-v1': ['cpu'] },
    devices: [{ id: 'cpu', label: 'CPU' }], models: [{ resource: 'yolov8n.pt', checkpoint_supported: true }],
    checkpoint_model: new URL(route.request().url()).searchParams.get('checkpoint_reference') ? 'yolov8n.pt' : null,
    checkpoint_assets: [{ model: 'yolov8n.pt', bytes: fixture.length, sha256: sha }],
    limits: { smoke_epochs: 3, smoke_batch: 2, strict_research_epochs: 3, strict_research_batch: 2,
      trusted_research_epochs: 20, cpu_research_batch: 4, cuda_research_batch: 2, max_images: 62 },
  } }))
  await page.route('**/api/trainer/inventory?**', route => route.fulfill({ json: {
    inventory_token: '0'.repeat(64), matched_count: 2, items: [
      { stable_image_id: train, normalized_rel_path: 'training.png' },
      { stable_image_id: validation, normalized_rel_path: 'validation.png' },
    ],
  } }))
  await page.route('**/api/ai/weights/upload', route => route.fulfill({ json: { ok: true, path: reference } }))
  await page.route('**/api/trainer/snapshot-specifications', route => {
    expect(route.request().postDataJSON().stable_image_ids).toEqual([train, validation])
    return route.fulfill({ json: { spec_digest: snapshot } })
  })
  await page.route('**/api/trainer/snapshots', route => route.fulfill({ json: { snapshot_id: snapshot } }))
  await page.route('**/api/trainer/submissions', route => {
    expect(route.request().headers()['x-trainer-control']).toBe('f'.repeat(64))
    expect(route.request().postDataJSON()).toMatchObject({
      project_scope: scope, snapshot_id: snapshot, checkpoint_reference: reference, device: 'cpu',
      profile: 'trusted-local-v1', model: 'yolov8n.pt',
      split: { train_member_ids: [train], validation_member_ids: [validation] },
    })
    return route.fulfill({ json: { status: 'finished', run_id: null, error: null } })
  })
  await openTrainingHistory(page)
  await page.locator('summary').getByText('Start training').click()
  await expect(page.getByRole('button', { name: 'Start training' })).toBeDisabled()
  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  await page.getByLabel('Model and task').selectOption('yolov8n.pt')
  await page.getByLabel('Official checkpoint').setInputFiles({ name: 'test.pt', mimeType: 'application/octet-stream', buffer: fixture })
  await expect(page.getByText('Official checkpoint verified.')).toBeVisible()
  await page.getByLabel('training.png').selectOption('train')
  await page.getByLabel('validation.png').selectOption('validation')
  await page.getByRole('button', { name: 'Start training' }).click()
  await expect(page.getByText('Submission finished')).toBeVisible()
})
