import { test, expect, type Page } from '@playwright/test'
import { createHash } from 'node:crypto'
import { installMockBackend } from './mock-backend'

async function openTrainingHistory(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
}

test('storage cleanup binds confirmation to the reviewed resource and reports reclamation', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const id = '11111111111141118111111111111111'
  const token = 'b'.repeat(64)
  let state = 'retained'
  let confirms = 0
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
      blocking_reasons: [], references: [], reclaimable: state === 'retained' }],
    limits: { provider_reservations: 4, provider_bytes: 4096, workspace_slots: 16, project_workspace_bytes: 8192 },
  } }))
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
  await openTrainingHistory(page)
  await page.getByRole('link', { name: 'Data & storage' }).click()
  await page.getByText('Trainer storage', { exact: true }).click()
  await page.getByRole('button', { name: 'Preview cleanup' }).click()
  await expect(page.getByRole('region', { name: 'Cleanup preview' })).toContainText(id)
  expect(confirms).toBe(0)
  await page.getByRole('button', { name: 'Cancel preview' }).click()
  expect(confirms).toBe(0)
  await page.getByRole('button', { name: 'Preview cleanup' }).click()
  await page.getByRole('button', { name: 'Confirm cleanup' }).click()
  await expect(page.getByRole('cell', { name: 'reclaimed', exact: true })).toBeVisible()
  expect(confirms).toBe(1)
})

test('training history polls a registered project and reloads its recorded outcome', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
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
  await page.getByRole('link', { name: 'Back to project' }).click()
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
  await page.getByRole('link', { name: 'Back to project' }).click()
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
  const region = page.getByRole('region', { name: 'Trainer submissions' })
  await expect(region.getByText('Training · Cancelled')).toBeVisible()
  token = 'replacement'
  await page.getByRole('button', { name: 'Retry training', exact: true }).click()
  await expect(page.getByText('Retry training from its original initialization. Optimizer-state continuation is unavailable.')).toBeVisible()
  expect(requests).toBe(0)
  await page.getByRole('button', { name: 'Confirm retry', exact: true }).click()
  await expect(region.getByText('Training retry · Preparing')).toBeVisible({ timeout: 18000 })
  expect(requests).toBe(1)
  await page.getByRole('link', { name: 'Back to project' }).click()
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await expect(region.getByText('Training retry · Preparing')).toBeVisible()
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

test('training resends the same project-bound intent after losing both responses and reopening', async ({ page }) => {
  await installMockBackend(page)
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
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: token, framework_available: true, profiles: { 'trusted-local-v1': ['cpu'] },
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
      profile: 'trusted-local-v1', model: 'yolov8n.pt',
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
  await page.getByLabel('Experiment name').fill('Lost response experiment')
  await next.click()
  await page.getByLabel('Model and task').selectOption('yolov8n.pt')
  await page.getByLabel('Official checkpoint').setInputFiles({ name: 'test.pt', mimeType: 'application/octet-stream', buffer: fixture })
  await expect(page.getByText('Official checkpoint verified.')).toBeVisible()
  await next.click()
  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  await page.getByLabel('training.png').selectOption('train')
  await page.getByLabel('validation.png').selectOption('validation')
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

test('registered initialization submits only the explicitly selected version and role', async ({ page }) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const parent = 'b'.repeat(64)
  const active = 'c'.repeat(64)
  const snapshot = 'd'.repeat(64)
  let submissions = 0
  let launches = 0
  await page.route('**/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route =>
    route.fulfill({ json: { items: [], next_after_run_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route => route.fulfill({ json: {
    project_scope: scope, control_token: 'f'.repeat(64), framework_available: true,
    profiles: { 'trusted-local-v1': ['cpu'] }, devices: [{ id: 'cpu', label: 'CPU' }],
    models: [{ resource: 'yolov8n-seg.pt', checkpoint_supported: true }], checkpoint_assets: [],
    limits: { smoke_epochs: 3, smoke_batch: 2 },
  } }))
  await page.route(url => url.pathname === '/api/model-lake', route => {
    expect(new URL(route.request().url()).searchParams.get('project_scope')).toBe(scope)
    const model = { family: 'yolov8', scale: 'n', task: 'instance_segmentation', compatibility_error: null }
    return route.fulfill({ json: { scope, active, runtime: { loading: false, version_id: null },
      capacity: { artifact_bytes: 0, limit_bytes: 8192, registry_bytes: 0, registry_bytes_remaining: 2048 }, versions: [
      { ...model, id: parent, name: 'Selected candidate', status: 'candidate', role: 'last' },
      { ...model, id: active, name: 'Current active version', status: 'active', role: 'best' },
    ] } })
  })
  await page.route('**/api/trainer/inventory?**', route => route.fulfill({ json: {
    inventory_token: '0'.repeat(64), matched_count: 2, items: [
      { stable_image_id: '1'.repeat(64), normalized_rel_path: 'training.png' },
      { stable_image_id: '2'.repeat(64), normalized_rel_path: 'validation.png' },
    ],
  } }))
  await page.route('**/api/trainer/snapshot-specifications', route => route.fulfill({ json: { spec_digest: snapshot } }))
  await page.route('**/api/trainer/snapshots', route => route.fulfill({ json: { snapshot_id: snapshot } }))
  await page.route('**/api/trainer/submissions', route => {
    if (route.request().method() === 'GET') return route.fulfill({ json: {
      project_scope: scope, items: [], next_after_submission_id: null,
    } })
    const body = route.request().postDataJSON()
    submissions++
    expect(body).toMatchObject({ project_scope: scope, model: 'yolov8n-seg.pt', snapshot_id: snapshot,
      registered_parent: { version_id: parent, role: 'last' } })
    expect(body).not.toHaveProperty('checkpoint_reference')
    return route.fulfill({ status: 202, json: {
      kind: 'training', scope_id: scope, submission_id: body.submission_id,
      status: 'preparation_ready', revision: 2, run_id: null, error: null,
      preparation: { phase: 'ready', publication_id: snapshot, completed: 7, total: 7 },
    } })
  })
  await page.route('**/api/trainer/submissions/*/launch-prepared', route => {
    expect(route.request().postDataJSON()).toEqual({ project_scope: scope, expected_revision: 2 })
    launches++
    return route.fulfill({ json: { status: 'running', run_id: '11111111111141118111111111111111' } })
  })
  await openTrainingHistory(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('link', { name: 'Start new training' }).click()
  await expect(page.getByRole('heading', { name: 'Name your model' })).toBeFocused()
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  await page.getByLabel('Experiment name').fill('Candidate experiment')
  await next.click()
  await page.getByLabel('Initialization', { exact: true }).selectOption('registered')
  await expect(next).toBeDisabled()
  await page.getByLabel('Registered checkpoint', { exact: true }).selectOption(parent)
  await next.click()
  await page.getByLabel('Execution profile').selectOption('trusted-local-v1')
  await page.getByLabel('Device', { exact: true }).selectOption('cpu')
  await page.getByLabel('training.png').selectOption('train')
  await page.getByLabel('validation.png').selectOption('validation')
  await next.click()
  expect(submissions).toBe(0)
  await page.getByRole('button', { name: 'Prepare training', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Train model' })).toBeVisible()
  expect(submissions).toBe(1)
  expect(launches).toBe(0)
  await page.getByRole('button', { name: 'Start training', exact: true }).click()
  await expect.poll(() => launches).toBe(1)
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
  const epochs = [{ epoch: 1, [key]: .35 }, { epoch: 2, [key]: null }, { epoch: 3, [key]: .18 }]
  await page.route(`**/api/trainer/runs/${runId}/results?**`, route => route.fulfill({ json: {
    kind: 'training', run_id: runId, elapsed_seconds: 30, output_sha256: digest, verification: 'verified',
    artifacts: [best, last], final: epochs[2], best: epochs[0], epochs, checkpoints: { best, last },
    provenance: { plan_id: 'c'.repeat(64), snapshot_id: '9'.repeat(64),
      split_plan: { train_member_ids: ['train'], validation_member_ids: ['val'] },
      model_identity: { model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' },
      training_config: { epochs: 3, batch_size: 2, training_seed: 7 }, execution_profile: 'trusted-local-v1', device: 'cpu' },
  } }))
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
  await expect(page.getByRole('img', { name: /mAP50-95/ })).toBeVisible()
  await page.getByText('Epoch values', { exact: true }).click()
  await expect(page.getByRole('cell', { name: 'Unavailable' })).toBeVisible()
  await page.getByLabel('Checkpoint', { exact: true }).selectOption('last')
  await page.getByLabel('Confidence (0–1)').fill('0.002')
  await page.getByRole('button', { name: 'Start evaluation' }).click()
  await expect(page.getByText('Evaluation finished')).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('verified-results.png'), fullPage: true })
})

test('a late comparison never replaces the latest selection', async ({ page }) => {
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
    kind: 'evaluation', run_id: main, elapsed_seconds: 1, output_sha256: digest, verification: 'verified',
    artifacts: [], evaluation: { source_run_id: source, checkpoint_role: 'best', checkpoint_sha256: digest,
      dataset: 'training_validation', settings: { image_size: 96, batch_size: 2, confidence_ppm: 1000,
        iou_ppm: 700000, max_detections: 300, seed: 0, precision: 'fp32' } },
    metrics: { images: 2, instances: 2, duration_ms: 1000, box: scores, mask: null, classes: [] },
    pixel_metrics: { classes: [{
      class_id: 0, label: 'Crack', image_count: 2, mean_iou: .4, median_iou: .4, global_iou: .3,
      mean_dice: .5, median_dice: .5, global_dice: .4, zero_prediction_count: 0,
      mean_precision: .5, mean_recall: .75, global_precision: .25, global_recall: .6,
      precision_image_count: 2, recall_image_count: 1,
      foreground_positive: { image_count: 1, mean_iou: .8, mean_precision: 1, mean_recall: .75,
        precision_image_count: 1, recall_image_count: 1 },
      background_only: { image_count: 1, mean_iou: 0, mean_precision: 0, mean_recall: null,
        precision_image_count: 1, recall_image_count: 0 },
      per_image: [],
    }] },
    provenance: { plan_id: digest, snapshot_id: digest, split_plan: { train_member_ids: [], validation_member_ids: [] },
      model_identity: { model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' },
      training_config: { epochs: 1, batch_size: 2, training_seed: 7 }, execution_profile: 'trusted-local-v1', device: 'cpu' },
  }
  await page.route('**/api/trainer/current-project', route => route.fulfill({ json: { project_scope: scope } }))
  await page.route('**/api/trainer/runs?**', route => route.fulfill({ json: { items: peers, next_after_run_id: null } }))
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
  await expect(page.getByText('Macro (mean across images) · precision 0.5 (2/2 images), recall 0.75 (1/2 images)'))
    .toBeVisible()
  await expect(page.getByText('Micro (pooled pixels) · precision 0.25, recall 0.6')).toBeVisible()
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
