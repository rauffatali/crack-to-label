import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('Model Lake shows pending, loaded preview and failed promotion separately', async ({ page }) => {
  await page.setViewportSize({ width: 430, height: 900 })
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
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
      created_at: '2026-12-03T00:00:00Z', run_id: run, role: 'best', bytes: 2048,
      sha256: 'e'.repeat(64), task: 'object_detection', family: 'yolov8', scale: 'n',
      compatibility_error: null, evaluation_count: 1,
    })),
  }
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
      id, verification: 'verified', source: { classes: ['crack'], run_id: run, role: 'best',
        epoch: 1, execution_profile: 'trusted-local-v1', plan: { split_plan: { validation_member_ids: ['candidate'] } } },
      history: [], metric_catalog: { schema_version: 1, metrics: [{ id: 'box.map50', label: 'Box mAP50',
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
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('button', { name: /Road candidate/ }).click()
  await expect(page.getByRole('heading', { name: 'Road candidate' })).toBeVisible()
  await page.getByText('Model storage and capacity', { exact: true }).click()
  await expect(page.getByText(/Registry metadata/)).toBeVisible()
  await expect(page.getByLabel('Metric', { exact: true })).toHaveValue('box.map50')
  await expect(page.getByText(/different members/)).toBeVisible()
  await expect(page.getByRole('button', { name: 'Promote', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Compare and assess' }).click()
  await expect(page.getByText('training overlap', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Promote', exact: true })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'Preview candidate' })).toBeDisabled()
  await page.getByRole('checkbox', { name: /I trust the Trainer checkpoint/ }).check()
  await page.getByRole('button', { name: 'Preview candidate' }).click()
  await expect(page.getByText(/Requested model .* YOLO11 Segmentation/)).toBeVisible()
  await expect(page.getByText(/Loaded model .* YOLOv8/)).toBeVisible()
  inventory.runtime = { ...inventory.runtime, loading: false, version_id: candidate, preview: true }
  await expect(page.getByText(`Loaded model · YOLOv8 · ${candidate.slice(0, 12)} · preview · cpu`)).toBeVisible()
  await expect(page.getByText('Persistent active selection · Road baseline')).toBeVisible()
  expect(previewUpdates).toBe(1)
})
