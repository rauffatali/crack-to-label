import { expect, test } from '@playwright/test'

import { installMockBackend, trainerCapabilities } from './mock-backend'

async function loadMockDataset(page: import('@playwright/test').Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
}

test.describe('Trainer Phase 1A shell', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
  })

  test('navigation opens Trainer beside Analytics without resetting dataset state', async ({ page }) => {
    let datasetLoads = 0
    await page.route('**/api/dataset/load', async (route) => {
      datasetLoads += 1
      await route.fallback()
    })
    await loadMockDataset(page)

    const analytics = page.getByRole('button', { name: 'Analytics' })
    const trainer = page.getByRole('button', { name: 'Trainer' })
    await expect(analytics).toBeVisible()
    await expect(trainer).toBeVisible()
    expect((await analytics.boundingBox())!.x).toBeLessThan((await trainer.boundingBox())!.x)
    await expect(trainer.locator('svg')).toHaveCount(1)
    await expect(trainer.locator('span[aria-hidden="true"]', { hasText: /^T$/ })).toHaveCount(0)

    await trainer.click()
    await page.waitForURL('**/trainer')
    await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()
    await page.getByRole('link', { name: /Annotator/ }).click()
    await page.waitForURL('**/annotate')
    await expect(page.getByText(/tiny\.png/).first()).toBeVisible()
    expect(datasetLoads).toBe(1)

    await page.getByRole('button', { name: 'Analytics' }).click()
    await page.waitForURL('**/analytics')
    await expect(page.getByRole('heading', { name: 'Dataset Analytics' })).toBeVisible()
  })

  test('default filters are capability-derived and preserve informational cards', async ({ page }) => {
    let capabilityRequests = 0
    await page.route('**/api/trainer/capabilities', async (route) => {
      capabilityRequests += 1
      await route.fallback()
    })

    await page.goto('/trainer')
    const newTraining = page.getByRole('tab', { name: 'New Training' })
    await expect(newTraining).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByText('Trainer foundation is available')).toBeVisible()
    const filters = page.getByRole('button', { name: 'Filters', exact: true })
    const controlledPanelId = await filters.getAttribute('aria-controls')
    expect(controlledPanelId).toBeTruthy()
    await expect(filters).toHaveAttribute('aria-expanded', 'false')
    await expect(page.locator(`[id="${controlledPanelId}"]`)).toBeHidden()

    const backend = page.getByLabel('Backend', { exact: true })
    const category = page.getByLabel('Category', { exact: true })
    await expect(backend).toBeHidden()
    await expect(category).toBeHidden()
    await expect(page.getByRole('button', { name: 'Reset' })).toBeHidden()
    await expect(page.getByText(/active filters|Backend: Ultralytics|Category: Object Detection/i)).toHaveCount(0)

    await filters.click()
    await expect(filters).toHaveAttribute('aria-expanded', 'true')
    await expect(backend).toHaveValue('ultralytics')
    await expect(category).toHaveValue('object_detection')
    await expect(backend.locator('option')).toHaveText([
      'All',
      'Meta',
      'Hugging Face Transformers',
      'Ultralytics',
    ])
    await expect(category.locator('option')).toHaveText([
      'All',
      'Instance Segmentation',
      'Object Detection',
    ])
    await expect(page.getByLabel('Model', { exact: true })).toHaveCount(0)

    await expect(page.getByRole('heading', { name: 'YOLO11 Detection' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'YOLO26 Detection' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'YOLOv8 Detection' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Segment Anything' })).toHaveCount(0)
    await expect(page.getByText('3 models', { exact: true })).toBeVisible()
    await expect(page.getByLabel('Training status: planning_available')).toHaveText('Planning Available')
    await expect(page.getByLabel('Training status: unsupported')).toHaveCount(2)
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()
    await expect(page.getByRole('button', { name: 'Select YOLO11 Detection' })).toHaveCount(1)
    await expect(page.getByText(/until both an operational training adapter/i)).toBeVisible()

    const cardsBeforeCollapse = await page.locator('article').allTextContents()
    const countBeforeCollapse = await page.getByText('3 models', { exact: true }).textContent()
    await filters.click()
    await expect(filters).toHaveAttribute('aria-expanded', 'false')
    await expect(backend).toBeHidden()
    await expect(category).toBeHidden()
    expect(await page.locator('article').allTextContents()).toEqual(cardsBeforeCollapse)
    expect(await page.getByText('3 models', { exact: true }).textContent()).toBe(countBeforeCollapse)

    await filters.press('Enter')
    await expect(backend).toHaveValue('ultralytics')
    await expect(category).toHaveValue('object_detection')
    await filters.press(' ')
    await expect(filters).toHaveAttribute('aria-expanded', 'false')

    await page.waitForTimeout(750)
    expect(capabilityRequests).toBe(1)
  })

  test('YOLO11 planning selection is single-choice, accessible, and survives filters and tabs', async ({ page }) => {
    await page.goto('/trainer')
    const selectYolo = page.getByRole('button', { name: 'Select YOLO11 Detection' })
    await expect(selectYolo).toBeVisible()
    await expect(page.getByRole('button', { name: /Select YOLO26 Detection/ })).toHaveCount(0)
    await selectYolo.click()
    const selected = page.getByRole('button', { name: 'Selected model' })
    await expect(selected).toHaveAttribute('aria-pressed', 'true')

    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await page.getByLabel('Backend', { exact: true }).selectOption('meta')
    await expect(page.getByText('Selected model: YOLO11 Detection')).toBeVisible()
    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await page.getByRole('tab', { name: 'New Training' }).click()
    await expect(page.getByText('Selected model: YOLO11 Detection')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()
  })

  test('failed real worker exposes categorized safe diagnostics without traceback or paths', async ({ page }) => {
    const failedRun = {
      run_id: `train-run-${'f'.repeat(36)}`,
      display_name: 'YOLO11 Nano diagnostic smoke',
      schema_version: 1,
      snapshot_id: `snapshot-${'d'.repeat(24)}`,
      snapshot_content_digest: `sha256:${'1'.repeat(64)}`,
      snapshot_specification_digest: `sha256:${'2'.repeat(64)}`,
      model_family_id: 'yolo11-detection',
      training_adapter_id: 'ultralytics-yolo-detection',
      executor_id: 'local',
      execution_mode: 'ultralytics-detection-training-v1',
      status: 'FAILED',
      created_at: '2026-07-30T00:00:00Z',
      updated_at: '2026-07-30T00:00:02Z',
      completed_at: '2026-07-30T00:00:02Z',
      current_attempt_id: `attempt-${'e'.repeat(32)}`,
      parameter_digest: `sha256:${'3'.repeat(64)}`,
      checkpoint_reference_id: 'builtin:yolo11-detection:nano',
      error_code: 'CHECKPOINT_DESERIALIZATION_FAILED',
      safe_error_message: 'The local YOLO11 checkpoint could not be loaded by the installed training environment.',
      current_stage: 'CHECKPOINT_DESERIALIZATION',
      failure_stage: 'CHECKPOINT_DESERIALIZATION',
      diagnostic_id: 'diagnostic-0123456789abcdef',
      latest_safe_message: 'The local YOLO11 checkpoint could not be loaded by the installed training environment.',
      attempts: [{
        attempt_id: `attempt-${'e'.repeat(32)}`,
        status: 'FAILED',
        created_at: '2026-07-30T00:00:00Z',
        started_at: '2026-07-30T00:00:00Z',
        heartbeat_at: '2026-07-30T00:00:01Z',
        completed_at: '2026-07-30T00:00:02Z',
        exit_code: 2,
        failure_code: 'CHECKPOINT_DESERIALIZATION_FAILED',
        safe_failure_message: 'The local YOLO11 checkpoint could not be loaded by the installed training environment.',
        execution_bundle_digest: `sha256:${'4'.repeat(64)}`,
        artifact_manifest_digest: null,
        failure_stage: 'CHECKPOINT_DESERIALIZATION',
        diagnostic_id: 'diagnostic-0123456789abcdef',
        launcher_pid: 15368,
        worker_pid: 29096,
        worker_parent_pid: 15368,
        worker_authenticated: true,
        handshake_at: '2026-07-30T00:00:00Z',
      }],
      heartbeat_health: 'overdue',
      cancellable: false,
      retryable: true,
      dry_run: false,
      model_training_performed: false,
      can_start_training: false,
      current_epoch: null,
      total_epochs: 1,
      latest_metrics: {},
      best_metric: null,
      checkpoint_state: 'pending',
      parameters: { model_size: 'nano', device: 'cpu' },
      previous_inference: null,
      model_registered: false,
      model_activated: false,
      training_lease: null,
    }
    await page.route('**/api/trainer/runs', async (route) => {
      const request = route.request()
      if (new URL(request.url()).pathname === '/api/trainer/runs' && request.method() === 'GET') {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({ schema_version: 1, runs: [failedRun], can_start_training: false }),
        })
        return
      }
      await route.fallback()
    })

    await page.goto('/trainer')
    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await expect(page.getByRole('heading', { name: 'Training Runs' })).toBeVisible()
    const article = page.getByRole('article').first()
    await expect(article.getByText('Real local training')).toBeVisible()
    await expect(article.getByText('Checkpoint Deserialization').first()).toBeVisible()
    await expect(article.getByText('CHECKPOINT_DESERIALIZATION_FAILED')).toBeVisible()
    await expect(article.getByText('diagnostic-0123456789abcdef')).toBeVisible()
    await expect(article.getByText(/could not be loaded by the installed training environment/)).toBeVisible()
    await expect(article.getByText(/C:\\|D:\\|traceback|yolo11n\.pt/i)).toHaveCount(0)
  })

  test('Backend and Category filter cards locally with deterministic fallbacks', async ({ page }) => {
    let capabilityRequests = 0
    await page.route('**/api/trainer/capabilities', async (route) => {
      capabilityRequests += 1
      await route.fallback()
    })
    await page.goto('/trainer')

    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    const backend = page.getByLabel('Backend', { exact: true })
    const category = page.getByLabel('Category', { exact: true })
    const initialUrl = page.url()

    await category.selectOption('instance_segmentation')
    await expect(page.getByRole('heading', { name: 'YOLO11 Segmentation' })).toBeVisible()
    await expect(page.getByText('1 model', { exact: true })).toBeVisible()

    await backend.selectOption('huggingface-transformers')
    await expect(category).toHaveValue('instance_segmentation')
    await expect(page.getByRole('heading', { name: 'Mask2Former' })).toBeVisible()

    await category.selectOption('semantic_segmentation')
    await expect(page.getByRole('heading', { name: 'Mask2Former' })).toBeVisible()
    await expect(page.getByText('1 model', { exact: true })).toBeVisible()

    await backend.selectOption('meta')
    await expect(category).toHaveValue('instance_segmentation')
    await expect(page.getByRole('heading', { name: 'Segment Anything' })).toBeVisible()
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(backend).toBeHidden()
    await expect(category).toBeHidden()
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(backend).toHaveValue('meta')
    await expect(category).toHaveValue('instance_segmentation')
    await expect(page).toHaveURL(initialUrl)
    expect(capabilityRequests).toBe(1)
  })

  test('All Categories combinations deduplicate families and Reset restores metadata defaults', async ({ page }) => {
    let capabilityRequests = 0
    await page.route('**/api/trainer/capabilities', async (route) => {
      capabilityRequests += 1
      await route.fallback()
    })
    await page.goto('/trainer')
    const filters = page.getByRole('button', { name: 'Filters', exact: true })
    await filters.click()

    const backend = page.getByLabel('Backend', { exact: true })
    const category = page.getByLabel('Category', { exact: true })
    await expect(category.locator('option').first()).toHaveText('All')

    await category.selectOption('all')
    await expect(backend).toHaveValue('ultralytics')
    await expect(page.getByText('4 models', { exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'YOLO11 Segmentation' })).toHaveCount(1)

    await backend.selectOption('all')
    await expect(category).toHaveValue('all')
    await expect(page.getByText('6 models', { exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Mask2Former' })).toHaveCount(1)

    await category.selectOption('instance_segmentation')
    await expect(backend).toHaveValue('all')
    await expect(page.getByText('3 models', { exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'YOLO11 Segmentation' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Mask2Former' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Segment Anything' })).toBeVisible()

    await page.getByRole('button', { name: 'Reset' }).click()
    await expect(filters).toHaveAttribute('aria-expanded', 'true')
    await expect(backend).toHaveValue('ultralytics')
    await expect(category).toHaveValue('object_detection')
    await expect(page.getByText('3 models', { exact: true })).toBeVisible()
    expect(capabilityRequests).toBe(1)
  })

  test('deduplicates families and prioritizes available then experimental capability metadata', async ({ page }) => {
    const availableFamily = {
      ...trainerCapabilities.model_families[5],
      family_id: 'available-sam',
      display_name: 'Available SAM',
      training_status: 'available',
      supported_training_tasks: ['instance_segmentation'],
      local_training_supported: true,
      unavailable_reason_code: null,
      unavailable_reason: null,
    }
    const duplicateMask2Former = { ...trainerCapabilities.model_families[4] }
    await page.route('**/api/trainer/capabilities', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          ...trainerCapabilities,
          model_families: [
            ...trainerCapabilities.model_families,
            duplicateMask2Former,
            availableFamily,
          ],
        }),
      })
    })

    await page.goto('/trainer')
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(page.getByLabel('Backend', { exact: true })).toHaveValue('meta')
    await expect(page.getByLabel('Category', { exact: true })).toHaveValue('instance_segmentation')
    await expect(page.getByRole('heading', { name: 'Available SAM' })).toHaveCount(1)

    await page.getByLabel('Backend', { exact: true }).selectOption('huggingface-transformers')
    await expect(page.getByRole('heading', { name: 'Mask2Former' })).toHaveCount(1)
    await expect(page.getByText('1 model', { exact: true })).toBeVisible()
  })

  test('prioritizes planning-capable metadata over experimental and unsupported capabilities', async ({ page }) => {
    const experimentalFamily = {
      ...trainerCapabilities.model_families[5],
      family_id: 'experimental-sam',
      display_name: 'Experimental SAM',
      framework_id: 'roboflow',
      training_status: 'experimental',
      supported_training_tasks: ['instance_segmentation'],
      experimental: true,
    }
    await page.route('**/api/trainer/capabilities', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          ...trainerCapabilities,
          model_families: [...trainerCapabilities.model_families, experimentalFamily],
        }),
      })
    })

    await page.goto('/trainer')
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(page.getByLabel('Backend', { exact: true })).toHaveValue('ultralytics')
    await expect(page.getByLabel('Category', { exact: true })).toHaveValue('object_detection')
    await expect(page.getByRole('heading', { name: 'YOLO11 Detection' })).toBeVisible()
    await expect(page.getByLabel('Training status: planning_available')).toHaveText('Planning Available')
  })

  test('empty capability data shows a safe state without selectors', async ({ page }) => {
    await page.route('**/api/trainer/capabilities', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ ...trainerCapabilities, model_families: [] }),
      })
    })
    await page.goto('/trainer')
    await expect(page.getByText('No models are currently registered for Trainer.')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Filters', exact: true })).toHaveCount(0)
    await expect(page.getByLabel('Backend', { exact: true })).toHaveCount(0)
    await expect(page.getByLabel('Category', { exact: true })).toHaveCount(0)
  })

  test('malformed capability data without tasks shows a bounded empty result', async ({ page }) => {
    const malformedFamily = {
      ...trainerCapabilities.model_families[5],
      supported_inference_tasks: [],
      supported_training_tasks: [],
    }
    await page.route('**/api/trainer/capabilities', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          ...trainerCapabilities,
          model_families: [malformedFamily],
        }),
      })
    })

    await page.goto('/trainer')
    await expect(page.getByText('1 model', { exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Segment Anything' })).toBeVisible()
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(page.getByLabel('Backend', { exact: true })).toBeVisible()
    await expect(page.getByLabel('Category', { exact: true })).toHaveValue('all')
    await expect(page.getByLabel('Category', { exact: true }).locator('option')).toHaveText([
      'All',
    ])
  })

  test('tabs support keyboard navigation and show honest empty states', async ({ page }) => {
    await page.goto('/trainer')
    const newTraining = page.getByRole('tab', { name: 'New Training' })
    await newTraining.focus()
    await newTraining.press('ArrowRight')
    await expect(page.getByRole('tab', { name: 'Training Runs' })).toBeFocused()
    await expect(page.getByText(/No local runs yet/)).toBeVisible()

    await page.getByRole('tab', { name: 'Training Runs' }).press('ArrowRight')
    await expect(page.getByRole('tab', { name: 'Custom Models' })).toBeFocused()
    await expect(page.getByText(/No trained custom models/)).toBeVisible()

    await page.getByRole('tab', { name: 'Custom Models' }).press('End')
    await expect(page.getByRole('tab', { name: 'Compute' })).toBeFocused()
    await expect(page.getByText(/No compute executors/)).toBeVisible()
  })

  test('bounded fetch failure preserves navigation and Retry reloads once', async ({ page }) => {
    let attempts = 0
    await page.route('**/api/trainer/capabilities', async (route) => {
      attempts += 1
      if (attempts === 1) {
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Trainer capabilities are temporarily unavailable.' }),
        })
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(trainerCapabilities),
      })
    })

    await page.goto('/trainer')
    await expect(page.getByRole('alert')).toContainText(/could not be loaded/i)
    await expect(page.getByRole('link', { name: /Annotator/ })).toBeVisible()
    await page.getByRole('button', { name: 'Retry' }).click()
    await expect(page.getByText('Trainer foundation is available')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Filters', exact: true })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    await expect(page.getByLabel('Backend', { exact: true })).toHaveValue('ultralytics')
    await expect(page.getByLabel('Category', { exact: true })).toHaveValue('object_detection')
    expect(attempts).toBe(2)
  })

  test('narrow Trainer layout has no page-level horizontal overflow', async ({ page }) => {
    await page.setViewportSize({ width: 640, height: 720 })
    await page.goto('/trainer')
    await page.getByRole('button', { name: 'Filters', exact: true }).click()
    const hasOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    )
    expect(hasOverflow).toBe(false)
  })

  test('readiness renders canonical-output states and explicit approval actions', async ({ page }) => {
    const items = [
      {
        image_id: 0,
        stable_id: 'image-reviewed',
        rel_path: 'images/reviewed.png',
        source_domain: 'app_output',
        state: 'ineligible',
        eligible: false,
        selectable: false,
        approval_state: null,
        annotation_count: 1,
        class_count: 1,
        representations: ['boxes'],
        confirmed_empty: false,
        can_approve: true,
        can_confirm_empty: false,
        reason_codes: ['approval_required'],
        reasons: ['Explicit training approval is required.'],
      },
      {
        image_id: 1,
        stable_id: 'image-empty',
        rel_path: 'images/empty.png',
        source_domain: 'app_output',
        state: 'ineligible',
        eligible: false,
        selectable: false,
        approval_state: null,
        annotation_count: 0,
        class_count: 0,
        representations: [],
        confirmed_empty: false,
        can_approve: false,
        can_confirm_empty: true,
        reason_codes: ['approval_required'],
        reasons: ['Explicit training approval is required.'],
      },
    ]
    const report = () => ({
      schema_version: 2,
      dataset_loaded: true,
      annotation_source: 'app_output',
      class_map_digest: 'digest',
      total_images: items.length,
      candidate_images: items.length,
      annotated_images: 1,
      approved_images: items.filter((item) => item.approval_state === 'approved_for_training').length,
      eligible_images: items.filter((item) => item.eligible).length,
      warning_images: 0,
      stale_approval_images: 0,
      confirmed_empty_images: items.filter((item) => item.confirmed_empty).length,
      ineligible_images: items.filter((item) => !item.eligible).length,
      representation_counts: {
        boxes: 1,
        polygons: 0,
        masks: 0,
        confirmed_empty: items.filter((item) => item.confirmed_empty).length,
      },
      ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
      page: 1,
      page_size: 25,
      total_pages: 1,
      items,
    })
    await page.route('**/api/trainer/readiness?**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(report()),
      })
    })
    await page.route(/\/api\/trainer\/images\/\d+\/approval$/, async (route) => {
      const imageId = Number(new URL(route.request().url()).pathname.split('/').at(-2))
      const item = items[imageId]
      if (route.request().method() === 'DELETE') {
        Object.assign(item, {
          state: 'ineligible',
          eligible: false,
          selectable: false,
          approval_state: null,
          confirmed_empty: false,
        })
      } else {
        const body = route.request().postDataJSON() as { state: string }
        Object.assign(item, {
          state: 'eligible',
          eligible: true,
          selectable: true,
          approval_state: body.state,
          confirmed_empty: body.state === 'confirmed_empty',
          reason_codes: [],
          reasons: [],
        })
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ success: true, item }),
      })
    })

    await page.goto('/trainer')
    await expect(page.getByRole('heading', { name: 'Training data' })).toBeVisible()
    await expect(page.getByText(/selected · .*selectable/)).toHaveCount(0)
    await expect(page.getByText('App annotations', { exact: true })).toBeVisible()
    await expect(page.getByText('Source dataset', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Select all' })).toHaveCount(0)
    await expect(page.getByLabel('Number of candidates to select')).toHaveCount(0)
    await page.getByRole('button', { name: 'Approve' }).click()
    await expect(page.getByRole('button', { name: 'Select all' })).toBeVisible()
    await expect(page.getByText('1 available', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Confirm empty' }).click()
    await expect(page.getByText('2 available', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Revoke' }).first().click()
    await expect(page.getByText('1 available', { exact: true })).toBeVisible()
  })

  test('source switching keeps complete-set selections separate and the candidate body bounded', async ({ page }) => {
    const makeItem = (
      index: number,
      source: 'app_output' | 'source_dataset',
      selectable = true,
    ) => ({
      image_id: source === 'app_output' ? index : 100 + index,
      stable_id: `${source}-${index}`,
      rel_path: index < 2
        ? `${index === 0 ? 'train' : 'test'}/images/duplicate.png`
        : `images/candidate-${index.toString().padStart(3, '0')}.png`,
      source_domain: source,
      state: source === 'app_output'
        ? selectable ? 'eligible' : 'invalidated'
        : selectable ? 'selectable' : 'ineligible',
      eligible: selectable,
      selectable,
      approval_state: source === 'app_output' ? 'approved_for_training' : null,
      annotation_count: 1,
      class_count: 1,
      representations: source === 'app_output' ? ['boxes'] : ['masks'],
      confirmed_empty: false,
      can_approve: false,
      can_confirm_empty: false,
      reason_codes: selectable ? [] : ['invalid_geometry'],
      reasons: selectable ? [] : ['Source annotation geometry is invalid.'],
    })
    const appItems = Array.from({ length: 8 }, (_, index) => makeItem(index, 'app_output', index !== 7))
    const sourceItems = Array.from({ length: 8 }, (_, index) => makeItem(index, 'source_dataset', index !== 6))
    const response = (source: 'app_output' | 'source_dataset') => {
      const items = source === 'app_output' ? appItems : sourceItems
      return {
        schema_version: 2,
        dataset_loaded: true,
        annotation_source: source,
        class_map_digest: 'digest',
        total_images: 2500,
        candidate_images: 2500,
        annotated_images: 2500,
        approved_images: source === 'app_output' ? 2499 : 0,
        eligible_images: 2499,
        warning_images: 0,
        stale_approval_images: source === 'app_output' ? 1 : 0,
        confirmed_empty_images: 0,
        ineligible_images: 1,
        representation_counts: {
          boxes: source === 'app_output' ? 2500 : 0,
          polygons: 0,
          masks: source === 'source_dataset' ? 2500 : 0,
          confirmed_empty: 0,
        },
        ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
        page: 1,
        page_size: 25,
        total_pages: 100,
        items,
      }
    }
    await page.route('**/api/trainer/readiness?**', async (route) => {
      const url = new URL(route.request().url())
      const source = (url.searchParams.get('annotation_source') ?? 'app_output') as
        'app_output' | 'source_dataset'
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(response(source)),
      })
    })
    await page.route('**/api/trainer/readiness/selection?**', async (route) => {
      const url = new URL(route.request().url())
      const source = (url.searchParams.get('annotation_source') ?? 'app_output') as
        'app_output' | 'source_dataset'
      const mode = url.searchParams.get('mode') ?? 'all'
      const requested = url.searchParams.get('count')
        ? Number(url.searchParams.get('count'))
        : null
      const available = Array.from(
        { length: 7 },
        (_, index) => `${source}-${index}`,
      )
      const stableIds = mode === 'first_n' && requested !== null
        ? available.slice(0, requested)
        : available
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          annotation_source: source,
          mode,
          requested_count: requested,
          available_selectable: available.length,
          skipped_ineligible: 1,
          stable_ids: stableIds,
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          message: requested !== null && requested > available.length
            ? `Only ${available.length} selectable annotated images are available.`
            : null,
        }),
      })
    })
    let thumbnailRequests = 0
    await page.route(/\/api\/images\/\d+\/thumbnail/, async (route) => {
      thumbnailRequests += 1
      if (new URL(route.request().url()).pathname === '/api/images/106/thumbnail') {
        await route.fulfill({ status: 404, body: 'Preview unavailable.' })
        return
      }
      await route.fallback()
    })

    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/trainer')
    await expect(page.getByRole('button', { name: 'App annotations, 2500 candidates' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Source dataset, 2500 candidates' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Select all' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Clear selection', exact: true })).toBeDisabled()
    await expect(page.getByLabel('Number of candidates to select')).toHaveValue('100')
    await expect(page.getByLabel('Number of candidates to select')).toHaveClass(/appearance:textfield/)
    await page.getByLabel('Number of candidates to select').fill('0')
    await expect(page.getByRole('button', { name: 'Apply', exact: true })).toBeDisabled()
    await expect(page.getByText('Enter a positive whole number.')).toBeVisible()
    await page.getByLabel('Number of candidates to select').fill('100')
    await expect(page.getByRole('img', { name: 'Preview of duplicate.png' }).first()).toBeVisible()
    await expect(page.getByText('duplicate.png', { exact: true })).toHaveCount(2)
    await expect(page.getByText('train/images/', { exact: true })).toBeVisible()
    await expect(page.getByText('test/images/', { exact: true })).toBeVisible()
    await expect(page.getByText(/D:\\|\/e2e\/fixture/)).toHaveCount(0)
    await expect(page.getByRole('img', { name: 'Preview of duplicate.png' }).first()).toHaveAttribute(
      'src',
      /\/api\/images\/0\/thumbnail/,
    )
    await page.getByRole('button', { name: 'Select all' }).click()
    await expect(page.getByText('7 selected', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Clear selection', exact: true })).toBeEnabled()
    await expect(page.getByText(/2,?499 available/)).toBeVisible()
    await expect(page.getByText(/1 ineligible images were not selected/)).toBeVisible()

    await page.getByRole('button', { name: 'Source dataset' }).click()
    await expect(page.getByText('7 selected', { exact: true })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Approve' })).toHaveCount(0)
    await expect(page.getByText(/1 instance · 1 class · Masks/).first()).toBeVisible()
    await expect(page.getByRole('img', { name: 'Preview of duplicate.png' }).first()).toHaveAttribute(
      'src',
      /\/api\/images\/100\/thumbnail/,
    )
    await page.getByLabel('Number of candidates to select').fill('3')
    await page.getByLabel('Number of candidates to select').press('Enter')
    await expect(page.getByText('3 selected', { exact: true })).toBeVisible()
    const sourceViewport = page.getByLabel('Source dataset candidates')
    await sourceViewport.locator('article').nth(6).scrollIntoViewIfNeeded()
    await expect(
      page.getByRole('img', { name: 'Preview unavailable for candidate-006.png' }),
    ).toBeVisible()
    await expect(page.getByLabel('Select duplicate.png in train/images/')).toBeChecked()

    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await expect(page.getByText(/No local runs yet/)).toBeVisible()
    await page.getByRole('tab', { name: 'New Training' }).click()
    await expect(page.getByRole('button', { name: 'Source dataset' })).toHaveAttribute('aria-pressed', 'true')
    await expect(page.getByLabel('Number of candidates to select')).toHaveValue('3')
    await expect(page.getByLabel('Select duplicate.png in train/images/')).toBeChecked()

    await page.getByRole('button', { name: 'App annotations' }).click()
    await expect(page.getByText('7 selected', { exact: true })).toBeVisible()
    await page.getByLabel('Number of candidates to select').fill('100')
    await page.getByLabel('Number of candidates to select').press('Enter')
    await expect(page.getByText('Only 7 selectable annotated images are available.')).toBeVisible()
    await expect(page.getByText('7 selected', { exact: true })).toBeVisible()

    const viewport = page.getByLabel('App annotation candidates')
    await expect(viewport.locator('article')).toHaveCount(8)
    const desktopGrid = await viewport.evaluate((element) => {
      const cards = Array.from(element.querySelectorAll('article'))
      const rects = cards.map((card) => card.getBoundingClientRect())
      const firstTop = rects[0]?.top ?? 0
      return {
        display: getComputedStyle(element).display,
        scrollable: element.scrollHeight > element.clientHeight,
        firstRowCount: rects.filter((rect) => Math.abs(rect.top - firstTop) < 2).length,
      }
    })
    expect(desktopGrid.display).toBe('grid')
    expect(desktopGrid.scrollable).toBe(true)
    expect(desktopGrid.firstRowCount).toBeGreaterThanOrEqual(4)
    expect(desktopGrid.firstRowCount).toBeLessThanOrEqual(5)
    expect(thumbnailRequests).toBeLessThan(25)
    const headingBox = await page.getByRole('heading', { name: 'Training candidates' }).boundingBox()
    const availableBox = await page.getByText(/2,?499 available/).boundingBox()
    const bulkWideBox = await page.getByTestId('training-bulk-actions').boundingBox()
    const subsetWideBox = await page.getByTestId('training-subset-actions').boundingBox()
    expect(headingBox).not.toBeNull()
    expect(availableBox).not.toBeNull()
    expect(bulkWideBox).not.toBeNull()
    expect(subsetWideBox).not.toBeNull()
    expect(availableBox!.x).toBeGreaterThan(headingBox!.x)
    expect(bulkWideBox!.x).toBeGreaterThan(subsetWideBox!.x)

    await page.setViewportSize({ width: 520, height: 900 })
    const bulkBox = await page.getByTestId('training-bulk-actions').boundingBox()
    const subsetBox = await page.getByTestId('training-subset-actions').boundingBox()
    expect(bulkBox).not.toBeNull()
    expect(subsetBox).not.toBeNull()
    expect(bulkBox!.y).toBeGreaterThan(subsetBox!.y)
    const narrowColumns = await viewport.evaluate((element) => {
      const cards = Array.from(element.querySelectorAll('article'))
      const rects = cards.map((card) => card.getBoundingClientRect())
      const firstTop = rects[0]?.top ?? 0
      return rects.filter((rect) => Math.abs(rect.top - firstTop) < 2).length
    })
    expect(narrowColumns).toBe(2)
    expect(await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    )).toBe(false)
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()

    await loadMockDataset(page)
    await page.getByRole('button', { name: 'Trainer' }).click()
    await expect(page.getByRole('button', { name: 'App annotations' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    await expect(page.getByText('7 selected', { exact: true })).toHaveCount(0)
    await expect(page.getByLabel('Number of candidates to select')).toHaveValue('100')
  })

  test('explicit checkpoint download exposes progress, cancel, retry, and verified availability', async ({ page }) => {
    await page.addInitScript(() => {
      const originalSetInterval = window.setInterval.bind(window)
      const originalClearInterval = window.clearInterval.bind(window)
      const tracked = new Map<number, number | undefined>()
      window.setInterval = ((handler: TimerHandler, timeout?: number, ...args: unknown[]) => {
        const id = originalSetInterval(handler, timeout, ...args)
        tracked.set(id, timeout)
        return id
      }) as typeof window.setInterval
      window.clearInterval = ((id?: number) => {
        if (id !== undefined) tracked.delete(id)
        originalClearInterval(id)
      }) as typeof window.clearInterval
      Object.defineProperty(window, '__trainerActivePollingIntervals', {
        configurable: false,
        value: () => [...tracked.values()].filter((delay) => delay === 750).length,
      })
    })
    type AcquisitionStatus = 'missing' | 'downloading' | 'cancelled' | 'available'
    let status: AcquisitionStatus = 'missing'
    let starts = 0
    let checkpointGets = 0
    let downloadingGetsBeforeComplete = Number.POSITIVE_INFINITY
    const item = {
      image_id: 1,
      stable_id: 'checkpoint-candidate',
      rel_path: 'images/checkpoint-candidate.png',
      source_domain: 'app_output',
      state: 'eligible',
      eligible: true,
      selectable: true,
      approval_state: 'approved_for_training',
      annotation_count: 1,
      class_count: 1,
      representations: ['boxes'],
      confirmed_empty: false,
      can_approve: false,
      can_confirm_empty: false,
      reason_codes: [],
      reasons: [],
    }

    const checkpoint = {
      schema_version: 1,
      registry_id: 'builtin:yolo11-detection:nano',
      display_name: 'YOLO11 Nano â€” local',
      checkpoint_kind: 'pytorch_checkpoint',
      framework: 'ultralytics',
      task: 'object_detection',
      family_id: 'yolo11-detection',
      model_size: 'nano',
      file_size_bytes: 5_500_000,
      sha256: 'b'.repeat(64),
      trust_category: 'DOWNLOADED_AND_LOCALLY_HASHED',
      availability_status: 'available',
      compatibility_status: 'compatible',
      checksum_status: 'local_hash_calculated',
      from_scratch: false,
      blocking_reasons: [],
      asset_version: 'v8.3.0',
      expected_sha256: null,
      verification_method: 'post_download_sha256',
      provenance_schema_version: 1,
      acquisition_provenance: null,
    }
    const acquisition = () => ({
      schema_version: 1,
      acquisition_id: status === 'missing' ? null : 'checkpoint-e2e',
      family_id: 'yolo11-detection',
      model_size: 'nano',
      registry_id: 'builtin:yolo11-detection:nano',
      display_name: 'YOLO11 Nano',
      status,
      progress: status === 'available' ? 1 : status === 'downloading' ? 0.5 : 0,
      downloaded_bytes: status === 'available' ? 5_500_000 : status === 'downloading' ? 2_750_000 : 0,
      total_bytes: status === 'missing' || status === 'cancelled' ? null : 5_500_000,
      cancellable: status === 'downloading',
      retryable: status === 'cancelled',
      error_code: null,
      safe_error_message: null,
      checkpoint: status === 'available' ? checkpoint : null,
    })

    await page.route('**/api/trainer/readiness?**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          schema_version: 2,
          dataset_loaded: true,
          annotation_source: 'app_output',
          class_map_digest: 'mock-digest',
          total_images: 1,
          candidate_images: 1,
          annotated_images: 1,
          approved_images: 1,
          eligible_images: 1,
          warning_images: 0,
          stale_approval_images: 0,
          confirmed_empty_images: 0,
          ineligible_images: 0,
          representation_counts: {
            boxes: 1,
            polygons: 0,
            masks: 0,
            confirmed_empty: 0,
          },
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          page: 1,
          page_size: 25,
          total_pages: 1,
          items: [item],
        }),
      })
    })
    await page.route('**/api/trainer/readiness/selection?**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          annotation_source: 'app_output',
          mode: 'all',
          requested_count: null,
          available_selectable: 1,
          skipped_ineligible: 0,
          stable_ids: [item.stable_id],
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          message: null,
        }),
      })
    })
    await page.route('**/api/trainer/base-checkpoints**', async (route) => {
      const request = route.request()
      const pathname = new URL(request.url()).pathname
      if (pathname === '/api/trainer/base-checkpoints' && request.method() === 'GET') {
        checkpointGets += 1
        if (status === 'downloading' && Number.isFinite(downloadingGetsBeforeComplete)) {
          if (downloadingGetsBeforeComplete <= 0) {
            status = 'available'
          } else {
            downloadingGetsBeforeComplete -= 1
          }
        }
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            schema_version: 1,
            family_id: 'yolo11-detection',
            download_available: true,
            checkpoints: status === 'available' ? [checkpoint] : [],
            acquisitions: [acquisition()],
          }),
        })
        return
      }
      if (pathname === '/api/trainer/base-checkpoints/acquire' && request.method() === 'POST') {
        starts += 1
        status = 'downloading'
        if (starts > 1) downloadingGetsBeforeComplete = 1
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(acquisition()),
        })
        return
      }
      if (
        pathname === '/api/trainer/base-checkpoints/acquire/nano'
        && request.method() === 'DELETE'
      ) {
        status = 'cancelled'
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(acquisition()),
        })
        return
      }
      await route.fallback()
    })

    await page.goto('/trainer')
    await page.getByRole('button', { name: 'Select YOLO11 Detection' }).click()
    await page.getByRole('button', { name: 'Select all' }).click()
    await page.getByRole('button', { name: 'Validate training draft' }).click()

    await expect(page.getByText('No compatible local checkpoint is available.')).toBeVisible()
    await page.getByRole('button', { name: 'Download Nano checkpoint' }).click()
    await expect(page.getByLabel('Checkpoint download progress')).toBeVisible()
    await expect.poll(() => page.evaluate(() => (
      (window as Window & {
        __trainerActivePollingIntervals: () => number
      }).__trainerActivePollingIntervals()
    ))).toBe(1)
    await expect(page.getByText(/2.62 MB of 5.25 MB/)).toBeVisible()
    await page.getByRole('button', { name: 'Cancel download' }).click()
    await expect(page.getByText('The previous download was cancelled.')).toBeVisible()
    await page.getByRole('button', { name: 'Retry YOLO11 Nano download' }).click()

    await expect(page.getByLabel('Base checkpoint')).toHaveValue(
      'builtin:yolo11-detection:nano',
    )
    await expect(page.getByText('No compatible local checkpoint is available.')).toHaveCount(0)
    expect(starts).toBe(2)
    await expect.poll(() => page.evaluate(() => (
      (window as Window & {
        __trainerActivePollingIntervals: () => number
      }).__trainerActivePollingIntervals()
    ))).toBe(0)
    const terminalGetCount = checkpointGets
    await page.waitForTimeout(1_600)
    expect(checkpointGets).toBe(terminalGetCount)

    await page.goto('/annotate')
    await expect.poll(() => page.evaluate(() => (
      (window as Window & {
        __trainerActivePollingIntervals: () => number
      }).__trainerActivePollingIntervals()
    ))).toBe(0)
  })

  test('Phase 1D-A plans and finalizes an inert mounted-session specification', async ({ page }) => {
    const items = Array.from({ length: 10 }, (_, index) => ({
      image_id: index,
      stable_id: `snapshot-candidate-${index}`,
      rel_path: `images/candidate-${index}.png`,
      source_domain: 'app_output',
      state: 'eligible',
      eligible: true,
      selectable: true,
      approval_state: 'approved_for_training',
      annotation_count: 2,
      class_count: 1,
      representations: ['boxes'],
      confirmed_empty: false,
      can_approve: false,
      can_confirm_empty: false,
      reason_codes: [],
      reasons: [],
    }))
    await page.route('**/api/trainer/readiness?**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          schema_version: 2,
          dataset_loaded: true,
          annotation_source: 'app_output',
          class_map_digest: 'mock-digest',
          total_images: 10,
          candidate_images: 10,
          annotated_images: 10,
          approved_images: 10,
          eligible_images: 10,
          warning_images: 0,
          stale_approval_images: 0,
          confirmed_empty_images: 0,
          ineligible_images: 0,
          representation_counts: {
            boxes: 10,
            polygons: 0,
            masks: 0,
            confirmed_empty: 0,
          },
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          page: 1,
          page_size: 25,
          total_pages: 1,
          items,
        }),
      })
    })
    await page.route('**/api/trainer/readiness/selection?**', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          annotation_source: 'app_output',
          mode: 'all',
          requested_count: null,
          available_selectable: 10,
          skipped_ineligible: 0,
          stable_ids: items.map((item) => item.stable_id),
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          message: null,
        }),
      })
    })

    let finalizeRequests = 0
    let materializeRequests = 0
    await page.route('**/api/trainer/snapshot-specification/validate', async (route) => {
      finalizeRequests += 1
      await route.fallback()
    })
    await page.route('**/api/trainer/snapshots/materialize', async (route) => {
      materializeRequests += 1
      await route.fallback()
    })

    await page.goto('/trainer')
    await expect(page.getByRole('heading', { name: 'Split and snapshot plan' })).toHaveCount(0)
    await expect(page.getByText(/Select a supported training model/)).toBeVisible()
    await page.getByRole('button', { name: 'Select YOLO11 Detection' }).click()
    await page.getByRole('button', { name: 'Select all' }).click()
    await page.getByRole('button', { name: 'Validate training draft' }).click()

    await expect(page.getByRole('heading', { name: 'Split and snapshot plan' })).toBeVisible()
    await expect(page.getByLabel('Split policy')).toHaveValue('generated_deterministic')
    await expect(page.getByLabel('Validation percent')).toHaveValue('20')
    await expect(page.getByLabel('Deterministic seed')).toHaveValue('42')
    await expect(page.getByLabel('Base checkpoint')).toHaveValue(
      'builtin:yolo11-detection:nano',
    )
    await expect(page.getByText('8', { exact: true }).first()).toBeVisible()
    await expect(page.getByText('2', { exact: true }).first()).toBeVisible()
    await expect(page.getByRole('columnheader', { name: 'Val instances' })).toBeVisible()
    await expect(page.getByText(/RARE_CLASS:/)).toBeVisible()
    await expect(page.getByText('Disk preflight passed.')).toBeVisible()
    await expect(page.getByText('Checksum', { exact: true })).toBeVisible()
    await expect(page.getByText('Local Hash Calculated', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: /download/i })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Finalize snapshot specification' })).toBeEnabled()
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()

    await page.getByRole('button', { name: 'Finalize snapshot specification' }).click()
    await expect(page.getByText('Snapshot specification finalized')).toBeVisible()
    await expect(page.getByText('Ready for immutable snapshot materialization.')).toBeVisible()
    expect(finalizeRequests).toBe(1)

    await expect(page.getByRole('heading', { name: 'Immutable snapshot' })).toBeVisible()
    await page.getByRole('button', { name: 'Create immutable snapshot' }).click()
    const confirmation = page.getByRole('dialog', { name: 'Create immutable snapshot?' })
    await expect(confirmation).toBeVisible()
    await expect(confirmation.getByText(/10 images/)).toBeVisible()
    await expect(confirmation.getByText(/No model will be loaded/)).toBeVisible()
    await confirmation.getByRole('button', { name: 'Confirm and create' }).click()
    expect(materializeRequests).toBe(1)
    await expect(page.getByText(/Creating immutable snapshot|Snapshot ready/)).toBeVisible()

    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await page.getByRole('tab', { name: 'New Training' }).click()
    await expect(page.getByText('Snapshot specification finalized')).toBeVisible()
    await expect(page.getByText('Snapshot ready')).toBeVisible()
    await expect(page.getByText('Verified', { exact: true }).last()).toBeVisible()
    await page.getByRole('button', { name: 'Verify integrity' }).click()
    await expect(page.getByText(/Integrity verified: 26 files/)).toBeVisible()
    await expect(page.getByText(/D:\\|\/snapshots\//)).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()

    await expect(page.getByRole('heading', { name: 'Local YOLO11 Detection training' })).toBeVisible()
    await expect(page.getByText(/active SAM 3 inference model must be explicitly unloaded/)).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start local training' })).toBeEnabled()
    await page.getByRole('button', { name: 'Start local training' }).click()
    const trainingReview = page.getByRole('dialog', { name: 'Review local training' })
    await expect(trainingReview.getByText(/YOLO11 Detection/)).toBeVisible()
    await expect(trainingReview.getByText(/No automatic Model Lake registration/)).toBeVisible()
    await expect(trainingReview.getByText(/will not reload automatically/)).toBeVisible()
    await trainingReview.getByRole('button', { name: 'Unload model and start training' }).click()
    await expect(page.getByText(/Training YOLO11 Detection|Training completed/)).toBeVisible()
    await expect(page.getByText('Training completed')).toBeVisible()
    await expect(page.getByText(/not been evaluated independently, registered in Model Lake, or activated/)).toBeVisible()
    await expect(page.getByText('Verified', { exact: true }).last()).toBeVisible()

    await expect(page.getByRole('heading', { name: 'Local execution validation' })).toBeVisible()
    await expect(page.getByText(/Real local training would require unloading the active SAM 3 model/)).toBeVisible()
    await page.getByRole('button', { name: 'Validate local execution' }).click()
    const dryRunConfirmation = page.getByRole('dialog', { name: 'Validate local execution?' })
    await expect(dryRunConfirmation.getByText(/No model will be loaded/)).toBeVisible()
    await expect(dryRunConfirmation.getByText(/No checkpoint will be deserialized/)).toBeVisible()
    await expect(dryRunConfirmation.getByText(/No GPU lease will be acquired/)).toBeVisible()
    await expect(dryRunConfirmation.getByText(/No training will occur/)).toBeVisible()
    await dryRunConfirmation.getByRole('button', { name: 'Confirm dry run' }).click()
    await expect(page.getByText(/Execution dry run in progress|Execution dry run completed/)).toBeVisible()
    await expect(page.getByText('Heartbeat: Healthy')).toBeVisible()
    await expect(page.getByText('Execution dry run completed')).toBeVisible()
    await expect(page.getByText(/No model training was performed/).first()).toBeVisible()

    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await expect(page.getByRole('heading', { name: 'Training Runs' })).toBeVisible()
    await expect(page.getByText(/Execution dry run mock-run/)).toBeVisible()
    await expect(page.getByText('Execution', { exact: true })).toBeVisible()
    await expect(page.getByText('Execution dry run', { exact: true })).toBeVisible()
    await expect(page.getByText(/D:\\|\/runs\//)).toHaveCount(0)

    await page.evaluate(async (snapshotId) => {
      const created = await fetch('/api/trainer/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          snapshot_id: snapshotId,
          model_family_id: 'yolo11-detection',
          training_adapter_id: 'ultralytics-yolo-detection',
          executor_id: 'local',
          execution_mode: 'structured_dry_run',
        }),
      }).then((response) => response.json())
      await fetch(`/api/trainer/runs/${created.run_id}/start-dry-run`, {
        method: 'POST',
      })
    }, `snapshot-${'e'.repeat(24)}`)
    await page.getByRole('button', { name: 'Refresh' }).click()
    const activeRun = page.getByRole('article')
    await expect(activeRun.locator('span').filter({ hasText: /^Running$/ })).toBeVisible()
    await activeRun.getByRole('button', { name: 'Cancel' }).click()
    await expect(activeRun.locator('span').filter({ hasText: /^Cancelled$/ })).toBeVisible()
    await activeRun.getByRole('button', { name: 'Show bounded log tail' }).click()
    await expect(activeRun.getByText('bounded safe log tail')).toBeVisible()
    await activeRun.getByRole('button', { name: 'Retry' }).click()
    await expect(activeRun.locator('span').filter({ hasText: /^(Running|Completed)$/ })).toBeVisible()
    await expect(activeRun.locator('span').filter({ hasText: /^Completed$/ })).toBeVisible()
    await expect(activeRun.getByText('Attempts').locator('..')).toContainText('2')
    await expect(activeRun.getByText(/No model training was performed/).last()).toBeVisible()
    await page.getByRole('tab', { name: 'New Training' }).click()

    await page.getByLabel('Deterministic seed').fill('43')
    await expect(page.getByText('Finalized specification is stale')).toBeVisible()
    await expect(page.getByText(/changed/).last()).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeDisabled()

    await page.setViewportSize({ width: 520, height: 900 })
    await page.reload()
    await expect(page.getByText('Snapshot ready')).toBeVisible()
    await expect(page.getByText(`snapshot-${'e'.repeat(24)}`)).toBeVisible()
    await page.getByRole('tab', { name: 'Training Runs' }).click()
    await expect(page.getByText(/Execution dry run mock-run/)).toBeVisible()
    await expect(
      page.getByRole('article').locator('span').filter({ hasText: /^Completed$/ }),
    ).toBeVisible()
    expect(await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    )).toBe(false)
  })
})
