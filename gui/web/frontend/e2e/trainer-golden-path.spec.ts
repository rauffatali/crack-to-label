import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const MODEL_NAME = 'Trainer E2E Baseline'
const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

const recommendationResponse = {
  schema_version: 1,
  state: 'READY',
  recommended_parameters: {
    device: 'cpu', batch_size: 4, image_size: 640, workers: 0, amp: false,
    epochs: 100, validation_percent: 20, seed: 42, pretrained: true,
    model_size: 'nano', base_model_family: 'YOLO11', patience: 50,
  },
  detected_hardware: {
    platform: 'e2e', cpu_count: 4,
    total_memory_bytes: 8 * 1024 ** 3, available_memory_bytes: 4 * 1024 ** 3,
    accelerator: { kind: 'cpu', name: 'Mock CPU', availability: 'available', total_memory_bytes: null, free_memory_bytes: null },
  },
  rationale: ['Deterministic E2E recommendation.'], warnings: [], user_override_allowed: true,
} as const

async function installNavigationDiagnostics(page: Page) {
  await page.addInitScript(() => {
    for (const name of ['pushState', 'replaceState'] as const) {
      const original = history[name]
      history[name] = function (...args: Parameters<History[typeof name]>) {
        const target = String(args[2] ?? '')
        console.info(`[trainer-nav:${name}] ${location.pathname} -> ${target}\n${new Error('navigation source').stack ?? ''}`)
        return original.apply(this, args)
      } as History[typeof name]
    }
  })
  page.on('console', (message) => {
    if (message.text().startsWith('[trainer-nav:')) console.log(message.text())
  })
}

function readinessItems() {
  return Array.from({ length: 10 }, (_, index) => ({
    image_id: index, stable_id: `e2e-trainer-candidate-${index}`,
    rel_path: `images/candidate-${index}.png`, source_domain: 'app_output',
    state: 'eligible', eligible: true, selectable: true,
    approval_state: 'approved_for_training', annotation_count: 2, class_count: 1,
    representations: ['boxes'], confirmed_empty: false,
    can_approve: false, can_confirm_empty: false, reason_codes: [], reasons: [],
  }))
}

async function installCurrentAncillaryMocks(page: Page) {
  await page.route('**/api/miirag/workflow-state', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      schema_version: 1, state: 'NOT_CONFIGURED', title: 'Human Loop not configured',
      description: 'Human Loop is optional for this dataset.', action: 'configure',
      action_label: 'Configure Human Loop', destination: '/human-loop', dataset_available: true,
      dataset_loaded: true, dataset_path: DATASET_PATH, human_loop_enabled: false,
      active_model_id: null, candidate_model_id: null, feedback_count: 0, feedback_target: 10,
      review_session: null, training_run_id: null, training_run_status: null, pending_handoff: null,
      campaign_id: null, campaign_dataset_count: 0, campaign_remaining: 0,
      campaign_current_dataset_compatible: null, campaign_current_dataset_enrolled: false,
    }) })
  })
  await page.route('**/api/annotations/review-index', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ images: [], total_images: 0, unresolved_images: 0 }) })
  })
  await page.route('**/api/trainer/preparation-progress', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      active: false, operation: null, stage: null, processed: null, total: null,
      current: null, started_at: null, updated_at: null, completed_at: null, success: null,
    }) })
  })
  await page.route('**/api/trainer/adapters/ultralytics-yolo-detection/recommendation', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(recommendationResponse) })
  })
  await page.route('**/api/trainer/snapshots/*/execution-configuration', async (route) => {
    const snapshotId = new URL(route.request().url()).pathname.split('/').at(-2) ?? ''
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      schema_version: 1,
      snapshot_id: snapshotId,
      specification_digest: `sha256:${'e'.repeat(64)}`,
      model_family_id: 'yolo11-detection',
      training_adapter_id: 'ultralytics-yolo-detection',
      parameters: recommendationResponse.recommended_parameters,
      checkpoint_reference_id: 'builtin:yolo11-detection:nano',
      checkpoint: {
        registry_id: 'builtin:yolo11-detection:nano',
        display_name: 'YOLO11 Nano — local',
        family_id: 'yolo11-detection',
        model_size: 'nano',
      },
    }) })
  })
}

async function installTrainerGoldenReadiness(page: Page) {
  const items = readinessItems()
  await page.route('**/api/trainer/readiness?**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      schema_version: 2, dataset_loaded: true, annotation_source: 'app_output',
      class_map_digest: 'trainer-e2e-digest', total_images: items.length,
      candidate_images: items.length, annotated_images: items.length, approved_images: items.length,
      approvable_images: 0, revokable_images: items.length,
      eligible_images: items.length, warning_images: 0, stale_approval_images: 0,
      confirmed_empty_images: 0, ineligible_images: 0,
      representation_counts: { boxes: items.length, polygons: 0, masks: 0, confirmed_empty: 0 },
      ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
      page: 1, page_size: 25, total_pages: 1, items,
    }) })
  })
  await page.route('**/api/trainer/readiness/selection?**', async (route) => {
    const url = new URL(route.request().url())
    const mode = url.searchParams.get('mode') ?? 'all'
    const requested = url.searchParams.get('count') ? Number(url.searchParams.get('count')) : null
    const allIds = items.map((item) => item.stable_id)
    const stableIds = mode === 'first_n' && requested != null ? allIds.slice(0, requested) : allIds
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      annotation_source: 'app_output', mode, requested_count: requested,
      available_selectable: allIds.length, skipped_ineligible: 0, stable_ids: stableIds,
      ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 }, message: null,
    }) })
  })
}

async function loadDatasetAndOpenTrainer(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
  await page.getByRole('button', { name: /Open Trainer/i }).click()
  await page.waitForURL('**/trainer')
}

async function selectYolo11AndContinue(page: Page) {
  const card = page.getByRole('article').filter({ has: page.getByRole('heading', { name: 'YOLO11 Detection' }) })
  const modelButton = card.getByRole('button')
  await expect(modelButton).toHaveAttribute('aria-pressed', 'false')
  await modelButton.click()
  await expect(modelButton).toHaveAttribute('aria-pressed', 'true')
  await expect(modelButton).toHaveText('Selected model')
  const continueButton = page.getByRole('button', { name: /^Continue/ }).last()
  await expect(continueButton).toBeVisible()
  await expect(continueButton).toBeEnabled()
  await continueButton.click()
  await expect(page.getByText(/Viewing step 3 of 5/i)).toBeVisible()
}

test.describe('Trainer golden path', () => {
  test.beforeEach(async ({ page }) => {
    await installNavigationDiagnostics(page)
    await installMockBackend(page)
    await installCurrentAncillaryMocks(page)
    await installTrainerGoldenReadiness(page)
  })

  test('bulk Saved App Output approval requires an explicit count confirmation', async ({ page }) => {
    const baseItems = readinessItems()
    let approved = false
    let receivedBulkCount: number | null = null

    await page.route('**/api/trainer/readiness?**', async (route) => {
      const source = new URL(route.request().url()).searchParams.get('annotation_source') ?? 'app_output'
      if (source !== 'app_output') {
        await route.fallback()
        return
      }
      const items = baseItems.map((item) => ({
        ...item,
        state: approved ? 'selectable' : 'ineligible',
        eligible: approved,
        selectable: approved,
        approval_state: approved ? 'approved_for_training' : null,
        can_approve: !approved,
        reason_codes: approved ? [] : ['approval_required'],
        reasons: approved ? [] : ['Explicit training approval is required.'],
      }))
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          schema_version: 2,
          dataset_loaded: true,
          annotation_source: 'app_output',
          class_map_digest: 'trainer-e2e-digest',
          total_images: items.length,
          candidate_images: items.length,
          annotated_images: items.length,
          approved_images: approved ? items.length : 0,
          approvable_images: approved ? 0 : items.length,
          revokable_images: approved ? items.length : 0,
          eligible_images: approved ? items.length : 0,
          warning_images: 0,
          stale_approval_images: 0,
          confirmed_empty_images: 0,
          ineligible_images: approved ? 0 : items.length,
          representation_counts: { boxes: items.length, polygons: 0, masks: 0, confirmed_empty: 0 },
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          page: 1,
          page_size: 25,
          total_pages: 1,
          items,
        }),
      })
    })
    await page.route('**/api/trainer/readiness/bulk-approval', async (route) => {
      const body = route.request().postDataJSON() as {
        action: string
        expected_count: number
        confirmation: boolean
      }
      receivedBulkCount = body.expected_count
      expect(body.action).toBe('approve')
      expect(body.confirmation).toBe(true)
      expect(body.expected_count).toBe(baseItems.length)
      approved = true
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          success: true,
          action: 'approve',
          expected_count: baseItems.length,
          affected_count: baseItems.length,
          message: `Approved ${baseItems.length} Saved App Output image(s).`,
        }),
      })
    })

    await loadDatasetAndOpenTrainer(page)
    const startTraining = page.getByRole('button', { name: /Start new training/i }).first()
    await startTraining.click()
    await page.getByLabel('Model display name').fill('Bulk approval regression')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()
    await selectYolo11AndContinue(page)

    const bulkApprove = page.getByRole('button', { name: /Approve all reviewed (10)/ })
    await expect(bulkApprove).toBeVisible()
    await bulkApprove.click()

    const confirmation = page.getByRole('alertdialog', { name: 'Confirm bulk training approval' })
    await expect(confirmation).toContainText('Approve 10 reviewed Saved App Output images for training?')
    expect(receivedBulkCount).toBeNull()
    await confirmation.getByRole('button', { name: 'Confirm' }).click()

    await expect(page.getByRole('button', { name: /Revoke approvals (10)/ })).toBeEnabled()
    expect(receivedBulkCount).toBe(10)
  })

  test('failed split preparation shows actionable exclusion counts and affected images', async ({ page }) => {
    await page.route('**/api/trainer/split/plan', async (route) => {
      await route.fulfill({
        status: 422,
        contentType: 'application/json',
        body: JSON.stringify({
          detail: {
            code: 'SNAPSHOT_PREFLIGHT_BLOCKED',
            message: 'At least two non-test, distinct compatible images are required.',
            preflight: {
              selected_images: 10,
              compatible_images: 10,
              usable_images: 1,
              excluded_images: 9,
              test_split_excluded: 8,
              duplicate_content_excluded: 1,
              exclusion_preview: [
                {
                  stable_id: 'protected-id',
                  rel_path: 'test/images/protected.png',
                  original_split: 'test',
                  reason_code: 'TEST_SPLIT_EXCLUDED',
                },
                {
                  stable_id: 'duplicate-id',
                  rel_path: 'images/duplicate.png',
                  original_split: null,
                  reason_code: 'DUPLICATE_IMAGE_CONTENT',
                },
              ],
              exclusion_preview_truncated: false,
            },
          },
        }),
      })
    })

    await loadDatasetAndOpenTrainer(page)
    const startTraining = page.getByRole('button', { name: /Start new training/i }).first()
    await startTraining.click()
    await page.getByLabel('Model display name').fill('Preflight regression')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()
    await selectYolo11AndContinue(page)
    await page.getByRole('button', { name: 'Select all' }).click()
    await page.getByRole('button', { name: 'Validate training draft' }).click()
    await expect(page.getByText('Draft is ready for split and snapshot planning.')).toBeVisible()
    await page.getByRole('button', { name: /^Continue/ }).click()
    await expect(page.getByText(/Viewing step 4 of 5/i)).toBeVisible()

    const summary = page.getByTestId('trainer-split-preflight-summary')
    await expect(summary).toBeVisible()
    await expect(summary).toContainText('Protected test excluded')
    await expect(summary).toContainText('Duplicate image content excluded')
    await expect(summary).toContainText('test/images/protected.png')
    await expect(summary).toContainText('images/duplicate.png')
    await expect(summary).toContainText(/Usable for train\/validation split\s*1/)
  })

  test('split controls stay locked while preparation is in flight', async ({ page }) => {
    let releasePreparation: (() => void) | null = null
    const preparationGate = new Promise<void>((resolve) => {
      releasePreparation = resolve
    })
    await page.route('**/api/trainer/split/plan', async (route) => {
      await preparationGate
      await route.fallback()
    })

    await loadDatasetAndOpenTrainer(page)
    const startTraining = page.getByRole('button', { name: /Start new training/i }).first()
    await startTraining.click()
    await page.getByLabel('Model display name').fill('Split lock regression')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()
    await selectYolo11AndContinue(page)
    await page.getByRole('button', { name: 'Select all' }).click()
    await page.getByRole('button', { name: 'Validate training draft' }).click()
    await expect(page.getByText('Draft is ready for split and snapshot planning.')).toBeVisible()
    await page.getByRole('button', { name: /^Continue/ }).click()
    await expect(page.getByText(/Viewing step 4 of 5/i)).toBeVisible()

    await expect(page.getByTestId('trainer-split-controls-locked')).toBeVisible()
    await expect(page.getByLabel('Split policy')).toBeDisabled()
    await expect(page.getByLabel('Validation percent')).toBeDisabled()
    await expect(page.getByLabel('Deterministic seed')).toBeDisabled()
    await expect(page.getByLabel('Base checkpoint')).toBeDisabled()
    const policyBefore = await page.getByLabel('Split policy').inputValue()

    releasePreparation?.()

    await expect(page.getByTestId('trainer-split-controls-locked')).toHaveCount(0)
    await expect(page.getByLabel('Split policy')).toBeEnabled()
    await expect(page.getByLabel('Validation percent')).toBeEnabled()
    await expect(page.getByLabel('Deterministic seed')).toBeEnabled()
    await expect(page.getByLabel('Base checkpoint')).toBeEnabled()
    await expect(page.getByLabel('Split policy')).toHaveValue(policyBefore)
  })

  test('Setup → Trainer wizard → immutable snapshot → local training → completed model', async ({ page }) => {
    const criticalRequests: string[] = []
    await page.route('**/api/trainer/**', async (route) => {
      const request = route.request(); const path = new URL(request.url()).pathname
      if (request.method() === 'POST' && (
        path === '/api/trainer/draft/validate' || path === '/api/trainer/snapshot-specification/validate'
        || path === '/api/trainer/snapshots/materialize' || path === '/api/trainer/local-training-preflight'
        || path === '/api/trainer/runs' || path.endsWith('/start-local-training')
      )) criticalRequests.push(path)
      await route.fallback()
    })

    await loadDatasetAndOpenTrainer(page)
    await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()
    const startTraining = page.getByRole('button', { name: /Start new training/i }).first()
    await expect(startTraining).toBeVisible(); await expect(startTraining).toBeEnabled(); await startTraining.click()
    await expect(page.getByText(/Viewing step 1 of 5/i)).toBeVisible()
    await page.getByLabel('Model display name').fill(MODEL_NAME)
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()
    await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
    await expect(page).toHaveURL(/\/trainer$/)
    await selectYolo11AndContinue(page)

    await page.getByRole('button', { name: 'Select all' }).click()
    await expect(page.getByText('10 selected', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Validate training draft' }).click()
    await expect(page.getByText('Draft is ready for split and snapshot planning.')).toBeVisible()
    await page.getByRole('button', { name: /^Continue/ }).click()
    await expect(page.getByText(/Viewing step 4 of 5/i)).toBeVisible()
    await expect(page.getByLabel('Base checkpoint')).toHaveValue('builtin:yolo11-detection:nano')
    await page.getByRole('button', { name: 'Finalize snapshot specification' }).click()
    const createSnapshotButton = page.getByRole('button', { name: 'Create training snapshot' })
    await expect(createSnapshotButton).toBeVisible()
    await expect(createSnapshotButton).toBeEnabled()
    await createSnapshotButton.click()
    const snapshotDialog = page.getByRole('dialog', { name: 'Create training snapshot?' })
    await expect(snapshotDialog).toBeVisible(); await expect(snapshotDialog.getByText(/10 selected images/)).toBeVisible()
    await snapshotDialog.getByRole('button', { name: 'Create snapshot' }).click()
    await expect(page.getByText(/Viewing step 5 of 5/i)).toBeVisible({ timeout: 20_000 })
    await expect(page.getByRole('heading', { name: 'Local YOLO11 Detection training' })).toBeVisible()
    await page.getByRole('button', { name: 'Start local training' }).click()
    const trainingDialog = page.getByRole('dialog', { name: 'Review local training' })
    await expect(trainingDialog).toBeVisible()
    await expect(trainingDialog.getByText(/No automatic Model Lake registration/)).toBeVisible()
    await trainingDialog.getByRole('button', { name: 'Unload model and start training' }).click()
    await expect(page.getByText('Training completed')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('Verified', { exact: true }).last()).toBeVisible()
    await expect(page.getByText(/This checkpoint has not been evaluated independently, registered in Model Lake, or activated\./i)).toBeVisible()
    await page.getByRole('button', { name: 'Back to models' }).click()
    await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()
    expect(criticalRequests).toContain('/api/trainer/draft/validate')
    expect(criticalRequests).toContain('/api/trainer/snapshot-specification/validate')
    expect(criticalRequests).toContain('/api/trainer/snapshots/materialize')
    expect(criticalRequests).toContain('/api/trainer/runs')
    expect(criticalRequests.some((path) => path.endsWith('/start-local-training'))).toBe(true)
  })
})