import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const MODEL_NAME = 'Trainer E2E Baseline'
const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

function readinessItems() {
  return Array.from({ length: 10 }, (_, index) => ({
    image_id: index,
    stable_id: `e2e-trainer-candidate-${index}`,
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
}

async function installCurrentAnnotatorBootstrap(page: Page) {
  // AnnotatorEntryGate now verifies the process-local backend dataset before it
  // renders Annotator. Keep the golden-path mock aligned with that authoritative
  // session contract so a backend/UI drift cannot be hidden by navigation alone.
  await page.route('**/api/miirag/workflow-state', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        schema_version: 2,
        dataset_available: true,
        dataset_loaded: true,
        dataset_path: DATASET_PATH,
        human_loop_enabled: false,
        active_model_id: null,
        candidate_model_id: null,
        feedback_count: 0,
        feedback_target: 0,
        review_session: null,
        pending_handoff: null,
        training_run_id: null,
        training_run_status: null,
        campaign_id: null,
        campaign_dataset_count: 0,
        campaign_remaining: 0,
        campaign_current_dataset_compatible: null,
        campaign_current_dataset_enrolled: false,
        state: 'NO_ACTIVE_MODEL',
        recommended_action: null,
      }),
    })
  })

  await page.route('**/api/annotations/review-index', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        images: [{
          image_id: 1,
          rel_path: 'images/tiny.png',
          labels: [],
          severities: [],
          confidences: [],
          has_needs_review: false,
          has_unresolved_review: false,
          has_reviewed: false,
        }],
        total_images: 1,
        unresolved_images: 0,
      }),
    })
  })
}

async function installTrainerGoldenReadiness(page: Page) {
  const items = readinessItems()

  await page.route('**/api/trainer/readiness?**', async (route) => {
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
        approved_images: items.length,
        eligible_images: items.length,
        warning_images: 0,
        stale_approval_images: 0,
        confirmed_empty_images: 0,
        ineligible_images: 0,
        representation_counts: {
          boxes: items.length,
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
    const url = new URL(route.request().url())
    const mode = url.searchParams.get('mode') ?? 'all'
    const requested = url.searchParams.get('count')
      ? Number(url.searchParams.get('count'))
      : null
    const allIds = items.map((item) => item.stable_id)
    const stableIds = mode === 'first_n' && requested != null
      ? allIds.slice(0, requested)
      : allIds

    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        annotation_source: 'app_output',
        mode,
        requested_count: requested,
        available_selectable: allIds.length,
        skipped_ineligible: 0,
        stable_ids: stableIds,
        ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
        message: null,
      }),
    })
  })
}

async function loadDatasetFromSetup(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await expect(page.getByText(/tiny\.png/).first()).toBeVisible()
}

test.describe('Trainer golden path', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
    await installCurrentAnnotatorBootstrap(page)
    await installTrainerGoldenReadiness(page)
  })

  test('Setup → Trainer wizard → immutable snapshot → local training → completed model', async ({ page }) => {
    const criticalRequests: string[] = []
    await page.route('**/api/trainer/**', async (route) => {
      const request = route.request()
      const path = new URL(request.url()).pathname
      if (
        request.method() === 'POST'
        && (
          path === '/api/trainer/draft/validate'
          || path === '/api/trainer/snapshot-specification/validate'
          || path === '/api/trainer/snapshots/materialize'
          || path === '/api/trainer/local-training-preflight'
          || path === '/api/trainer/runs'
          || path.endsWith('/start-local-training')
        )
      ) {
        criticalRequests.push(path)
      }
      await route.fallback()
    })

    await loadDatasetFromSetup(page)

    await page.getByRole('button', { name: 'Trainer' }).click()
    await page.waitForURL('**/trainer')
    await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()

    await page.getByRole('button', { name: /Start new training/i }).first().click()
    await expect(page.getByText(/Viewing step 1 of 5/i)).toBeVisible()

    await page.getByLabel('Model display name').fill(MODEL_NAME)
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()

    await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
    await page.getByRole('button', { name: 'Select YOLO11 Detection' }).click()
    await page.getByRole('button', { name: 'Continue →' }).click()

    await expect(page.getByText(/Viewing step 3 of 5/i)).toBeVisible()
    await expect(page.getByText(/Use recommended/)).toBeVisible()
    await page.getByRole('button', { name: 'Select all' }).click()
    await expect(page.getByText('10 selected', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Validate training draft' }).click()
    await expect(page.getByRole('heading', { name: 'Split and snapshot plan' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue →' }).click()

    await expect(page.getByText(/Viewing step 4 of 5/i)).toBeVisible()
    await expect(page.getByLabel('Base checkpoint')).toHaveValue('builtin:yolo11-detection:nano')
    await page.getByRole('button', { name: 'Finalize snapshot specification' }).click()
    await expect(page.getByText('Snapshot specification finalized')).toBeVisible()

    await page.getByRole('button', { name: 'Create immutable snapshot' }).click()
    const snapshotDialog = page.getByRole('dialog', { name: 'Create immutable snapshot?' })
    await expect(snapshotDialog).toBeVisible()
    await expect(snapshotDialog.getByText(/10 images/)).toBeVisible()
    await snapshotDialog.getByRole('button', { name: 'Confirm and create' }).click()

    await expect(page.getByText(/Snapshot ready/)).toBeVisible({ timeout: 20_000 })
    await expect(page.getByText(/Viewing step 5 of 5/i)).toBeVisible({ timeout: 20_000 })
    await expect(page.getByRole('heading', { name: 'Local YOLO11 Detection training' })).toBeVisible()

    await page.getByRole('button', { name: 'Start local training' }).click()
    const trainingDialog = page.getByRole('dialog', { name: 'Review local training' })
    await expect(trainingDialog).toBeVisible()
    await expect(trainingDialog.getByText(/No automatic Model Lake registration/)).toBeVisible()
    await trainingDialog.getByRole('button', { name: 'Unload model and start training' }).click()

    await expect(page.getByText('Training completed')).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('Verified', { exact: true }).last()).toBeVisible()
    await expect(page.getByText(/No model was registered or activated|not registered and not activated/i)).toBeVisible()

    await page.getByRole('button', { name: 'Back to models' }).click()
    await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()
    const completedModel = page.getByRole('article').filter({ hasText: 'YOLO11 Nano local training' })
    await expect(completedModel).toBeVisible()
    await expect(completedModel.getByText('Completed', { exact: true })).toBeVisible()
    await expect(completedModel.getByText('Verified', { exact: true })).toBeVisible()
    await expect(completedModel.getByRole('button', { name: 'Training results →' })).toBeVisible()

    expect(criticalRequests).toEqual(expect.arrayContaining([
      '/api/trainer/draft/validate',
      '/api/trainer/snapshot-specification/validate',
      '/api/trainer/snapshots/materialize',
      '/api/trainer/local-training-preflight',
      '/api/trainer/runs',
    ]))
    expect(criticalRequests.some((path) => path.endsWith('/start-local-training'))).toBe(true)
  })
})
