import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

const recommendationResponse = {
  schema_version: 1,
  state: 'READY',
  recommended_parameters: {
    device: 'cpu',
    batch_size: 4,
    image_size: 640,
    workers: 0,
    amp: false,
    epochs: 100,
    validation_percent: 20,
    seed: 42,
    pretrained: true,
    model_size: 'nano',
    base_model_family: 'YOLO11',
    patience: 50,
  },
  detected_hardware: {
    platform: 'e2e',
    cpu_count: 4,
    total_memory_bytes: 8 * 1024 ** 3,
    available_memory_bytes: 4 * 1024 ** 3,
    accelerator: {
      kind: 'cpu',
      name: 'Mock CPU',
      availability: 'available',
      total_memory_bytes: null,
      free_memory_bytes: null,
    },
  },
  rationale: ['Deterministic E2E recommendation.'],
  warnings: [],
  user_override_allowed: true,
} as const

async function installCurrentAncillaryMocks(page: Page) {
  await page.route('**/api/miirag/workflow-state', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        schema_version: 1,
        state: 'NOT_CONFIGURED',
        title: 'Human Loop not configured',
        description: 'Human Loop is optional for this dataset.',
        action: 'configure',
        action_label: 'Configure Human Loop',
        destination: '/human-loop',
        dataset_available: true,
        dataset_loaded: true,
        dataset_path: DATASET_PATH,
        human_loop_enabled: false,
        active_model_id: null,
        candidate_model_id: null,
        feedback_count: 0,
        feedback_target: 10,
        review_session: null,
        training_run_id: null,
        training_run_status: null,
        pending_handoff: null,
        campaign_id: null,
        campaign_dataset_count: 0,
        campaign_remaining: 0,
        campaign_current_dataset_compatible: null,
        campaign_current_dataset_enrolled: false,
      }),
    })
  })

  await page.route('**/api/annotations/review-index', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ images: [], total_images: 0, unresolved_images: 0 }),
    })
  })

  await page.route('**/api/trainer/preparation-progress', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        active: false,
        operation: null,
        stage: null,
        processed: null,
        total: null,
        current: null,
        started_at: null,
        updated_at: null,
        completed_at: null,
        success: null,
      }),
    })
  })

  await page.route(
    '**/api/trainer/adapters/ultralytics-yolo-detection/recommendation',
    async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(recommendationResponse),
      })
    },
  )
}

async function loadDatasetAndChooseStandardAnnotation(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
  await page.getByRole('button', { name: /Choose review mode/i }).click()
  await page.getByRole('button', { name: /Open Annotator/i }).click()
  await page.waitForURL('**/annotate')
  await expect(page.getByRole('button', { name: 'Trainer' })).toBeVisible()
}

async function openTrainerWizardAtModelSelection(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
  await page.getByRole('button', { name: /Open Trainer/i }).click()
  await page.waitForURL('**/trainer')

  const startTraining = page.getByRole('button', { name: /Start new training/i }).first()
  await expect(startTraining).toBeVisible()
  await expect(startTraining).toBeEnabled()
  await startTraining.click()
  await expect(page.getByText(/Viewing step 1 of 5/i)).toBeVisible()

  await page.getByLabel('Model display name').fill('Domain isolation regression')
  await page.getByLabel('Baseline model').check()
  await page.getByRole('button', { name: /Continue to model selection/i }).click()
  await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
}

async function selectYolo11AndContinue(page: Page) {
  const card = page.getByRole('article').filter({
    has: page.getByRole('heading', { name: 'YOLO11 Detection' }),
  })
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

function readiness(source: 'app_output' | 'source_dataset') {
  const prefix = source === 'app_output' ? 'app' : 'source'
  const ids = Array.from({ length: 3 }, (_, index) => `${prefix}-${index}`)
  return {
    schema_version: 2,
    dataset_loaded: true,
    annotation_source: source,
    class_map_digest: 'entry-regression-digest',
    total_images: 3,
    candidate_images: 3,
    annotated_images: 3,
    approved_images: source === 'app_output' ? 3 : 0,
    approvable_images: 0,
    revokable_images: source === 'app_output' ? 3 : 0,
    eligible_images: 3,
    warning_images: 0,
    stale_approval_images: 0,
    confirmed_empty_images: 0,
    ineligible_images: 0,
    representation_counts: {
      boxes: source === 'app_output' ? 3 : 0,
      polygons: 0,
      masks: source === 'source_dataset' ? 3 : 0,
      confirmed_empty: 0,
    },
    ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
    page: 1,
    page_size: 25,
    total_pages: 1,
    items: ids.map((stable_id, index) => ({
      image_id: source === 'app_output' ? index : 100 + index,
      stable_id,
      rel_path: `images/${prefix}-${index}.png`,
      source_domain: source,
      state: source === 'app_output' ? 'eligible' : 'selectable',
      eligible: true,
      selectable: true,
      approval_state: source === 'app_output' ? 'approved_for_training' : null,
      annotation_count: 1,
      class_count: 1,
      representations: source === 'app_output' ? ['boxes'] : ['masks'],
      confirmed_empty: false,
      can_approve: false,
      can_confirm_empty: false,
      reason_codes: [],
      reasons: [],
    })),
  }
}

test.describe('Trainer current Setup entry regressions', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
    await installCurrentAncillaryMocks(page)
  })

  test('explicit project entry opens Annotator and Trainer without reloading the dataset', async ({ page }) => {
    let datasetLoads = 0
    await page.route('**/api/dataset/load', async (route) => {
      datasetLoads += 1
      await route.fallback()
    })

    await loadDatasetAndChooseStandardAnnotation(page)
    expect(datasetLoads).toBe(1)

    await page.getByRole('button', { name: 'Trainer' }).click()
    await page.waitForURL('**/trainer')
    await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()

    await page.getByRole('link', { name: /Annotator/ }).click()
    await page.waitForURL('**/annotate')
    await expect(page.getByRole('button', { name: 'Trainer' })).toBeVisible()
    expect(datasetLoads).toBe(1)
  })

  test('candidate selections stay isolated between app and source annotation domains', async ({ page }) => {
    await page.route('**/api/trainer/readiness?**', async (route) => {
      const source = (new URL(route.request().url()).searchParams.get('annotation_source') ?? 'app_output') as
        'app_output' | 'source_dataset'
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(readiness(source)),
      })
    })
    await page.route('**/api/trainer/readiness/selection?**', async (route) => {
      const url = new URL(route.request().url())
      const source = (url.searchParams.get('annotation_source') ?? 'app_output') as
        'app_output' | 'source_dataset'
      const prefix = source === 'app_output' ? 'app' : 'source'
      const all = Array.from({ length: 3 }, (_, index) => `${prefix}-${index}`)
      const count = Number(url.searchParams.get('count') ?? all.length)
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          annotation_source: source,
          mode: url.searchParams.get('mode') ?? 'all',
          requested_count: Number.isFinite(count) ? count : null,
          available_selectable: 3,
          skipped_ineligible: 0,
          stable_ids: all.slice(0, count),
          ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
          message: null,
        }),
      })
    })

    await openTrainerWizardAtModelSelection(page)
    await selectYolo11AndContinue(page)

    await page.getByRole('button', { name: 'Select all' }).click()
    await expect(page.getByText('3 selected', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Source dataset' }).click()
    await expect(page.getByText('3 selected', { exact: true })).toHaveCount(0)
    await page.getByLabel('Number of candidates to select').fill('2')
    await page.getByLabel('Number of candidates to select').press('Enter')
    await expect(page.getByText('2 selected', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Saved App Output' }).click()
    await expect(page.getByText('3 selected', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Source dataset' }).click()
    await expect(page.getByText('2 selected', { exact: true })).toBeVisible()
  })
})