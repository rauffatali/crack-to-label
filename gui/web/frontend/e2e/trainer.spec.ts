import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

async function installCurrentProjectStateMocks(page: Page) {
  // These endpoints are part of the current application bootstrap but predate
  // the legacy mock backend. Register them after installMockBackend so these
  // more-specific routes take precedence over its catch-all /api handler.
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
}

async function loadDatasetToProjectEntry(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()

  await expect(page).toHaveURL(/\/setup$/)
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
}

async function openTrainerFromSetup(page: Page) {
  await loadDatasetToProjectEntry(page)
  await page.getByRole('button', { name: /Open Trainer/i }).click()
  await page.waitForURL('**/trainer')
  await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()
}

async function startNewTraining(page: Page) {
  await openTrainerFromSetup(page)
  const start = page.getByRole('button', { name: /Start new training/i }).first()
  await expect(start).toBeVisible()
  await expect(start).toBeEnabled()
  await start.click()
  await expect(page.getByText(/Viewing step 1 of 5/i)).toBeVisible()
}

test.describe('Trainer current workflow regressions', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
    await installCurrentProjectStateMocks(page)
  })

  test('loading a dataset stops at Setup project entry until the user chooses a workspace', async ({ page }) => {
    await loadDatasetToProjectEntry(page)

    await expect(page.getByRole('button', { name: /Open Trainer/i })).toBeVisible()
    await expect(page.getByText('Annotate or review', { exact: true })).toBeVisible()
    await expect(page).not.toHaveURL(/\/annotate$/)
    await expect(page).not.toHaveURL(/\/trainer$/)
  })

  test('standard annotation remains an explicit Setup choice', async ({ page }) => {
    await loadDatasetToProjectEntry(page)

    await page.getByRole('button', { name: /Choose review mode/i }).click()
    await expect(page.getByRole('heading', { name: 'Choose how this dataset should open' })).toBeVisible()
    await page.getByRole('button', { name: /Standard annotation.*Open Annotator/i }).click()

    await expect(page).toHaveURL(/\/annotate$/)
    await expect(page.getByText('Restoring annotation session…')).toHaveCount(0)
  })

  test('Trainer opens from Setup without reloading the dataset', async ({ page }) => {
    let datasetLoads = 0
    await page.route('**/api/dataset/load', async (route) => {
      datasetLoads += 1
      await route.fallback()
    })

    await openTrainerFromSetup(page)
    expect(datasetLoads).toBe(1)
  })

  test('new training uses the current five-step wizard and semantic model selection', async ({ page }) => {
    await startNewTraining(page)

    await page.getByLabel('Model display name').fill('Trainer regression baseline')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()

    await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
    const yolo11 = page.getByRole('button', { name: 'Select YOLO11 Detection' })
    await expect(yolo11).toBeVisible()
    await expect(yolo11).toBeEnabled()
    await yolo11.click()
    await expect(page.getByRole('button', { name: /^Continue/ })).toBeVisible()
  })

  test('model-selection step explains the required choice before configuration', async ({ page }) => {
    await startNewTraining(page)

    await page.getByLabel('Model display name').fill('Trainer selection guard')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()

    await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
    await expect(page.getByText(/Select a supported training model/i)).toBeVisible()
    await expect(page.getByRole('button', { name: 'Select YOLO11 Detection' })).toBeVisible()
  })
})
