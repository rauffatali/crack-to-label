import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

async function loadDatasetToProjectEntry(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()

  // Setup owns project entry. Loading a dataset must not silently choose
  // Annotator or Trainer for the user.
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
  await page.getByRole('button', { name: /Start new training/i }).first().click()
  await expect(page.getByText(/Viewing step 1 of 5/i)).toBeVisible()
}

test.describe('Trainer current workflow regressions', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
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

    await page.waitForURL('**/annotate')
    await expect(page.getByText(/tiny\.png/).first()).toBeVisible()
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
    await expect(page.getByRole('button', { name: 'Continue →' })).toBeEnabled()
  })

  test('model selection is required before the data step can be opened', async ({ page }) => {
    await startNewTraining(page)

    await page.getByLabel('Model display name').fill('Trainer selection guard')
    await page.getByLabel('Baseline model').check()
    await page.getByRole('button', { name: /Continue to model selection/i }).click()

    await expect(page.getByText(/Viewing step 2 of 5/i)).toBeVisible()
    await expect(page.getByRole('button', { name: 'Continue →' })).toBeDisabled()
    await expect(page.getByText(/Select a supported training model/i)).toBeVisible()
  })
})
