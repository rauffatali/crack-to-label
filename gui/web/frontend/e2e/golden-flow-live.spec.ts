import path from 'path'
import { fileURLToPath } from 'url'
import { test, expect } from '@playwright/test'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const goldenRoot = path.join(__dirname, 'fixtures', 'golden-dataset')

test.describe('Golden flow (live backend)', () => {
  test.beforeEach(({}, testInfo) => {
    testInfo.skip(
      process.env.E2E_LIVE_BACKEND !== '1',
      'Set E2E_LIVE_BACKEND=1 and run the FastAPI server on 127.0.0.1:7878 (see gui/web/backend/main.py).',
    )
  })

  test('setup can load directly without a validation preflight', async ({ page }) => {
    await page.goto('/setup')
    await page.locator('#dataset-path').fill(goldenRoot)

    const loadButton = page.getByRole('button', { name: /Load Dataset/i })
    await expect(loadButton).toBeEnabled()
    await expect(page.getByText('Validation is an optional preflight', { exact: false })).toBeVisible()

    await loadButton.click()
    await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible({
      timeout: 120_000,
    })
    await expect(page).toHaveURL(/\/setup$/)
  })

  test('successful load after Change dataset returns to project entry', async ({ page }) => {
    await page.goto('/setup')
    await page.locator('#dataset-path').fill(goldenRoot)
    await page.getByRole('button', { name: /Load Dataset/i }).click()
    await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible({
      timeout: 120_000,
    })

    await page.getByRole('button', { name: 'Change dataset' }).click()
    await expect(page.getByRole('button', { name: /Keep current dataset/i })).toBeVisible()
    await expect(page.getByRole('button', { name: /Load Dataset/i })).toBeVisible()

    await page.getByRole('button', { name: /Load Dataset/i }).click()
    await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible({
      timeout: 120_000,
    })
    await expect(page.getByRole('button', { name: /Keep current dataset/i })).toHaveCount(0)
    await expect(page).toHaveURL(/\/setup$/)
  })

  test('setup → validate → load → project entry → annotator → Trainer landing', async ({ page }) => {
    await page.goto('/setup')

    await page.locator('#dataset-path').fill(goldenRoot)

    await page.getByRole('button', { name: /Validate Path/i }).click()
    await expect(page.getByText('Total Images')).toBeVisible({ timeout: 60_000 })
    await expect(page.getByText('Dataset structure is valid', { exact: false })).toBeVisible({
      timeout: 60_000,
    })

    await page.getByRole('button', { name: /Load Dataset/i }).click()
    await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible({
      timeout: 120_000,
    })
    await expect(page).toHaveURL(/\/setup$/)

    await page.getByRole('button', { name: /Choose review mode/i }).click()
    await expect(page.getByRole('heading', { name: 'Choose how this dataset should open' })).toBeVisible()
    await page.getByRole('button', { name: /Standard annotation.*Open Annotator/i }).click()
    await page.waitForURL('**/annotate', { timeout: 30_000 })

    await expect(page.getByText(/tiny\.png/).first()).toBeVisible({ timeout: 30_000 })

    // This leg is intentionally unmocked. It proves the browser, persisted
    // Setup session, process-local FastAPI session and Trainer entry surface
    // agree on the same dataset before any training draft is created.
    await page.getByRole('button', { name: 'Trainer' }).click()
    await page.waitForURL('**/trainer', { timeout: 30_000 })
    await expect(page.getByRole('heading', { name: 'Trainer', exact: true })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Models & training runs' })).toBeVisible()
  })
})
