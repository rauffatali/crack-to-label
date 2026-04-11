import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test.describe('Golden flow (mocked API)', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
  })

  test('setup → validate → load → annotator shows image metadata', async ({ page }) => {
    await page.goto('/setup')

    await expect(page.getByRole('heading', { level: 1 })).toContainText(/crack/i)
    await expect(page.getByRole('heading', { level: 1 })).toContainText(/label/i)

    await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')

    await page.getByRole('button', { name: /Validate Path/i }).click()
    await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
    await expect(page.getByText('Total Images')).toBeVisible()

    await page.getByRole('button', { name: /Load Dataset/i }).click()

    await page.waitForURL('**/annotate', { timeout: 30_000 })

    await expect(page.getByText(/tiny\.png/).first()).toBeVisible({ timeout: 20_000 })
    await expect(page.getByText('1 × 1', { exact: true })).toBeVisible()

    // Regression guard: Back to Setup should render the setup screen (not blank).
    await page.getByRole('button', { name: /Back to Setup/i }).click()
    await page.waitForURL('**/setup', { timeout: 10_000 })
    await expect(page.getByRole('heading', { level: 1 })).toContainText(/crack/i)
  })
})
