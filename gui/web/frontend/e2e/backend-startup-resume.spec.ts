import { expect, test } from '@playwright/test'
import { installMockBackend } from './mock-backend'

const SESSION_KEY = 'crackToLabel.web.session.v1'
const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'

test.describe('backend startup and process-aware dataset resume', () => {
  test('waits through a 12-second cold start and restores the saved dataset once', async ({ page }) => {
    await installMockBackend(page)
    const startedAt = Date.now()
    let loads = 0

    await page.addInitScript(
      ({ key, path }) => {
        localStorage.setItem(
          key,
          JSON.stringify({ datasetPath: path, lastImageId: 1, labels: ['crack'] }),
        )
      },
      { key: SESSION_KEY, path: DATASET_PATH },
    )
    await page.route('**/api/health', async (route) => {
      if (Date.now() - startedAt < 12_000) {
        await route.abort('connectionrefused')
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          status: 'ok',
          version: 'e2e-mock',
          backend_instance_id: 'cold-process',
        }),
      })
    })
    await page.route('**/api/dataset/load', async (route) => {
      loads += 1
      await route.fallback()
    })

    await page.goto('/')
    await expect(page.getByText('Connecting…')).toBeVisible()
    await page.waitForTimeout(2_000)
    await expect(page.locator('#dataset-path')).toHaveCount(0)

    await page.waitForURL('**/annotate', { timeout: 20_000 })
    await expect(page.getByText('Connecting…')).toHaveCount(0)
    expect(loads).toBe(1)
  })

  test('backend instance change discards transient state and force-restores once', async ({ page }) => {
    await installMockBackend(page)
    let instanceId = 'process-a'
    let available = true
    let loads = 0

    await page.addInitScript(
      ({ key, path }) => {
        localStorage.setItem(
          key,
          JSON.stringify({ datasetPath: path, lastImageId: 1, labels: ['crack'] }),
        )
      },
      { key: SESSION_KEY, path: DATASET_PATH },
    )
    await page.route('**/api/health', async (route) => {
      if (!available) {
        await route.abort('connectionrefused')
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          status: 'ok',
          version: 'e2e-mock',
          backend_instance_id: instanceId,
        }),
      })
    })
    await page.route('**/api/dataset/load', async (route) => {
      loads += 1
      await route.fallback()
    })

    await page.goto('/')
    await page.waitForURL('**/annotate', { timeout: 15_000 })
    expect(loads).toBe(1)

    available = false
    await expect(page.getByText('Connecting…')).toBeVisible({ timeout: 7_000 })
    instanceId = 'process-b'
    available = true

    await expect.poll(() => loads, { timeout: 8_000 }).toBe(2)
    await expect(page).toHaveURL(/\/annotate$/)
    await expect(page.getByText(/job is no longer available/i)).toHaveCount(0)
  })

  test('dataset validation is disabled whenever the backend is unavailable', async ({ page }) => {
    await installMockBackend(page)
    let available = true
    await page.route('**/api/health', async (route) => {
      if (!available) {
        await route.abort('connectionrefused')
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          status: 'ok',
          version: 'e2e-mock',
          backend_instance_id: 'process-a',
        }),
      })
    })

    await page.goto('/setup')
    await page.locator('#dataset-path').fill(DATASET_PATH)
    await expect(page.getByRole('button', { name: /Validate Path/i })).toBeEnabled()

    available = false
    await expect(page.getByText('Connecting…')).toBeVisible({ timeout: 7_000 })
    await expect(page.getByRole('button', { name: /Validate Path/i })).toBeDisabled()
  })
})
