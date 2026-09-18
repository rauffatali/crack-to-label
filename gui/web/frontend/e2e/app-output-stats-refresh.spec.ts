import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('successful Sync export refreshes Annotator app-output count', async ({ page }) => {
  await installMockBackend(page, {
    total_images: 1,
    annotated_images: 0,
    app_annotated_images: 0,
    has_app_output: false,
    formats: [],
    bbox_files: 0,
    polygon_files: 0,
    mask_files: 0,
    total_boxes: 0,
    total_polygons: 0,
    formats_breakdown: {},
    app_progress: {
      processed_images: 0,
      remaining_images: 1,
      progress_percent: 0,
      formats: [],
      bbox_files: 0,
      polygon_files: 0,
      mask_files: 0,
      total_boxes: 0,
      total_polygons: 0,
      formats_breakdown: {},
    },
  })

  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()

  await page.getByRole('button', { name: /Open Annotator/i }).first().click()
  await page.waitForURL('**/annotate')

  const appOutputStat = page.getByText('Saved App Output', { exact: true }).locator('..')
  await expect(appOutputStat.getByText('0', { exact: true })).toBeVisible()

  const saveSyncOrder: string[] = []
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname
    if (request.method() === 'PUT' && path === '/api/images/1/annotations') {
      saveSyncOrder.push('save')
    }
    if (request.method() === 'POST' && path === '/api/export/sync') {
      saveSyncOrder.push('sync')
    }
  })

  await page.getByRole('checkbox', { name: 'YOLO Seg' }).check()
  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    store.setState({ dirtyAnnotations: true })
  })

  const saveAndSync = page.getByRole('button', { name: 'Save & Sync' })
  await expect(saveAndSync).toBeEnabled()
  await saveAndSync.click()

  await expect.poll(() => saveSyncOrder).toEqual(['save', 'sync'])
  await expect(appOutputStat.getByText('1', { exact: true })).toBeVisible({ timeout: 10_000 })
  await expect(page.getByText('100%', { exact: true })).toBeVisible()
})

test('Save & Sync aborts Sync when the automatic save fails', async ({ page }) => {
  await installMockBackend(page)

  let syncRequests = 0
  await page.route('**/api/images/1/annotations', async (route) => {
    if (route.request().method() === 'PUT') {
      await route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Synthetic save failure.' }),
      })
      return
    }
    await route.fallback()
  })
  page.on('request', (request) => {
    if (
      request.method() === 'POST'
      && new URL(request.url()).pathname === '/api/export/sync'
    ) {
      syncRequests += 1
    }
  })

  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
  await page.getByRole('button', { name: /Open Annotator/i }).first().click()
  await page.waitForURL('**/annotate')

  await page.getByRole('checkbox', { name: 'YOLO Seg' }).check()
  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    store.setState({ dirtyAnnotations: true })
  })

  await page.getByRole('button', { name: 'Save & Sync' }).click()
  await page.waitForTimeout(600)
  expect(syncRequests).toBe(0)
  await expect(page.getByRole('button', { name: 'Save & Sync' })).toBeEnabled()
})
