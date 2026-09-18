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

  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    store.setState({ dirtyAnnotations: true })
  })
  await expect(page.getByRole('button', { name: 'Sync export' })).toBeDisabled()
  await expect(page.getByText('Save the current annotation before Sync export.')).toBeVisible()

  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    store.setState({ dirtyAnnotations: false })
  })
  await page.getByRole('checkbox', { name: 'YOLO Seg' }).check()
  await page.getByRole('button', { name: 'Sync export' }).click()

  await expect(appOutputStat.getByText('1', { exact: true })).toBeVisible({ timeout: 10_000 })
  await expect(page.getByText('100%', { exact: true })).toBeVisible()
})
