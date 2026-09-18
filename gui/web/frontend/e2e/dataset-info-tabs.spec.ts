import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

const appProgress = {
  processed_images: 1425,
  remaining_images: 1053,
  progress_percent: 57.5,
  formats: ['YOLO_SEG'],
  bbox_files: 0,
  polygon_files: 1425,
  mask_files: 0,
  total_boxes: 0,
  total_polygons: 1425,
  formats_breakdown: {
    YOLO_SEG: { count: 1425, polygons: 1425 },
  },
}

test('Dataset Info separates source data from app progress without another request', async ({
  page,
}) => {
  let validationRequests = 0
  page.on('request', (request) => {
    if (new URL(request.url()).pathname.startsWith('/api/dataset/validate')) {
      validationRequests += 1
    }
  })
  await installMockBackend(page, {
    total_images: 2478,
    annotated_images: 2478,
    app_annotated_images: 1425,
    has_app_output: true,
    formats: ['IMAGE_MASK'],
    bbox_files: 0,
    polygon_files: 0,
    mask_files: 2478,
    total_boxes: 0,
    total_polygons: 0,
    formats_breakdown: {
      IMAGE_MASK: { count: 2478 },
    },
    app_progress: appProgress,
  })

  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()

  const sourceTab = page.getByRole('tab', { name: 'Source Dataset' })
  const appTab = page.getByRole('tab', { name: 'Saved App Output' })
  await expect(sourceTab).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByText('2478', { exact: true })).toHaveCount(3)
  await expect(page.getByText('IMAGE_MASK', { exact: true })).toBeVisible()

  const requestCountBeforeSwitch = validationRequests
  const urlBeforeSwitch = page.url()
  await appTab.click()
  await expect(appTab).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByText('1425', { exact: true })).toHaveCount(4)
  await expect(page.getByText('1053', { exact: true })).toBeVisible()
  await expect(page.getByText('57.5%', { exact: true })).toBeVisible()
  expect(validationRequests).toBe(requestCountBeforeSwitch)
  expect(page.url()).toBe(urlBeforeSwitch)

  await appTab.press('ArrowLeft')
  await expect(sourceTab).toHaveAttribute('aria-selected', 'true')
  await expect(sourceTab).toBeFocused()
})

test('Dataset Info keeps the original single view when output is absent', async ({
  page,
}) => {
  await installMockBackend(page, {
    total_images: 3,
    annotated_images: 3,
    app_annotated_images: 0,
    has_app_output: false,
    formats: ['IMAGE_MASK'],
    bbox_files: 0,
    polygon_files: 0,
    mask_files: 3,
    total_boxes: 0,
    total_polygons: 0,
    formats_breakdown: {
      IMAGE_MASK: { count: 3 },
    },
  })

  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()

  await expect(page.getByRole('tablist')).toHaveCount(0)
  await expect(page.getByText('Annotated', { exact: true })).toBeVisible()
  await expect(page.getByText('3', { exact: true })).toHaveCount(3)
})
