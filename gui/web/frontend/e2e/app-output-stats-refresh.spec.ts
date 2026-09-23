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
    const state = store.getState()
    state.addBox({ x1: 1, y1: 1, x2: 8, y2: 8, label: 'crack' })
    state.pushHistory()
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
    const state = store.getState()
    state.addBox({ x1: 1, y1: 1, x2: 8, y2: 8, label: 'crack' })
    state.pushHistory()
  })

  await page.getByRole('button', { name: 'Save & Sync' }).click()
  await page.waitForTimeout(600)
  expect(syncRequests).toBe(0)
  await expect(page.getByRole('button', { name: 'Save & Sync' })).toBeEnabled()
})

test('Save & Sync preserves edits made while Save is in flight and blocks stale Sync', async ({ page }) => {
  await installMockBackend(page)

  let firstSaveStartedResolve: (() => void) | null = null
  let releaseFirstSaveResolve: (() => void) | null = null
  const firstSaveStarted = new Promise<void>((resolve) => { firstSaveStartedResolve = resolve })
  const releaseFirstSave = new Promise<void>((resolve) => { releaseFirstSaveResolve = resolve })
  let saveRequests = 0
  let syncRequests = 0

  await page.route('**/api/images/1/annotations', async (route) => {
    if (route.request().method() !== 'PUT') {
      await route.fallback()
      return
    }
    saveRequests += 1
    if (saveRequests === 1) {
      firstSaveStartedResolve?.()
      await releaseFirstSave
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ success: true, message: 'Annotations saved.' }),
    })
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

  // A1: this exact snapshot should be the payload of the first Save.
  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    const state = store.getState()
    state.addBox({ x1: 1, y1: 1, x2: 8, y2: 8, label: 'crack' })
    state.pushHistory()
  })

  await expect(page.getByRole('button', { name: 'Save & Sync' })).toBeEnabled()
  await page.getByRole('button', { name: 'Save & Sync' }).click()
  await firstSaveStarted

  // A2: a newer edit arrives while the A1 PUT is deliberately held open.
  await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    const state = store.getState()
    state.addBox({ x1: 10, y1: 10, x2: 18, y2: 18, label: 'crack' })
    state.pushHistory()
  })
  releaseFirstSaveResolve?.()

  await expect(page.getByText('Newer edits are still unsaved. Save & Sync again when ready.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Save & Sync' })).toBeEnabled()
  expect(syncRequests).toBe(0)
  expect(saveRequests).toBe(1)

  const afterFirstSave = await page.evaluate(() => {
    const store = (window as any).__crackToLabelStore
    const state = store.getState()
    return {
      boxes: state.boxes.length,
      dirty: state.dirtyAnnotations,
      historyLength: state.history.length,
      historyIndex: state.historyIndex,
    }
  })
  expect(afterFirstSave).toEqual({
    boxes: 2,
    dirty: true,
    historyLength: 2,
    historyIndex: 1,
  })

  // A second explicit Save & Sync persists A2; only then may dataset Sync start.
  await page.getByRole('button', { name: 'Save & Sync' }).click()
  await expect.poll(() => saveRequests).toBe(2)
  await expect.poll(() => syncRequests).toBe(1)
  await expect(page.getByRole('button', { name: 'Sync export' })).toBeVisible()
})

