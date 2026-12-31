import { test, expect, type Page } from '@playwright/test'
import { installMockBackend } from './mock-backend'

async function loadAnnotator(page: Page): Promise<void> {
  await installMockBackend(page)
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate', { timeout: 30_000 })
  await expect(page.getByText(/tiny\.png/).first()).toBeVisible()
}

async function seedInstanceAnnotations(page: Page, selectedShape: 'box1' | 'box2'): Promise<void> {
  await page.evaluate((selected) => {
    const store = (window as any).__crackToLabelStore
    if (!store) throw new Error('Store debug hook is unavailable')
    store.setState({
      boxes: [
        {
          id: 'box-1',
          x1: 0,
          y1: 0,
          x2: 1,
          y2: 1,
          label: 'crack',
          instance_id: 1,
          selected: selected === 'box1',
        },
        {
          id: 'box-2',
          x1: 0,
          y1: 0,
          x2: 1,
          y2: 1,
          label: 'crack',
          instance_id: 2,
          selected: selected === 'box2',
        },
      ],
      polygons: [
        {
          id: 'poly-1',
          points: [[0, 0], [1, 0], [1, 1]],
          label: 'crack',
          instance_id: 1,
          selected: false,
        },
      ],
      dirtyAnnotations: false,
    })
  }, selectedShape)
}

test.describe('Instance ID editing', () => {
  test('renames a whole selected instance into an existing target ID', async ({ page }) => {
    await loadAnnotator(page)
    await seedInstanceAnnotations(page, 'box1')

    await expect(page.getByText('Current #1')).toBeVisible()
    await page.getByLabel('Target instance ID').fill('2')
    await expect(page.getByText('Target #2 already exists')).toBeVisible()
    await page.getByRole('button', { name: 'Apply ID' }).click()

    const ids = await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      const state = store.getState()
      return {
        boxes: state.boxes.map((b: { instance_id?: number }) => b.instance_id),
        polygons: state.polygons.map((p: { instance_id?: number }) => p.instance_id),
        dirty: state.dirtyAnnotations,
      }
    })
    expect(ids).toEqual({ boxes: [2, 2], polygons: [2], dirty: true })
  })

  test('can move only the selected annotation to split an instance', async ({ page }) => {
    await loadAnnotator(page)
    await seedInstanceAnnotations(page, 'box1')

    await page.getByLabel('Target instance ID').fill('3')
    await page.getByLabel('Selected only').check()
    await expect(page.getByText('Selected-only mode will leave other members')).toBeVisible()
    await page.getByRole('button', { name: 'Apply ID' }).click()

    const ids = await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      const state = store.getState()
      return {
        boxes: state.boxes.map((b: { instance_id?: number }) => b.instance_id),
        polygons: state.polygons.map((p: { instance_id?: number }) => p.instance_id),
        selected: [
          ...state.boxes
            .filter((b: { selected?: boolean }) => b.selected)
            .map((b: { instance_id?: number }) => b.instance_id),
          ...state.polygons
            .filter((p: { selected?: boolean }) => p.selected)
            .map((p: { instance_id?: number }) => p.instance_id),
        ],
      }
    })
    expect(ids).toEqual({ boxes: [3, 2], polygons: [1], selected: [3] })
  })
})
