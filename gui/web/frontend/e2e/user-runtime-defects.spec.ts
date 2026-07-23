import { expect, test, type Page } from '@playwright/test'
import { installMockBackend } from './mock-backend'

async function loadAnnotator(page: Page): Promise<void> {
  await installMockBackend(page)
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate', { timeout: 30_000 })
  await page.waitForFunction(() => {
    const store = (window as any).__crackToLabelStore
    const state = store?.getState()
    return Boolean(state && state.currentImageDetail && !state.loadingAnnotations)
  })
}

test.describe('User-reported runtime regressions', () => {
  test('recovers one stale dataset-validation job without showing a terminal error', async ({ page }) => {
    await installMockBackend(page)
    let starts = 0

    await page.route('**/api/dataset/validate-async', async (route) => {
      starts += 1
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ job_id: `job-${starts}` }),
      })
    })
    await page.route('**/api/dataset/validate-status/**', async (route) => {
      const jobId = new URL(route.request().url()).pathname.split('/').pop()
      if (jobId === 'job-1') {
        await route.fulfill({
          status: 404,
          contentType: 'application/json',
          body: JSON.stringify({
            detail: {
              code: 'JOB_NOT_FOUND',
              message: 'The dataset validation job is no longer available.',
            },
          }),
        })
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          progress: 1,
          message: 'Dataset structure is valid (recovered).',
          done: true,
          error: null,
          stats: { total_images: 1, annotated_images: 0, formats: [] },
        }),
      })
    })

    await page.goto('/setup')
    await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
    await page.getByRole('button', { name: /Validate Path/i }).click()

    await expect(page.getByRole('heading', { name: 'Dataset Info' })).toBeVisible()
    await expect(page.getByText(/recovered/i)).toBeVisible()
    await expect(page.getByText(/job is no longer available/i)).toHaveCount(0)
    expect(starts).toBe(2)
  })

  test('auto mode keeps independent same-class polygons in separate instances', async ({ page }) => {
    await loadAnnotator(page)

    const result = await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      store.setState({
        boxes: [],
        polygons: [{
          id: 'first',
          points: [[1, 1], [5, 1], [5, 5], [1, 5]],
          label: 'crack.fatigue',
          instance_id: 1,
          selected: true,
        }],
        instanceDrawMode: 'auto',
        forcedInstanceId: null,
      })
      store.getState().addPolygon({
        points: [[50, 50], [60, 50], [60, 60], [50, 60]],
        label: 'crack.fatigue',
      })
      store.getState().generateBoxesFromInstances()
      const state = store.getState()
      return {
        polygonIds: state.polygons.map((p: { instance_id?: number }) => p.instance_id),
        boxes: state.boxes.map((b: any) => ({
          instanceId: b.instance_id,
          coords: [b.x1, b.y1, b.x2, b.y2],
          label: b.label,
        })),
      }
    })

    expect(result.polygonIds).toEqual([1, 2])
    expect(result.boxes).toEqual([
      { instanceId: 1, coords: [1, 1, 5, 5], label: 'crack.fatigue' },
      { instanceId: 2, coords: [50, 50, 60, 60], label: 'crack.fatigue' },
    ])
  })

  test('Smart preview prioritizes the component containing the positive point', async ({ page }) => {
    await loadAnnotator(page)
    let predictionRequests = 0
    await page.route('**/api/ai/predict', async (route) => {
      predictionRequests += 1
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          boxes: [],
          labels: [],
          scores: [0.9],
          polygons: [
            [[60, 60], [95, 60], [95, 95], [60, 95]],
            [[10, 10], [20, 10], [20, 20], [10, 20]],
          ],
        }),
      })
    })

    await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      store.setState({
        currentImageId: 1,
        currentImageDetail: {
          id: 1,
          filename: 'tiny.png',
          rel_path: 'images/tiny.png',
          width: 100,
          height: 100,
          has_mask: false,
        },
        activeTool: 'smart',
        persistentTool: null,
        aiStatus: {
          loaded: true,
          loading: false,
          model: 'SAM 3',
          progress: 1,
          message: '',
          supports_prompt: true,
          supports_point_prompt: true,
          supports_box_prompt: true,
          supports_interactive_prompt: false,
        },
        samPromptStack: [],
        samPreview: null,
      })
    })
    await page.waitForTimeout(100)
    const result = await page.evaluate(async () => {
      const store = (window as any).__crackToLabelStore
      store.setState({ samPromptStack: [{ x: 15, y: 15, sign: 1 }] })
      await store.getState().runSamPreview()
      const state = store.getState()
      return state.samPreview
    })

    expect(predictionRequests).toBe(1)
    expect(result?.points).toEqual([[10, 10], [20, 10], [20, 20], [10, 20]])
  })

  test('Smart refinement sends one combined prompt and acceptance starts a new group', async ({ page }) => {
    await loadAnnotator(page)
    const promptBodies: any[] = []
    await page.route('**/api/ai/predict', async (route) => {
      promptBodies.push(route.request().postDataJSON())
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          boxes: [],
          labels: [],
          scores: [0.9],
          polygons: [[[10, 10], [20, 10], [20, 20], [10, 20]]],
        }),
      })
    })

    await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      store.setState({
        currentImageId: 1,
        currentImageDetail: {
          id: 1,
          filename: 'tiny.png',
          rel_path: 'images/tiny.png',
          width: 100,
          height: 100,
          has_mask: false,
        },
        activeTool: 'smart',
        aiStatus: {
          loaded: true,
          loading: false,
          model: 'SAM 3',
          progress: 1,
          message: '',
          supports_prompt: true,
          supports_point_prompt: true,
          supports_box_prompt: true,
          supports_interactive_prompt: false,
        },
        samPromptStack: [],
        samPreview: null,
      })
    })
    await page.waitForTimeout(50)
    const state = await page.evaluate(async () => {
      const store = (window as any).__crackToLabelStore
      store.setState({ samPromptStack: [{ x: 15, y: 15, sign: 1 }] })
      await store.getState().runSamPreview()
      store.setState({
        samPromptStack: [
          { x: 15, y: 15, sign: 1 },
          { x: 18, y: 18, sign: 0 },
        ],
      })
      await store.getState().runSamPreview()
      store.getState().commitSamPreview('crack.fatigue')
      store.setState({ samPromptStack: [{ x: 70, y: 70, sign: 1 }] })
      await store.getState().runSamPreview()
      const latest = store.getState()
      return {
        promptCount: latest.samPromptStack.length,
        polygonCount: latest.polygons.length,
      }
    })

    expect(promptBodies).toHaveLength(3)
    expect(promptBodies[0].prompt.positive_points).toEqual([[15, 15]])
    expect(promptBodies[1].prompt.positive_points).toEqual([[15, 15]])
    expect(promptBodies[1].prompt.negative_points).toEqual([[18, 18]])
    expect(promptBodies[1].prompt.boxes).toHaveLength(1)
    expect(promptBodies[2].prompt.positive_points).toEqual([[70, 70]])
    expect(promptBodies[2].prompt.negative_points).toEqual([])
    expect(promptBodies[2].prompt.boxes).toBeUndefined()
    expect(state).toEqual({ promptCount: 1, polygonCount: 1 })
  })

  test('selected Smart annotation is preserved unless explicitly targeted for edit', async ({ page }) => {
    await loadAnnotator(page)
    const result = await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      const original = {
        id: 'polygon-a',
        instance_id: 7,
        points: [[10, 10], [30, 10], [30, 30], [10, 30]],
        label: 'crack.fatigue',
        severity: 'high',
        visibility: 'partial',
        selected: true,
        provenance: {
          origin: 'manual',
          ai_assisted: false,
          human_modified: true,
          human_confirmed: true,
        },
      }
      store.setState({
        currentImageId: 1,
        polygons: [original],
        boxes: [],
        history: [{ boxes: [], polygons: [original] }],
        historyIndex: 0,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
        samPreview: {
          points: [[60, 60], [80, 60], [80, 80], [60, 80]],
          imageId: 1,
          seq: 1,
          promptCount: 1,
          score: 0.9,
        },
        samPromptStack: [{ x: 70, y: 70, sign: 1 }],
      })

      store.getState().commitSamPreview('crack.fatigue')
      const afterAppend = store.getState()
      const appended = afterAppend.polygons.find((polygon: any) => polygon.id !== 'polygon-a')
      const preserved = afterAppend.polygons.find((polygon: any) => polygon.id === 'polygon-a')
      afterAppend.undo()
      const afterAppendUndo = store.getState()

      afterAppendUndo.beginSamPolygonEdit('polygon-a')
      const editSeq = store.getState().samPreviewSeq
      store.setState({
        samPreview: {
          points: [[40, 40], [55, 40], [55, 55], [40, 55]],
          imageId: 1,
          seq: editSeq,
          promptCount: 1,
          editTargetPolygonId: 'polygon-a',
        },
      })
      store.getState().commitSamPreview('crack.linear')
      const afterEdit = store.getState()
      const edited = afterEdit.polygons.find((polygon: any) => polygon.id === 'polygon-a')
      afterEdit.undo()
      const restored = store.getState().polygons.find((polygon: any) => polygon.id === 'polygon-a')

      return {
        appendCount: afterAppend.polygons.length,
        preserved,
        appendedId: appended?.id,
        appendedInstanceId: appended?.instance_id,
        appendUndoCount: afterAppendUndo.polygons.length,
        editedCount: afterEdit.polygons.length,
        edited,
        restored,
      }
    })

    expect(result.appendCount).toBe(2)
    expect(result.preserved).toMatchObject({
      id: 'polygon-a',
      instance_id: 7,
      points: [[10, 10], [30, 10], [30, 30], [10, 30]],
      label: 'crack.fatigue',
      severity: 'high',
      visibility: 'partial',
    })
    expect(result.appendedId).toBeTruthy()
    expect(result.appendedId).not.toBe('polygon-a')
    expect(result.appendedInstanceId).not.toBe(7)
    expect(result.appendUndoCount).toBe(1)
    expect(result.editedCount).toBe(1)
    expect(result.edited).toMatchObject({
      id: 'polygon-a',
      instance_id: 7,
      points: [[40, 40], [55, 40], [55, 55], [40, 55]],
      label: 'crack.linear',
      severity: 'high',
      visibility: 'partial',
    })
    expect(result.restored).toMatchObject({
      id: 'polygon-a',
      instance_id: 7,
      points: [[10, 10], [30, 10], [30, 30], [10, 30]],
      label: 'crack.fatigue',
    })
  })

  test('Smart edit target is cleared by cancellation and prediction failure', async ({ page }) => {
    await loadAnnotator(page)
    await page.route('**/api/ai/predict', async (route) => {
      await route.fulfill({
        status: 507,
        contentType: 'application/json',
        body: JSON.stringify({
          detail: {
            code: 'SAM_MASK_RESIZE_OOM',
            message: 'The prompt masks could not be resized within available GPU memory. No incomplete SAM 3 result was published.',
          },
        }),
      })
    })
    const result = await page.evaluate(async () => {
      const store = (window as any).__crackToLabelStore
      const original = {
        id: 'polygon-a',
        instance_id: 7,
        points: [[10, 10], [30, 10], [30, 30], [10, 30]],
        label: 'crack.fatigue',
        selected: true,
      }
      store.setState({
        currentImageId: 1,
        currentImageDetail: {
          id: 1,
          filename: 'tiny.png',
          rel_path: 'images/tiny.png',
          width: 100,
          height: 100,
          has_mask: false,
        },
        activeTool: 'select',
        polygons: [original],
        boxes: [],
        aiStatus: {
          loaded: true,
          loading: false,
          model: 'SAM 3',
          progress: 1,
          message: '',
          supports_prompt: true,
          supports_point_prompt: true,
          supports_box_prompt: true,
          supports_interactive_prompt: false,
        },
      })
      store.getState().beginSamPolygonEdit('polygon-a')
      store.getState().clearSamPreview()
      const cancelledTarget = store.getState().samEditTargetPolygonId

      store.getState().beginSamPolygonEdit('polygon-a')
      store.setState({ samPromptStack: [{ x: 15, y: 15, sign: 1 }] })
      await store.getState().runSamPreview()
      // The mounted canvas also owns a debounced preview request. Wait for
      // that newest generation to settle before asserting terminal cleanup.
      await new Promise((resolve) => window.setTimeout(resolve, 700))
      const failed = store.getState()
      return {
        cancelledTarget,
        failedTarget: failed.samEditTargetPolygonId,
        polygon: failed.polygons[0],
        preview: failed.samPreview,
        toast: failed.toasts.at(-1)?.message,
      }
    })

    expect(result.cancelledTarget).toBeNull()
    expect(result.failedTarget).toBeNull()
    expect(result.polygon).toMatchObject({
      id: 'polygon-a',
      instance_id: 7,
      points: [[10, 10], [30, 10], [30, 30], [10, 30]],
      label: 'crack.fatigue',
    })
    expect(result.preview).toBeNull()
    expect(result.toast).toMatch(/could not be resized/i)
    expect(result.toast).not.toMatch(/Traceback|models\\.sam|dataset/i)
  })

  test('independent Smart polygons with different labels survive save and reload', async ({ page }) => {
    await loadAnnotator(page)
    let persisted: any = null
    await page.route('**/api/images/1/annotations*', async (route) => {
      if (route.request().method() === 'PUT') {
        persisted = route.request().postDataJSON()
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({ success: true }),
        })
        return
      }
      if (route.request().method() === 'GET' && persisted) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(persisted),
        })
        return
      }
      await route.fallback()
    })

    const saveResult = await page.evaluate(async () => {
      const store = (window as any).__crackToLabelStore
      const polygonA = {
        id: 'polygon-a',
        instance_id: 7,
        points: [[10, 10], [30, 10], [30, 30], [10, 30]],
        label: 'crack.fatigue',
        selected: true,
      }
      store.setState({
        currentImageId: 1,
        labels: ['crack.fatigue', 'pothole'],
        polygons: [polygonA],
        boxes: [],
        selectedExportFormats: ['yolo_seg'],
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
        samPreview: {
          points: [[60, 60], [80, 60], [80, 80], [60, 80]],
          imageId: 1,
          seq: 1,
          promptCount: 1,
        },
      })
      store.getState().commitSamPreview('pothole')
      const beforeSave = store.getState().polygons.map((polygon: any) => ({
        id: polygon.id,
        instance_id: polygon.instance_id,
        label: polygon.label,
        points: polygon.points,
      }))
      const saved = await store.getState().saveCurrentAnnotations()
      return { saved, beforeSave }
    })

    expect(saveResult.saved).toBe(true)
    expect(saveResult.beforeSave).toHaveLength(2)
    expect(persisted?.polygons).toHaveLength(2)

    const afterReload = await page.evaluate((savedPayload) => {
      const store = (window as any).__crackToLabelStore
      store.setState({ polygons: [], boxes: [], dirtyAnnotations: false })
      store.getState().setAnnotations(savedPayload)
      return store.getState().polygons.map((polygon: any) => ({
        id: polygon.id,
        instance_id: polygon.instance_id,
        label: polygon.label,
        points: polygon.points,
      }))
    }, persisted)

    expect(afterReload).toHaveLength(2)
    expect(afterReload.map((polygon: any) => ({
      instance_id: polygon.instance_id,
      label: polygon.label,
      points: polygon.points,
    }))).toEqual(saveResult.beforeSave.map((polygon: any) => ({
      instance_id: polygon.instance_id,
      label: polygon.label,
      points: polygon.points,
    })))
    expect(afterReload.map((polygon: any) => polygon.label)).toEqual([
      'crack.fatigue',
      'pothole',
    ])
  })

  test('one physical undo or redo action advances history by one step', async ({ page }) => {
    await loadAnnotator(page)
    await page.evaluate(() => {
      const store = (window as any).__crackToLabelStore
      if (!store) throw new Error('Store debug hook is unavailable')
      const box = (id: string, x: number) => ({
        id,
        x1: x,
        y1: 0,
        x2: x + 1,
        y2: 1,
        label: 'crack',
        selected: false,
      })
      store.setState({
        boxes: [box('b0', 0), box('b1', 2)],
        polygons: [],
        history: [
          { boxes: [], polygons: [] },
          { boxes: [box('b0', 0)], polygons: [] },
          { boxes: [box('b0', 0), box('b1', 2)], polygons: [] },
        ],
        historyIndex: 2,
      })
    })
    await page.waitForTimeout(100)
    expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().historyIndex)).toBe(2)

    await page.evaluate(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }))
    })
    expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().historyIndex)).toBe(1)
    await page.evaluate(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, repeat: true }))
    })
    expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().historyIndex)).toBe(1)

    await page.evaluate(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'y', ctrlKey: true }))
    })
    expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().historyIndex)).toBe(2)
    await page.evaluate(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'y', ctrlKey: true, repeat: true }))
    })
    expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().historyIndex)).toBe(2)
  })
})
