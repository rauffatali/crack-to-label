import { expect, test } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('empty confirmation binds to the checked revision and can be renewed without reload', async ({ page }) => {
  await installMockBackend(page)
  let revision = 'a'.repeat(64)
  const writes: Record<string, any>[] = []
  await page.route('**/api/images/*/annotation-feedback', route => route.fulfill({ json: { revision } }))
  await page.route('**/api/images/*/annotations', async route => {
    if (route.request().method() !== 'PUT') return route.fallback()
    writes.push(route.request().postDataJSON())
    return writes.length === 1
      ? route.fulfill({ status: 409, json: { detail: { code: 'EMPTY_CONFIRMATION_STALE' } } })
      : route.fulfill({ json: { success: true } })
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByLabel('YOLO Bbox', { exact: true }).check()
  const confirm = page.getByLabel('Confirm empty image on save')
  const save = page.getByRole('button', { name: 'Save annotations', exact: true })
  const checkAtRevision = async () => {
    const read = page.waitForResponse(response => response.url().endsWith('/annotation-feedback'))
    await confirm.check()
    await read
  }
  await checkAtRevision()
  revision = 'b'.repeat(64)
  await save.click()
  await expect(page.getByText('The empty-image confirmation expired.', { exact: false })).toBeVisible()
  await expect(confirm).not.toBeChecked()
  expect(writes[0].feedback.expected_revision).toBe('a'.repeat(64))
  await checkAtRevision()
  await save.click()
  await expect.poll(() => writes.length).toBe(2)
  expect(writes[1].feedback.expected_revision).toBe(revision)
})

for (const [result, message] of [
  ['empty', 'Prompt annotations were kept.'],
  ['failed', 'Fixture inference failed'],
  ['stale', null],
] as const) {
  test(`${result} SAM box-prompt Detect preserves the saved rectangle`, async ({ page }) => {
    await installMockBackend(page)
    await page.route('**/api/ai/status', route => route.fulfill({ json: {
      loaded: true, model: 'SAM', prompt_family: 'sam', supports_prompt: true, supports_box_prompt: true,
    } }))
    const box = [0.1, 0.1, 0.9, 0.9]
    await page.route('**/api/images/1/annotations*', route => route.request().method() === 'GET'
      ? route.fulfill({ json: { boxes: [box], box_labels: ['crack'], polygons: [] } })
      : route.fulfill({ json: { success: true } }))
    await page.route('**/api/ai/predict', route => {
      if (result === 'failed') return route.fulfill({ status: 422, json: { detail: { message } } })
      if (result === 'stale') return route.fulfill({ status: 409, json: { detail: { code: 'AI_PREDICTION_STALE' } } })
      return route.fulfill({ json: { boxes: [], polygons: [], labels: [], scores: [], feedback_batch_id: 'a'.repeat(32) } })
    })
    await page.goto('/setup')
    await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
    await page.getByRole('button', { name: /Validate Path/i }).click()
    await page.getByRole('button', { name: /Load Dataset/i }).click()
    await page.waitForURL('**/annotate')
    await page.getByLabel('YOLO Bbox', { exact: true }).check()
    const frame = await page.locator('.konvajs-content canvas').first().boundingBox()
    await page.mouse.click(frame!.x + frame!.width / 2, frame!.y + frame!.height / 2)
    await expect(page.getByLabel('Label for selection')).toHaveValue('crack')
    const prediction = page.waitForResponse(response => response.url().endsWith('/api/ai/predict'))
    const detect = page.getByRole('button', { name: 'Detect', exact: true })
    await detect.click()
    await prediction
    await expect(detect).toBeEnabled()
    if (message) await expect(page.getByText(message, { exact: false })).toBeVisible()
    await expect(page.getByLabel('Label for selection')).toHaveValue('crack')
    const save = page.waitForRequest(request => request.method() === 'PUT' && request.url().includes('/annotations'))
    await page.getByRole('button', { name: 'Save annotations', exact: true }).click()
    const payload = (await save).postDataJSON()
    expect(payload.boxes).toEqual([box])
    expect(payload.automatic_feedback).toBeUndefined()
  })
}

test('a SAM prompt box is consumed while the drawing class labels the prediction', async ({ page }) => {
  await installMockBackend(page)
  await page.route('**/api/ai/status', route => route.fulfill({ json: {
    loaded: true, model: 'SAM', prompt_family: 'sam', supports_prompt: true, supports_box_prompt: true,
  } }))
  const promptBox = [0.1, 0.1, 0.9, 0.9]
  await page.route('**/api/images/1/annotations*', route => route.request().method() === 'GET'
    ? route.fulfill({ json: { boxes: [promptBox], box_labels: ['crack'], polygons: [] } })
    : route.fulfill({ json: { success: true } }))
  await page.route('**/api/ai/predict', route => route.fulfill({ json: {
    boxes: [[2, 2, 12, 12]], polygons: [], labels: [''], scores: [0.8],
    proposal_ids: ['a'.repeat(32)], feedback_batch_id: 'b'.repeat(32),
  } }))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByLabel('YOLO Bbox', { exact: true }).check()
  await page.getByLabel('Default for new shapes').selectOption('crack')
  const frame = await page.locator('.konvajs-content canvas').first().boundingBox()
  await page.mouse.click(frame!.x + frame!.width / 2, frame!.y + frame!.height / 2)
  const request = page.waitForRequest(value => value.url().endsWith('/api/ai/predict'))
  await page.getByRole('button', { name: 'Detect', exact: true }).click()
  expect((await request).postDataJSON().prompt.boxes).toHaveLength(1)
  await expect(page.getByText('Predict complete.', { exact: true })).toBeVisible()
  const save = page.waitForRequest(value => value.method() === 'PUT' && value.url().includes('/annotations'))
  await page.getByRole('button', { name: 'Save annotations', exact: true }).click()
  expect((await save).postDataJSON()).toMatchObject({ boxes: [[2, 2, 12, 12]], box_labels: ['crack'] })
})

test('a selection click during Detect preserves blank geometry until the user assigns its class', async ({ page }) => {
  await installMockBackend(page)
  await page.route('**/api/ai/status', route => route.fulfill({ json: {
    loaded: true, loading: false, model: 'SAM 2', prompt_family: 'sam', supports_box_prompt: true,
  } }))
  let release!: () => void
  const pending = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/ai/predict', async route => {
    await pending
    await route.fulfill({ json: {
      boxes: [[90, 90, 180, 180]], polygons: [], labels: [''], scores: [0.8],
      proposal_ids: ['a'.repeat(32)], feedback_batch_id: 'b'.repeat(32),
    } })
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByLabel('YOLO Bbox', { exact: true }).check()
  const detect = page.getByRole('button', { name: 'Detect', exact: true })
  const started = page.waitForRequest(request => request.url().endsWith('/api/ai/predict'))
  await detect.click()
  await started
  const frame = await page.locator('.konvajs-content canvas').first().boundingBox()
  await page.mouse.click(frame!.x + 25, frame!.y + 25)
  release()
  await expect(page.getByText('Predict complete.', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Save annotations', exact: true }).click()
  await expect(page.getByText('Assign a project label to every box and polygon before saving.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Clear boxes', exact: true })).toBeEnabled()
  await page.keyboard.press('Control+a')
  await page.getByLabel('Label for selection').selectOption('crack')
  const saved = page.waitForRequest(request => request.method() === 'PUT' && request.url().includes('/annotations'))
  await page.getByRole('button', { name: 'Save annotations', exact: true }).click()
  expect((await saved).postDataJSON().automatic_feedback.class_assignments).toEqual({ ['a'.repeat(32)]: 'human' })
})

test('deleting the only AI proposal leaves a pending save and protects navigation', async ({ page }) => {
  await installMockBackend(page)
  await page.route('**/api/dataset/load', route => route.fulfill({ json: {
    success: true, labels: ['crack'], stats: { total_images: 2, annotated_images: 0, formats: [] },
    images: [
      { id: 1, filename: 'tiny.png', rel_path: 'images/tiny.png' },
      { id: 2, filename: 'next.png', rel_path: 'images/next.png' },
    ],
  } }))
  await page.route('**/api/ai/status', route => route.fulfill({ json: { loaded: true, model: 'YOLO11' } }))
  await page.route('**/api/images/*/annotations', route => route.request().method() === 'GET'
    ? route.fulfill({ json: { boxes: [], polygons: [] } }) : route.fallback())
  await page.route('**/api/ai/predict', route => route.fulfill({ json: {
    boxes: [[90, 90, 180, 180]], polygons: [], labels: ['crack'], scores: [0.8],
    proposal_ids: ['a'.repeat(32)], feedback_batch_id: 'b'.repeat(32),
  } }))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByLabel('YOLO Bbox', { exact: true }).check()
  await page.getByRole('button', { name: 'Detect', exact: true }).click()
  await expect(page.getByText('Predict complete.', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Clear boxes', exact: true }).click()
  await expect(page.getByText('unsaved', { exact: false }).last()).toBeVisible()
  const saved = page.waitForRequest(request => request.method() === 'PUT' && request.url().includes('/annotations'))
  await page.getByRole('button', { name: 'Next image', exact: true }).click()
  expect((await saved).postDataJSON().automatic_feedback).toMatchObject({
    displayed_ids: ['a'.repeat(32)], canvas_ids: [], reviewed_empty: false,
  })
})

test('Detect and ordinary Save track only an applied batch through undo, redo and repeated inference', async ({ page }) => {
  await installMockBackend(page)
  const passes: { before: Record<string, unknown> }[] = []
  const writes: Record<string, any>[] = []
  await page.route('**/api/ai/status', route => route.fulfill({ json: {
    loaded: true, loading: false, model: 'YOLO11', prompt_family: 'none',
  } }))
  await page.route('**/api/ai/predict', async route => {
    passes.push(route.request().postDataJSON().detect_context)
    const id = passes.length.toString(16)
    await route.fulfill({ json: {
      boxes: [[100 + passes.length * 40, 100, 120 + passes.length * 40, 140]], polygons: [],
      labels: ['crack'], scores: [0.8], provenance: { model: 'YOLO11' },
      proposal_ids: [id.repeat(32)], feedback_batch_id: (passes.length + 4).toString(16).repeat(32),
    } })
  })
  await page.route('**/api/images/*/annotations', async route => {
    if (route.request().method() !== 'PUT') return route.fallback()
    writes.push(route.request().postDataJSON())
    await route.fulfill({ json: { success: true } })
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')

  const quality = page.getByRole('region', { name: 'Annotation Review', exact: true })
  await expect(quality.getByRole('status')).toHaveText('No annotation selected')
  await expect(page.getByRole('heading', { name: 'AI Proposal Review' })).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Save AI feedback' })).toHaveCount(0)
  const sidebar = page.getByText('Instance IDs', { exact: true })
    .or(page.getByTitle('Generate shared boxes for missing instances'))
    .or(quality.getByRole('heading'))
  await expect(sidebar).toHaveText(['Instance IDs', 'Generate boxes', 'Annotation Review'])

  await page.getByLabel('YOLO Bbox', { exact: true }).check()
  const detect = page.getByRole('button', { name: 'Detect', exact: true })
  const save = async () => {
    const request = page.waitForRequest(req => req.method() === 'PUT' && req.url().includes('/annotations'))
    await page.getByRole('button', { name: 'Save annotations', exact: true }).click()
    await request
    await expect(page.getByRole('button', { name: 'Save annotations', exact: true })).toBeEnabled()
  }
  await detect.click()
  await expect(page.getByText('Predict complete.', { exact: true })).toBeVisible()
  expect(writes).toHaveLength(0)
  await page.getByRole('button', { name: 'Undo', exact: true }).click()
  await save()
  expect(writes[0].automatic_feedback).toBeUndefined()

  await detect.click()
  await expect.poll(() => passes.length).toBe(2)
  await expect(detect).toBeEnabled()
  await page.getByRole('button', { name: 'Undo', exact: true }).click()
  await page.getByRole('button', { name: 'Redo', exact: true }).click()
  await detect.click()
  await expect.poll(() => passes.length).toBe(3)
  await expect(detect).toBeEnabled()
  expect(Object.keys(passes[2].before)).toContain('2'.repeat(32))
  await save()
  expect(writes[1].automatic_feedback).toMatchObject({
    batch_id: '7'.repeat(32),
    displayed_ids: ['3'.repeat(32)],
    canvas_ids: expect.arrayContaining(['2'.repeat(32), '3'.repeat(32)]),
    drawn_ids: [],
    reviewed_empty: false,
  })
})
