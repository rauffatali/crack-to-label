import { test, expect } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('persistent approvals and experiment selection have independent controls and counts', async ({ page }, testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64), binding = 'b'.repeat(64), raw = 'c'.repeat(64)
  const approved = new Set<string>()
  const rows = Array.from({ length: 600 }, (_, i) => ({
    stable_image_id: (i+1).toString(16).padStart(64, '0'),
    normalized_rel_path: (i < 60 ? 'test' : 'train') + '/images/' + String(i).padStart(4,'0') + '.png',
    image_id: i, annotation_count: 1, annotation_mode: 'nonempty', current_raw_identity: raw,
  }))
  // 60 held-out approvals and 200 previously approved training images.
  rows.slice(0,260).forEach(row => approved.add(row.stable_image_id))
  const batchSizes: number[] = []
  let failOnce = true
  let releaseSecond!: () => void
  const second = new Promise<void>(resolve => { releaseSecond = resolve })
  let scans = 0
  await page.route(url => url.pathname === '/api/trainer/current-project', route =>
    route.fulfill({ json: { project_scope: scope } }))
  await page.route(url => url.pathname === '/api/trainer/runs' || url.pathname === '/api/trainer/submissions', route =>
    route.fulfill({ json: { project_scope: scope, items: [], next_after_run_id: null, next_after_submission_id: null } }))
  await page.route(url => url.pathname === '/api/trainer/capabilities', route =>
    route.fulfill({ json: { project_scope: scope, control_token: 'f'.repeat(64), framework_available: true,
      candidate_scan_version: 1, reviewed_approval_version: 1, local_research_version: 1, profiles: { 'trusted-local-v1': ['cpu'] },
      devices: [{ id: 'cpu', label: 'CPU' }], models: [{ resource: 'yolov8n.pt', checkpoint_supported: true,
        identity: { provider_id: 'ultralytics', model_family: 'yolov8', model_scale: 'n', architecture_head: 'detect' } }],
      checkpoint_assets: [], limits: { research_max_images: 96, extended_research_images: 112, local_research_images: 10000, local_research_epochs: 500, local_research_batch: 64 } } }))
  await page.route(url => url.pathname === '/api/trainer/training-candidates/scans', route => {
    scans++
    return route.fulfill({ json: { scan_id: String(scans).padStart(32,'0'), dataset_binding: binding } })
  })
  const currentRows = () => rows.map(row => ({ ...row, eligible: approved.has(row.stable_image_id),
    state: approved.has(row.stable_image_id) ? 'approved' : 'requires_adoption',
    reason_code: approved.has(row.stable_image_id) ? null : 'legacy_content_reapproval_required',
    approved_identity: approved.has(row.stable_image_id) ? raw : null,
    approval_state: approved.has(row.stable_image_id) ? 'approved_for_training' : null }))
  await page.route(url => /^\/api\/trainer\/training-candidates\/scans\/[0-9]+$/.test(url.pathname), route => {
    const url = new URL(route.request().url())
    const after = Number(url.searchParams.get('after'))
    const items = currentRows().slice(after)
    return route.fulfill({ json: { scan_id: url.pathname.split('/').at(-1), dataset_binding: binding,
      state: 'complete', phase: 'complete', processed: rows.length, checked: rows.length, total: rows.length,
      candidate_count: rows.length, reused: scans > 1 ? rows.length : 0, workers: 4, items,
      next_after: after+items.length, error: null } })
  })
  await page.route('**/api/trainer/reviewed-approvals', async route => {
    const body = route.request().postDataJSON()
    expect(body.project_scope).toBe(scope); expect(body.dataset_binding).toBe(binding)
    const members = body.members as { stable_image_id: string; expected_raw_identity: string; state: string }[]
    expect(members.length).toBeLessThanOrEqual(20)
    const failures: { stable_image_id: string; code: string; message: string }[] = []
    const ids = new Set<string>()
    batchSizes.push(members.length)
    if (batchSizes.length === 2) await second
    for (const member of members) {
      expect(approved.has(member.stable_image_id)).toBe(false)
      expect(member.expected_raw_identity).toBe(raw)
      expect(member.state).toBe('approved_for_training')
      expect(rows.find(row => row.stable_image_id === member.stable_image_id)?.normalized_rel_path).toMatch(/^train\//)
      if (failOnce) {
        failOnce = false
        failures.push({ stable_image_id: member.stable_image_id, code: 'identity_conflict', message: 'App output changed after it was reviewed.' })
      } else {
        approved.add(member.stable_image_id); ids.add(member.stable_image_id)
      }
    }
    return route.fulfill({ json: { items: currentRows().filter(row => ids.has(row.stable_image_id)), failed: failures } })
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button', { name: 'Trainer', exact: true }).click()
  await page.getByRole('link', { name: 'Training runs', exact: true }).click()
  await page.getByRole('link', { name: 'Start new training' }).click()
  await page.getByLabel('Experiment name').fill('Bulk approval regression')
  const next = page.getByRole('button', { name: 'Continue', exact: true })
  await next.click()
  const card = page.getByRole('article', { name: 'YOLOv8 Detection', exact: true })
  await card.getByRole('button', { name: 'Select YOLOv8 Detection', exact: true }).click()
  await card.getByLabel('Model size', { exact: true }).selectOption('yolov8n.pt')
  await card.getByRole('button', { name: 'Confirm YOLOv8 Detection', exact: true }).click()
  await next.click()
  const count = page.getByLabel('Number of candidates to select')
  const apply = page.getByRole('button', { name: 'Apply', exact: true })
  const approvalsPanel = page.getByRole('region', {name:'Annotation approval', exact:true})
  const selectionPanel = page.getByRole('region', {name:'Training image selection', exact:true})
  const approvalCount = approvalsPanel.getByLabel('Number of candidates to approve')
  const coverage = approvalsPanel.getByRole('progressbar', {name:'Dataset approval coverage'})
  await expect(count).toHaveValue('20')
  await expect(approvalCount).toHaveValue('20')
  await expect(approvalsPanel.getByText('200 approved', {exact:true})).toBeVisible()
  await expect(approvalsPanel.getByText('340 awaiting approval', {exact:true})).toBeVisible()
  await expect(coverage).toHaveAttribute('max','540')
  await expect(coverage).toHaveAttribute('value','200')
  await expect(page.getByText('60 held-out test images',{exact:true})).toBeVisible()
  await expect(approvalsPanel.getByText('Approvals are saved across sessions and training experiments.')).toBeVisible()
  await expect(selectionPanel.getByText('Selection applies only to the current training experiment.')).toBeVisible()
  await expect(selectionPanel.getByText('0 of 200 selected', {exact:true})).toBeVisible()
  await count.fill('75')
  await approvalCount.fill('100')
  await expect(count).toHaveValue('75')
  await expect(apply).toBeEnabled()
  await approvalsPanel.getByRole('button', { name: 'Approve', exact: true }).click()
  expect(batchSizes).toEqual([])
  await page.getByRole('button', { name: 'Confirm approval', exact: true }).click()
  const progress = page.getByRole('progressbar', { name: 'Approval progress' })
  try {
    await expect(progress).toHaveAttribute('max', '100')
    await expect(progress).toHaveAttribute('value', '20')
    await expect(page.getByText('19 approved', { exact: false })).toBeVisible()
    await expect(page.getByText('1 failed', { exact: false }).first()).toBeVisible()
  } finally { releaseSecond() }
  await expect(approvalsPanel.getByText('99 of 100 approvals verified.', { exact: true })).toBeVisible()
  await expect(page.getByRole('alert').filter({ hasText: 'App output changed after it was reviewed.' })).toBeVisible()
  await expect(coverage).toHaveAttribute('value','299')
  await expect(approvalsPanel.getByText('299 approved', {exact:true})).toBeVisible()
  await expect(selectionPanel.getByText('0 of 299 selected',{exact:true})).toBeVisible()
  await approvalCount.fill('1')
  await approvalsPanel.getByRole('button', { name: 'Approve', exact: true }).click()
  await page.getByRole('button', { name: 'Confirm approval', exact: true }).click()
  await expect(approvalsPanel.getByText('1 newly approved', {exact:true})).toBeVisible()
  await expect(approvalsPanel.getByText('300 total approved', {exact:true})).toBeVisible()
  await expect(coverage).toHaveAttribute('value','300')
  await expect(approvalsPanel.getByRole('button', { name: 'Approve all (240)', exact: true })).toBeEnabled()
  await expect(approvalsPanel.getByRole('button', { name: 'Revoke all (300)', exact: true })).toBeEnabled()
  await expect(approvalsPanel.getByText('240 awaiting approval', {exact:true})).toBeVisible()
  await expect(count).toHaveValue('75')
  await count.fill('100')
  await expect(approvalCount).toHaveValue('1')
  await approvalsPanel.getByRole('button',{name:'Approve all (240)',exact:true}).click()
  await expect(page.getByRole('alertdialog').getByText(/Approve 240 reviewed/)).toBeVisible()
  await page.getByRole('alertdialog').getByRole('button',{name:'Cancel',exact:true}).click()
  await expect(apply).toBeEnabled()
  // Like EdmCrack600, the first two pages and part of the third contain test
  // images. A successful bulk selection must reveal the actual selected cards.
  await expect(page.getByText('Page 1 of 24', { exact: true })).toBeVisible()
  await expect(page.getByRole('checkbox', { name: 'Select test/images/0000.png', exact: true })).toBeDisabled()
  await apply.click()
  await expect(selectionPanel.getByText('100 of 300 selected', { exact: true })).toBeVisible()
  await expect(page.getByText('Page 3 of 24', { exact: true })).toBeVisible()
  const firstSelected = page.getByRole('checkbox', { name: 'Select train/images/0060.png', exact: true })
  await expect(firstSelected).toBeChecked()
  await expect(firstSelected).toBeInViewport()
  const toolbar = approvalsPanel.locator('..')
  await toolbar.screenshot({path:testInfo.outputPath('approval-selection-toolbar-desktop.png')})
  const originalViewport = page.viewportSize()!
  await page.setViewportSize({width:390,height:844})
  await expect(approvalsPanel).toBeVisible()
  await expect(selectionPanel).toBeVisible()
  for (const section of [approvalsPanel,selectionPanel]) {
    expect(await section.evaluate(el=>el.scrollWidth <= el.clientWidth + 1)).toBe(true)
  }
  await toolbar.screenshot({path:testInfo.outputPath('approval-selection-toolbar-mobile.png')})
  await page.setViewportSize(originalViewport)

  await expect(page.getByRole('checkbox', { name: 'Select test/images/0059.png', exact: true })).not.toBeChecked()
  await page.getByRole('button', { name: 'Next page', exact: true }).click()
  await expect(page.getByText('Page 4 of 24', { exact: true })).toBeVisible()
  // Reapplying an unchanged selection must still reveal it.
  await apply.click()
  await expect(page.getByText('Page 3 of 24', { exact: true })).toBeVisible()
  await expect(firstSelected).toBeChecked()
  await page.getByRole('button', { name: 'Clear selection', exact: true }).click()
  await expect(selectionPanel.getByText('0 of 300 selected', { exact: true })).toBeVisible()
  await expect(firstSelected).not.toBeChecked()
  await page.getByRole('button', { name: 'Previous page', exact: true }).click()
  await page.getByRole('button', { name: 'Select all', exact: true }).click()
  await expect(page.getByText('Page 3 of 24', { exact: true })).toBeVisible()
  await expect(selectionPanel.getByText('300 of 300 selected', { exact: true })).toBeVisible()
  await expect(firstSelected).toBeChecked()
  await expect(page.getByLabel('Epochs', { exact: true })).toHaveAttribute('max', '500')
  await page.getByLabel('Epochs', { exact: true }).fill('100')
  await expect(page.getByLabel('Epochs', { exact: true })).toHaveValue('100')
  await expect(page.getByText('The selected execution profile currently accepts up to 96 images per run.')).toHaveCount(0)
  await page.getByLabel('Split policy',{exact:true}).selectOption('generated')
  await page.getByLabel('Validation (%)',{exact:true}).fill('20')
  await page.getByRole('button',{name:'Create split',exact:true}).click()
  await page.getByText('Review split membership',{exact:true}).click()
  const membership=page.getByRole('region',{name:'Split membership',exact:true})
  await expect(membership.getByText('Showing 1-20 of 300 images',{exact:true})).toBeVisible()
  await expect(membership.getByRole('row')).toHaveCount(21)
  await membership.getByRole('button',{name:'Next split page',exact:true}).click()
  await expect(membership.getByText('Showing 21-40 of 300 images',{exact:true})).toBeVisible()
  await membership.getByRole('button',{name:'Validation 60',exact:true}).click()
  await expect(membership.getByText('Showing 1-20 of 60 images',{exact:true})).toBeVisible()
  await expect.poll(async()=>await membership.getByRole('combobox').evaluateAll(nodes=>nodes.every(node=>(node as HTMLSelectElement).value==='validation'))).toBe(true)
  await membership.getByRole('button',{name:'All 300',exact:true}).click()
  await membership.getByRole('searchbox',{name:'Search split images'}).fill('train/images/0060.png')
  const role=membership.getByRole('combobox',{name:'train/images/0060.png',exact:true})
  await expect(role).toBeVisible()
  const beforeRole=await role.inputValue()
  await role.selectOption(beforeRole==='train'?'validation':'train')
  await expect(role).toHaveValue(beforeRole==='train'?'validation':'train')
  await membership.getByRole('searchbox',{name:'Search split images'}).fill('')
  const scrollArea=membership.getByLabel('Split membership rows',{exact:true})
  expect(await scrollArea.evaluate(el=>el.scrollHeight>el.clientHeight)).toBe(true)
  await membership.screenshot({path:testInfo.outputPath('split-membership-desktop.png')})
  await page.setViewportSize({width:390,height:844})
  expect(await membership.evaluate(el=>el.scrollWidth<=el.clientWidth+1)).toBe(true)
  await membership.screenshot({path:testInfo.outputPath('split-membership-mobile.png')})
  await page.setViewportSize(originalViewport)
  expect(batchSizes).toEqual([20,20,20,20,20,1])
  expect(approved.size).toBe(360)
})
