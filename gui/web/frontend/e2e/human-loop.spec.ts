import { expect, test } from '@playwright/test'
import { installMockBackend } from './mock-backend'

test('Human Loop aligns the empty-state cards on desktop', async ({page}) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const emptyLake = {scope, revision:0, active:null, policy:null, runtime:{}}
  await page.route(url => url.pathname === '/api/trainer/context', r => r.fulfill({
    json:{project_scope:scope, control_token:'token'},
  }))
  await page.route(url => url.pathname === '/api/model-lake', r => r.fulfill({
    json:{...emptyLake, versions:[]},
  }))
  await page.route(url => url.pathname === '/api/model-lake/human-loop', r => r.fulfill({
    json:{...emptyLake, current:null, cycles:[], collections:[], datasets:[], attempts:[], candidates:[], composition:null},
  }))

  await page.setViewportSize({width:1280,height:800})
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\fixture')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.getByRole('button',{name:'Human Loop',exact:true}).click()
  const start = page.getByRole('region', {name:'Start a learning cycle'})
  const history = page.getByRole('complementary').filter({has:page.getByRole('heading',{name:'Cycle history'})})
  await expect(start).toBeVisible()
  await expect(history).toBeVisible()
  const desktopStart = (await start.boundingBox())!
  const desktopHistory = (await history.boundingBox())!
  expect(desktopHistory.y).toBe(desktopStart.y)
  expect(desktopHistory.height).toBe(desktopStart.height)

  await page.setViewportSize({width:420,height:900})
  const narrowStart = (await start.boundingBox())!
  const narrowHistory = (await history.boundingBox())!
  expect(narrowHistory.y).toBeGreaterThan(narrowStart.y + narrowStart.height)
})

test('Human Loop resumes a cycle from durable state and keeps adoption explicit', async ({page}, testInfo) => {
  await installMockBackend(page)
  const scope = 'a'.repeat(64)
  const baseline = 'b'.repeat(64)
  const candidate = 'c'.repeat(64)
  const cycle = 'd'.repeat(32)
  const snapshot = 'e'.repeat(64)
  const benchmark = 'f'.repeat(64)
  const policy = {id: '1'.repeat(64), rules: [{metric: 'box.map50_95', minimum: 0, direction: 'maximize', required: true}]}
  const runtime = {version_id: baseline, preview: true, loading: false, loaded_model: {display_name: 'Temporary preview'}}
  let revision = 2
  let decision: {decision: 'adopt'; candidate_id: string; reason: string} | undefined
  let active: string | null = null
  let adopted = 0
  let prepared = false
  let trained = false
  let registered = false
  let baselineEvaluated = false
  let matched = false
  let eligibleImages = 0
  let splitFrozen = false
  let multipleSplits = false
  const versions = [
    {id: baseline, name: 'Pavement baseline', status:'candidate', compatibility_error: null, role:'last', task:'object_detection'},
    {id: candidate, name: 'Adapted checkpoint', status:'candidate', compatibility_error: null, role:'last', task:'object_detection'},
  ]
  const route = (name: string) => (url: URL) => url.pathname === '/api/' + name
  await page.route(route('trainer/context'), r => r.fulfill({json: {project_scope: scope, control_token: 'token'}}))
  await page.route(route('model-lake'), r => r.fulfill({json: {scope, revision, active, versions, policy, runtime}}))
  await page.route(route('model-lake/human-loop'), r => r.fulfill({json: {
    scope, revision, active, policy, runtime, current: active && !decision ? cycle : null, collections: [],
    datasets: [{scope, name:'Pavement dataset', path:'D:\\fixture',
      partitions:splitFrozen ? [{id:'9'.repeat(64), counts:{train:2,validation:1,test:1}},
        ...(multipleSplits ? [{id:'7'.repeat(64), counts:{train:3,validation:2,test:1}}] : [])] : [],
      feedback:{eligible:eligibleImages, unresolved:1, excluded:1, unavailable:0, outcomes:{corrected:eligibleImages, unresolved:1}}}],
    cycles: active ? [{id:cycle, baseline_id:baseline, target:2, scopes:[scope], started_at:'2026-12-29T12:00:00Z',
      preparation:prepared ? {snapshot_id:snapshot,eligible_images:2} : undefined, decision}] : [],
    attempts:trained ? [{run_id:'8'.repeat(32), name:'Adaptation attempt', kind:'training', state:'SUCCEEDED'}] : [],
    composition:prepared ? {replay:{count:1,seed:0}, contributions:[{scope,kind:'new',role:'train',source_members:2}]} : null,
    metric_labels: {'class.0.box.map50': 'Box AP50 · class · Crack'},
    candidates:registered ? [{id:candidate,status:decision ? 'active' : 'candidate',comparisons:[{
      scope,snapshot_id:benchmark,baseline_count:baselineEvaluated ? 1 : 0,candidate_count:matched ? 1 : 0,
      pair:matched ? {eligible:true,baseline_evaluation_id:'3'.repeat(64),candidate_evaluation_id:'4'.repeat(64),
        rules:[{rule:{metric:'box.map50_95'},baseline:.26,candidate:.27,outcome:'passed'},
          {rule:{metric:'class.0.box.map50'},baseline:.43,candidate:.45,outcome:'passed'}],
        comparison:{classification:'strict',differences:[]}} : null,
    }]}] : [],
  }}))
  await page.route(route('model-lake/human-loop/start'), async r => {
    expect(r.request().postDataJSON()).toEqual({revision,baseline_id:baseline, target:2,scopes:[scope]})
    revision++; active = baseline
    await r.fulfill({json:{cycle_id:cycle}})
  })
  await page.route(route('model-lake/human-loop/prepare'), async r => {
    expect(r.request().postDataJSON()).toMatchObject({revision,cycle_id:cycle,
      sources:[{scope,partition_id:'9'.repeat(64)}], replay_count:1})
    revision++; prepared = true
    await r.fulfill({json:{snapshot_id:snapshot}})
  })
  await page.route(route('model-lake/human-loop/decision'), async r => {
    expect(r.request().postDataJSON()).toEqual({revision,cycle_id:cycle,decision:'adopt',
      candidate_id:candidate,reason:'Matched held-out results',acknowledged:true,
      evidence:[{snapshot_id:benchmark,baseline_evaluation_id:'3'.repeat(64),candidate_evaluation_id:'4'.repeat(64)}]})
    revision++; adopted++; active = candidate
    decision = {decision:'adopt',candidate_id:candidate,reason:'Matched held-out results'}
    await r.fulfill({json:{saved:true}})
  })
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\fixture')
  await page.getByRole('button',{name:/Validate Path/i}).click()
  await page.getByRole('button',{name:/Load Dataset/i}).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button',{name:'Human Loop',exact:true}).click()
  await page.getByLabel('Baseline',{exact:true}).selectOption(baseline)
  await page.getByLabel('Eligible image target').fill('2')
  await page.screenshot({path:testInfo.outputPath('cycle-setup.png')})
  await page.getByRole('button',{name:'Start cycle and select baseline'}).click()
  const cycleWorkspace = page.getByRole('article', {name:'Cycle 1'})
  await expect(cycleWorkspace.getByRole('region', {name:'Training'})).toBeHidden()
  const prepare = page.getByRole('button',{name:'Prepare adaptation',exact:true})
  const trainerReview = page.getByRole('link', {name:'Open Trainer data review'})
  await expect(page.getByRole('link', {name:'Open Annotator with baseline'})).toBeVisible()
  await expect(page.getByText('2 more eligible images needed.')).toBeVisible()
  await expect(trainerReview).toHaveAttribute('href', '/trainer?view=new&return=datasets&cycle=' + cycle)
  await expect(prepare).toBeDisabled()
  await expect(page.getByText('Replay settings', {exact:true})).toBeHidden()
  await page.screenshot({path:testInfo.outputPath('collecting.png')})
  await page.setViewportSize({width:390,height:844})
  await expect.poll(() => page.locator('main').evaluate(main => main.scrollWidth <= main.clientWidth)).toBe(true)
  await page.screenshot({path:testInfo.outputPath('collecting-narrow.png')})
  await page.setViewportSize({width:1280,height:720})
  await page.getByText('Cycle decision', {exact:true}).click()
  await expect(page.getByRole('button', {name:'End cycle'})).toBeVisible()
  await page.getByText('Cycle decision', {exact:true}).click()
  await expect(page.getByText('Temporary preview (preview)')).toBeVisible()
  eligibleImages = 2
  await page.getByRole('button', {name:'Refresh cycle'}).click()
  await expect(page.getByText('Feedback target reached. Review the training split below.')).toBeVisible()
  await expect(prepare).toBeDisabled()
  await expect(page.getByText('Pavement dataset needs a reviewed split.')).toBeVisible()
  splitFrozen = true
  await page.getByRole('button', {name:'Refresh cycle'}).click()
  await expect(prepare).toBeEnabled()
  const trainingData = page.getByRole('region', {name:'Confirm training data'})
  await expect(trainingData.getByRole('combobox', {name:/Reviewed split/})).toBeHidden()
  await expect(trainingData.getByText('Reviewed split selected')).toBeVisible()
  await page.getByText('What counts as feedback?', {exact:true}).click()
  await expect(page.getByText('2 eligible · 1 unresolved · 1 excluded · 0 unavailable')).toBeVisible()
  await page.getByText('What counts as feedback?', {exact:true}).click()
  await page.getByText('Replay settings', {exact:true}).click()
  await page.getByLabel('Replay strategy').selectOption('sample')
  await page.getByLabel('Replay images').fill('1')
  await trainingData.screenshot({path:testInfo.outputPath('06-confirm-training-data.png')})
  multipleSplits = true
  await page.getByRole('button', {name:'Refresh cycle'}).click()
  const splitPicker = page.getByRole('combobox', {name:'Reviewed split for Pavement dataset'})
  await expect(splitPicker).toBeVisible()
  await expect(prepare).toBeDisabled()
  await splitPicker.selectOption('9'.repeat(64))
  await expect(prepare).toBeEnabled()
  await prepare.click()
  await expect(page.getByRole('link',{name:'Open adaptation in Trainer'})).toHaveAttribute('href',
    new RegExp('snapshot=' + snapshot + '.*cycle=' + cycle))
  await expect(page.getByText('Waiting for a registered candidate')).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('training.png')})
  trained = true
  await page.reload()
  await expect(page.getByRole('link', {name:'Open results in Trainer'})).toHaveAttribute('href',
    '/trainer?view=results&run=' + '8'.repeat(32) + '&cycle=' + cycle)
  registered = true
  await page.reload()
  await expect(page.getByRole('link', {name:'Evaluate baseline'})).toHaveAttribute('href',
    '/trainer?view=models&version=' + baseline + '&cycle=' + cycle + '&test=1')
  baselineEvaluated = true
  await page.reload()
  await expect(page.getByRole('link', {name:'Evaluate candidate'})).toHaveAttribute('href',
    '/trainer?view=models&version=' + candidate + '&cycle=' + cycle + '&test=1')
  matched = true
  await page.reload()
  await expect(page.getByText('Comparison policy passed')).toBeVisible()
  await page.screenshot({path:testInfo.outputPath('comparison.png')})
  await expect(cycleWorkspace.getByRole('heading', {name:'Training',exact:true})).toBeHidden()
  await page.getByText('Comparison policy passed', {exact:true}).click()
  const comparison = page.getByRole('table')
  await expect(comparison.getByRole('columnheader', {name:'Baseline'})).toBeVisible()
  await expect(comparison.getByRole('columnheader', {name:'Candidate'})).toBeVisible()
  await expect(comparison.getByRole('rowheader', {name:'Box AP',exact:true})).toBeVisible()
  await expect(comparison.getByRole('rowheader', {name:'Box AP50 · class · Crack',exact:true})).toBeVisible()
  await comparison.screenshot({path:testInfo.outputPath('15-comparison-evidence.png')})
  await page.getByText('Comparison policy passed', {exact:true}).click()
  const adopt = page.getByRole('button',{name:'Adopt candidate',exact:true})
  await expect(adopt).toBeDisabled()
  await page.getByLabel('Decision reason').fill('Matched held-out results')
  await expect(adopt).toBeDisabled()
  await page.getByRole('checkbox',{name:/I authorize operational adoption/}).check()
  await adopt.click()
  await expect(page.getByText('Adopted',{exact:true})).toBeVisible()
  expect(adopted).toBe(1)
  await page.setViewportSize({width:420,height:900})
  await expect(page.getByRole('button',{name:'Roll back to baseline'})).toBeVisible()
  await expect.poll(() => page.locator('main').evaluate(main => main.scrollWidth <= main.clientWidth)).toBe(true)
  await page.screenshot({path:testInfo.outputPath('adopted-narrow.png'),fullPage:true})
  await page.getByRole('button', {name:'Start another cycle'}).click()
  await expect(cycleWorkspace).toBeHidden()
  await page.getByRole('button', {name:'Back to cycle'}).click()
  await expect(page.getByRole('button',{name:'Roll back to baseline'})).toBeVisible()
})
