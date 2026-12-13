import { expect, test, type Page } from '@playwright/test'
import { installMockBackend } from './mock-backend'

async function start(page: Page, count = 7) {
  await installMockBackend(page)
  const images = Array.from({ length: count }, (_, i) => ({
    id: i + 1, filename: 'road-' + i + '.png', rel_path: (i % 2 ? 'North/' : 'South/') + 'road-' + i + '.png',
  }))
  await page.route('**/api/dataset/load', route => route.fulfill({ json: {
    success: true, images, labels: ['Crack', 'Patch'], review_generation: 'a',
  } }))
  await page.route('**/api/annotations/review-index*', route => route.fulfill({ json: {
    review_generation: 'a', total_images: count,
    images: images.map(({ id, rel_path }) => ({
      image_id: id, rel_path, review_token: 'token' + id,
      labels: id === 1 ? [] : ['Crack', 'Patch'], severities: ['low', 'high'],
      confidences: ['high'], has_needs_review: true, has_reviewed: true, has_unresolved_review: true,
    })),
  } }))
  await page.route(/\/api\/images\/\d+(\?|$)/, route => {
    const id = Number(new URL(route.request().url()).pathname.split('/').pop())
    return route.fulfill({ json: { ...images[id - 1], width: 200, height: 100, has_mask: false } })
  })
  await page.route('**/api/annotations/class-counts', route => route.fulfill({json: {counts: []}}))
  await page.route('**/review-preview?*', route => {
    const id = Number(new URL(route.request().url()).pathname.split('/')[3])
    return route.fulfill({json:{
      detail:{...images[id-1], width:200,height:100,has_mask:false},
      annotations: id === 1 || id === 7 ? {boxes:[],box_labels:[],polygons:[],polygon_labels:[]} : {
        boxes:[[10,20,50,60],[110,15,150,80],[0,0,0,0]], box_labels:['Crack','Patch','Crack'],
        box_instance_ids:[1,2,3], box_severity:['low','high','unknown'],
        polygons:[[[10,20],[50,20],[30,60]],[[0,0],[0,1],[0,2]]], polygon_labels:['Crack','Crack'],polygon_instance_ids:[1,4],
      }
    }})
  })
  await page.route('**/review-thumbnail?*', route => route.fulfill({contentType:'image/svg+xml',
    body:'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><rect width="200" height="100" fill="gray"/></svg>'}))
  await page.route(/\/api\/images\/\d+\/(content|thumbnail)(\?|$)/,route=>route.fulfill({contentType:'image/svg+xml',
    body:'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" />'}))
  await page.goto('/setup')
  await page.locator('#dataset-path').fill('D:\\e2e\\fixture\\dataset')
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await expect(page.getByRole('heading', {name:'Dataset Info'})).toBeVisible()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await page.waitForURL('**/annotate')
  await page.getByRole('button', { name: 'Filter images' }).click()
}

test('one image-level sequence for search, class and severity', async ({ page }, testInfo) => {
  await start(page)
  await expect(page.getByRole('dialog')).toBeVisible()
  await page.screenshot({ path: testInfo.outputPath('filters.png') })
  await page.getByLabel('Filename or relative path').fill('nOrTh/')
  await page.getByLabel('Class', {exact:true}).selectOption('Crack')
  await page.getByLabel('Severity', {exact:true}).selectOption('high')
  await expect(page.getByText('3 of 7 images')).toBeVisible()
  await page.getByRole('button', {name:'Compare matching images'}).click()
  await expect(page.getByRole('article')).toHaveCount(3)
  await expect(page.getByLabel('Crop to class')).toBeEnabled()
  await expect(page.getByLabel('Crop to class')).not.toBeChecked()
  await expect(page.getByRole('article').locator('h3')).toHaveText(['North/road-1.png','North/road-3.png','North/road-5.png'])
  await page.goBack()
  await page.getByRole('button',{name:'Next image'}).click()
  await expect.poll(() => page.evaluate(() => (window as any).__crackToLabelStore.getState().currentImageId)).toBe(2)
})

const button = (page:Page, name:string) => page.getByRole('button',{name,exact:true})
const enter = (page:Page) => button(page,'Compare matching images').click()
const gallery = (page:Page) => page.getByRole('region',{name:'Matching images'})

test('crop, linked shapes, metadata-only fallback, pins, keyboard and reset', async ({page}) => {
  let previews = 0
  page.on('request', req => { if (req.url().includes('/review-preview')) previews++ })
  await start(page)
  await enter(page)
  await expect(gallery(page).locator('svg')).toHaveCount(7)
  await expect(page.getByLabel('Crop to class')).toBeDisabled()
  const second = gallery(page).getByRole('article').nth(1)
  await expect(second).toContainText('3 shapes')
  await expect(second.locator('svg')).toHaveAttribute('viewBox','0 0 200 100')
  await button(page,'Filter images').click()
  await page.getByLabel('Class',{exact:true}).selectOption('Crack')
  await button(page,'Apply').click()
  await expect(gallery(page).getByText('No target geometry')).toHaveCount(1)
  const first = gallery(page).getByRole('article').first()
  await expect(first).toContainText('2 shapes')
  await expect(page.getByLabel('Crop to class')).not.toBeChecked()
  await expect(first.locator('svg')).toHaveAttribute('viewBox','0 0 200 100')
  await page.getByLabel('Crop to class').check()
  await expect(first.locator('svg')).toHaveAttribute('viewBox','4 14 52 52')
  await page.getByLabel('Show other labels').check()
  await expect(first.locator('rect')).toHaveCount(2)
  await page.getByLabel('Crop to class').uncheck()
  await expect(first.locator('svg')).toHaveAttribute('viewBox','0 0 200 100')
  await page.getByLabel('Tile size').press('ArrowRight')
  for(let i=0;i<5;i++) await gallery(page).getByRole('article').nth(i).getByRole('button').first().press('Enter')
  await expect(page.getByText(/Four images are pinned/)).toBeVisible()
  await expect(page.getByRole('region',{name:'Pinned images'}).getByRole('article')).toHaveCount(4)
  expect(previews).toBe(7)
  await page.setViewportSize({width:360,height:700})
  expect(await page.locator('main').evaluate(el=>el.scrollWidth<=el.clientWidth)).toBe(true)
  await page.getByLabel('Crop to class').check()
  await button(page,'Filter images').click()
  await page.getByLabel('Filename or relative path').fill('nothing')
  await expect(page.getByText('Removed pins outside the current filters.')).toBeAttached()
  await button(page,'Apply').click()
  await button(page,'Reset filters').click()
  await expect(gallery(page).getByRole('article')).toHaveCount(7)
  await expect(page.getByLabel('Crop to class')).toBeDisabled()
  await expect(button(page,'Clear pins')).toHaveCount(0)
  await button(page,'Filter images').click()
  await page.getByLabel('Class',{exact:true}).selectOption('Crack')
  await button(page,'Apply').click()
  await expect(page.getByLabel('Crop to class')).not.toBeChecked()
})

test('pixels appear before delayed overlays and exact open waits for geometry', async ({page}) => {
  await start(page)
  let release!: () => void
  const wait = new Promise<void>(resolve => { release = resolve })
  await page.route('**/review-preview?*', async route => {
    await wait
    await route.fallback().catch(() => {})
  })
  try {
    await enter(page)
    const first = gallery(page).getByRole('article').first()
    await expect(first.locator('img')).toBeVisible()
    await expect(first.getByText('Loading annotations…')).toBeVisible()
    await expect(first.getByRole('button',{name:/^Open /})).toBeDisabled()
    release()
    await expect(first.locator('svg')).toBeVisible()
    await expect(first.getByRole('button',{name:/^Open /})).toBeEnabled()
  } finally {
    release()
  }
})

test('rescan blocks stale numeric-id operations and retains the exact image', async ({page}) => {
  await start(page)
  await button(page,'Apply').click()
  await expect.poll(() => page.evaluate(() => {
    const s = (window as any).__crackToLabelStore.getState()
    return s.reviewStatus === 'ready' && !s.loadingImage && !s.loadingAnnotations
  })).toBe(true)
  const original = await page.evaluate(() => (window as any).__crackToLabelStore.getState().currentImageDetail.rel_path)
  let release!: () => void
  const pending = new Promise<void>(resolve => { release = resolve })
  let writes = 0
  page.on('request', r => { if (r.method() === 'PUT' && r.url().includes('/annotations')) writes++ })
  const images = await page.evaluate(() => {
    const { images } = (window as any).__crackToLabelStore.getState()
    return images.map((im: any, i: number) => ({ ...im, id: i + 10 }))
  })
  await page.route('**/api/dataset/rescan', async route => {
    await pending
    await route.fulfill({json:{success:true,images,labels:['Crack','Patch'],review_generation:'b'}})
  })
  await page.route('**/api/annotations/review-index*', route => route.fulfill({json:{
    review_generation:'b', total_images:images.length,
    images:images.map((im:any)=>({image_id:im.id,rel_path:im.rel_path,review_token:'new'+im.id,labels:[]}))
  }}))
  await page.route(/\/api\/images\/\d+(\?|$)/, route => {
    const id=Number(new URL(route.request().url()).pathname.split('/').pop())
    return route.fulfill({json:{...images.find((im:any)=>im.id===id),width:200,height:100,has_mask:false}})
  })
  await page.evaluate(() => { void (window as any).__crackToLabelStore.getState().rescanDataset() })
  try {
    await expect(page.getByText('Refreshing dataset...', {exact:true})).toBeVisible()
    const blocked = await page.evaluate(async () => {
      const s = (window as any).__crackToLabelStore.getState()
      return [await s.saveCurrentAnnotations(), await s.navigateTo(2)]
    })
    expect(blocked).toEqual([false,false])
    expect(writes).toBe(0)
  } finally { release() }
  await expect.poll(() => page.evaluate(() => {
    const s=(window as any).__crackToLabelStore.getState()
    return s.reviewGeneration === 'b' && s.reviewStatus === 'ready' && !s.loadingImage
  })).toBe(true)
  expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().currentImageDetail.rel_path)).toBe(original)
  expect(writes).toBe(0)
})

test('warm tiles survive filter changes and reopening without repeat requests', async ({page}) => {
  let previews = 0, thumbnails = 0
  page.on('request', req => {
    if (req.url().includes('/review-preview?')) previews++
    if (req.url().includes('/review-thumbnail?')) thumbnails++
  })
  await start(page)
  await enter(page)
  await expect(gallery(page).locator('svg')).toHaveCount(7)
  const cold = { previews, thumbnails }
  await button(page,'Filter images').click()
  await page.getByLabel('Class',{exact:true}).selectOption('Crack')
  await button(page,'Apply').click()
  await expect(gallery(page).locator('svg')).toHaveCount(6)
  await button(page,'Filter images').click()
  await button(page,'Reset').click()
  await button(page,'Apply').click()
  await expect(gallery(page).locator('svg')).toHaveCount(7)
  await page.getByRole('link',{name:'Annotator',exact:true}).click()
  await button(page,'Filter images').click()
  await enter(page)
  await expect(gallery(page).locator('svg')).toHaveCount(7)
  expect({ previews, thumbnails }).toEqual(cold)
  console.log('Warm reuse', { cold, warm: { previews, thumbnails } })
  await button(page,'Refresh index').click()
  await expect(gallery(page).locator('svg')).toHaveCount(7)
  expect(previews).toBe(cold.previews + 7)
  expect(thumbnails).toBe(cold.thumbnails + 7)
})

test('save is explicit, blocked on drafts, and cannot route on rejected or superseded saves', async ({page}) => {
  await start(page)
  await page.evaluate(() => {
    const store=(window as any).__crackToLabelStore
    store.setState({polygonDraft:true})
  })
  await expect(button(page,'Compare matching images')).toBeDisabled()
  await page.evaluate(() => (window as any).__crackToLabelStore.setState({polygonDraft:false,samPromptStack:[{x:1,y:1}]}))
  await expect(page.getByText(/Finish or clear Smart/)).toBeVisible()
  await page.evaluate(() => {
    const store=(window as any).__crackToLabelStore
    store.setState({samPromptStack:[],selectedExportFormats:[]})
    store.getState().addBox({x1:10,y1:10,x2:30,y2:30,label:'Crack'})
  })
  await button(page,'Save & Compare').click()
  await expect(page.getByText(/Select at least one export/)).toBeVisible()
  await page.evaluate(()=>(window as any).__crackToLabelStore.setState({selectedExportFormats:['coco']}))
  let saves=0
  await page.route(/\/images\/1\/annotations(\?|$)/,async route=>{
    saves++
    if(saves===2) await page.evaluate(()=>(window as any).__crackToLabelStore.getState().addBox({x1:50,y1:10,x2:70,y2:30,label:'Patch'}))
    await route.fulfill({json:{success:saves>1}})
  })
  await button(page,'Save & Compare').click()
  await expect(page.getByText('Failed to save annotations')).toBeVisible()
  await button(page,'Save & Compare').click()
  await expect.poll(()=>page.evaluate(()=>(window as any).__crackToLabelStore.getState().boxes.length)).toBe(2)
  await expect(page).toHaveURL(/annotate$/)
  await button(page,'Save & Compare').click()
  await expect(page).toHaveURL(/compare$/)
  expect(saves).toBe(3)
})

test('failed exact open leaves the settled editor intact and retry opens only the requested image',async ({page})=>{
  await start(page)
  await enter(page)
  const open=button(page,'Open North/road-1.png in Annotator')
  await expect(open).toBeEnabled()
  await page.route('**/images/2/review-preview?*',route=>route.fulfill({status:409}),{times:1})
  await open.click()
  await expect(page.getByText(/Could not open/)).toBeVisible()
  expect(await page.evaluate(()=>(window as any).__crackToLabelStore.getState().currentImageId)).toBe(1)
  await open.click()
  await expect(page).toHaveURL(/annotate$/)
  expect(await page.evaluate(()=>(window as any).__crackToLabelStore.getState().currentImageDetail.rel_path)).toBe('North/road-1.png')
  await page.goBack()
  await expect(gallery(page)).toBeVisible()
})

test('bounded demand across 10,000 images, page changes and close',async ({page})=>{
  await page.addInitScript(()=>{
    const metrics=(window as any).metrics={active:0,peak:0,cancelled:0,started:0,retained:0,high:0}
    const send=XMLHttpRequest.prototype.send
    const original=XMLHttpRequest.prototype.open
    XMLHttpRequest.prototype.open=function(...args:any[]){
      ;(this as any).tracked=String(args[1]).includes('/review-')
      return (original as any).apply(this,args)
    } as any
    XMLHttpRequest.prototype.send=function(...args){
      if((this as any).tracked){
        metrics.started++
        metrics.peak=Math.max(metrics.peak,++metrics.active)
        // DONE precedes loadend. Axios can start the thumbnail between the two events.
        let finished = false
        const finish = () => { if (!finished) metrics.active--; finished = true }
        this.addEventListener('readystatechange', () => { if (this.readyState === XMLHttpRequest.DONE) finish() })
        this.addEventListener('loadend', finish, {once:true})
        this.addEventListener('abort',()=>metrics.cancelled++,{once:true})
      }
      return send.apply(this,args)
    }
    const create=URL.createObjectURL, revoke=URL.revokeObjectURL
    URL.createObjectURL=blob=>{ metrics.high=Math.max(metrics.high,++metrics.retained); return create(blob) }
    URL.revokeObjectURL=url=>{ metrics.retained--; revoke(url) }
  })
  await start(page,10000)
  await page.evaluate(async () => {
    const { TilePool } = await import('/src/pages/reviewTiles.ts')
    const metrics = (window as any).metrics
    metrics.queued = metrics.entries = metrics.loaded = 0
    const original = TilePool.prototype.pump
    TilePool.prototype.pump = function() {
      original.call(this)
      const entries = [...this.entries.values()]
      metrics.entries = Math.max(metrics.entries, entries.length)
      metrics.queued = Math.max(metrics.queued, entries.filter(e=>e.listeners.size && !e.value && !e.controller).length)
      metrics.loaded = Math.max(metrics.loaded, entries.filter(e=>e.value).length)
    }
  })
  await page.route('**/review-preview?*',async route=>{
    await new Promise(r=>setTimeout(r,160))
    await route.fallback()
  })
  await enter(page)
  await expect(gallery(page).getByRole('article')).toHaveCount(48)
  await expect.poll(()=>page.evaluate(()=>(window as any).metrics.active)).toBe(4)
  await button(page,'Next page').click()
  await expect(gallery(page).locator('h3').first()).toHaveText('South/road-48.png')
  await expect(gallery(page).locator('svg').first()).toBeVisible()
  await gallery(page).getByRole('button',{name:/^Pin /}).first().click()
  await button(page,'Next page').click()
  await expect(page.getByRole('article')).toHaveCount(49)
  await expect(gallery(page).locator('svg').first()).toBeVisible()
  await button(page,'Previous page').click()
  await expect(gallery(page).locator('svg').first()).toBeVisible()
  await gallery(page).getByRole('article').last().scrollIntoViewIfNeeded()
  await expect(gallery(page).locator('article').last().locator('svg')).toBeVisible()
  await button(page, 'Filter images').click()
  const search = page.getByLabel('Filename or relative path')
  await search.fill('South/road-3')
  await search.fill('North/road-99')
  await search.fill('South/road-9998.png')
  await button(page, 'Apply').click()
  await expect(gallery(page).getByRole('article')).toHaveCount(1)
  await expect(gallery(page).locator('h3')).toHaveText('South/road-9998.png')
  await expect(gallery(page).locator('svg')).toBeVisible()
  await page.getByRole('link',{name:/Annotator/}).click()
  await expect.poll(()=>page.evaluate(()=>(window as any).metrics.retained)).toBe(0)
  const metrics=await page.evaluate(()=>(window as any).metrics)
  console.log('Scale measurements',metrics)
  expect(metrics.peak).toBeLessThanOrEqual(4)
  expect(metrics.cancelled).toBeGreaterThan(0)
  expect(metrics.started).toBeLessThan(200)
  expect(metrics.high).toBeLessThanOrEqual(52)
  expect(metrics.entries).toBeLessThanOrEqual(52)
  expect(metrics.queued).toBeLessThanOrEqual(48)
  expect(metrics.loaded).toBeGreaterThan(0)
})

test('deep link, incomplete index, single retry and late same-id session changes', async ({page})=>{
  await installMockBackend(page)
  await page.goto('/compare')
  await expect(page.getByRole('link',{name:'Go to Setup'})).toBeVisible()
  await page.route('**/review-preview?*', route => route.fulfill({status:409}))
  let reads=0
  let release!:()=>void
  const waiting = new Promise<void>(resolve=>{release=resolve})
  await page.route('**/api/annotations/review-index*',async route=>{
    const n=++reads
    if(n===3) await waiting
    const generation=n>=4?'second':'first'
    await route.fulfill({json:{review_generation:generation,total_images:1,images:n===1?[]:[{
      image_id:1,rel_path:'images/tiny.png',labels:[generation],review_token:generation,
      severities:[],confidences:[],
    }]}}).catch(()=>{})
  })
  await page.evaluate(()=>{
    const store=(window as any).__crackToLabelStore
    store.getState().setDataset('mock',[{id:1,filename:'tiny.png',rel_path:'images/tiny.png'}],[],[],null,'first')
    void store.getState().loadReviewIndex()
  })
  await expect(button(page,'Retry index')).toBeVisible()
  expect(reads).toBe(1)
  await button(page,'Retry index').click()
  await expect(gallery(page).getByRole('article')).toHaveCount(1)
  await gallery(page).getByRole('button',{name:/^Pin /}).click()
  await button(page,'Refresh index').click()
  await expect.poll(()=>reads).toBe(3)
  await page.evaluate(()=>{
    const state=(window as any).__crackToLabelStore.getState()
    state.setDataset('different',state.images,[],[],null,'second')
  })
  await expect.poll(()=>reads).toBe(4)
  release()
  await expect(page.getByText('1 matching')).toBeVisible()
  await expect(button(page,'Clear pins')).toHaveCount(0)
  expect(await page.evaluate(()=>(window as any).__crackToLabelStore.getState().reviewIndexByImageId[1].labels)).toEqual(['second'])
  await page.evaluate(()=>{
    const state=(window as any).__crackToLabelStore.getState()
    state.setDataset('empty',[],[],[],null,'empty')
  })
  await expect(button(page,'Retry index')).toBeVisible()
  await page.route('**/api/annotations/review-index*',route=>route.fulfill({json:{review_generation:'empty',total_images:0,images:[]}}))
  await button(page,'Retry index').click()
  await expect(page.getByText('0 matching')).toBeVisible()
})

test('failed media retry, close during open and dirty history travel',async ({page})=>{
  await start(page)
  await page.route('**/images/2/review-thumbnail?*',route=>route.fulfill({status:503}),{times:1})
  await enter(page)
  await button(page,'Retry').click()
  const open=button(page,'Open North/road-1.png in Annotator')
  await expect(open).toBeEnabled()
  let release!:()=>void
  const wait=new Promise<void>(resolve=>{release=resolve})
  let opens=0
  await page.route('**/images/2/review-preview?*',async route=>{opens++; await wait; await route.fallback().catch(()=>{})})
  await open.click()
  await expect(open).toBeDisabled()
  await page.goBack()
  await expect(page).toHaveURL(/annotate$/)
  release()
  expect(opens).toBe(1)
  await page.evaluate(()=>(window as any).__crackToLabelStore.getState().addBox({x1:1,y1:2,x2:4,y2:8,label:'Crack'}))
  await page.goForward()
  await expect(page).toHaveURL(/annotate$/)
  expect(await page.evaluate(()=>{
    const s=(window as any).__crackToLabelStore.getState()
    return [s.currentImageId,s.boxes.length,s.dirtyAnnotations]
  })).toEqual([1,1,true])
})

test('saved geometry waits for a fresh index before gallery reads',async ({page})=>{
  await start(page)
  await page.evaluate(()=>{
    const store=(window as any).__crackToLabelStore
    store.setState({selectedExportFormats:['coco']})
    store.getState().addBox({x1:10,y1:10,x2:30,y2:30,label:'Crack'})
  })
  let release!:()=>void
  const wait=new Promise<void>(resolve=>{release=resolve})
  await page.route('**/api/annotations/review-index*',async route=>{await wait;await route.fallback()})
  await button(page,'Save & Compare').click()
  await expect(page.getByText('Indexing…')).toBeVisible()
  const count=await page.getByRole('article').count()
  release()
  expect(count).toBe(0)
  await expect(page.getByRole('article')).toHaveCount(7)
})

test('same settled image preserves undo state and pending polygon survives history', async ({page}) => {
  await start(page)
  await page.evaluate(() => {
    const state=(window as any).__crackToLabelStore.getState()
    state.pushHistory()
  })
  await enter(page)
  await button(page,'Open South/road-0.png in Annotator').click()
  await expect(page).toHaveURL(/annotate$/)
  expect(await page.evaluate(()=>(window as any).__crackToLabelStore.getState().history.length)).toBe(2)
  await button(page,'Polygon draw tool').click()
  await page.locator('.konvajs-content').click()
  await expect.poll(()=>page.evaluate(()=>(window as any).__crackToLabelStore.getState().polygonDraft)).toBe(true)
  await button(page,'Filter images').click()
  await expect(button(page,'Compare matching images')).toBeDisabled()
  await button(page,'Apply').click()
  await page.goBack()
  await expect(page).toHaveURL(/annotate$/)
  expect(await page.evaluate(()=>(window as any).__crackToLabelStore.getState().polygonDraft)).toBe(true)
})

test('mapped class, review and confidence share membership with excluded current image',async ({page})=>{
  await start(page)
  await page.getByLabel('Class',{exact:true}).selectOption('Crack')
  await page.getByLabel('Review status',{exact:true}).selectOption('unresolved')
  await page.getByLabel('Confidence',{exact:true}).selectOption('low')
  await expect(button(page,'Compare matching images')).toBeDisabled()
  await page.getByLabel('Confidence',{exact:true}).selectOption('high')
  await expect(page.getByText('6 of 7 images')).toBeVisible()
  await button(page,'Apply').click()
  await expect(button(page,'Go to first match (6)')).toBeVisible()
  const result=await page.evaluate(async ()=>{
    const store=(window as any).__crackToLabelStore
    const {selectFilteredImages}=await import('/src/store/index.ts')
    store.getState().propagateLabelRenames([{from:'Crack',to:'Linear'}])
    const state=store.getState()
    return [state.currentImageId,state.reviewFilters.classLabel,selectFilteredImages(state).map((i:any)=>i.id)]
  })
  expect(result).toEqual([1,'Linear',[2,3,4,5,6,7]])
})

test('tiny edge crop remains finite and invalid shapes cannot obscure a valid target',async ({page})=>{
  await installMockBackend(page)
  await page.goto('/compare')
  const result=await page.evaluate(async ()=>{
    const {geometry,viewBox}=await import('/src/pages/reviewTiles.ts')
    const tile=geometry({detail:{width:100,height:50},annotations:{
      boxes:[[0,0,0.5,0.5],[NaN,1,2,3],[1,2,Infinity,4],[1,2,1,2]],
      box_labels:['Crack','Crack','Crack','Crack'],
      polygons:[[[0,1],[0,2],[0,3]],[[1,1],[2,3],[4,NaN]]],polygon_labels:['Crack','Crack'],
    }},['Crack'])
    return [tile.shapes.length,viewBox(tile,tile.shapes),viewBox(tile,[])]
  })
  expect(result).toEqual([1,[0,0,5.3,5.3],[0,0,100,50]])
})

test('server restart restores the dataset and drops session-only pins and filters', async ({page}) => {
  await start(page)
  await page.getByLabel('Filename or relative path').fill('north')
  await enter(page)
  await gallery(page).getByRole('button',{name:/^Pin /}).first().click()
  await expect(button(page,'Clear pins')).toBeVisible()
  let restored = false
  await page.route('**/api/health', route=>route.fulfill({json:{status:'ok',version:'0.2.18',backend_instance_id:'restart'}}))
  await page.route('**/api/dataset/load', async route=>{
    restored=true
    await route.fallback()
  })
  await expect.poll(()=>restored,{timeout:10000}).toBe(true)
  await expect(page.getByText('7 matching')).toBeVisible()
  await expect(button(page,'Clear pins')).toHaveCount(0)
  await expect(page).toHaveURL(/compare$/)
})

test('a restart during a pending edit keeps local work and blocks comparison', async ({page}) => {
  await start(page)
  await page.evaluate(() => (window as any).__crackToLabelStore.getState().addBox({
    x1: 10, y1: 10, x2: 30, y2: 30, label: 'Crack',
  }))
  await expect(button(page, 'Save & Compare')).toBeEnabled()
  await page.route('**/api/health', route => route.fulfill({json:{
    status: 'ok', version: '0.2.18', backend_instance_id: 'restart',
  }}))
  await expect(page.getByText(/local edits were kept/i)).toBeVisible({timeout: 12000})
  await expect(button(page, 'Save & Compare')).toBeDisabled()
  expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().boxes.length)).toBe(1)
  await expect(page).toHaveURL(/annotate$/)
})

test('long paths and labels fit a narrow gallery without accidental editor shortcuts', async ({page}) => {
  await start(page)
  await enter(page)
  await page.setViewportSize({ width: 340, height: 650 })
  const path = 'segment/'.repeat(20) + 'crack'.repeat(24) + '.jpg'
  const label = 'LongLabel'.repeat(30)
  await page.evaluate(({path, label}) => {
    const store = (window as any).__crackToLabelStore
    const state = store.getState()
    const image = { ...state.images[1], rel_path: path }
    const summary = { ...state.reviewIndexByImageId[2], rel_path: path, labels: [label], review_token: 'long' }
    store.setState({images: [image], reviewIndexByImageId: {2: summary}})
    state.setReviewFilters({classLabel: label})
  }, {path, label})
  await expect(gallery(page).locator('h3')).toHaveText(path)
  await expect(page.getByText(label, {exact: true})).toBeVisible()
  const pin = button(page, 'Pin ' + path)
  await pin.focus()
  await page.keyboard.press('Delete')
  await page.keyboard.press('b')
  await page.keyboard.press('Enter')
  await expect(button(page, 'Clear pins')).toBeVisible()
  await button(page, 'Clear pins').click()
  await expect(button(page, 'Clear pins')).toHaveCount(0)
  await pin.click()
  await gallery(page).getByRole('button', {name: 'Unpin ' + path}).click()
  await expect(button(page, 'Clear pins')).toHaveCount(0)
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
  expect(await page.evaluate(() => (window as any).__crackToLabelStore.getState().currentImageId)).toBe(1)
})
