import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import AnnotatorLink from '../components/AnnotatorLink'
import FilterDialog from '../components/dialogs/FilterDialog'
import { labelToFill, labelToStroke } from '../lib/labelColors'
import { selectFilteredImages, useStore } from '../store'
import type { ImageInfo } from '../types'
import { MAX_PINS, PAGE_SIZE, TilePool, viewBox, type TileValue } from './reviewTiles'

type Options = ReturnType<typeof useStore.getState>['comparison']
function update(patch: Partial<Options>) {
  useStore.setState(s => ({ comparison: { ...s.comparison, ...patch } }))
}

function ReviewTile({ image, token, pool, large, open, toggle, disabled }: {
  image: ImageInfo; token: string; pool: TilePool; large: boolean
  open: () => void; toggle: () => void; disabled: boolean
}) {
  const ref = useRef<HTMLElement>(null)
  const [tile, setTile] = useState<TileValue>(null)
  const { crop, others, pins } = useStore(s => s.comparison)
  const labels = useStore(s => s.labels)
  const active = useStore(s => s.reviewFilters.classLabel)
  const specific = active !== '__all__'
  const pinned = pins.includes(image.id)
  useEffect(() => {
    setTile(null)
    const { observer, dispose } = pool.observe(image, token, setTile)
    observer.observe(ref.current!)
    return dispose
  }, [pool, image, token])

  const data = tile && tile !== 'error' && !('pending' in tile) ? tile : null
  const pending = tile && tile !== 'error' && 'pending' in tile ? tile : null
  const targets = data?.shapes.filter(s => !specific || s.label === active) ?? []
  const view = data && viewBox(data, specific && crop ? targets : [])
  const dimmed = specific && others ? data?.shapes.filter(s => s.label !== active) ?? [] : []
  const action = pinned ? 'Unpin' : 'Pin'
  return (
    <article ref={ref} aria-label={image.rel_path} className={`panel min-w-0 overflow-hidden ${pinned ? 'border-sky-500' : ''}`}>
      <div className={`flex items-center justify-center bg-gray-950 text-xs text-gray-300 ${large ? 'h-[42vh] min-h-[240px]' : 'aspect-[4/3]'}`}>
        {data && view ? (
          <svg role="img" aria-label={image.filename + ' overlays'} viewBox={view.join(' ')} className="w-full h-full block">
            <image href={data.url} width={data.width} height={data.height} preserveAspectRatio="none" />
            {[...dimmed, ...targets].map((shape, i) => {
              const dim = i < dimmed.length
              const style = {
                stroke: labelToStroke(shape.label, labels), fill: labelToFill(shape.label, labels, dim ? 0.04 : 0.16),
                strokeWidth: dim ? 1 : 2, strokeOpacity: dim ? 0.5 : 1, strokeDasharray: dim ? '4 3' : undefined,
                vectorEffect: 'non-scaling-stroke',
              }
              return shape.points
                ? <polygon key={i} points={shape.points} {...style} />
                : <rect key={i} x={shape.x1} y={shape.y1} width={shape.x2 - shape.x1} height={shape.y2 - shape.y1} {...style} />
            })}
          </svg>
        ) : pending ? (
          <img src={pending.url} alt={image.filename} className="w-full h-full object-contain" />
        ) : tile === 'error' ? (
          <div className="text-center">Unavailable<br />
            <button className="btn-secondary mt-1 text-xs" onClick={() => pool.retry(token)}>Retry</button>
          </div>
        ) : 'Loading…'}
      </div>
      <div className="p-2 text-xs">
        <h3 className="truncate text-gray-100 font-medium" title={image.rel_path}>{image.rel_path}</h3>
        <p className="h-5 text-gray-300 truncate">{data
          ? targets.length ? `${targets.length} shape${targets.length === 1 ? '' : 's'}` : specific ? 'No target geometry' : 'No valid shapes'
          : pending ? 'Loading annotations…' : ''}</p>
        <div className="flex gap-1">
          <button className="btn-secondary flex-1 text-xs px-1 min-h-8" aria-label={action + ' ' + image.rel_path}
            aria-pressed={pinned} disabled={disabled} onClick={toggle}>{action}</button>
          <button className="btn-ghost flex-1 text-xs px-1 min-h-8 text-sky-300 disabled:opacity-50" aria-label={'Open ' + image.rel_path + ' in Annotator'}
            disabled={disabled || !data} onClick={open}>Open</button>
        </div>
      </div>
    </article>
  )
}

export default function ComparePage() {
  const navigate = useNavigate()
  const matches = useStore(selectFilteredImages)
  const labels = useStore(s => s.labels)
  const index = useStore(s => s.reviewIndexByImageId)
  const status = useStore(s => s.reviewStatus)
  const load = useStore(s => s.loadReviewIndex)
  const dataset = useStore(s => s.datasetPath)
  const filters = useStore(s => s.reviewFilters)
  const { pins, page, size, crop, others } = useStore(s => s.comparison)
  const specific = filters.classLabel !== '__all__'
  const [dialog, setDialog] = useState(false)
  const [opening, setOpening] = useState(false)
  const [notice, setNotice] = useState('')
  const request = useRef<AbortController | null>(null)
  const main = useRef<HTMLElement>(null)
  const pinsPanel = useRef<HTMLElement>(null)
  const datasetVersion = useStore(s => s.datasetVersion)
  const pool = useMemo(() => new TilePool(labels, datasetVersion), [labels, datasetVersion])
  const pages = Math.max(1, Math.ceil(matches.length / PAGE_SIZE))
  const current = Math.min(page, pages - 1)
  const images = matches.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE)
  const pinned = useMemo(() => pins.flatMap(id => matches.find(img => img.id === id) ?? []), [matches, pins])
  const ready = status === 'ready'
  const display = ready || status === 'refreshing'
  const busy = !ready || opening
  const criteria = [
    filters.search && 'Path “' + filters.search + '”',
    filters.reviewStatus === 'needs_review' ? 'Needs review' : filters.reviewStatus === 'unresolved'
      ? 'Unreviewed' : filters.reviewStatus === 'reviewed' ? 'Reviewed' : '',
    filters.severity !== 'all' && 'Severity ' + filters.severity,
    filters.confidence !== 'all' && 'Confidence ' + filters.confidence,
  ].filter(Boolean).join(' · ')

  useEffect(() => {
    if (dataset && status === 'idle') void load()
  }, [dataset, status, load])

  useLayoutEffect(() => () => request.current?.abort(), [])

  const restored = useRef(false)
  useLayoutEffect(() => {
    if (!display || restored.current) return
    restored.current = true
    main.current?.scrollTo(0, useStore.getState().comparison.scroll)
  }, [display])

  useLayoutEffect(() => {
    const el = main.current
    if (!el) return
    const version = useStore.getState().datasetVersion
    el.focus({ preventScroll: true })
    return () => {
      if (useStore.getState().datasetVersion === version) update({ scroll: el.scrollTop })
    }
  }, [])

  useEffect(() => {
    if (!ready) return
    if (pinned.length !== pins.length) {
      update({ pins: pinned.map(i => i.id) })
      setNotice('Removed pins outside the current filters.')
    }
    if (current !== page) update({ page: current })
  }, [current, page, ready, pinned, pins])

  function goTo(next: number) {
    update({ page: next, scroll: 0 })
    main.current?.scrollTo(0, 0)
  }

  function toggle(id: number) {
    setNotice('')
    if (pins.includes(id)) update({ pins: pins.filter(pin => pin !== id) })
    else if (pins.length === MAX_PINS) setNotice('Four images are pinned. Unpin one to add another.')
    else update({ pins: [...pins, id] })
  }

  async function open(image: ImageInfo) {
    if (busy || request.current) return
    const controller = request.current = new AbortController()
    setOpening(true)
    setNotice('')
    const state = useStore.getState()
    const ok = await state.navigateTo(image.id, controller.signal)
    if (controller.signal.aborted) return
    const latest = useStore.getState()
    request.current = null
    setOpening(false)
    if (ok && latest.datasetVersion === state.datasetVersion && latest.currentImageId === image.id
        && latest.currentImageDetail?.rel_path === image.rel_path) navigate('/annotate')
    else setNotice('Could not open this image. Refresh the index and try again.')
  }

  function tile(image: ImageInfo, large = false) {
    const token = display && index[image.id]?.review_token
    return token && <ReviewTile key={datasetVersion + ':' + token} image={image} pool={pool} token={token} large={large}
      disabled={busy} toggle={() => toggle(image.id)} open={() => void open(image)} />
  }

  if (!dataset) return <main className="p-6 space-y-4 text-gray-200">
    <h1 className="text-lg font-semibold">Compare images</h1>
    <p>Load a dataset to compare annotations.</p><Link className="btn-secondary" to="/setup">Go to Setup</Link>
  </main>

  return (
    <main ref={main} tabIndex={-1} className="h-[100dvh] overflow-y-auto bg-gray-900 text-gray-200 text-sm outline-none">
      <header className="bg-gray-800 border-b border-gray-700 px-4 py-3 space-y-3">
        <div className="flex flex-wrap gap-2 items-center">
          <AnnotatorLink />
          <h1 className="font-semibold text-base">Compare images</h1>
          <span className="text-gray-300 tabular-nums">{ready ? matches.length + ' matching' : status === 'error' ? 'Index unavailable' : 'Indexing…'}</span>
          {pinned.length > 0 && <button className="btn-ghost text-xs text-sky-300" onClick={() => pinsPanel.current?.focus()}>
            {pinned.length} pinned
          </button>}
          <button className="btn-primary ml-auto" disabled={opening} onClick={() => setDialog(true)}>Filter images</button>
          <button className="btn-secondary" disabled={opening || status === 'loading' || status === 'refreshing'} onClick={() => { setNotice(''); void load(status === 'ready') }}>
            {status === 'error' ? 'Retry index' : 'Refresh index'}
          </button>
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-2 items-center text-xs">
          <strong className="truncate max-w-full text-sky-300" title={filters.classLabel}>{specific ? filters.classLabel : 'All classes'}</strong>
          <label className="flex items-center gap-2"><input type="checkbox" disabled={!specific} checked={specific && crop}
            onChange={e => update({ crop: e.target.checked })} />Crop to class</label>
          <label className="flex items-center gap-2"><input type="checkbox" disabled={!specific} checked={specific && others}
            onChange={e => update({ others: e.target.checked })} />Show other labels</label>
          <label className="flex items-center gap-2 ml-auto">Tile size
            <input type="range" min="120" max="480" step="20" value={size} onChange={e => update({ size: Number(e.target.value) })} />
            <span className="tabular-nums">{size} px</span>
          </label>
        </div>
        <p className="text-xs text-gray-400 break-words">
          {criteria && <span className="text-gray-200 mr-3">{criteria}</span>}
          {' '}{specific ? 'Image filters may match different shapes. Cropping changes the view only.' : 'Choose a class in filters to crop or dim other labels.'}
        </p>
      </header>
      <div role="status" className="sticky top-0 z-10 bg-gray-900 text-amber-200 empty:hidden px-4 py-2">
        {opening ? 'Opening image…' : status === 'error' ? 'Review unavailable. Retry the index or reload the dataset from Setup.' : notice}
      </div>
      <div className="p-4 space-y-4">
        {display && pinned.length > 0 && <section ref={pinsPanel} tabIndex={-1} aria-label="Pinned images" className="space-y-2">
          <div className="flex items-center gap-3">
            <h2 className="font-medium">Side by side · {pinned.length} / 4</h2>
            <button className="btn-ghost text-xs" onClick={() => { update({ pins: [] }); setNotice('') }}>Clear pins</button>
          </div>
          <div className="grid gap-3" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 290px), 1fr))' }}>
            {pinned.map(img => tile(img, true))}
          </div>
        </section>}
        {!display ? null : ready && !matches.length ? <p>No matching images. <button className="btn-secondary" onClick={() => useStore.getState().resetReviewFilters()}>Reset filters</button></p>
          : <section aria-label="Matching images" className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="mr-auto font-medium">Matching images</h2>
              {pages > 1 && <>
                <button className="btn-secondary text-xs" disabled={busy || !current} onClick={() => goTo(current - 1)}>Previous page</button>
                <span>Page {current + 1} of {pages}</span>
                <button className="btn-secondary text-xs" disabled={busy || current + 1 === pages} onClick={() => goTo(current + 1)}>Next page</button>
              </>}
            </div>
            <div className="grid gap-3" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${size}px), 1fr))` }}>
              {images.map(img => tile(img))}
            </div>
          </section>}
      </div>
      {dialog && <FilterDialog comparing onClose={() => setDialog(false)} />}
    </main>
  )
}
