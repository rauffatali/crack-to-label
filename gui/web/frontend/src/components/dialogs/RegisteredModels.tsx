import { useEffect, useMemo, useRef, useState } from 'react'
import type { InferenceDevice } from '../../types'
import { Link } from 'react-router-dom'
import { api, modelLakeError, type AnnotationModel } from '../../api/client'
import { rememberModel } from '../../lib/sessionPersistence'
import { useStore } from '../../store'

type Catalog = Awaited<ReturnType<typeof api.getAnnotationCatalog>>
type CatalogSnapshot = { key: string; revision: number; data?: Catalog; error?: string }
type Props = {
  enabled: boolean
  device: InferenceDevice
  initial?: string
  onSelect: (reference: string) => void
  busy: boolean
  setBusy: (value: boolean) => void
}

const keyOf = (row: AnnotationModel) => row.source_scope + ':' + row.id
const nameOf = (row: AnnotationModel) => row.name || `${row.family.toUpperCase()}${row.scale} · ${row.role}`
const taskName = (task: string) => task === 'detect' ? 'Object detection' : task === 'segment' || task === 'instance_segment' || task === 'instance_segmentation'
  ? 'Instance segmentation' : task.replace(/_/g, ' ')
const reason = (code: string) => modelLakeError({ response: { data: { detail: { code } } } })

function Provenance({ row }: { row: AnnotationModel }) {
  return <details className="text-xs leading-5 text-gray-300">
    <summary className="cursor-pointer text-blue-300">Checkpoint and evaluation details</summary>
    <div className="mt-1 space-y-1 break-words rounded bg-gray-900/60 p-3">
      <p>Registered {new Date(row.created_at).toLocaleString()} · {row.backend} · {row.role}</p>
      <p>Class order · {row.classes.join(', ')}</p>
      <p>Source project · {row.source_scope}</p>
      <p>Version · {row.id}</p>
      <p>SHA-256 · {row.sha256}</p>
      <p>{row.verification === 'verified' ? 'Checkpoint verified' : row.verification === 'artifact_invalid'
        ? 'Checkpoint verification failed' : 'Integrity check required at load'}</p>
      {row.evaluations.length > 0 && <p>Source evaluations apply to their own datasets and settings.</p>}
      {row.evaluations.map(item => <p key={item.id}>
        {item.dataset.replace(/_/g, ' ')} · {item.images} images
        {Object.entries(item.scores).map(([key, score]) => score != null &&
          <span key={key}> · {key} {score.toFixed(3)}</span>)}
      </p>)}
    </div>
  </details>
}

export function useRegisteredModels({ enabled, device, initial, onSelect, busy, setBusy }: Props) {
  const status = useStore(s => s.aiStatus)
  const loaded = status?.loaded_model
  const refreshStatus = useStore(s => s.loadAIStatus)
  const datasetVersion = useStore(s => s.datasetVersion)
  const labels = useStore(s => s.labels)
  const datasetKey = JSON.stringify([datasetVersion, labels])
  const [snapshot, setSnapshot] = useState<CatalogSnapshot>()
  const [revision, refresh] = useState(0)
  const catalog = snapshot?.key === datasetKey ? snapshot.data : undefined
  const refreshing = snapshot?.key !== datasetKey || snapshot.revision !== revision
  const catalogError = !refreshing ? snapshot?.error : undefined
  const [error, setError] = useState('')
  const [selection, select] = useState(initial)
  const [search, setSearch] = useState('')
  const [project, setProject] = useState('')
  const [task, setTask] = useState('')
  const [trust, setTrust] = useState('')
  const pending = busy || Boolean(status?.loading)
  const selectionLocked = pending || refreshing || Boolean(catalogError)

  // Prefetch once per dialog and dataset identity. Refreshes retain the last
  // visible snapshot, but it is never actionable until revalidated.
  useEffect(() => {
    const controller = new AbortController()
    setError('')
    setTrust('')
    api.getAnnotationCatalog(controller.signal).then(data => {
      if (controller.signal.aborted) return
      setSnapshot({ key: datasetKey, revision, data })
      setProject(value => data.versions.some(row => row.source_scope === value) ? value : '')
      setTask(value => data.versions.some(row => row.task === value) ? value : '')
    }).catch(issue => {
      if (controller.signal.aborted) return
      setSnapshot(previous => ({ key: datasetKey, revision,
        data: previous?.key === datasetKey ? previous.data : undefined,
        error: modelLakeError(issue) }))
    })
    return () => controller.abort()
  }, [datasetKey, revision])

  useEffect(() => {
    setProject('')
    setTask('')
    setSearch('')
  }, [datasetKey])

  useEffect(() => { setTrust('') }, [enabled, device])

  const rows = useMemo(() => [...(catalog?.versions ?? [])].sort((a, b) =>
    Number(Boolean(a.compatibility_error)) - Number(Boolean(b.compatibility_error))
    || nameOf(a).localeCompare(nameOf(b)) || b.created_at.localeCompare(a.created_at)), [catalog])
  const projects = new Map(rows.map(row => [row.source_scope, row.source_label]))
  const duplicateKey = (row: AnnotationModel) => [row.source_scope, nameOf(row), row.role, row.family, row.scale, row.task].join(':')
  const counts = new Map<string, number>()
  for (const row of rows) counts.set(duplicateKey(row), (counts.get(duplicateKey(row)) ?? 0) + 1)
  const projectName = (scope: string) => {
    const label = projects.get(scope)
    return [...projects.values()].filter(value => value === label).length > 1
      ? label + ' · ' + scope.slice(0, 8) : label
  }
  const visible = rows.filter(row => (!task || row.task === task) && (!project || row.source_scope === project)
    && [nameOf(row), row.source_label, row.family + row.scale, taskName(row.task), row.role, row.status,
      row.backend, ...row.classes].join(' ').toLowerCase().includes(search.trim().toLowerCase()))
  const selected = selection ? visible.find(row => keyOf(row) === selection) : visible[0]
  const chosenRow = useRef<HTMLButtonElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // Keep a remembered selection in view inside its own list. Never scroll
    // the dialog (or its source tabs) when an asynchronous catalog arrives.
    if (!enabled || !selected || !chosenRow.current || !listRef.current) return
    const list = listRef.current
    const row = chosenRow.current.getBoundingClientRect()
    const bounds = list.getBoundingClientRect()
    if (row.top < bounds.top) list.scrollTop += row.top - bounds.top
    else if (row.bottom > bounds.bottom) list.scrollTop += row.bottom - bounds.bottom
  }, [enabled, selected])

  const preview = selected?.status === 'candidate'
  const consent = selected && catalog ? [keyOf(selected), selected.revision, selected.sha256, device,
    catalog.destination_scope, catalog.dataset_generation].join(':') : ''
  function choose(row: AnnotationModel) {
    select(keyOf(row))
    onSelect(keyOf(row))
    rememberModel('registered', keyOf(row))
    setTrust('')
    setError('')
  }

  async function load() {
    if (!enabled || !selected || !catalog || selected.compatibility_error || selectionLocked || !consent || trust !== consent) return
    setBusy(true)
    setError('')
    setTrust('')
    rememberModel('registered', keyOf(selected))
    try {
      const result = await api.updateModelLake<{ attempt_id: string }>(catalog.authority, '/catalog/load', {
        source_scope: selected.source_scope, version_id: selected.id, revision: selected.revision,
        sha256: selected.sha256, mode: preview ? 'preview' : 'session', device, trust_acknowledged: true,
        dataset_generation: catalog.dataset_generation,
      })
      const deadline = Date.now() + 120000
      while (Date.now() < deadline) {
        await refreshStatus()
        const current = useStore.getState().aiStatus
        if (!result.attempt_id || current?.load_attempt_id !== result.attempt_id) break
        if (current.loading) {
          await new Promise(resolve => setTimeout(resolve, 450))
          continue
        }
        if (current.error_code) return
        const actual = current.loaded_model
        if (current.loaded && actual?.generation === result.attempt_id && actual.version_id === selected.id
          && actual.project_scope === selected.source_scope && actual.destination_scope === catalog.destination_scope
          && actual.dataset_generation === catalog.dataset_generation && actual.checkpoint_sha256 === selected.sha256
          && actual.preview === preview && actual.requested_device === device
          && actual.device && catalog.devices.some(kind => kind === actual.device)
          && (device === 'auto' || actual.device === device)) return
        break
      }
      setError('Could not confirm this load. Check the current model before predicting.')
    } catch (issue) {
      setError(modelLakeError(issue))
      await refreshStatus()
    } finally {
      setBusy(false)
    }
  }

  const content = <section aria-label="My Models" className="space-y-3 text-sm">
    <div className="flex items-center justify-between gap-2">
      <Link className="text-blue-300 underline underline-offset-2" to="/trainer?view=models">Manage models in Trainer</Link>
      <button type="button" className="btn-ghost text-xs shrink-0" disabled={pending || refreshing}
        onClick={() => { setTrust(''); refresh(v => v + 1) }}>
        {refreshing ? 'Refreshing…' : 'Refresh'}
      </button>
    </div>
    {catalogError && <p role="alert" className="text-amber-200">{catalogError}{catalog ? ' Refresh before loading.' : ''}</p>}
    {error && <p role="alert" className="text-amber-200">{error}</p>}
    {!catalog && refreshing && <p role="status" className="py-4 text-gray-300">Checking registered checkpoints…</p>}
    {catalog && <>
      {catalog.issues.length > 0 && <details className="text-xs text-amber-200">
        <summary className="cursor-pointer">{catalog.issues.length} project(s) could not be verified</summary>
        {catalog.issues.map((issue, index) => <p key={index}>{issue.source_scope?.slice(0, 10) || 'Unknown project'} · {reason(issue.code)}</p>)}
      </details>}
      {catalog.truncated && <p role="alert" className="text-amber-200">The catalog reached its scan limit. Some models are omitted.</p>}
      {!rows.length && !catalog.issues.length && !catalog.truncated && <p className="py-4 text-gray-300">
        No registered models yet. In Trainer, choose a completed run and register its best or last checkpoint.</p>}
      {rows.length > 0 && <>
        <fieldset disabled={selectionLocked} className="grid min-w-0 grid-cols-2 gap-2 sm:grid-cols-[1.3fr_1fr_1fr]">
          <input className="input col-span-2 sm:col-span-1" type="search" placeholder="Search models" aria-label="Search models"
            value={search} onChange={event => { setSearch(event.target.value); setTrust('') }} />
          <select className="input min-w-0" aria-label="Filter by project" value={project}
            onChange={event => { setProject(event.target.value); setTrust('') }}>
            <option value="">All projects</option>
            {[...projects.keys()].map(scope => <option key={scope} value={scope}>{projectName(scope)}</option>)}
          </select>
          <select className="input min-w-0" aria-label="Filter by task" value={task}
            onChange={event => { setTask(event.target.value); setTrust('') }}>
            <option value="">All tasks</option>
            {[...new Set(rows.map(row => row.task))].map(value => <option key={value} value={value}>{taskName(value)}</option>)}
          </select>
        </fieldset>
        {!visible.length ? <p>No matches. Clear the search or filters.</p> :
          <div ref={listRef} className="max-h-[30vh] divide-y divide-gray-700 overflow-y-auto rounded-md border border-gray-600 bg-gray-900/60">
            {visible.map(row => {
              const current = loaded?.project_scope === row.source_scope && loaded.version_id === row.id
                && loaded.checkpoint_sha256 === row.sha256
              return <button type="button" key={keyOf(row)} ref={selected === row ? chosenRow : undefined} aria-pressed={selected === row} disabled={selectionLocked}
                className="block w-full break-words border-l-2 border-transparent px-3 py-2 text-left hover:bg-gray-700 focus-visible:ring-inset aria-pressed:border-blue-400 aria-pressed:bg-blue-950"
                onClick={() => choose(row)}>
                <span className="font-semibold text-gray-100">{nameOf(row)}</span>
                {(counts.get(duplicateKey(row)) ?? 0) > 1 &&
                  <span className="ml-2 text-xs text-gray-300">{new Date(row.created_at).toLocaleString()} · {row.id.slice(0, 8)}</span>}
                {current && <span className="ml-2 text-xs text-emerald-300">Loaded{loaded.preview ? ' preview' : ''}</span>}
                <span className="mt-0.5 block text-xs leading-5 text-gray-300">{projectName(row.source_scope)} · {row.family.toUpperCase()}{row.scale} · {taskName(row.task)} · {row.role} · {row.status}{row.baseline ? ' · baseline' : ''}</span>
                {row.compatibility_error && <span className="block text-xs text-amber-200">{reason(row.compatibility_error)}</span>}
              </button>
            })}
          </div>}
        {selection && !selected && visible.length > 0 && <p className="text-xs text-amber-200">The selected model is unavailable in this list. Choose a model.</p>}
        {selected && <>
          <Provenance key={selected.id} row={selected} />
          {!selected.compatibility_error && <>
            <p className="text-xs text-gray-300">{preview ? 'Candidate preview' : 'Session only'} · The baseline and persistent selection stay unchanged.</p>
            <label className="flex items-start gap-2 text-xs leading-5 text-gray-200">
              <input type="checkbox" className="mt-1" disabled={selectionLocked} checked={!refreshing && !catalogError && Boolean(consent) && trust === consent}
                onChange={event => setTrust(event.target.checked ? consent : '')}/>
              <span className="min-w-0 break-words">I trust the {selected.role} checkpoint from {projectName(selected.source_scope)}. PyTorch checkpoints can execute serialized code.</span>
            </label>
          </>}
        </>}
      </>}
    </>}
  </section>

  const readiness = refreshing ? 'Checking models…'
    : catalogError || !catalog ? 'Catalog unavailable'
    : !selected ? 'Select a registered model'
    : selected.compatibility_error ? 'Selected model is incompatible'
    : trust !== consent ? 'Confirm checkpoint trust to continue' : ''
  return { content, load, preview, readiness, supported: selected && !selected.compatibility_error ? selected.supported_devices : catalog?.devices }
}
