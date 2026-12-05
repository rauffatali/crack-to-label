import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, modelLakeError, type TrainerCapabilities, type TrainerEvaluationConfig, type TrainerMetricRow,
  type TrainerResults, type TrainerRun, type TrainerSubmission, type TrainerComparison } from '../api/client'

import TrainerEvaluationEvidence from './TrainerEvaluationEvidence'

const defaults: TrainerEvaluationConfig = {
  image_size: 160, batch_size: 2, confidence_ppm: 1000, iou_ppm: 700000,
  max_detections: 300, seed: 0, precision: 'fp32',
}
const settingsFields = [
  ['image_size', 'Image size (px)', 96, 320, 32],
  ['batch_size', 'Batch size', 1, 2, 1],
  ['confidence_ppm', 'Confidence (0–1)', .000001, 1, .000001],
  ['iou_ppm', 'NMS IoU (0–1)', .000001, 1, .000001],
  ['max_detections', 'Maximum detections per image', 1, 300, 1],
  ['seed', 'Seed', 0, 4294967295, 1],
] as const

function number(value: number | null | undefined) {
  return typeof value === 'number' ? value.toLocaleString(undefined, { maximumSignificantDigits: 6 }) : 'Unavailable'
}

function download(filename: string, content: Blob) {
  const url = URL.createObjectURL(content)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function MetricTable({ rows }: { rows: { label: string; metrics: TrainerMetricRow | null }[] }) {
  const keys = [...new Set(rows.flatMap(row => Object.keys(row.metrics ?? {})))].sort()
  if (!keys.length) return <p>Metrics unavailable.</p>
  return (
    <table className="w-full text-left text-sm">
      <thead><tr><th scope="col">Metric</th>{rows.map(row => <th scope="col" key={row.label}>{row.label}</th>)}</tr></thead>
      <tbody>{keys.map(key => <tr key={key} className="border-t border-gray-700">
        <th scope="row" className="py-1 font-normal">{key}</th>
        {rows.map(row => <td key={row.label}>{number(row.metrics?.[key])}</td>)}
      </tr>)}</tbody>
    </table>
  )
}

function TrainingCurve({ rows: observationsByEpoch }: { rows: TrainerMetricRow[] }) {
  const rows = useMemo<TrainerMetricRow[]>(() => observationsByEpoch.map((row, index) => {
    const previous = index === 0 ? 0 : observationsByEpoch[index - 1].time
    return { ...row, ...(typeof row.time === 'number' && typeof previous === 'number'
      ? { 'Epoch duration (s)': row.time - previous } : {}) }
  }), [observationsByEpoch])
  const metrics = [...new Set(rows.flatMap(row => Object.keys(row)))].filter(key => !['epoch', 'time'].includes(key))
  const [selected, setSelected] = useState(metrics[0] ?? '')
  const canvas = useRef<HTMLCanvasElement>(null)
  const observations = rows.map(row => row[selected]).filter((value): value is number => typeof value === 'number')
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const { width, height } = context.canvas
    context.clearRect(0, 0, width, height)
    const series = rows.flatMap(row => typeof row[selected] === 'number' ? [row[selected]] : [])
    if (!series.length) return
    const min = Math.min(...series)
    const max = Math.max(...series)
    const left = 96, right = width - 28, top = 28, bottom = height - 46
    context.strokeStyle = '#475569'
    context.strokeRect(left, top, right - left, bottom - top)
    context.font = '17px system-ui'
    context.fillStyle = '#cbd5e1'
    context.fillText(number(max), 6, top + 8)
    context.fillText(number(min), 6, bottom)
    context.fillText('Epoch 1', left, bottom + 30)
    context.fillText(String(rows.length), right - 28, bottom + 30)
    context.strokeStyle = '#56d6c9'
    context.fillStyle = '#56d6c9'
    context.lineWidth = 3
    let previous: { x: number; y: number } | null = null
    rows.forEach((row, index) => {
      const value = row[selected]
      if (typeof value !== 'number') {
        previous = null
        return
      }
      const x = rows.length === 1 ? (left + right) / 2 : left + index / (rows.length - 1) * (right - left)
      const y = min === max ? (top + bottom) / 2 : bottom - (value - min) / (max - min) * (bottom - top)
      if (previous) {
        context.beginPath()
        context.moveTo(previous.x, previous.y)
        context.lineTo(x, y)
        context.stroke()
      }
      context.beginPath()
      context.arc(x, y, 4, 0, Math.PI * 2)
      context.fill()
      previous = { x, y }
    })
  }, [rows, selected])
  if (!metrics.length) return <p>Epoch curves unavailable.</p>
  return <section className="space-y-2">
    <h3 className="font-semibold">Epoch curves</h3>
    <label>Metric <select className="input ml-2" value={selected} onChange={event => setSelected(event.target.value)}>
      {metrics.map(key => <option key={key}>{key}</option>)}
    </select></label>
    {observations.length ? <canvas ref={canvas} width={760} height={260} className="h-auto w-full max-w-3xl"
      role="img" aria-label={`${selected} by epoch. Individual observations are listed below.`} /> :
      <p>No observations for this metric.</p>}
    <details><summary>Epoch values</summary>
      <table className="text-sm"><thead><tr><th scope="col">Epoch</th><th scope="col">{selected}</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.epoch}><th scope="row">{row.epoch}</th><td>{number(row[selected])}</td></tr>)}</tbody>
      </table>
    </details>
  </section>
}

function EvaluationForm({ result, scope, follow }: {
  result: Extract<TrainerResults, {kind: 'training'}>; scope: string; follow: (id: string) => void;
}) {
  const [capabilities, setCapabilities] = useState<TrainerCapabilities | null>(null)
  const [role, setRole] = useState<'best' | 'last'>(result.checkpoints.best ? 'best' : 'last')
  const [settings, setSettings] = useState(defaults)
  const [device, setDevice] = useState('cpu')
  const [dataset, setDataset] = useState<'training_validation' | 'independent_test'>('training_validation')
  const [approved, setApproved] = useState<Awaited<ReturnType<typeof api.getTrainerApprovedImages>> | null>(null)
  const [members, setMembers] = useState<string[]>([])
  const sourceIds = new Set([...result.provenance.split_plan.train_member_ids, ...result.provenance.split_plan.validation_member_ids])
  const independentChoices = approved?.items.filter(item => !sourceIds.has(item.stable_image_id)) ?? []
  useEffect(() => {
    if (dataset !== 'independent_test') return
    let current = true
    api.getTrainerApprovedImages().then(value => {
      if (current) setApproved(value)
    }).catch(() => { if (current) setError('Approved evaluation images could not be loaded.') })
    return () => { current = false }
  }, [dataset])
  const [receipt, setReceipt] = useState<TrainerSubmission | null>(null)
  const [posting, setPosting] = useState(false)
  const [error, setError] = useState('')
  const profile = result.provenance.execution_profile ?? ''
  const devices = capabilities?.profiles[profile] ?? []
  const active = receipt && ['preparing', 'running', 'cancel_requested'].includes(receipt.status)
  useEffect(() => {
    let current = true
    api.getTrainerCapabilities().then(value => {
      if (current && value.project_scope === scope) setCapabilities(value)
    }).catch(() => { if (current) setError('Evaluation capability could not be checked.') })
    return () => { current = false }
  }, [scope])
  useEffect(() => {
    if (!capabilities || !receipt || !active) return
    let current = true
    const timeout = setTimeout(async () => {
      try {
        const updated = await api.getTrainerSubmission(capabilities, receipt.submission_id)
        if (!current) return
        setReceipt(updated)
        if (updated.run_id && updated.run_id !== receipt.run_id) follow(updated.run_id)
      } catch {
        if (current) {
          setError('Evaluation status is temporarily unavailable.')
          setReceipt({ ...receipt })
        }
      }
    }, 1200)
    return () => { current = false; clearTimeout(timeout) }
  }, [capabilities, receipt, active, follow])

  if (!result.checkpoints.best && !result.checkpoints.last) return <p>Evaluation requires a verified checkpoint.</p>
  return <form className="space-y-3" onSubmit={async event => {
    event.preventDefault()
    if (!capabilities || posting || active) return
    setPosting(true)
    setError('')
    try {
      const snapshot_id = dataset === 'independent_test' && approved
        ? await api.prepareTrainerSnapshot(approved.inventory_token, members) : undefined
      const value = await api.submitTrainerEvaluation(capabilities, {
        submission_id: crypto.randomUUID().replace(/-/g, ''), source_run_id: result.run_id,
        checkpoint_role: role, dataset, ...(snapshot_id ? { snapshot_id } : {}), device, profile, settings,
      })
      setReceipt(value)
      if (value.run_id) follow(value.run_id)
    } catch { setError('Could not start evaluation. Check the current Trainer activity and device.') }
    finally { setPosting(false) }
  }}>
    <h3 className="font-semibold">Evaluate checkpoint</h3>
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      <label>Checkpoint <select className="input block" aria-label="Checkpoint" value={role} onChange={event => setRole(event.target.value as 'best' | 'last')}>
        <option value="best" disabled={!result.checkpoints.best}>Best</option>
        <option value="last" disabled={!result.checkpoints.last}>Last</option>
      </select></label>
      <label>Dataset <select className="input block" aria-label="Evaluation dataset" value={dataset}
        onChange={event => setDataset(event.target.value as 'training_validation' | 'independent_test')}>
        <option value="training_validation">Frozen validation split ({result.provenance.split_plan.validation_member_ids.length} images)</option>
        <option value="independent_test">Independent test selection</option>
      </select></label>
      <div>Execution profile <p>{profile}</p></div>
      <label>Device <select className="input block" value={device} onChange={event => setDevice(event.target.value)}>
        {!devices.length && <option value="cpu">Unavailable</option>}
        {devices.map(id => <option key={id} value={id}>{capabilities?.devices.find(item => item.id === id)?.label ?? id}</option>)}
      </select></label>
      {settingsFields.map(([key, label, min, max, step]) => {
        const scale = key.endsWith('_ppm') ? 1e6 : 1
        return <label key={key}>{label}<input className="input block w-full" type="number" required min={min} max={max} step={step}
          value={Number.isFinite(settings[key]) ? settings[key] / scale : ''}
          onChange={event => setSettings({ ...settings, [key]: Math.round(event.target.valueAsNumber * scale) })} /></label>
      })}
    </div>
    {dataset === 'independent_test' && <fieldset className="space-y-2">
      <legend>Approved test images</legend>
      {!approved ? <p>Loading approved images…</p> : independentChoices.length === 0 ?
        <p>No approved images outside the source training and validation splits are available.</p> :
        <ul className="max-h-52 overflow-auto">{independentChoices.map(item => <li key={item.stable_image_id}>
          <label><input type="checkbox" className="mr-2" checked={members.includes(item.stable_image_id)}
            onChange={event => setMembers(event.target.checked ? [...members, item.stable_image_id] :
              members.filter(id => id !== item.stable_image_id))} />{item.normalized_rel_path}</label>
        </li>)}</ul>}
    </fieldset>}
    <p className="text-sm text-gray-400">Evaluation uses FP32 and the selected immutable image and annotation data.</p>
    <button className="btn-primary" disabled={posting || Boolean(active) || !devices.includes(device)
      || (dataset === 'independent_test' && !members.length)}>Start evaluation</button>
    {active && receipt && !receipt.run_id && <button type="button" className="btn-secondary ml-2"
      onClick={async () => {
        if (!capabilities) return
        try { setReceipt(await api.getTrainerSubmission(capabilities, receipt.submission_id, true)) }
        catch { setError('Cancellation could not be confirmed.') }
      }}>Cancel preparation</button>}
    {receipt && <p role="status">Evaluation {receipt.status.replace(/_/g, ' ')}{receipt.error && ` (${receipt.error})`}</p>}
    {error && <p role="alert">{error}</p>}
  </form>
}

function evaluationRows(result: Extract<TrainerResults, {kind: 'evaluation'}>) {
  return [{ label: 'Box', metrics: result.metrics.box }, { label: 'Mask', metrics: result.metrics.mask }]
    .filter(row => row.metrics !== null)
}

function EvaluationDetails({ result, scope, peers }: {
  result: Extract<TrainerResults, {kind: 'evaluation'}>; scope: string; peers: TrainerRun[];
}) {
  const [comparison, setComparison] = useState<TrainerComparison | null>(null)
  const [message, setMessage] = useState('')
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])
  const other = comparison?.other.kind === 'evaluation' ? comparison.other : null
  const candidates = peers.filter(run => run.run_id !== result.run_id && run.state === 'SUCCEEDED'
    && run.evaluation_source_run_id === result.evaluation.source_run_id)
  const datasetLabel = result.evaluation.dataset === 'independent_test' ? 'independent test' : 'validation'
  return <>
    <p>Checkpoint <strong>{result.evaluation.checkpoint_role}</strong> · {result.metrics.images} {datasetLabel} images ·{' '}
      {result.metrics.instances} instances · {number(result.metrics.duration_ms / 1000)} s</p>
    <p className="break-all text-xs">Checkpoint SHA-256 {result.evaluation.checkpoint_sha256}</p>
    {result.metrics.instances ? <MetricTable rows={evaluationRows(result)} /> :
      <p>Instance metrics are unavailable for a dataset with zero targets.</p>}
    <details><summary>Per-class metrics</summary>
      {result.metrics.classes.map(row => <section key={row.class_id} className="mt-2">
        <h4>{row.label ?? 'Class'} (ID {row.class_id}) · {row.instances} instances</h4>
        {row.instances ? <MetricTable rows={[{ label: 'Box', metrics: row.box }, { label: 'Mask', metrics: row.mask }]
          .filter(group => group.metrics !== null)} /> : <p>Instance metrics unavailable for this class.</p>}
      </section>)}
    </details>
    {result.evaluation.selection && <p className="break-all">Independent test snapshot {result.evaluation.selection.snapshot_id}</p>}
    <TrainerEvaluationEvidence charts={result.metrics.charts} labels={result.population?.labels ?? []}
      pixels={result.pixel_metrics?.classes} />
    <details><summary>Evaluation settings</summary><dl className="text-sm">
      {settingsFields.map(([key, label]) => <div key={key}><dt className="inline">{label} </dt>
        <dd className="inline">{number(result.evaluation.settings[key] / (key.endsWith('_ppm') ? 1e6 : 1))}</dd></div>)}
      <div>Precision FP32</div>
    </dl></details>
    {candidates.length > 0 && <label>Compare with <select className="input" defaultValue="" onChange={async event => {
      const id = event.target.value
      pending.current?.abort()
      setComparison(null)
      setMessage('')
      if (!id) return
      const controller = new AbortController()
      pending.current = controller
      try {
        const selected = await api.getTrainerComparison(scope, result.run_id, id, controller.signal)
        if (!controller.signal.aborted) setComparison(selected)
      } catch {
        if (!controller.signal.aborted) setMessage('The comparison result is unavailable.')
      }
    }}><option value="">Select an evaluation</option>
      {candidates.map(run => <option key={run.run_id} value={run.run_id}>{new Date(run.created_at).toLocaleString()} · {run.run_id.slice(0, 8)}</option>)}
    </select></label>}
    {message && <p role="status">{message}</p>}
    {comparison?.classification === 'environment_differences' &&
      <p>Environment differences: {comparison.differences.map(value => value.replace(/_/g, ' ')).join(', ')}.</p>}
    {other && (comparison?.classification === 'incompatible' ?
      <p>Incompatible evaluations: {comparison.differences.map(value => value.replace(/_/g, ' ')).join(', ')}.</p> :
      <MetricTable rows={[result, other].flatMap(item => evaluationRows(item).map(row => ({
        ...row, label: `${item.evaluation.checkpoint_role} ${row.label.toLowerCase()}`,
      })))} />)}
  </>
}

export default function TrainerRunResults({ run, scope, peers, follow }: {
  run: TrainerRun; scope: string; peers: TrainerRun[]; follow: (id: string) => void;
}) {
  const [result, setResult] = useState<TrainerResults | null>(null)
  const [registered, setRegistered] = useState<Partial<Record<'best' | 'last', string>>>({})
  const [registering, setRegistering] = useState(false)
  const [modelName, setModelName] = useState('')
  const [modelDescription, setModelDescription] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api.getTrainerResults(scope, run.run_id, controller.signal).then(setResult).catch(() => {
      if (!controller.signal.aborted) setError('Verified results are unavailable.')
    })
    return () => controller.abort()
  }, [scope, run.run_id])
  if (!result) return <p role="status">{error || 'Verifying stored results…'}</p>
  const provenance = result.provenance
  const model = provenance.model_identity
  async function register(role: 'best' | 'last') {
    setRegistering(true)
    setError('')
    try {
      const capability = await api.getTrainerCapabilities()
      if (capability.project_scope !== scope) throw new Error('Project changed.')
      const version = await api.updateModelLake<{ id: string }>(capability, '/versions', {
        run_id: run.run_id, role, name: modelName.trim(), description: modelDescription.trim(),
      })
      setRegistered(previous => ({ ...previous, [role]: version.id }))
    } catch (error) {
      setError(modelLakeError(error))
    } finally {
      setRegistering(false)
    }
  }
  return <section className="space-y-4 rounded border border-gray-700 bg-gray-800 p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-lg font-semibold">{result.kind === 'evaluation' ? 'Evaluation results' : 'Training results'}</h2>
      <div className="flex gap-2">
        <button className="btn-secondary" onClick={() => download(
          `trainer-${run.run_id}.json`, new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }))}>Export JSON</button>
        <button className="btn-secondary" onClick={async () => {
          try { download(`trainer-${run.run_id}.csv`, await api.getTrainerResultCsv(scope, run.run_id)) }
          catch { setError('CSV export could not be verified.') }
        }}>Export CSV</button>
      </div>
    </div>
    <p role="status">Stored artifacts verified</p>
    {error && <p role="alert">{error}</p>}
    <p>{model.model_family}{model.model_scale} · {model.architecture_head.replace(/_/g, ' ')} · {provenance.execution_profile ?? 'Profile unavailable'} ·{' '}
      {provenance.device ?? 'Device unavailable'} · elapsed {number(result.elapsed_seconds)} s</p>
    <details className="break-all"><summary>Dataset and training configuration</summary>
      <p>Snapshot {provenance.snapshot_id}</p><p>Plan {provenance.plan_id}</p>
      <p>{provenance.split_plan.train_member_ids.length} training images · {provenance.split_plan.validation_member_ids.length} validation images</p>
      <p>{provenance.training_config.epochs} epochs · Batch {provenance.training_config.batch_size} · Seed {provenance.training_config.training_seed}</p>
      {provenance.cpu_policy && <p>CPU limit {provenance.cpu_policy.max_logical_cpus} logical CPUs ·{' '}
        {provenance.cpu_policy.framework_threads} framework thread</p>}
      {provenance.research_settings && <p>Requested {provenance.research_settings.image_size}px ·{' '}
        {provenance.research_settings.optimizer} · learning rate {provenance.research_settings.learning_rate_ppm / 1000000} ·{' '}
        horizontal flip {provenance.research_settings.horizontal_flip_ppm / 10000}%</p>}
      {provenance.initialization && <p>
        Initialized from the {provenance.initialization.role} checkpoint of{' '}
        <Link to={`/model-lake?version=${provenance.initialization.version_id}`}>the registered parent</Link>.
        {provenance.parent_checkpoint && <> {provenance.parent_checkpoint.parameters_changed} of{' '}
          {provenance.parent_checkpoint.parameters_verified} parameter tensors changed during training.</>}
      </p>}
      {provenance.software && <dl className="text-sm">{Object.entries(provenance.software).map(([name, value]) =>
        <div key={name}><dt className="inline">{name.replace(/_/g, ' ')} </dt><dd className="inline">{value ?? 'Unavailable'}</dd></div>)}</dl>}
    </details>
    {result.kind === 'historical_training' && <>
      <p>Historical run. The retained checkpoint has its original opaque role.</p>
      {result.epochs ? <><MetricTable rows={[{ label: 'Final epoch', metrics: result.final ?? null }]} />
        <TrainingCurve rows={result.epochs} /></> : <p>Detailed epoch metrics unavailable.</p>}
    </>}
    {result.kind === 'training' && <>
      {result.training_duration_ms != null && <p>Framework training time {number(result.training_duration_ms / 1000)} s</p>}
      <MetricTable rows={[{ label: 'Final epoch', metrics: result.final }, { label: 'Best checkpoint epoch', metrics: result.best }]} />
      <TrainingCurve rows={result.epochs} />
      {result.effective_training_settings && <details><summary>Effective framework settings</summary>
        <dl>{Object.entries(result.effective_training_settings).map(([name, value]) =>
          <div key={name}><dt className="inline">{name} </dt><dd className="inline">{value}</dd></div>)}</dl>
      </details>}
      <h3 className="font-semibold">Checkpoints</h3>
      <details>
        <summary>Model Lake display details</summary>
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          <label>Display name <input className="input w-full" value={modelName} maxLength={120}
            onChange={event => setModelName(event.target.value)} /></label>
          <label>Description <textarea className="input w-full" value={modelDescription} maxLength={2000}
            onChange={event => setModelDescription(event.target.value)} /></label>
        </div>
      </details>
      <ul className="space-y-1">
        {(['best', 'last'] as const).map(role => {
          const checkpoint = result.checkpoints[role]
          return <li key={role} className="break-all">{role} · {checkpoint ?
            <>epoch {number(checkpoint.epoch)} · {number(checkpoint.bytes)} bytes · SHA-256 <code>{checkpoint.sha256}</code>
              {checkpoint.availability === 'reclaimed' ? ' · Workspace copy reclaimed' : registered[role]
                ? <Link className="btn-secondary ml-2" to={`/model-lake?version=${registered[role]}`}>Open {role} in Model Lake</Link>
                : <button type="button" className="btn-secondary ml-2" disabled={registering}
                    onClick={() => void register(role)}>{registering ? 'Registering…' : `Register ${role}`}</button>}
            </> :
            'Unavailable'}</li>
        })}
      </ul>
      {result.workspace_state
        ? <p>{result.workspace_state === 'reclaimed' ? 'Workspace data reclaimed.' : 'Workspace cleanup was interrupted.'}{' '}
            Registered models can be evaluated from Model Lake.</p>
        : <EvaluationForm result={result} scope={scope} follow={follow} />}
    </>}
    {result.kind === 'evaluation' && <>
      <EvaluationDetails result={result} scope={scope} peers={peers} />
      <Link className="btn-secondary" to={`/model-lake?evaluation=${run.run_id}`}>Attach in Model Lake</Link>
    </>}
    <details><summary>Artifact inventory</summary><ul className="break-all text-sm">
      {result.artifacts.map(item => <li key={item.role}>{item.role} · {item.bytes.toLocaleString()} bytes · <code>{item.sha256}</code></li>)}
    </ul></details>
  </section>
}
