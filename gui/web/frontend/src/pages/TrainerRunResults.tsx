import { useEffect, useRef, useState } from 'react'
import { api, type TrainerCapabilities, type TrainerEvaluationConfig, type TrainerMetricRow,
  type TrainerResults, type TrainerRun, type TrainerSubmission } from '../api/client'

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

function TrainingCurve({ rows }: { rows: TrainerMetricRow[] }) {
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
      const value = await api.submitTrainerEvaluation(capabilities, {
        submission_id: crypto.randomUUID().replace(/-/g, ''), source_run_id: result.run_id,
        checkpoint_role: role, dataset: 'training_validation', device, profile, settings,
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
      <label>Dataset <select className="input block" defaultValue="training_validation">
        <option value="training_validation">Frozen validation split ({result.provenance.split_plan.validation_member_ids.length} images)</option>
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
    <p className="text-sm text-gray-400">This is a separate evaluation on the training run’s validation split. Precision mode is FP32.</p>
    <button className="btn-primary" disabled={posting || Boolean(active) || !devices.includes(device)}>Start evaluation</button>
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
  const [other, setOther] = useState<Extract<TrainerResults, {kind: 'evaluation'}> | null>(null)
  const [message, setMessage] = useState('')
  const candidates = peers.filter(run => run.run_id !== result.run_id && run.state === 'SUCCEEDED'
    && run.evaluation_source_run_id === result.evaluation.source_run_id)
  const comparable = other && other.evaluation.checkpoint_role !== result.evaluation.checkpoint_role
    && other.evaluation.dataset === result.evaluation.dataset
    && other.provenance.publication_id === result.provenance.publication_id
    && other.provenance.device === result.provenance.device
    && other.provenance.execution_profile === result.provenance.execution_profile
    && JSON.stringify(other.evaluation.settings) === JSON.stringify(result.evaluation.settings)
  return <>
    <p>Checkpoint <strong>{result.evaluation.checkpoint_role}</strong> · {result.metrics.images} validation images ·{' '}
      {result.metrics.instances} instances · {number(result.metrics.duration_ms / 1000)} s</p>
    <p className="break-all text-xs">Checkpoint SHA-256 {result.evaluation.checkpoint_sha256}</p>
    <MetricTable rows={evaluationRows(result)} />
    <details><summary>Per-class metrics</summary>
      {result.metrics.classes.map(row => <section key={row.class_id} className="mt-2">
        <h4>Class {row.class_id} · {row.instances} instances</h4>
        <MetricTable rows={[{ label: 'Box', metrics: row.box }, { label: 'Mask', metrics: row.mask }].filter(group => group.metrics !== null)} />
      </section>)}
    </details>
    <details><summary>Evaluation settings</summary><dl className="text-sm">
      {settingsFields.map(([key, label]) => <div key={key}><dt className="inline">{label} </dt>
        <dd className="inline">{number(result.evaluation.settings[key] / (key.endsWith('_ppm') ? 1e6 : 1))}</dd></div>)}
      <div>Precision FP32</div>
    </dl></details>
    {candidates.length > 0 && <label>Compare with <select className="input" defaultValue="" onChange={async event => {
      const id = event.target.value
      setOther(null)
      setMessage('')
      if (!id) return
      try {
        const selected = await api.getTrainerResults(scope, id)
        if (selected.kind === 'evaluation') setOther(selected)
      } catch { setMessage('The comparison result is unavailable.') }
    }}><option value="">Select an evaluation</option>
      {candidates.map(run => <option key={run.run_id} value={run.run_id}>{new Date(run.created_at).toLocaleString()} · {run.run_id.slice(0, 8)}</option>)}
    </select></label>}
    {message && <p role="status">{message}</p>}
    {other && (!comparable ? <p>The checkpoint roles, datasets, devices, profiles, or settings do not match the requirements for a best-versus-last comparison.</p> :
      <MetricTable rows={[result, other].flatMap(item => evaluationRows(item).map(row => ({
        ...row, label: `${item.evaluation.checkpoint_role} ${row.label.toLowerCase()}`,
      })))} />)}
  </>
}

export default function TrainerRunResults({ run, scope, peers, follow }: {
  run: TrainerRun; scope: string; peers: TrainerRun[]; follow: (id: string) => void;
}) {
  const [result, setResult] = useState<TrainerResults | null>(null)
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
    </details>
    {result.kind === 'historical_training' && <p>Historical run. Detailed metrics and checkpoint roles are unavailable in this record.</p>}
    {result.kind === 'training' && <>
      {result.training_duration_ms != null && <p>Framework training time {number(result.training_duration_ms / 1000)} s</p>}
      <MetricTable rows={[{ label: 'Final epoch', metrics: result.final }, { label: 'Best checkpoint epoch', metrics: result.best }]} />
      <TrainingCurve rows={result.epochs} />
      <h3 className="font-semibold">Checkpoints</h3>
      <ul className="space-y-1">
        {(['best', 'last'] as const).map(role => {
          const checkpoint = result.checkpoints[role]
          return <li key={role} className="break-all">{role} · {checkpoint ?
            <>epoch {number(checkpoint.epoch)} · {number(checkpoint.bytes)} bytes · SHA-256 <code>{checkpoint.sha256}</code></> :
            'Unavailable'}</li>
        })}
      </ul>
      <EvaluationForm result={result} scope={scope} follow={follow} />
    </>}
    {result.kind === 'evaluation' && <EvaluationDetails result={result} scope={scope} peers={peers} />}
    <details><summary>Artifact inventory</summary><ul className="break-all text-sm">
      {result.artifacts.map(item => <li key={item.role}>{item.role} · {item.bytes.toLocaleString()} bytes · <code>{item.sha256}</code></li>)}
    </ul></details>
  </section>
}
