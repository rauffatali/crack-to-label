import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type TrainerRun, type TrainerLivePhase, type TrainerLiveSnapshot } from '../../api/client'
import { forgetTrainerCache } from '../../api/trainerReadCache'
import { TrainerRetry } from '../../pages/TrainerSubmissionHistory'
import {TrainingStartupProgress,isTrainingStarting} from './TrainerPreparationProgress'
import TrainingLineChart, { chartSeries, type EpochPoint, type ChartSeries } from './TrainingLineChart'

const TERMINAL = new Set(['SUCCEEDED', 'FAILED', 'CANCELLED', 'INTERRUPTED'])
const phaseLabel: Record<TrainerLivePhase, string> = {
  initializing: 'Loading model and dataset',
  training: 'Training batches',
  validation: 'Validating epoch',
  saving: 'Saving epoch checkpoint',
  epoch_complete: 'Epoch recorded by framework',
  finalizing: 'Finalizing framework outputs',
  verifying: 'Verifying retained outputs',
}
const stateLabel: Record<TrainerRun['state'], string> = {
  CREATED: 'Waiting to start', STARTING: 'Starting training', RUNNING: 'Running',
  CANCEL_REQUESTED: 'Cancellation requested', SUCCEEDED: 'Completed',
  FAILED: 'Failed', CANCELLED: 'Cancelled', INTERRUPTED: 'Interrupted',
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return '—'
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hours > 0) return `${hours}h ${minutes}m ${secs}s`
  if (minutes > 0) return `${minutes}m ${secs}s`
  return `${secs}s`
}

const losses = chartSeries([['box_loss','Box loss'], ['cls_loss','Classification loss'], ['dfl_loss','DFL loss'],
  ['seg_loss','Segmentation loss'], ['sem_loss','Semantic loss']])
const boxMetrics = chartSeries([['box_map50_95','AP'], ['box_map50','AP50'], ['box_precision','Precision'], ['box_recall','Recall']])
const maskMetrics = chartSeries([['mask_map50_95','AP'], ['mask_map50','AP50'], ['mask_precision','Precision'], ['mask_recall','Recall']])
const metricGroups = [...losses, ...boxMetrics, ...maskMetrics]
function pointsFor(live: TrainerLiveSnapshot | null,offset=0): EpochPoint[] {
  return (live?.epochs ?? []).map(row => {
    const point: EpochPoint = { epoch: row.epoch+offset }
    for (const {key} of metricGroups) {
      const value = row.metrics[key]
      if (Number.isFinite(value)) point[key] = value / 1000000
    }
    return point
  })
}

type Props = {
  scope: string
  id: string
  onFollow?: (id: string) => void
  onResults?: (run: TrainerRun) => void
}

export default function LocalTrainingPanel({scope, id, onFollow, onResults}: Props) {
  const [run, setRun] = useState<TrainerRun | null>(null)
  const [live, setLive] = useState<TrainerLiveSnapshot | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const [cancelPending, setCancelPending] = useState(false)
  const [cancelMessage, setCancelMessage] = useState('')
  const latest = useRef<TrainerRun | null>(null)
  const observedWork = useRef<string|null>(null)
  useEffect(() => {
    const request = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    function accept(fresh: TrainerRun) {
      if (request.signal.aborted || fresh.run_id !== id ||
          (latest.current && latest.current.revision > fresh.revision)) return false
      if (latest.current && !TERMINAL.has(latest.current.state) && TERMINAL.has(fresh.state))
        forgetTrainerCache(scope)
      latest.current = fresh
      setRun(fresh)
      return true
    }
    async function read() {
      try {
        const fresh = await api.getTrainerLiveMonitor(scope, id, request.signal)
        if (accept(fresh.run)) {
          if(fresh.live?.latest&&fresh.live.latest.phase!=='initializing'||fresh.live?.epochs.length)
            observedWork.current=scope+':'+id
          setLive(previous => fresh.live ?? (TERMINAL.has(fresh.run.state) ? previous : null))
          setUnavailable(false)
        }
      } catch {
        if (request.signal.aborted) return
        setUnavailable(true)
        // Durable state and cancellation remain usable if optional telemetry fails.
        try { accept(await api.getTrainerRun(scope, id, request.signal)) }
        catch { /* retain the last explicitly observed state */ }
      }
      if (!request.signal.aborted && !TERMINAL.has(latest.current?.state ?? ''))
        timer = setTimeout(read, 1500)
    }
    void read()
    return () => { request.abort(); clearTimeout(timer) }
  }, [scope, id])
  const offset=run?.continuation?.source_epoch??0
  const points = useMemo(() => pointsFor(live,offset), [live,offset])
  if (!run) return <section aria-label="Live training monitor" className="panel p-4">
    <p role="status">{unavailable ? 'Run details are temporarily unavailable.' : 'Loading training monitor…'}</p>
  </section>
  const done = TERMINAL.has(run.state)
  const trainingRun = run.execution_kind === 'ultralytics_train_v1' && !run.evaluation_source_run_id && !run.evaluation_intake_id
  const stale = unavailable || Boolean(live?.latest && live.latest.phase !== 'verifying' && live.age_ms > 15000)
  const current = !done && !stale && run.state === 'RUNNING' ? live?.latest : null
  const starting=trainingRun&&observedWork.current!==scope+':'+id&&isTrainingStarting(run,live?.latest)
  const total = run.progress.total
  const completed = run.progress.completed
  const fraction = total > 0 ? Math.min(1, Math.max(0, current?.phase === 'training' && current.batches
    ? (current.epoch - 1 + current.batch / current.batches) / total : completed / total)) : 0
  const elapsed = done && run.started_at && run.finished_at
    ? (Date.parse(run.finished_at) - Date.parse(run.started_at)) / 1000
    : live?.latest ? (live.latest.elapsed_ms + (!done && current?.phase === 'verifying' ? live.age_ms : 0)) / 1000
      : run.started_at && !done ? (Date.now() - Date.parse(run.started_at)) / 1000 : null
  const eta = current && current.phase === 'training' && points.length && elapsed !== null && fraction > 0 && fraction < 1
    ? elapsed * (1 - fraction) / fraction : null
  const status = current ? phaseLabel[current.phase] : done || run.state !== 'RUNNING'
    ? stateLabel[run.state] : completed === total && total > 0
      ? 'Epoch updates complete — awaiting verified outcome' : stateLabel[run.state]
  const latestPoint = points[points.length - 1]
  const visibleSeries = (series: ChartSeries[]) => series.filter(item => points.some(point => point[item.key] !== undefined))
  const lossSeries = visibleSeries(losses), boxSeries = visibleSeries(boxMetrics), maskSeries = visibleSeries(maskMetrics)

  async function cancel() {
    const target = latest.current
    if (!target || cancelPending || !['CREATED','STARTING','RUNNING'].includes(target.state)) return
    setCancelPending(true)
    setCancelMessage('')
    try {
      const updated = await api.cancelTrainerRun(scope, target)
      if (updated.run_id !== id || updated.revision < target.revision) throw new Error('Cancellation identity mismatch.')
      if (!latest.current || latest.current.revision <= updated.revision) {
        latest.current = updated
        setRun(updated)
      }
    } catch { setCancelMessage('Cancellation could not be confirmed. Check the current run state before retrying.') }
    finally { setCancelPending(false) }
  }

  return <section aria-label="Live training monitor" className="space-y-4 rounded-md border border-gray-700 bg-gray-900/50 p-4 sm:p-5 min-w-0">
    <header className="flex flex-wrap items-center justify-between gap-2">
      <div>
        <h3 className="text-base font-semibold">Training monitor</h3>
        <p className="mt-1 text-xs text-gray-400">Live observations, not verified scientific results.</p>
      </div>
      <span role="status" className={`rounded-full border px-3 py-1 text-xs font-medium ${run.state === 'SUCCEEDED'
        ? 'border-emerald-700/60 bg-emerald-950/40 text-emerald-200'
        : run.state === 'RUNNING' ? 'border-blue-700/60 bg-blue-950/40 text-blue-200'
          : 'border-gray-600 bg-gray-800 text-gray-200'}`}>{status}</span>
    </header>
    {(stale && !done) && <p role="status" className="text-xs text-amber-200">Live updates unavailable or delayed. Showing recorded progress and last observations only.</p>}
    {done && live && <p className="text-xs text-gray-400">Last live observations from this session. Use verified results for retained scientific metrics.</p>}
    {trainingRun && !live && !done && !stale && <p className="text-xs text-gray-400">Waiting for live observations. Recorded epoch progress remains available for older or unsupported profiles.</p>}
    {starting?<TrainingStartupProgress run={run} current={current} stale={stale}/>:<>
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <dl className="rounded-md bg-gray-800/50 p-3 min-w-0">
        <dt className="text-xs text-gray-400">{current?.epoch ? 'Current epoch' : 'Recorded epochs'}</dt>
        <dd className="mt-1 text-lg font-semibold tabular-nums">{offset+(current?.epoch || completed)} / {offset+total}</dd>
      </dl>
      <dl className="rounded-md bg-gray-800/50 p-3 min-w-0">
        <dt className="text-xs text-gray-400">Current batch</dt>
        <dd className="mt-1 text-lg font-semibold tabular-nums">{current?.phase === 'training' && current.batches ? `${current.batch} / ${current.batches}` : '—'}</dd>
      </dl>
      <dl className="rounded-md bg-gray-800/50 p-3 min-w-0">
        <dt className="text-xs text-gray-400">Elapsed</dt>
        <dd className="mt-1 text-lg font-semibold tabular-nums">{formatDuration(elapsed)}</dd>
      </dl>
      <dl className="rounded-md bg-gray-800/50 p-3 min-w-0">
        <dt className="text-xs text-gray-400">Estimated training remaining</dt>
        <dd className="mt-1 text-lg font-semibold tabular-nums">{formatDuration(eta)}</dd>
      </dl>
    </div>
    <div className="space-y-1">
      <div className="flex flex-wrap justify-between gap-2 text-sm text-gray-300">
        <span>{trainingRun ? 'Training batch progress' : 'Recorded execution progress'}</span>
        <strong className="tabular-nums">{(fraction * 100).toFixed(1)}%</strong>
      </div>
      {total > 0 && <progress aria-label={trainingRun ? 'Training batch progress' : 'Execution progress'}
        className="block h-2.5 w-full overflow-hidden rounded-full accent-blue-500" max={1} value={fraction} />}
      <p className="text-xs text-gray-400">{completed} of {total} {trainingRun ? 'epoch updates recorded' : 'execution steps recorded'}.{offset>0&&` Cumulative: ${offset+completed} / ${offset+total}.`}
        {trainingRun && ' Completion also requires validation, checkpoint verification and durable publication.'}</p>
      {eta !== null && <p className="text-xs text-gray-400">Estimate from observed elapsed time and training work; excludes final output verification.</p>}
    </div>
    </>}
    {latestPoint && <div className="space-y-3 border-t border-gray-700 pt-3">
      <h4 className="text-sm font-semibold">Latest observed metrics · epoch {latestPoint.epoch}</h4>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-4">
        {metricGroups.filter(item => latestPoint[item.key] !== undefined).map(item => <dl key={item.key} className="rounded-md bg-gray-800/50 p-2.5 min-w-0">
          <dt className="text-xs text-gray-400">{item.key.startsWith('mask_') ? 'Mask ' : item.key.startsWith('box_') && !item.key.endsWith('_loss') ? 'Box ' : ''}{item.label}</dt>
          <dd className="mt-1 font-semibold tabular-nums">{latestPoint[item.key]!.toFixed(4)}</dd>
        </dl>)}
      </div>
      <div className="grid gap-3 xl:grid-cols-2 min-w-0">
        {lossSeries.length > 0 && <TrainingLineChart title="Training losses" description="Observed after each fitted epoch" points={points} series={lossSeries} />}
        {boxSeries.length > 0 && <TrainingLineChart title="Box validation" description="Observed epoch validation scores" points={points} series={boxSeries} fixedRange={[0,1]} />}
        {maskSeries.length > 0 && <TrainingLineChart title="Mask validation" description="Observed epoch validation scores" points={points} series={maskSeries} fixedRange={[0,1]} />}
      </div>
      <details className="text-xs">
        <summary className="cursor-pointer text-gray-300">Observed epoch values</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left">
            <thead><tr><th className="p-2" scope="col">Epoch</th>{visibleSeries(metricGroups).map(item => <th scope="col" className="p-2" key={item.key}>{item.key.startsWith('mask_')?'Mask ':item.key.startsWith('box_')&&!item.key.endsWith('_loss')?'Box ':''}{item.label}</th>)}</tr></thead>
            <tbody>{points.map(point => <tr className="border-t border-gray-700" key={point.epoch}>
              <th scope="row" className="p-2">{point.epoch}</th>{visibleSeries(metricGroups).map(item => <td className="p-2 tabular-nums" key={item.key}>{point[item.key]?.toFixed(4) ?? '—'}</td>)}</tr>)}</tbody>
          </table>
        </div>
      </details>
    </div>}
    {live?.activity.length ? <details className="border-t border-gray-700 pt-3 text-sm">
      <summary className="cursor-pointer font-medium">Training activity</summary>
      <ul className="mt-2 max-h-60 overflow-y-auto space-y-1 text-xs text-gray-400">
        {[...live.activity].reverse().map((entry,index) => <li className="flex flex-wrap gap-2" key={index}>
          <span className="tabular-nums">{formatDuration(entry.elapsed_ms/1000)}</span>
          <span>{entry.epoch > 0 && `Epoch ${entry.epoch+offset} · `}{phaseLabel[entry.phase]}</span>
        </li>)}
      </ul>
      <p className="mt-2 text-xs text-gray-400">Recent structured activity, not raw framework logs.</p>
    </details> : null}
    {run.error && <p role="status" className="break-words text-sm text-amber-200">Recorded error: {run.error.code}</p>}
    {cancelMessage && <p role="status" className="text-sm text-amber-200">{cancelMessage}</p>}
    <div className="flex flex-wrap items-center gap-2">
      {['CREATED','STARTING','RUNNING'].includes(run.state) && <button type="button" className="btn-secondary min-h-11"
        disabled={cancelPending} onClick={() => { void cancel() }}>{cancelPending ? 'Requesting cancellation…' : 'Cancel run'}</button>}
      {run.state === 'SUCCEEDED' && onResults && <button type="button" className="btn-primary min-h-11" onClick={() => onResults(run)}>Open verified results</button>}
      {onFollow && <TrainerRetry scope={scope} run={run} follow={onFollow} />}
    </div>
  </section>
}
