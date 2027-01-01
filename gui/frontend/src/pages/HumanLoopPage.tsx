import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, modelLakeError, type LakeVersion, type LoopEvidence, type LoopOverview,
  type TrainerAuthority, type TrainerEvaluationConfig } from '../api/client'
import AnnotatorLink from '../components/AnnotatorLink'
import { TrainerRefreshButton } from '../components/trainer/TrainerPresentation'
import { AP_DEFINITION, comparisonMetricLabel } from '../components/trainer/trainerMetricLabels'
import { useStore } from '../store'

const name = (version?: LakeVersion) => version?.name || (version ? `${version.family.toUpperCase()}${version.scale} · ${version.role}` : 'None')
const readable = (value: string) => value.replace(/_/g, ' ').toLowerCase()
const modelLink = (version: string, cycle: string) => '/trainer?' + new URLSearchParams({view: 'models', version, cycle})
const cycleLink = (cycle: string) => '/human-loop?' + new URLSearchParams({cycle})
const sectionHeading = 'text-xl font-semibold text-gray-100'
const stagePanel = 'space-y-5 p-4 sm:p-6'
const actionRow = 'flex flex-wrap items-center justify-end gap-2 border-t border-gray-700 pt-3'
const statusRow = 'flex flex-wrap items-center justify-between gap-3 py-3'
const inProgress = ['CREATED', 'STARTING', 'RUNNING', 'CANCEL_REQUESTED', 'preparing', 'accepted']

export default function HumanLoopPage() {
  const path = useStore(state => state.datasetPath)
  return <main className="h-[100dvh] overflow-y-auto bg-gray-900 px-4 text-gray-200">
    <div className="mx-auto max-w-[1400px] space-y-5 pt-6 pb-12">
      <nav aria-label="Primary pages" className="flex flex-wrap items-center gap-3 text-sm">
        <AnnotatorLink />
        <Link to="/trainer?view=runs" className="btn-ghost px-2 py-1.5 text-gray-400">Trainer</Link>
        <Link to="/trainer" className="btn-ghost px-2 py-1.5 text-gray-400">Model Lake</Link>
        <Link to="/setup" className="btn-ghost px-2 py-1.5 text-gray-400">Setup</Link>
      </nav>
      <header>
        <h1 className="text-3xl font-semibold text-gray-100">Human Loop</h1>
        <p className="mt-1 max-w-3xl text-sm text-gray-400">Use a model to annotate faster, train a candidate from reviewed feedback, then decide which model to use.</p>
      </header>
      {path ? <ProjectLoop key={path} /> : <section className="panel p-5">
        <p>Open a dataset to start a learning cycle.</p>
        <Link to="/setup" className="btn-primary mt-3">Open Setup</Link>
      </section>}
    </div>
  </main>
}

function ProjectLoop() {
  const [query, setQuery] = useSearchParams()
  const selected = query.get('cycle') ?? undefined
  const [state, setState] = useState<LoopOverview | null>(null)
  const [versions, setVersions] = useState<LakeVersion[]>([])
  const [authority, setAuthority] = useState<TrainerAuthority | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [stale, setStale] = useState(true)
  const [feedback, setFeedback] = useState<LoopOverview['datasets'] | null>(null)
  const [collections, setCollections] = useState<LoopOverview['collections']>([])
  const [baseline, setBaseline] = useState('')
  const [datasets, setDatasets] = useState<string[] | null>(null)
  const [target, setTarget] = useState('10')
  const [partitions, setPartitions] = useState<Record<string, string>>({})
  const [replayMode, setReplayMode] = useState('all')
  const [replay, setReplay] = useState('1')
  const [reason, setReason] = useState('')
  const [acknowledged, setAcknowledged] = useState(false)
  const [candidate, setCandidate] = useState('')
  const [creating, setCreating] = useState(false)
  const operation = useRef<AbortController | null>(null)
  const write = useRef<AbortController | null>(null)
  const refresh = useCallback(async (scan = false) => {
    operation.current?.abort()
    const request = new AbortController()
    operation.current = request
    try {
      const cap = await api.getTrainerContext(request.signal, false)
      const lake = await api.getModelLake(cap, request.signal)
      if (lake.scope !== cap.project_scope) throw new Error('Project changed')
      const view = await api.getHumanLoop(cap, request.signal, selected, scan).catch(issue => {
        if (lake.versions.length || issue?.response?.status !== 404) throw issue
        return {scope: lake.scope, revision: lake.revision, policy: lake.policy, runtime: lake.runtime,
          active: lake.active, current: null, attempts: [], cycles: [], candidates: [], datasets: [],
          composition: null, collections: []} satisfies LoopOverview
      })
      if (request.signal.aborted) return
      if (view.scope !== cap.project_scope || view.revision !== lake.revision) {
        setStale(true)
        setError('The project changed while loading. Refresh to continue.')
        return
      }
      setState(view)
      setAuthority(cap)
      setVersions(lake.versions)
      setStale(false)
      setDatasets(old => old ?? [cap.project_scope])
      if (scan) {
        setFeedback(view.datasets)
        setCollections(view.collections)
        const stored = view.cycles.find(row => row.id === (selected ?? view.current))?.intent
        if (stored) {
          setPartitions(Object.fromEntries(stored.sources.map(row => [row.scope, row.partition_id])))
          setReplayMode(stored.replay_count === null ? 'all' : stored.replay_count === 0 ? 'none' : 'sample')
          if (stored.replay_count) setReplay(String(stored.replay_count))
        }
      }
      setError('')
    } catch (issue) {
      if (!request.signal.aborted) {
        setError(modelLakeError(issue))
        setStale(true)
      }
    }
  }, [selected])

  useEffect(() => {
    setStale(true)
    setFeedback(null)
    setCandidate('')
    setReason('')
    setAcknowledged(false)
    void refresh(true)
    return () => operation.current?.abort()
  }, [refresh])
  useEffect(() => () => write.current?.abort(), [])

  const cycle = state?.cycles.find(row => row.id === (selected ?? state.cycles[state.cycles.length - 1]?.id))
  const live = cycle?.id === state?.current && !cycle?.decision
  const activeMatches = !!cycle && state?.active === cycle.baseline_id
  const canWrite = !busy && !stale
  const chosen = state?.candidates.find(row => row.id === (candidate || cycle?.decision?.candidate_id))
    ?? state?.candidates[0]
  const registered = (id?: string | null) => versions.find(version => version.id === id)
  const datasetName = (scope: string) => state?.datasets.find(row => row.scope === scope)?.name ?? 'Unavailable dataset'

  useEffect(() => {
    if (busy || !cycle?.preparation) return
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void refresh()
    }, 8000)
    return () => window.clearInterval(timer)
  }, [busy, cycle?.preparation?.snapshot_id, refresh])

  async function submit(action: string, values: object) {
    if (!authority || !state || !canWrite || write.current) return
    const controller = new AbortController()
    write.current = controller
    operation.current?.abort()
    setBusy(true)
    setError('')
    let problem = ''
    try {
      const reply = await api.updateModelLake<{cycle_id?: string}>(authority, '/human-loop/' + action,
        { revision: state.revision, ...values }, controller.signal)
      if (reply.cycle_id) {
        setCreating(false)
        setBaseline('')
        setPartitions({})
        setQuery({cycle: reply.cycle_id})
        return
      }
      setReason('')
      setAcknowledged(false)
    } catch (issue) {
      if (!controller.signal.aborted) problem = modelLakeError(issue)
    } finally {
      write.current = null
      if (!controller.signal.aborted) {
        if (action !== 'start' || problem) await refresh(action !== 'decision')
        if (problem) setError(problem)
        setBusy(false)
      }
    }
  }

  function evaluate(version: LakeVersion, snapshot: string, settings: TrainerEvaluationConfig | null) {
    return {to: modelLink(version.id, cycle!.id) + '&test=1', state: {
      trainerRegisteredTestSeed: {scope: state!.scope, versionId: version.id, runId: version.run_id,
        task: version.task, checkpointSha256: version.sha256, snapshot, settings: settings ?? undefined},
    }}
  }

  function decide(decision: 'adopt' | 'retain' | 'reject' | 'end' | 'rollback') {
    if (!cycle || !reason.trim()) return
    const candidateId = decision === 'end' || decision === 'rollback' ? null : chosen?.id
    const evidence: LoopEvidence[] | null = decision === 'adopt' && chosen ? chosen.comparisons.map(test => ({
      snapshot_id: test.snapshot_id, baseline_evaluation_id: test.pair!.baseline_evaluation_id,
      candidate_evaluation_id: test.pair!.candidate_evaluation_id,
    })) : null
    void submit('decision', {cycle_id: cycle.id, decision, candidate_id: candidateId,
      evidence, reason: reason.trim(), acknowledged})
  }

  if (!state) return <section className="panel space-y-2 p-5">
    <p role={error ? 'alert' : 'status'}>{error || 'Loading learning cycles…'}</p>
    {error && <button type="button" className="btn-secondary" onClick={() => void refresh(true)}>Retry</button>}
  </section>

  const showStart = !state.current && (!cycle || creating)
  const emptyHistory = state.cycles.length === 0
  const baselineOptions = versions.filter(row => row.status !== 'rejected' && !row.compatibility_error)
  const chosenBaseline = baselineOptions.find(row => row.id === (baseline || state.active))
  const loadVersion = cycle && (!live || cycle.scopes.includes(state.scope)) &&
    registered(live ? cycle.baseline_id : state.active)
  const loaded = state.runtime.loaded_model
  const trainingUrl = cycle?.preparation && '/trainer?' + new URLSearchParams({
    view: 'new', parent: cycle.baseline_id, snapshot: cycle.preparation.snapshot_id, scope: state.scope, cycle: cycle.id,
  })
  const dataRows = cycle?.scopes.map(scope => state.datasets.find(row => row.scope === scope)) ?? []
  const eligible = (feedback ?? []).filter(row => cycle?.scopes.includes(row.scope))
    .reduce((sum, row) => sum + (row.feedback?.eligible ?? 0), 0)
  const targetReached = feedback !== null && eligible >= (cycle?.target ?? Infinity)
  const pickedSplits = dataRows.map(row => row?.partitions.find(part =>
    part.id === (partitions[row.scope] || (row.partitions.length === 1 ? row.partitions[0].id : ''))))
  const hasSplits = pickedSplits.every(Boolean)
  const canPrepare = canWrite && activeMatches && targetReached && hasSplits
    && (replayMode !== 'sample' || Number.isInteger(Number(replay)) && Number(replay) >= 1 && Number(replay) <= 2998)
  const rollback = cycle?.decision?.decision === 'adopt' && !cycle.rollback && !state.current &&
    cycle.id === state.cycles[state.cycles.length - 1]?.id && state.active === cycle.decision.candidate_id
  const readyToAdopt = !!chosen?.comparisons.length && chosen.comparisons.every(test => test.pair?.eligible)
  const status = cycle?.rollback ? 'Rolled back' : cycle?.decision ? ({
    adopt: 'Adopted', retain: 'Candidate retained', reject: 'Candidate rejected', end: 'Ended',
  })[cycle.decision.decision] : chosen ? 'Candidate registered' : cycle?.preparation ? 'Dataset prepared' : 'Collecting feedback'
  const trainingAttempts = state.attempts.filter(row => row.kind !== 'evaluation')
  const running = trainingAttempts.find(row => inProgress.includes(row.state))
  const finished = trainingAttempts.find(row => row.run_id === (chosen && registered(chosen.id)?.run_id) && row.run_id)
    ?? trainingAttempts.find(row => row.state === 'SUCCEEDED' && row.run_id)
  const training = running ?? finished ?? trainingAttempts[0]
  const canTrain = trainingUrl && live && activeMatches && !running
  const passingSets = chosen?.comparisons.filter(test => test.pair?.eligible).length ?? 0
  const attemptLink = (row: LoopOverview['attempts'][number], className: string) => row.run_id
    ? <Link className={className} to={'/trainer?' + new URLSearchParams({
      view: row.state === 'SUCCEEDED' ? 'results' : 'runs', run: row.run_id, cycle: cycle!.id,
    })}>{row.state === 'SUCCEEDED' ? 'Open results in Trainer' : 'Open run in Trainer'}</Link>
    : row.submission_id && row.kind === 'training'
      ? <Link className={className} to={'/trainer?' + new URLSearchParams({
        view: 'new', submission: row.submission_id, cycle: cycle!.id,
      })}>Open preparation in Trainer</Link>
      : null
  const openAnnotator = loadVersion && <Link to="/annotate" state={{annotationModel: state.scope + ':' + loadVersion.id}}
    className={live && activeMatches && !cycle.preparation && !targetReached ? 'btn-primary' : 'btn-secondary'}>
    Open Annotator with {live ? 'baseline' : 'selected model'}
  </Link>
  const candidatePicker = chosen && state.candidates.length > 1 && <label className="block max-w-xl text-sm">Candidate
    <select className="input mt-1 w-full" value={chosen.id} onChange={event => {
      setCandidate(event.target.value); setAcknowledged(false); setReason('')
    }}>
      {state.candidates.map(row => <option key={row.id} value={row.id}>{name(registered(row.id))} · {row.status}</option>)}
    </select>
  </label>
  const trainingPanel = cycle?.preparation &&
    <section className={chosen ? "panel p-4" : stagePanel} aria-labelledby="loop-training">
      <div className={statusRow}>
        <div className="min-w-0 break-words">
          <h2 id="loop-training" className={chosen ? "font-semibold text-gray-100" : sectionHeading}>{chosen ? 'Training' : 'Train the candidate'}</h2>
          <p className="mt-1 text-sm text-gray-300">{training
            ? finished === training && !chosen ? 'Run complete · checkpoint ready to register' : training.state === 'SUCCEEDED' ? 'Run complete' : readable(training.state)
            : canTrain ? 'Dataset prepared · ready to open in Trainer' : 'No training run recorded'}
            {!!training?.progress?.total && ` · ${training.progress.completed} / ${training.progress.total} epochs`}
          </p>
          {training?.error && <p className="text-sm text-amber-200">{readable(training.error)}</p>}
        </div>
        {training ? attemptLink(training, live && !chosen ? 'btn-primary' : 'btn-secondary')
          : canTrain && <Link className="btn-primary" to={trainingUrl}>Open adaptation in Trainer</Link>}
      </div>
      <details className="mb-2 text-sm">
        <summary className="cursor-pointer py-1 text-gray-400">Dataset and run details</summary>
        <div className="space-y-2 pb-2 pt-1 text-gray-300">
          <p>{cycle.preparation.eligible_images} eligible training images · {state.composition?.replay.count ?? 0} replay images</p>
          {state.composition && <ul>
            {state.composition.contributions.map(row => <li key={[row.scope,row.kind,row.role].join(':')}>
              {datasetName(row.scope)} · {row.source_members} {row.kind} {row.role} source members
            </li>)}
            {state.composition.replay.excluded?.map((row, index) => <li key={index}>Replay excluded · {row.reason}</li>)}
          </ul>}
          {state.attempts.filter(row => row !== training).map(row =>
            <div key={row.submission_id || row.run_id} className="flex flex-wrap items-center justify-between gap-2">
              <span className="min-w-0 break-words">{row.name || (row.kind === 'evaluation' ? 'Held-out evaluation' : 'Adaptation training')}
                {' · '}{readable(row.state)}{row.error && <span className="text-amber-200"> · {readable(row.error)}</span>}
              </span>
              {attemptLink(row, 'text-blue-300 underline')}
            </div>)}
          {training && canTrain && <Link className="text-blue-300 underline" to={trainingUrl}>Open adaptation in Trainer</Link>}
        </div>
      </details>
    </section>
  const evaluationPanel = cycle && chosen &&
    <section className={stagePanel} aria-labelledby="loop-evaluation">
      <div className={statusRow}>
        <div>
          <h2 id="loop-evaluation" className={sectionHeading}>{readyToAdopt ? 'Held-out evaluation' : 'Evaluate the candidate'}</h2>
          {!readyToAdopt && <p className="mt-1 text-sm text-gray-300">
            {chosen.comparisons.length ? `${passingSets} / ${chosen.comparisons.length} held-out sets passed` : 'No held-out sets available'}
          </p>}
        </div>
        <Link className="btn-secondary" to={modelLink(chosen.id, cycle.id)}>Open candidate in Model Lake</Link>
      </div>
      {!readyToAdopt && candidatePicker}
      {chosen.comparisons.map((test, index) => {
        const original = registered(cycle.baseline_id)
        const challenger = registered(chosen.id)
        const baselineEvaluation = live && original && <Link className="btn-secondary"
          {...evaluate(original, test.snapshot_id, test.settings)}>Evaluate baseline</Link>
        const candidateEvaluation = live && challenger && test.baseline_count > 0 && <Link className="btn-secondary"
          {...evaluate(challenger, test.snapshot_id, test.settings)}>Evaluate candidate</Link>
        return <div key={test.snapshot_id} className="border-t border-gray-700/70 py-2 text-sm">
          <div className={statusRow}>
            <div className="min-w-0 break-words">
              <h3 className="font-medium">{datasetName(test.scope)} · held-out set {index + 1}
                {test.images != null ? ` · ${test.images} images` : ''}</h3>
              <p className={test.pair && !test.pair.eligible ? 'text-amber-200' : 'text-gray-400'}>
                {test.pair ? test.pair.eligible ? 'Policy passed' : readable(test.pair.comparison.classification) + ' · adoption requirements unmet'
                  : !test.baseline_count ? 'Baseline evaluation needed'
                  : !test.candidate_count ? 'Candidate evaluation needed' : 'Matched comparison needed'}
              </p>
            </div>
            {!test.pair?.eligible && (test.baseline_count ? candidateEvaluation : baselineEvaluation)}
          </div>
          {(test.pair || (live && test.baseline_count > 0)) && <details open={readyToAdopt || undefined}>
            <summary className="cursor-pointer py-1 text-gray-400">{test.pair ? 'Comparison evidence' : 'Evaluation options'}</summary>
            <div className="space-y-2 py-2">
              {test.pair && <>
                <div className="overflow-x-auto rounded-md border border-gray-700">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-gray-900/50 text-xs text-gray-300">
                      <tr>
                        <th scope="col" className="px-2 py-2">Metric</th>
                        <th scope="col" className="px-2 py-2 text-right">Baseline</th>
                        <th scope="col" className="px-2 py-2 text-right">Candidate</th>
                        <th scope="col" className="px-2 py-2">Outcome</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-700 border-t border-gray-700">
                      {test.pair.rules.map(row => <tr key={row.rule.metric}>
                        <th scope="row" className="px-2 py-2 font-medium"
                          title={/\.map50(?:_95)?$/.test(row.rule.metric) ? AP_DEFINITION : undefined}>
                          {comparisonMetricLabel(row.rule.metric, state.metric_labels?.[row.rule.metric])}
                        </th>
                        <td className="px-2 py-2 text-right tabular-nums">{row.baseline?.toFixed(4) ?? 'unavailable'}</td>
                        <td className="px-2 py-2 text-right tabular-nums">{row.candidate?.toFixed(4) ?? 'unavailable'}</td>
                        <td className="px-2 py-2">{readable(row.outcome)}</td>
                      </tr>)}
                    </tbody>
                  </table>
                </div>
                {!!test.pair.comparison.differences.length && <p className="text-sm text-gray-400">{test.pair.comparison.differences.map(readable).join(', ')}</p>}
              </>}
              {(baselineEvaluation || (test.pair?.eligible && candidateEvaluation)) && <div className="flex flex-wrap gap-2">
                {baselineEvaluation}
                {test.pair?.eligible && candidateEvaluation}
              </div>}
            </div>
          </details>}
        </div>
      })}
    </section>
  return <>
    {error && <p role="alert" className="panel border-amber-700 p-3 text-amber-200">{error}</p>}
    {collections.length > 0 && <section className="panel space-y-3 p-5">
      <h2 className="text-lg font-semibold">Collecting in this dataset</h2>
      {collections.map(row => <div key={row.cycle_id} className="flex flex-wrap items-center gap-3 text-sm">
        <div className="mr-auto break-words">
          <p>{row.name} · {row.baseline_name}</p>
          {row.feedback && <p className="text-gray-400">
            {row.feedback.eligible} eligible · {row.feedback.unresolved} unresolved · {row.feedback.excluded} excluded
          </p>}
        </div>
        <Link className="btn-secondary" to="/annotate" state={{annotationModel: row.scope + ':' + row.baseline_id}}>Load cycle baseline</Link>
        <Link className="btn-secondary" to="/setup" state={{datasetPath: row.path, humanLoopCycle: row.cycle_id}}>Return to cycle dataset</Link>
      </div>)}
    </section>}
    <div className={`grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_19rem] ${emptyHistory ? 'lg:items-stretch' : ''}`}>
      <div className="min-w-0">
        {showStart && <section className={`panel ${stagePanel} ${emptyHistory ? 'lg:h-full' : ''}`} aria-labelledby="loop-start">
          <header><h2 id="loop-start" className={sectionHeading}>Start a learning cycle</h2></header>
          {!versions.length ? <p className="text-sm text-gray-300">Register a trained checkpoint in <Link className="text-blue-300 underline" to="/trainer">Model Lake</Link> to use it as a baseline.</p> : <>
            {!state.policy && <p className="rounded-md border border-amber-700/60 bg-amber-950/30 px-3 py-2 text-sm text-amber-200">
              Save a <Link className="underline" to="/trainer?view=lifecycle">comparison policy</Link> before starting.
            </p>}
            <form className="space-y-4" onSubmit={event => {
              event.preventDefault()
              if (chosenBaseline) void submit('start', {baseline_id: chosenBaseline.id, scopes: datasets, target: Number(target)})
            }}>
              <div className="grid gap-4 text-sm sm:grid-cols-[minmax(0,1fr)_11rem]">
                <label className="min-w-0 font-medium">Baseline
                  <select aria-label="Baseline" className="input mt-1 w-full" value={baseline || state.active || ''} onChange={event => setBaseline(event.target.value)}>
                    <option value="">Choose a registered checkpoint</option>
                    {baselineOptions.map(row => <option key={row.id} value={row.id}>{name(row)} · {readable(row.task)}</option>)}
                  </select>
                </label>
                <label className="font-medium">Eligible image target
                  <input type="number" required min={1} max={2998} className="input mt-1 w-full" value={target} onChange={event => setTarget(event.target.value)}/>
                </label>
              </div>
              <fieldset className="min-w-0 rounded-md border border-gray-700 px-3 text-sm">
                <legend className="px-1 font-medium">Annotation datasets</legend>
                <div className="divide-y divide-gray-700">
                  {state.datasets.map(row => <label key={row.scope} className="flex items-start gap-2 py-2">
                    <input type="checkbox" className="mt-0.5" checked={datasets?.includes(row.scope) ?? false} disabled={row.unavailable}
                      onChange={event => setDatasets(old => event.target.checked ? [...(old ?? []), row.scope] : (old ?? []).filter(scope => scope !== row.scope))}/>
                    <span className="min-w-0 break-words">{row.name}{row.scope === state.scope && <span className="text-gray-400"> (open dataset)</span>}</span>
                  </label>)}
                </div>
              </fieldset>
              <div className={actionRow}>
                {cycle && <button type="button" className="btn-secondary" onClick={() => setCreating(false)}>Back to cycle</button>}
                <button type="submit" className="btn-primary" disabled={!canWrite || !state.policy || !chosenBaseline || !datasets?.length}>Start cycle and select baseline</button>
              </div>
            </form>
          </>}
        </section>}
        {cycle && !showStart && <article className="panel" aria-labelledby="loop-cycle">
          <header className="rounded-t-lg border-b border-gray-700 bg-gray-900/45 px-4 py-4 sm:px-6 sm:py-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0">
                <h2 id="loop-cycle" className="text-2xl font-semibold tracking-tight text-gray-100">Cycle {state.cycles.indexOf(cycle) + 1}</h2>
                <p className="mt-1 break-words text-sm text-gray-400">{cycle.scopes.map(datasetName).join(' · ')}</p>
              </div>
              <div className="flex items-center gap-2">
                <span className={`rounded-full border px-2.5 py-1 text-xs font-medium ${live ? 'border-blue-500/50 bg-blue-950/50 text-blue-200' : 'border-gray-600 text-gray-200'}`}>{status}</span>
                <TrainerRefreshButton label="Refresh cycle" disabled={busy} onRefresh={() => void refresh(!cycle.preparation)}/>
              </div>
            </div>
          </header>
          {live && !activeMatches && <p role="status" className="border-b border-amber-800/60 bg-amber-950/30 px-4 py-3 text-sm text-amber-200 sm:px-6">
            The operational selection changed. Restore the cycle baseline in Model Lake or end this cycle.
          </p>}
          {!cycle.preparation && !cycle.decision && <>
            <section className={stagePanel} aria-labelledby="loop-feedback">
              <header className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 id="loop-feedback" className={sectionHeading}>Collect feedback in Annotator</h2>
                  <p className="mt-1 text-sm text-gray-300">Run <strong>Detect</strong> with the cycle baseline, review or edit the predictions, then <strong>Save</strong>.</p>
                </div>
                {openAnnotator}
              </header>
              <div className="rounded-lg border border-gray-700 bg-gray-900/50 p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 id="loop-progress-label" className="font-medium text-gray-100">Eligible feedback images</h3>
                  <span className="text-xl font-semibold tabular-nums text-blue-200">
                    {feedback ? eligible : 'Checking'} <span className="text-base text-gray-400">/ {cycle.target}</span>
                  </span>
                </div>
                <progress aria-labelledby="loop-progress-label" className="mt-2 block h-1.5 w-full overflow-hidden rounded-full bg-gray-700 [&::-webkit-progress-bar]:bg-gray-700 [&::-webkit-progress-value]:bg-blue-500 [&::-moz-progress-bar]:bg-blue-500"
                  max={cycle.target} value={feedback ? Math.min(eligible, cycle.target) : undefined}/>
                <p className="mt-2 text-sm text-gray-300">{
                  targetReached ? 'Feedback target reached. Review the training split below.'
                    : feedback ? `${cycle.target - eligible} more eligible images needed.` : 'Checking which saved feedback can count toward this cycle.'
                }</p>
                <details className="mt-3 text-sm text-gray-300">
                  <summary className="cursor-pointer py-1 text-blue-200">What counts as feedback?</summary>
                  <p className="mt-2 max-w-2xl">Human Loop records feedback automatically when you save reviewed predictions from the cycle baseline. Images with unresolved feedback, preview predictions, or a held-out test assignment are excluded from the target.</p>
                  <ul className="mt-3 space-y-3">
                    {cycle.scopes.map(scope => {
                      const counts = feedback?.find(row => row.scope === scope)?.feedback
                      return <li key={scope} className="break-words">
                        <span className="font-medium">{datasetName(scope)}</span>
                        <p>{counts
                          ? `${counts.eligible} eligible · ${counts.unresolved} unresolved · ${counts.excluded} excluded · ${counts.unavailable} unavailable`
                          : 'No feedback summary available'}{scope !== state.scope && counts ? ' · reviewed split coverage' : ''}</p>
                        {counts && Object.keys(counts.outcomes).length > 0 && <p className="text-gray-400">
                          {Object.entries(counts.outcomes).map(([outcome, count]) => `${count} ${readable(outcome)}`).join(' · ')}
                        </p>}
                      </li>
                    })}
                  </ul>
                </details>
              </div>
              {dataRows.map(data => data && data.scope !== state.scope && <p key={data.scope} className="break-words text-sm text-gray-300">
                <Link className="text-blue-300 underline" to="/setup"
                  state={{datasetPath: data.path, annotationModel: state.scope + ':' + cycle.baseline_id}}>Open {data.name} in Setup</Link>
                {' to annotate or prepare its reviewed split.'}
              </p>)}
            </section>
            <section className={`${stagePanel} border-t border-gray-700`} aria-labelledby="loop-prepare">
              <header className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 max-w-2xl">
                  <h2 id="loop-prepare" className={sectionHeading}>{targetReached && hasSplits ? 'Confirm training data' : 'Prepare the training data'}</h2>
                  <p className="mt-1 text-sm text-gray-300">{targetReached && hasSplits
                    ? 'Review the selected splits before freezing the adaptation dataset.'
                    : <>Approve the saved annotations in <strong>Saved App Output</strong> in Trainer. Then choose <strong>Freeze and use split</strong> in the partition planner.</>}</p>
                </div>
                <Link to={'/trainer?view=new&return=datasets&cycle=' + cycle.id}
                  className={targetReached && !hasSplits ? 'btn-primary' : targetReached ? 'text-sm text-blue-300 underline' : 'btn-secondary'}>Open Trainer data review</Link>
              </header>
              {!targetReached && <dl className="flex flex-wrap gap-x-8 gap-y-2 text-sm">
                <div><dt className="text-gray-400">Feedback target</dt>
                  <dd>{feedback ? `${eligible} of ${cycle.target} eligible images` : 'Checking feedback'}</dd></div>
                <div><dt className="text-gray-400">Reviewed splits</dt>
                  <dd>{hasSplits ? 'Selected for every dataset' : 'Still needed'}</dd></div>
              </dl>}
              {(targetReached || cycle.intent) && <>
                <ul className="divide-y divide-gray-700 rounded-lg border border-gray-700 bg-gray-900/35 px-4" aria-label="Reviewed splits">
                  {cycle.scopes.map((scope, index) => {
                    const data = dataRows[index]
                    const split = pickedSplits[index]
                    return <li key={scope} className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 py-3 text-sm">
                      <div className="min-w-0">
                        <h3 className="break-words font-medium text-gray-100">{datasetName(scope)}</h3>
                        {!data?.partitions.length ? <p className="mt-1 break-words text-gray-300">{datasetName(scope)} needs a reviewed split.</p>
                          : data.partitions.length === 1 ? <p className="mt-1 text-gray-400">Reviewed split selected</p>
                          : <select aria-label={`Reviewed split for ${data.name}`} className="input mt-1 w-full" value={split?.id ?? ''}
                            onChange={event => setPartitions(old => ({...old, [scope]: event.target.value}))}>
                            <option value="">Choose a reviewed split</option>
                            {data.partitions.map((part, partIndex) => <option key={part.id} value={part.id}>
                              Split {partIndex + 1} · {part.counts.train} train / {part.counts.validation} validation / {part.counts.test} test
                            </option>)}
                          </select>}
                      </div>
                      {split && <dl className="grid grid-cols-3 gap-x-5 text-right tabular-nums" aria-label="Split image counts">
                        <div><dt className="text-xs text-gray-400">Train</dt><dd className="font-semibold">{split.counts.train}</dd></div>
                        <div><dt className="text-xs text-gray-400">Validation</dt><dd className="font-semibold">{split.counts.validation}</dd></div>
                        <div><dt className="text-xs text-gray-400">Test</dt><dd className="font-semibold">{split.counts.test}</dd></div>
                      </dl>}
                    </li>
                  })}
                </ul>
                {(hasSplits || cycle.intent) && <details open={!!cycle.intent || undefined} className="text-sm">
                  <summary className="cursor-pointer py-1">
                    <span className="font-medium">Replay settings</span>
                    <span className="text-gray-400"> · {replayMode === 'all' ? 'All eligible baseline images'
                      : replayMode === 'none' ? 'No replay' : 'Sample baseline images'}</span>
                  </summary>
                  <p className="my-2 text-gray-400">Replay adds eligible images from the baseline’s training data.</p>
                  <div className="flex flex-wrap items-end gap-3">
                    <label className="block min-w-0">Replay strategy
                      <select className="input mt-1 w-full" value={replayMode} onChange={event => setReplayMode(event.target.value)}>
                        <option value="all">All eligible parent images</option>
                        <option value="sample">Sample parent images</option>
                        <option value="none">No replay</option>
                      </select>
                    </label>
                    {replayMode === 'sample' && <label className="block max-w-36">Replay images
                      <input type="number" min={1} max={2998} className="input mt-1 w-full" value={replay} onChange={event => setReplay(event.target.value)}/>
                    </label>}
                  </div>
                </details>}
              </>}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-gray-700 pt-3">
                <p className="text-sm text-gray-300">{targetReached && hasSplits
                  ? 'Preparing freezes the dataset. Training starts from Trainer.'
                  : 'Preparation requires the feedback target and a reviewed split for each dataset.'}</p>
                <button className="btn-primary" disabled={!canPrepare} onClick={() => void submit('prepare', {
                  cycle_id: cycle.id, replay_count: replayMode === 'all' ? null : replayMode === 'none' ? 0 : Number(replay),
                  sources: cycle.scopes.map((scope, index) => ({
                    scope, partition_id: pickedSplits[index]!.id,
                  })),
                })}>{busy ? 'Working…' : cycle.intent ? 'Retry preparation' : 'Prepare adaptation'}</button>
              </div>
            </section>
          </>}
          {!chosen && trainingPanel}
          {chosen && !readyToAdopt && evaluationPanel}
          {chosen && readyToAdopt && <details className="border-b border-gray-700 bg-emerald-950/20">
            <summary className="cursor-pointer px-4 py-3 text-sm font-medium text-emerald-200 sm:px-6">
              <span>Comparison policy passed</span> <span className="text-gray-300">· Review evidence</span>
            </summary>
            {evaluationPanel}
          </details>}
          <details key={cycle.id} open={!!(readyToAdopt || cycle.decision) || undefined} className="border-t border-gray-700">
            <summary className={`cursor-pointer px-4 py-4 font-semibold text-gray-100 sm:px-6 ${readyToAdopt || cycle.decision ? 'text-xl' : 'text-sm'}`}>{rollback ? 'Restore baseline' : 'Cycle decision'}</summary>
            <div className="space-y-4 px-4 pb-4 sm:px-6 sm:pb-6">
              {readyToAdopt && candidatePicker}
              {cycle.decision && <dl className="space-y-3 break-words text-sm">
                <div><dt className="font-medium">Decision reason</dt><dd className="text-gray-300">{cycle.decision.reason}</dd></div>
                {cycle.rollback && <div><dt className="font-medium">Rollback reason</dt><dd className="text-gray-300">{cycle.rollback.reason}</dd></div>}
              </dl>}
              {live && !chosen && <p className="text-sm text-gray-300">You can end this cycle before a candidate is registered.</p>}
              {live && chosen && <p className="break-words text-sm text-gray-300">
                Candidate <Link className="font-medium text-blue-300 underline" to={modelLink(chosen.id, cycle.id)}>{name(registered(chosen.id))}</Link>
              </p>}
              {live && chosen && !readyToAdopt && <p className="text-sm text-amber-200">Adoption requires eligible, matched comparisons on every held-out set.</p>}
              {(live || rollback) && <>
                {live && chosen && <label className="flex items-start gap-3 rounded-lg border border-gray-700 bg-gray-900/45 p-3 text-sm">
                  <input type="checkbox" className="mt-0.5" checked={acknowledged} onChange={event => setAcknowledged(event.target.checked)}/>
                  I authorize operational adoption based on these held-out comparisons. Retention outside the evaluated populations remains unknown.
                </label>}
                <label className="block max-w-xl text-sm">{rollback ? 'Reason for rollback' : 'Decision reason'}
                  <input className="input mt-1 w-full" maxLength={500} value={reason} onChange={event => setReason(event.target.value)}/>
                </label>
                <div className={actionRow}>
                  {rollback ? <button className="btn-primary" disabled={!canWrite || !reason.trim()} onClick={() => decide('rollback')}>Roll back to baseline</button> : <>
                    <button className="btn-secondary" disabled={!canWrite || !reason.trim()} onClick={() => decide('end')}>End cycle</button>
                    {chosen?.status === 'candidate' && <>
                      <button className="btn-secondary text-amber-200" disabled={!canWrite || !reason.trim() || !activeMatches} onClick={() => decide('reject')}>Reject candidate</button>
                      <button className="btn-secondary" disabled={!canWrite || !reason.trim() || !activeMatches} onClick={() => decide('retain')}>Retain candidate</button>
                      <button className="btn-primary" disabled={!canWrite || !reason.trim() || !activeMatches || !readyToAdopt || !acknowledged} onClick={() => decide('adopt')}>Adopt candidate</button>
                    </>}
                  </>}
                </div>
              </>}
            </div>
          </details>
        </article>}
      </div>
      <aside className="flex min-w-0 flex-col gap-4" aria-label="Cycle context and history">
        {cycle && !showStart && <section className="panel space-y-4 p-4" aria-labelledby="loop-models">
          <h2 id="loop-models" className="font-semibold text-gray-100">Models in use</h2>
          <dl className="divide-y divide-gray-700 break-words text-sm">
            <div className="pb-2"><dt className="text-xs text-gray-400">Cycle baseline</dt><dd className="mt-1"><Link className="text-blue-300 underline" to={modelLink(cycle.baseline_id, cycle.id)}>{name(registered(cycle.baseline_id))}</Link></dd></div>
            <div className="py-2"><dt className="text-xs text-gray-400">Operational selection</dt><dd className="mt-1">{name(registered(state.active))}</dd></div>
            <div className="pt-2"><dt className="text-xs text-gray-400">Loaded in Annotator</dt><dd className={`mt-1 ${state.runtime.preview ? 'text-amber-200' : ''}`}>{loaded?.display_name || name(registered(state.runtime.version_id))}{state.runtime.preview ? ' (preview)' : ''}{state.runtime.loading ? ' · loading' : ''}</dd></div>
          </dl>
          {(!live || cycle.preparation) && openAnnotator}
        </section>}
        {cycle && !showStart && cycle.preparation && (chosen ? trainingPanel :
          <section className="panel space-y-1 p-4" aria-labelledby="loop-evaluation-waiting">
            <h2 id="loop-evaluation-waiting" className="font-semibold text-gray-100">Evaluation</h2>
            <p className="text-sm text-gray-400">Waiting for a registered candidate</p>
          </section>)}
        <section className="panel flex-1 space-y-3 p-4" aria-labelledby="loop-history">
          <header className="flex items-center justify-between gap-2">
            <h2 id="loop-history" className="font-semibold text-gray-100">Cycle history</h2>
            {showStart && <TrainerRefreshButton label="Refresh cycle history" disabled={busy} onRefresh={() => void refresh()}/>}
          </header>
          {state.cycles.length ? <ol className="space-y-2">
            {[...state.cycles].reverse().map((row, index) => <li key={row.id}>
              <Link to={cycleLink(row.id)} onClick={() => setCreating(false)} aria-current={row.id === cycle?.id && !showStart ? 'page' : undefined}
                className={`block rounded-md border px-3 py-2 text-sm focus-visible:ring-2 focus-visible:ring-blue-400 ${row.id === cycle?.id && !showStart ? 'border-blue-500 bg-blue-950/40' : 'border-gray-700 hover:bg-gray-700'}`}>
                <span className="font-medium">Cycle {state.cycles.length - index}</span>
                <span className="block break-words text-gray-300">{name(registered(row.baseline_id))}
                  {row.decision?.candidate_id ? ' → ' + name(registered(row.decision.candidate_id)) : ''}</span>
                <time className="text-xs text-gray-400" dateTime={row.started_at}>{new Date(row.started_at).toLocaleString()}</time>
              </Link>
            </li>)}
          </ol> : <p className="text-sm text-gray-400">No learning cycles yet.</p>}
          {!state.current && versions.length > 0 && !showStart &&
            <button className="btn-primary" onClick={() => setCreating(true)}>Start another cycle</button>}
        </section>
      </aside>
    </div>
  </>
}
