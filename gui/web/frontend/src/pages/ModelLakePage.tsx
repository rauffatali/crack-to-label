import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import axios from 'axios'
import { api, modelLakeError, type LakeDetails, type LakeInventory, type LakeRule,
  type LakeVersion, type LakeMetric, type TrainerCapabilities, type TrainerSubmission } from '../api/client'
import { useStore } from '../store'

const field = 'input w-full rounded border border-gray-600 bg-gray-900 p-2 text-sm'
const panel = 'space-y-3 rounded border border-gray-700 bg-gray-800 p-4'
const hex64 = /^[0-9a-f]{64}$/
const runId = /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/
const newRule: LakeRule = { metric: 'box.map50_95', direction: 'maximize', minimum: 0, required: true }
const bytes = (value: number) => value.toLocaleString()
const short = (value: string | null) => value?.slice(0, 12) ?? 'None'
const format = (value: string) => value.replace(/_/g, ' ')

type Operation = (path: string, values: object) => Promise<void>

function PolicyEditor({ rules, metrics, disabled, submit }: {
  rules: LakeRule[]; metrics: LakeMetric[]; disabled: boolean; submit: Operation;
}) {
  const choices = metrics.filter(metric => metric.policy_eligible)
  const [draft, setDraft] = useState(rules.length ? rules : [newRule])
  function update(index: number, patch: Partial<LakeRule>) {
    setDraft(current => current.map((rule, row) => row === index ? { ...rule, ...patch } : rule))
  }
  return <form className={panel} onSubmit={event => {
    event.preventDefault()
    if (window.confirm('Save these promotion rules? Existing assessments will expire.')) void submit('/policy', { rules: draft })
  }}>
    <h2 className="font-semibold">Promotion policy</h2>
    <p className="text-sm text-gray-300">A minimum below zero permits a measured decrease. Required metrics must be available in both evaluations.</p>
    {draft.map((rule, index) => <fieldset key={index} className="grid gap-2 rounded border border-gray-700 p-3 sm:grid-cols-3">
      <legend className="text-sm">Rule {index + 1}</legend>
      <label>Metric <select aria-label="Metric" className={field} value={rule.metric} required
        onChange={event => {
          const selected = choices.find(metric => metric.id === event.target.value)
          if (selected) update(index, { metric: selected.id, direction: selected.direction ?? 'maximize' })
        }}>
        <option value="" disabled>Choose a metric</option>
        {rule.metric && !choices.some(metric => metric.id === rule.metric) &&
          <option value={rule.metric}>{rule.metric} · unavailable for selected model</option>}
        {choices.map(metric => <option key={metric.id} value={metric.id}>
          {metric.label}{metric.availability === 'unavailable' ? ' · currently unavailable' : ''}
        </option>)}
      </select></label>
      <label>Direction <select className={field} value={rule.direction}
        onChange={event => update(index, { direction: event.target.value as LakeRule['direction'] })}>
        <option value="maximize">Maximize</option><option value="minimize">Minimize</option>
      </select></label>
      <label>Minimum improvement <input className={field} type="number" step="any" min={-1} max={1} required
        value={Number.isNaN(rule.minimum) ? '' : rule.minimum}
        onChange={event => update(index, { minimum: event.target.valueAsNumber })} /></label>
      <label><input type="checkbox" checked={rule.required}
        onChange={event => update(index, { required: event.target.checked })} /> Required</label>
      <button type="button" className="btn-secondary" disabled={draft.length === 1}
        onClick={() => setDraft(current => current.filter((_, row) => row !== index))}>Remove rule</button>
    </fieldset>)}
    <div className="flex flex-wrap gap-2">
      <button type="button" className="btn-secondary" disabled={draft.length >= 32}
        onClick={() => setDraft(current => [...current, { ...newRule, metric: '' }])}>Add rule</button>
      <button className="btn-primary" disabled={disabled || !draft.some(rule => rule.required)
        || draft.some(rule => !choices.some(metric => metric.id === rule.metric))
        || new Set(draft.map(rule => rule.metric)).size !== draft.length}>Save policy</button>
    </div>
  </form>
}

function EvaluateVersion({ capability, detail, comparison, attach, disabled }: { capability: TrainerCapabilities;
  detail: LakeDetails; comparison: LakeInventory['comparison']; attach: (id: string) => Promise<void>; disabled: boolean }) {
  const profile = detail.source.execution_profile
  const devices = capability.profiles[profile] ?? []
  const [device, setDevice] = useState(devices[0] ?? '')
  const [population, setPopulation] = useState<'training_validation' | 'independent_test'>('training_validation')
  const [snapshot, setSnapshot] = useState('')
  const [useBaseline, setUseBaseline] = useState(false)
  const historyKey = `ctl:model-lake:evaluation:${capability.project_scope}:${detail.id}`
  const [submissionId, setSubmissionId] = useState(() => sessionStorage.getItem(historyKey) ?? '')
  const [recovering, setRecovering] = useState(Boolean(submissionId))
  const [receipt, setReceipt] = useState<Pick<TrainerSubmission, 'submission_id' | 'status' | 'run_id' | 'error'> | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const validationMembers = detail.source.plan.split_plan.validation_member_ids
  const baselineMembers = new Set(comparison?.member_ids ?? [])
  const matchingValidationIds = baselineMembers.size > 0 && validationMembers.length === baselineMembers.size
    && validationMembers.every(member => baselineMembers.has(member))
  const canReuse = comparison?.dataset === 'independent_test'
    ? Boolean(comparison.selection?.snapshot_id)
    : matchingValidationIds && comparison?.source_run_id === detail.source.run_id
  const reuse = useBaseline && canReuse
  const dataset = reuse && comparison ? comparison.dataset : population
  const snapshotId = reuse && comparison ? comparison.selection?.snapshot_id ?? '' : snapshot
  const running = receipt && ['preparing', 'running', 'cancel_requested'].includes(receipt.status)
  const attached = !!receipt?.run_id && Object.values(detail.evaluations).some(entry => entry.result.run_id === receipt.run_id)

  useEffect(() => {
    if (!submissionId) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    let credentials = capability
    async function refresh() {
      try {
        let value
        try {
          value = await api.getTrainerSubmission(credentials, submissionId)
        } catch (failure) {
          if (!axios.isAxiosError(failure) || failure.response?.status !== 403) throw failure
          credentials = await api.getTrainerCapabilities()
          if (controller.signal.aborted || credentials.project_scope !== capability.project_scope) return
          value = await api.getTrainerSubmission(credentials, submissionId)
        }
        if (controller.signal.aborted) return
        if (value.scope_id !== capability.project_scope || value.kind !== 'evaluation' ||
            value.model_version_id !== detail.id) {
          setRecovering(false)
          setError('This receipt cannot be verified for the selected model version.')
          return
        }
        setReceipt(value)
        setRecovering(false)
        if (value.run_id) sessionStorage.setItem(historyKey + ':run', value.run_id)
        if (['finished', 'failed', 'cancelled', 'requires_intervention', 'interrupted',
              'preparation_unverified', 'run_associated'].includes(value.status)) return
      } catch {
        if (controller.signal.aborted) return
        const savedRun = sessionStorage.getItem(historyKey + ':run')
        if (savedRun) {
          try {
            const run = await api.getTrainerRun(capability.project_scope, savedRun, controller.signal)
            if (controller.signal.aborted) return
            if (run.submission_id || run.evaluation_source_run_id !== detail.source.run_id) {
              setRecovering(false)
              setError('Evaluation receipt is unavailable. Check submission history.')
              return
            }
            const status = run.state === 'SUCCEEDED' ? 'finished' : run.state === 'CANCELLED' ? 'cancelled'
              : run.state === 'FAILED' || run.state === 'INTERRUPTED' ? 'failed'
              : run.state === 'CANCEL_REQUESTED' ? 'cancel_requested' : 'running'
            setRecovering(false)
            setReceipt({ submission_id: submissionId, status, run_id: savedRun, error: run.error?.code ?? null })
            if (['finished', 'failed', 'cancelled'].includes(status)) return
          } catch {
            if (!controller.signal.aborted) setError('Evaluation status is unavailable.')
          }
        } else {
          setRecovering(false)
          setError('Evaluation status is unavailable. Check Training runs for recorded evaluations.')
          return
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 750)
    }
    void refresh()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [capability, detail.id, detail.source.run_id, historyKey, submissionId])

  async function cancel() {
    if (!receipt) return
    setBusy(true)
    setError('')
    try {
      if (receipt.run_id) {
        const run = await api.getTrainerRun(capability.project_scope, receipt.run_id, new AbortController().signal)
        await api.cancelTrainerRun(capability.project_scope, run)
        setReceipt({ ...receipt, status: 'cancel_requested' })
      } else {
        setReceipt(await api.getTrainerSubmission(capability, receipt.submission_id, true))
      }
    } catch { setError('Cancellation could not be confirmed. Check the current evaluation status.') }
    finally { setBusy(false) }
  }

  return <form className="space-y-2" onSubmit={async event => {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const id = crypto.randomUUID().replace(/-/g, '')
      const submitted = await api.submitTrainerEvaluation(capability, { submission_id: id,
        source_run_id: detail.source.run_id, checkpoint_role: detail.source.role, model_version_id: detail.id,
        dataset, ...(dataset === 'independent_test' ? { snapshot_id: snapshotId } : {}), profile, device,
        ...(reuse && comparison ? { settings: comparison.settings } : {}) })
      sessionStorage.removeItem(historyKey + ':run')
      sessionStorage.setItem(historyKey, submitted.submission_id)
      setReceipt(submitted)
      setSubmissionId(submitted.submission_id)
    } catch (issue) { setError(modelLakeError(issue)) }
    finally { setBusy(false) }
  }}>
    <h3 className="font-semibold">Evaluate registered checkpoint</h3>
    {comparison && canReuse && <label className="block"><input type="checkbox" checked={reuse}
      onChange={event => setUseBaseline(event.target.checked)} /> Reuse baseline membership and settings</label>}
    {comparison?.dataset === 'training_validation' && !canReuse && <p className="text-sm text-gray-300">
      {matchingValidationIds ? 'The validation IDs match across separate training runs. Their immutable inputs still require verification.'
        : 'The original validation splits have different members.'}{' '}
      Evaluate both checkpoints on the same approved independent test snapshot for a strict comparison.
    </p>}
    <div className="grid gap-2 sm:grid-cols-2">
      <label>Evaluation dataset <select className={field} value={dataset} disabled={reuse}
        onChange={event => setPopulation(event.target.value as typeof population)}>
        <option value="training_validation">Original validation split</option>
        <option value="independent_test">Independent test snapshot</option>
      </select></label>
      <label>Evaluation device <select className={field} value={device} onChange={event => setDevice(event.target.value)}>
        {!devices.length && <option value="">Execution profile unavailable</option>}
        {devices.map(value => <option key={value} value={value}>{value === 'cpu' ? 'CPU' : value}</option>)}
      </select></label>
    </div>
    {dataset === 'independent_test' && <label>Approved snapshot ID
      <input className={field} value={snapshotId} disabled={reuse} onChange={event => setSnapshot(event.target.value.trim())} />
    </label>}
    <button className="btn-secondary" disabled={disabled || busy || recovering || !!running || !device
      || (dataset === 'independent_test' && !hex64.test(snapshotId))}>Start evaluation</button>
    {error && <p role="alert">{error}</p>}
    {recovering && <p role="status">Recovering evaluation status…</p>}
    {receipt && <p role="status">Evaluation {format(receipt.status)}{receipt.error ? ` · ${format(receipt.error)}` : ''}</p>}
    {running && receipt.status !== 'cancel_requested' && <button type="button" className="btn-secondary"
      disabled={busy} onClick={() => void cancel()}>Cancel evaluation</button>}
    {receipt?.run_id && <Link className="block underline" to={`/trainer?run=${receipt.run_id}`}>Open evaluation in Training runs</Link>}
    {receipt?.status === 'finished' && receipt.run_id && !attached && <button type="button" className="btn-secondary"
      disabled={disabled} onClick={() => void attach(receipt.run_id!)}>Attach completed evaluation</button>}
    {attached && <p role="status">Verified evaluation attached</p>}
  </form>
}

function SelectedVersion({ version, detail, state, capability, busy, perform, initialEvaluation }: {
  version: LakeVersion; detail: LakeDetails; state: LakeInventory; capability: TrainerCapabilities;
  busy: boolean; perform: Operation; initialEvaluation: string;
}) {
  const [run, setRun] = useState(initialEvaluation)
  const [selectedEvidence, setSelectedEvidence] = useState('')
  const [reason, setReason] = useState('')
  const evidenceId = selectedEvidence || Object.keys(detail.evaluations)[0] || ''
  const evidence = detail.evaluations[evidenceId]
  const baseline = state.baseline?.version_id === version.id
  const candidate = version.status === 'candidate'
  const assessment = state.assessment?.candidate === version.id && state.assessment.evaluation_id === evidenceId
    ? state.assessment : null
  const verified = detail.verification === 'verified'
  const path = `/versions/${version.id}`
  const actionable = reason.trim().length > 0 && !busy
  const attach = (id: string) => perform(path + '/evidence', { run_id: id })
  function decide(action: string, label: string, values: object = {}) {
    if (window.confirm(label)) void perform(path + '/' + action, { reason, ...values })
  }

  return <article className={panel}>
    <h2 className="text-lg font-semibold">{version.name || `${version.family}${version.scale} · ${version.role}`}</h2>
    <p>{format(version.task)} · {version.status}{baseline ? ' · scientific baseline' : ''}</p>
    {detail.description && <p>{detail.description}</p>}
    <p className={verified ? 'text-emerald-300' : 'text-amber-300'}>{verified ? 'Checkpoint bytes verified' : 'Checkpoint missing or corrupted'}</p>
    {version.compatibility_error && <p>Annotation unavailable · {format(version.compatibility_error)}</p>}
    <dl className="grid gap-2 text-sm sm:grid-cols-2">
      <div><dt>Checkpoint role and epoch</dt><dd>{version.role} · {detail.source.epoch ?? 'Unavailable'}</dd></div>
      <div><dt>Size</dt><dd>{bytes(version.bytes)} bytes</dd></div>
      <div><dt>Registered</dt><dd>{new Date(version.created_at).toLocaleString()}</dd></div>
      <div><dt>Classes</dt><dd>{detail.source.classes.join(', ')}</dd></div>
      {detail.parent && <div><dt>Registered parent</dt><dd><code className="break-all">{detail.parent}</code></dd></div>}
      <div className="break-all"><dt>Source training run</dt><dd>{version.run_id}</dd></div>
      <div className="break-all"><dt>Checkpoint SHA-256</dt><dd>{version.sha256}</dd></div>
    </dl>
    <details><summary>Immutable training provenance</summary><pre className="max-h-80 overflow-auto text-xs">{JSON.stringify(detail.source, null, 2)}</pre></details>
    <details><summary>Lifecycle history</summary>
      <ol className="space-y-1 text-sm">{detail.history.map(event => <li key={event.revision}>
        {new Date(event.at).toLocaleString()} · {format(event.action)}{event.reason ? ` · ${event.reason}` : ''}
      </li>)}</ol>
    </details>
    <div className="space-y-2 border-t border-gray-700 pt-3">
      <h3 className="font-semibold">Evaluation evidence</h3>
      <p>{version.evaluation_count} of {state.capacity.max_evaluations_per_version} evaluations attached</p>
      {evidence ? <>
        <label>Evaluation <select className={field} value={evidenceId} onChange={event => setSelectedEvidence(event.target.value)}>
          {Object.entries(detail.evaluations).map(([id, entry]) => <option key={id} value={id}>
            {format(entry.result.evaluation.dataset)} · {short(entry.result.run_id)}
          </option>)}
        </select></label>
        <Link className="block underline" to={`/trainer?run=${evidence.result.run_id}`}>Open attached evaluation in Training runs</Link>
        <details><summary>Verified observations and provenance</summary>
          <div className="max-h-64 overflow-auto"><table className="w-full text-left text-sm">
            <thead><tr><th scope="col">Metric</th><th scope="col">Observation</th></tr></thead>
            <tbody>{Object.entries(evidence.observations).map(([name, value]) => <tr key={name}>
              <th scope="row" className="font-normal">{detail.metric_catalog.metrics.find(metric => metric.id === name)?.label ?? name}</th><td>{value?.toPrecision(6) ?? 'Unavailable'}</td>
            </tr>)}</tbody>
          </table></div>
          {!!Object.keys(evidence.contributors ?? {}).length && <dl className="grid gap-1 py-2 text-sm">
            {Object.entries(evidence.contributors ?? {}).map(([name, count]) => <div key={name}>
              <dt className="inline">{detail.metric_catalog.metrics.find(metric => metric.id === name)?.label ?? name}</dt>
              <dd className="inline"> · {count}</dd>
            </div>)}
          </dl>}
          <pre className="max-h-48 overflow-auto text-xs">{JSON.stringify(evidence.result.provenance, null, 2)}</pre>
        </details>
      </> : <p>No verified evaluations attached.</p>}
      <form className="flex flex-wrap items-end gap-2" onSubmit={event => { event.preventDefault(); void attach(run) }}>
        <label className="grow">Verified evaluation run ID
          <input className={field} value={run} maxLength={32} onChange={event => setRun(event.target.value.trim())} />
        </label>
        <button className="btn-secondary" disabled={busy || !runId.test(run) || !verified || version.status === 'rejected'}>
          Attach evaluation
        </button>
      </form>
      {verified && version.status !== 'rejected' &&
        <EvaluateVersion capability={capability} detail={detail} comparison={state.comparison} attach={attach} disabled={busy} />}
    </div>
    <div className="space-y-2 border-t border-gray-700 pt-3">
      <h3 className="font-semibold">Lifecycle decisions</h3>
      <label>Decision reason<input className={field} value={reason} maxLength={500}
        onChange={event => setReason(event.target.value)} /></label>
      <div className="flex flex-wrap gap-2">
        <button className="btn-secondary" disabled={!actionable || !verified || !evidence || version.status === 'rejected'
          || (baseline && state.baseline?.evaluation_id === evidenceId)}
          onClick={() => decide('baseline', 'Change the scientific baseline?', { evaluation_id: evidenceId, replace: !!state.baseline })}>
          {state.baseline ? 'Replace baseline' : 'Establish baseline'}
        </button>
        <button className="btn-secondary" disabled={!actionable || !verified || version.status === 'active'
          || !(baseline || version.status === 'superseded')}
          onClick={() => decide('select', 'Change the persistent active selection?')}>Select for annotation</button>
        <button className="btn-secondary" disabled={busy || !verified || !candidate || baseline || !evidence || !state.baseline}
          onClick={() => void perform(path + '/assessment', { evaluation_id: evidenceId })}>Compare and assess</button>
        <button className="btn-primary" disabled={!actionable || !verified || !assessment?.eligible}
          onClick={() => decide('promote', 'Promote this candidate to active?', { assessment_id: assessment?.id })}>Promote</button>
        <button className="btn-secondary" disabled={!actionable || !candidate || baseline}
          onClick={() => decide('reject', 'Reject this candidate?')}>Reject candidate</button>
        <button className="btn-secondary" disabled={!actionable || !verified || version.status !== 'superseded' || !state.active}
          onClick={() => { if (window.confirm('Roll back to this version?')) void perform('/rollback', { reason, version_id: version.id }) }}>
          Roll back to this version
        </button>
      </div>
      {!state.baseline && <p>Establish a scientific baseline to compare models.</p>}
      {!state.policy && <p>Save a policy to assess promotion eligibility.</p>}
      {assessment && <section aria-label="Promotion assessment">
        <p>{assessment.eligible ? 'Eligible for explicit promotion' : 'Promotion unavailable'} · {format(assessment.comparability.classification)}</p>
        {!!assessment.comparability.differences.length && <p>{assessment.comparability.differences.map(format).join(', ')}</p>}
        <div className="overflow-auto"><table className="w-full text-left text-sm">
          <thead><tr>{['Metric', 'Baseline', 'Candidate', 'Improvement', 'Outcome'].map(label =>
            <th key={label} scope="col">{label}</th>)}</tr></thead>
          <tbody>{assessment.outcomes.map(row => <tr key={row.rule.metric}>
            <th scope="row">{row.rule.metric}</th><td>{row.baseline?.toPrecision(6) ?? 'Unavailable'}</td>
            <td>{row.candidate?.toPrecision(6) ?? 'Unavailable'}</td><td>{row.improvement?.toPrecision(6) ?? 'Unavailable'}</td>
            <td>{format(row.outcome)}</td>
          </tr>)}</tbody>
        </table></div>
      </section>}
    </div>
  </article>
}

export function ProjectLake() {
  const [query] = useSearchParams()
  const [capability, setCapability] = useState<TrainerCapabilities | null>(null)
  const [state, setState] = useState<LakeInventory | null>(null)
  const [detail, setDetail] = useState<LakeDetails | null>(null)
  const [selected, setSelected] = useState(query.get('version') ?? '')
  const [filter, setFilter] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [device, setDevice] = useState<'cpu' | 'cuda'>('cpu')
  const [consent, setConsent] = useState(false)
  const live = useRef(true)
  const request = useRef(0)

  useEffect(() => {
    live.current = true
    api.getTrainerCapabilities().then(value => { if (live.current) setCapability(value) })
      .catch(() => { if (live.current) setError('Project storage is unavailable.') })
    return () => { live.current = false; request.current += 1 }
  }, [])
  const refresh = useCallback(async () => {
    if (!capability) return
    const id = ++request.current
    try {
      const updated = await api.getModelLake(capability)
      if (live.current && id === request.current) setState(updated)
    } catch (issue) {
      if (live.current && id === request.current) setError(modelLakeError(issue))
    }
  }, [capability])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!state?.runtime.loading) return
    const timeout = setTimeout(() => void refresh(), 700)
    return () => clearTimeout(timeout)
  }, [state, refresh])
  const selectedVersion = state?.versions.find(version => version.id === selected)
    ?? state?.versions.find(version => version.id === state?.active) ?? state?.versions[0]
  useEffect(() => {
    if (!selectedVersion || !capability) return
    const controller = new AbortController()
    api.getModelLakeDetails(capability, selectedVersion.id, controller.signal).then(result => {
      if (!controller.signal.aborted) setDetail(result)
    }).catch(issue => { if (!controller.signal.aborted) setError(modelLakeError(issue)) })
    return () => controller.abort()
  }, [capability, selectedVersion?.id, state?.revision])

  const perform: Operation = async (path, values) => {
    if (!state || !capability || busy) return
    setBusy(true)
    setError('')
    try { await api.updateModelLake(capability, path, { ...values, revision: state.revision }) }
    catch (issue) { if (live.current) setError(modelLakeError(issue)) }
    finally {
      if (live.current) {
        setBusy(false)
        await refresh()
      }
    }
  }
  if (!state || !capability) return <p role={error ? 'alert' : 'status'}>{error || 'Loading Model Lake…'}</p>
  const visible = state.versions.filter(version => !filter || version.status === filter)
  const active = state.versions.find(version => version.id === state.active)
  const runtime = state.runtime
  return <>
    {error && <p role="alert" className="text-amber-300">{error}</p>}
    <div className="grid gap-4 lg:grid-cols-[minmax(16rem,1fr)_minmax(0,3fr)]">
      <div className="space-y-4">
        <section className={panel}>
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-semibold">Registered models</h2>
            <button type="button" className="btn-secondary" onClick={() => void refresh()}>Refresh</button>
          </div>
          <details className="text-sm text-gray-300">
            <summary className="cursor-pointer">Model storage and capacity</summary>
            <p>{bytes(state.capacity.artifact_bytes)} of {bytes(state.capacity.limit_bytes)} bytes ·{' '}
              {state.versions.length} of {state.capacity.max_versions} versions</p>
            <p>Registry metadata · {bytes(state.capacity.registry_bytes)} bytes used · {bytes(state.capacity.registry_bytes_remaining)} bytes available</p>
            <p>Registry revisions · {state.revision} of {state.capacity.max_revisions} · {state.capacity.revisions_remaining} remaining</p>
            {state.capacity.pending_bytes > 0 && <p>Pending checkpoint transfer · {bytes(state.capacity.pending_bytes)} bytes</p>}
            {state.capacity.orphan_artifact_bytes > 0 && <p>Unreferenced checkpoint allocation · {bytes(state.capacity.orphan_artifact_bytes)} bytes</p>}
          </details>
          <label>Status filter <select className={field} value={filter} onChange={event => setFilter(event.target.value)}>
            <option value="">All statuses</option>
            {['candidate', 'active', 'superseded', 'rejected'].map(status => <option key={status}>{status}</option>)}
          </select></label>
          {!visible.length && <p>{state.versions.length ? 'No versions match this filter.' : 'Register a verified checkpoint from Training runs.'}</p>}
          <ul className="space-y-1">{visible.map(version => <li key={version.id}>
            <button className="btn-secondary w-full justify-start text-left" aria-pressed={version.id === selectedVersion?.id}
              type="button" onClick={() => { setSelected(version.id); setConsent(false) }}>
              {version.name || `${version.family}${version.scale}`} · {version.role} · {version.status}
            </button>
          </li>)}</ul>
        </section>
        <section className={panel} aria-label="Annotation runtime">
          <h2 className="font-semibold">Annotation runtime</h2>
          <p>Scientific baseline · {state.versions.find(version => version.id === state.baseline?.version_id)?.name ||
            short(state.baseline?.version_id ?? null)}</p>
          <p>Persistent active selection · {active?.name || short(state.active)}</p>
          <p role="status">Loaded model · {runtime.loaded_model?.model ? `${runtime.loaded_model.model} · ` : ''}
            {short(runtime.version_id)}{runtime.preview ? ' · preview' : ''}{runtime.loaded_model?.device ? ` · ${runtime.loaded_model.device}` : ''}</p>
          {runtime.loaded_model?.generation && <p className="text-sm">Loaded generation · {short(runtime.loaded_model.generation)}</p>}
          {runtime.requested_model && (runtime.loading || runtime.error) && <p role="status">
            Requested model · {runtime.requested_model.model} · {short(runtime.requested_version)} · {runtime.requested_model.device}
          </p>}
          {runtime.error && <p role="alert">{runtime.error === 'annotation_insufficient_memory'
            ? 'Available memory is below the admission threshold. Unload the current model before trying again.'
            : `Load failed · ${format(runtime.error)}`}</p>}
          {runtime.version_id && runtime.version_id !== state.active && <p>The loaded model differs from the active selection.</p>}
          <label>Inference device <select className={field} value={device} onChange={event => setDevice(event.target.value as typeof device)}>
            <option value="cpu">CPU</option><option value="cuda">CUDA</option>
          </select></label>
          <label className="block text-sm"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} />{' '}
            I trust the Trainer checkpoint being loaded. PyTorch checkpoints can execute serialized code.</label>
          <div className="flex flex-wrap gap-2">
            <button className="btn-secondary" disabled={busy || runtime.loading || !consent || !active || !!active.compatibility_error}
              onClick={() => { setConsent(false); void perform('/load', { device, trust_acknowledged: true }) }}>
              {runtime.preview ? 'Restore active model' : 'Load active model'}
            </button>
            <button className="btn-secondary" disabled={busy || runtime.loading || !consent || selectedVersion?.status !== 'candidate'
              || !!selectedVersion.compatibility_error || detail?.id !== selectedVersion.id || detail.verification !== 'verified'}
              onClick={() => { setConsent(false); void perform(`/versions/${selectedVersion?.id}/preview`, { device, trust_acknowledged: true }) }}>
              Preview candidate
            </button>
            <button className="btn-secondary" disabled={busy || (!runtime.loading && !runtime.version_id)}
              onClick={() => void perform('/unload', {})}>Unload</button>
          </div>
        </section>
      </div>
      <div className="min-w-0 space-y-4">
        {selectedVersion && detail?.id === selectedVersion.id && <div className="flex flex-wrap gap-2">
          <Link className="btn-secondary" to={`/trainer?view=runs&run=${detail.source.run_id}`}>Open source training run</Link>
          {selectedVersion.status !== 'rejected' && !selectedVersion.compatibility_error && detail.verification === 'verified' &&
            <Link className="btn-secondary" to={`/trainer?view=new&parent=${detail.id}`}>Train from this checkpoint</Link>}
        </div>}
        {selectedVersion && (detail?.id === selectedVersion.id
          ? <SelectedVersion key={detail.id} version={selectedVersion} detail={detail} state={state} capability={capability}
            busy={busy} perform={perform} initialEvaluation={query.get('evaluation') ?? ''} />
          : <p role="status">Verifying registered model…</p>)}
        {detail && <PolicyEditor key={state.policy?.id ?? 'new'}
          rules={state.policy?.rules ?? []} metrics={detail.metric_catalog.metrics} submit={perform} disabled={busy} />}
      </div>
    </div>
  </>
}

export default function ModelLakePage() {
  const project = useStore(store => store.datasetPath)
  return <main className="h-full overflow-y-auto bg-gray-900 p-4 text-gray-100 sm:p-6">
    <div className="mx-auto max-w-7xl space-y-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-2xl font-semibold">Model Lake</h1>
        <nav className="flex flex-wrap gap-2" aria-label="Project workspaces">
          <Link className="btn-secondary" to="/trainer">Training runs</Link>
          <Link className="btn-secondary" to={project ? '/annotate' : '/setup'}>Back to project</Link>
        </nav>
      </header>
      {project ? <ProjectLake key={project} /> : <p>Open a project to use Model Lake.</p>}
    </div>
  </main>
}
