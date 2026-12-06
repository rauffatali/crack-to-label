import axios from 'axios'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, type TrainerRun, type TrainerRunRecovery, type TrainerSubmission } from '../api/client'
import { useStore } from '../store'
import TrainingStartForm from './TrainingStartForm'
import TrainerRunResults from './TrainerRunResults'
import { TrainerRetry, TrainerSubmissionHistory } from './TrainerSubmissionHistory'
import { TrainerStoragePanel } from './TrainerStoragePanel'
import { ProjectLake } from './ModelLakePage'

const stateLabel: Record<TrainerRun['state'], string> = {
  CREATED: 'Created',
  STARTING: 'Starting',
  RUNNING: 'Running',
  CANCEL_REQUESTED: 'Cancellation requested',
  SUCCEEDED: 'Succeeded',
  FAILED: 'Failed',
  CANCELLED: 'Cancelled',
  INTERRUPTED: 'Interrupted',
}

const recoveryLabel: Record<TrainerRunRecovery['status'], string> = {
  not_started: 'Execution has not started.',
  terminal: 'The run has a recorded terminal state.',
  busy: 'Another operation holds the Trainer lock. Check again after it completes.',
  unverified: 'Worker ownership could not be verified. Manual intervention is required.',
  alive_unowned: 'The recorded worker is alive, but the current Trainer does not own it.',
  cessation_observed: 'The recorded worker has stopped. Manual intervention is required.',
  requires_intervention: 'Runtime or output evidence is incomplete. Manual intervention is required.',
}

const errorLabel: Record<string, string> = {
  provider_training_timeout: 'Framework execution reached its time limit.',
  provider_heartbeat_timeout: 'The framework stopped reporting progress within its heartbeat window.',
  provider_native_exit_timeout: 'The worker did not exit within its deadline after reporting results.',
  provider_staging_verification_timeout: 'Verifying staged output reached its time limit.',
  cancellation_requires_intervention: 'Trainer could not complete execution or cleanup safely. Check recovery status.',
}

function RunRecovery({ scope, run }: { scope: string; run: TrainerRun }) {
  const [message, setMessage] = useState('')
  const [checking, setChecking] = useState(false)

  async function check() {
    setChecking(true)
    setMessage('')
    try {
      const observed = await api.checkTrainerRunRecovery(scope, run)
      if (observed.project_scope !== scope || observed.run_id !== run.run_id || observed.revision !== run.revision) {
        setMessage('Run status changed. Refresh the run before checking again.')
        return
      }
      setMessage(recoveryLabel[observed.status])
    } catch (failure) {
      setMessage(axios.isAxiosError(failure) && failure.response?.status === 409
        ? 'Recovery could not be verified. Check the latest run state and try again.'
        : 'Recovery status is currently unavailable.')
    } finally {
      setChecking(false)
    }
  }

  return <div className="mt-2">
    <button type="button" className="btn-secondary" disabled={checking} onClick={() => { void check() }}>
      {checking ? 'Checking recovery…' : 'Check recovery'}
    </button>
    {message && <p role="status" className="mt-1 text-gray-300">{message}</p>}
  </div>
}

function RunHistory({ submittedRun, follow }: { submittedRun: string | null; follow: (id: string) => void }) {
  const [cursors, setCursors] = useState<(string | null)[]>([null])
  const [page, setPage] = useState<Awaited<ReturnType<typeof api.getTrainerRuns>> | null>(null)
  const [error, setError] = useState('')
  const [projectScope, setProjectScope] = useState<string | null>(null)
  const [cancelPending, setCancelPending] = useState<string | null>(null)
  const [cancelMessage, setCancelMessage] = useState('')
  const [selected, setSelected] = useState<TrainerRun | null>(null)
  const cursor = cursors[cursors.length - 1]

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    async function refresh() {
      try {
        if (projectScope === null) {
          const scope = await api.getTrainerProject(controller.signal)
          if (!controller.signal.aborted) setProjectScope(scope)
          return
        }
        const value = await api.getTrainerRuns(projectScope, cursor, controller.signal)
        if (submittedRun && cursor === null && !value.items.some(run => run.run_id === submittedRun)) {
          value.items.unshift(await api.getTrainerRun(projectScope, submittedRun, controller.signal))
        }
        if (controller.signal.aborted) return
        setPage(previous => ({
          ...value,
          items: value.items.map(run => previous?.items.find(item =>
            item.run_id === run.run_id && item.revision > run.revision) ?? run),
        }))
        setError('')
      } catch (failure) {
        if (controller.signal.aborted) return
        if (axios.isAxiosError(failure) && failure.response?.status === 404) {
          setPage({ items: [], next_after_run_id: null })
          setError('')
        } else {
          setError('Training history is currently unavailable.')
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 3000)
    }
    void refresh()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [cursor, projectScope, submittedRun])

  function findRun(id: string) {
    setCursors([null])
    follow(id)
  }

  async function cancel(run: TrainerRun) {
    if (projectScope === null || cancelPending !== null) return
    setCancelPending(run.run_id)
    setCancelMessage('')
    try {
      const updated = await api.cancelTrainerRun(projectScope, run)
      setPage(previous => previous && ({
        ...previous,
        items: previous.items.map(item =>
          item.run_id === updated.run_id && item.revision <= updated.revision ? updated : item),
      }))
    } catch {
      setCancelMessage('Cancellation could not be confirmed. Check the current run state before retrying.')
    } finally {
      setCancelPending(null)
    }
  }

  const next = page?.next_after_run_id
  return (
    <>
      {error && <p role="status" className="text-amber-300">{error}</p>}
      {cancelMessage && <p role="status" className="text-amber-300">{cancelMessage}</p>}
      {!page && !error && <p role="status">Loading training historyâ€¦</p>}
      {page && page.items.length === 0 && <p>No recorded runs for this project.</p>}
      {page && page.items.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-gray-400">
              <tr>
                <th scope="col" className="p-3">Run</th>
                <th scope="col" className="p-3">State</th>
                <th scope="col" className="p-3">Progress</th>
                <th scope="col" className="p-3">Result</th>
              </tr>
            </thead>
            <tbody>
              {page.items.map((run) => (
                <tr key={run.run_id} className="border-t border-gray-700 align-top">
                  <th scope="row" className="p-3 font-normal">
                    <div>{run.evaluation_source_run_id ? 'Checkpoint evaluation' : run.execution_kind === 'contract_probe' ? 'Contract probe' : 'Ultralytics training'}</div>
                    <div className="text-gray-400">{new Date(run.created_at).toLocaleString()}</div>
                    <code className="text-xs text-gray-400">{run.run_id}</code>
                    {run.retry_of && <button className="btn-secondary mt-2" onClick={() => findRun(run.retry_of!)}>
                      Find previous attempt
                    </button>}
                  </th>
                  <td className="p-3">
                    <div>{stateLabel[run.state]}</div>
                    {run.execution_kind === 'ultralytics_train_v1' &&
                     (run.state === 'CREATED' || run.state === 'STARTING' || run.state === 'RUNNING') && (
                      <button type="button" className="btn-secondary mt-2"
                        disabled={cancelPending !== null} onClick={() => { void cancel(run) }}>
                        {cancelPending === run.run_id ? 'Requesting cancellationâ€¦' : 'Cancel run'}
                      </button>
                    )}
                  </td>
                  <td className="p-3">
                    {run.progress.completed} / {run.progress.total}
                    {run.evaluation_source_run_id ? ' evaluation steps' :
                      run.execution_kind === 'ultralytics_train_v1' ? ' epochs' : ''}
                    {run.evaluation_source_run_id && run.state === 'RUNNING' && (
                      <div className="text-gray-400">
                        {run.progress.completed === 0 ? 'Verifying inputs and loading the model' :
                          run.progress.completed === run.progress.total ? 'Verifying retained evidence' :
                          'Evaluating the selected dataset'}
                      </div>
                    )}
                  </td>
                  <td className="p-3">
                    {run.result?.kind === 'ultralytics_train_v1' && (
                      <>
                        <button type="button" className="btn-secondary"
                          aria-expanded={selected?.run_id === run.run_id}
                          onClick={() => setSelected(selected?.run_id === run.run_id ? null : run)}>
                          {selected?.run_id === run.run_id ? 'Hide results' : 'View verified results'}
                        </button>
                      </>
                    )}
                    {run.error && <p className="break-words text-xs text-amber-300" title={run.error.code}>
                      {errorLabel[run.error.code] ?? run.error.code}
                    </p>}
                    {projectScope && run.execution_kind === 'ultralytics_train_v1' && run.state !== 'SUCCEEDED' &&
                      <RunRecovery key={`recovery-${run.revision}`} run={run} scope={projectScope} />}
                    {projectScope && <TrainerRetry key={`retry-${run.revision}`} scope={projectScope} run={run} follow={findRun} />}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {selected && projectScope && <TrainerRunResults key={selected.run_id}
        run={selected} scope={projectScope} peers={page?.items ?? []} follow={follow} />}
      {(cursors.length > 1 || next) && (
        <nav aria-label="Training runs pages" className="mt-4 flex gap-3">
          <button type="button" className="btn-secondary" disabled={cursors.length === 1} onClick={() => {
            setPage(null)
            setCursors(cursors.slice(0, -1))
          }}>Previous</button>
          <button type="button" className="btn-secondary" disabled={!next} onClick={() => {
            if (next) {
              setPage(null)
              setCursors([...cursors, next])
            }
          }}>Next</button>
        </nav>
      )}
      {projectScope && <TrainerSubmissionHistory key={projectScope} scope={projectScope} follow={findRun} />}
    </>
  )
}

export default function TrainingRunsPage() {
  const datasetPath = useStore((store) => store.datasetPath)
  return (
    <main className="h-full overflow-y-auto bg-gray-900 p-6 text-gray-100">
      <div className="mx-auto max-w-6xl space-y-5">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <h1 className="text-2xl font-semibold">Trainer</h1>
          <Link className="btn-secondary" to={datasetPath ? '/annotate' : '/'}>Back to project</Link>
        </header>
        {datasetPath ? <ProjectTraining key={datasetPath} /> : <p>Open a project to view its training history.</p>}
      </div>
    </main>
  )
}

function ProjectTraining() {
  const [query, setQuery] = useSearchParams()
  const run = query.get('run')
  const view = query.get('view') ?? (run ? 'runs' : 'models')
  const follow = (id: string) => setQuery({ view: 'runs', run: id })
  return <>
    <nav aria-label="Trainer workspace" className="flex flex-wrap gap-2 border-b border-gray-700 pb-3">
      {([['models', 'Models'], ['runs', 'Training runs'], ['storage', 'Data & storage'], ['compute', 'Compute']]).map(([id, label]) =>
        <Link key={id} to={id === 'models' ? '/trainer' : `/trainer?view=${id}`}
          aria-current={view === id ? 'page' : undefined}
          className={view === id ? 'btn-primary' : 'btn-secondary'}>{label}</Link>)}
      <Link to="/trainer?view=new" className="btn-primary sm:ml-auto">Start new training</Link>
    </nav>
    {view === 'models' && <><RecentExperiments /><ProjectLake key={query.toString()} /></>}
    {view === 'runs' && <RunHistory key={run ?? ''} submittedRun={run} follow={follow} />}
    {view === 'storage' && <TrainerStoragePanel />}
    {view === 'compute' && <TrainerCompute />}
    {view === 'new' && <TrainingStartForm onRun={follow} />}
  </>
}

function RecentExperiments() {
  const [items, setItems] = useState<TrainerSubmission[]>([])
  useEffect(() => {
    const request = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const cap = await api.getTrainerCapabilities()
        if (request.signal.aborted) return
        const page = await api.getTrainerSubmissions(cap, request.signal, null)
        if (!request.signal.aborted && page.project_scope === cap.project_scope) {
          setItems(page.items.filter(item => item.scope_id === cap.project_scope && (
            item.experiment_name || ['preparing', 'running', 'cancel_requested', 'preparation_ready',
              'preparation_unverified', 'requires_intervention'].includes(item.status)
          )).slice(0, 4))
        }
      } catch {
        if (!request.signal.aborted) setItems([])
      }
      if (!request.signal.aborted) timer = setTimeout(read, 5000)
    }
    void read()
    return () => { request.abort(); clearTimeout(timer) }
  }, [])
  if (!items.length) return null
  return <section aria-label="Recent experiments" className="space-y-2">
    <h2 className="text-lg font-semibold">Recent experiments</h2>
    <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">{items.map(item => <li key={item.submission_id}>
      <Link className="block rounded border border-gray-700 bg-gray-800 p-3 hover:border-blue-400"
        to={item.run_id ? `/trainer?view=runs&run=${item.run_id}` : item.prepare_only
          ? `/trainer?view=new&submission=${item.submission_id}` : '/trainer?view=runs'}>
        <span className="block break-words font-medium">{item.experiment_name ??
          (item.kind === 'evaluation' ? 'Evaluation' : 'Training experiment')}</span>
        <span className="text-sm text-gray-300">{item.status.replace(/_/g, ' ')}</span>
      </Link>
    </li>)}</ul>
  </section>
}

function TrainerCompute() {
  const [cap, setCap] = useState<Awaited<ReturnType<typeof api.getTrainerCapabilities>> | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let active = true
    void api.getTrainerCapabilities().then(value => { if (active) setCap(value) })
      .catch(() => { if (active) setFailed(true) })
    return () => { active = false }
  }, [])
  if (!cap) return <p role="status">{failed ? 'Compute capabilities are unavailable.' : 'Checking compute capabilities…'}</p>
  return <section><h2 className="text-xl font-semibold">Compute</h2>
    <p>{cap.framework_available ? 'Trainer framework available' : 'Trainer framework unavailable'}</p>
    <ul className="mt-3 space-y-2">{Object.entries(cap.profiles).map(([profile, devices]) =>
      <li key={profile}>{profile === 'trusted-local-v1' ? 'Trusted local' : 'Strict Linux CPU'} · {
        devices.map(id => cap.devices.find(device => device.id === id)?.label ?? id).join(', ') || 'Unavailable'}</li>)}</ul>
  </section>
}
