import axios from 'axios'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, type TrainerRun } from '../api/client'
import { useStore } from '../store'
import TrainingStartForm from './TrainingStartForm'
import TrainerRunResults from './TrainerRunResults'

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
                    {run.error && <code className="break-all text-xs text-amber-300">{run.error.code}</code>}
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
    </>
  )
}

export default function TrainingRunsPage() {
  const datasetPath = useStore((store) => store.datasetPath)
  return (
    <main className="h-full overflow-y-auto bg-gray-900 p-6 text-gray-100">
      <div className="mx-auto max-w-6xl space-y-5">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <h1 className="text-2xl font-semibold">Training runs</h1>
          <nav className="flex flex-wrap gap-2" aria-label="Project workspaces">
            {datasetPath && <Link className="btn-secondary" to="/model-lake">Model Lake</Link>}
            <Link className="btn-secondary" to={datasetPath ? '/annotate' : '/'}>Back to project</Link>
          </nav>
        </header>
        {datasetPath ? <ProjectTraining key={datasetPath} /> : <p>Open a project to view its training history.</p>}
      </div>
    </main>
  )
}

function ProjectTraining() {
  const [query] = useSearchParams()
  const run = query.get('run')
  const [submittedRun, setSubmittedRun] = useState<string | null>(
    run && /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/.test(run) ? run : null,
  )
  return <><TrainingStartForm onRun={setSubmittedRun} /><RunHistory submittedRun={submittedRun} follow={setSubmittedRun} /></>
}
