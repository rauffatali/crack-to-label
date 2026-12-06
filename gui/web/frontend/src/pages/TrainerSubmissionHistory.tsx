import axios from 'axios'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type TrainerCapabilities, type TrainerRun, type TrainerSubmission } from '../api/client'
import { pendingTrainerOperations, type PendingTrainerOperation } from '../api/trainerPending'

const labels: Record<TrainerSubmission['status'], string> = {
  preparing: 'Preparing',
  running: 'Executing',
  cancel_requested: 'Cancellation requested',
  finished: 'Finished',
  failed: 'Failed',
  cancelled: 'Cancelled',
  preparation_unverified: 'Preparation ownership unverified',
  preparation_ready: 'Preparation complete',
  run_associated: 'Run created before launch',
  interrupted: 'Preparation interrupted',
  requires_intervention: 'Manual intervention required',
}

const messages: Record<string, string> = {
  preparation_abandoned: 'The preparation owner stopped before a run was associated.',
  ownership_unverified: 'This backend cannot verify execution ownership. Check recovery in run history.',
  submission_busy: 'A preparation owner holds the project lock. Check again after it completes.',
  submission_conflict: 'The operation changed. Check its current status before trying again.',
  recovery_requires_intervention: 'The run may have launched. Check recovery in run history.',
  retry_stale_revision: 'The original run changed. Refresh its history before retrying.',
  retry_ownership_unverified: 'Trainer cannot verify that the previous worker stopped.',
  retry_output_requires_intervention: 'The previous output needs manual intervention.',
  retry_ineligible: 'This run is ineligible for a linked retry.',
  retry_execution_changed: 'Trainer could not reconstruct the original execution commitment.',
  retry_initialization_changed: 'The original initialization has changed.',
  submission_capacity_exhausted: 'The project has reached its submission history limit.',
}

function describe(code: string | null) {
  return code ? messages[code] ?? code.replace(/_/g, ' ') : ''
}

function failureMessage(error: unknown) {
  return axios.isAxiosError(error) ? describe(error.response?.data?.detail?.code ?? null) : ''
}

export function TrainerSubmissionHistory({ scope, follow }: { scope: string; follow: (id: string) => void }) {
  const cap = useRef<TrainerCapabilities | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [items, setItems] = useState<TrainerSubmission[]>([])
  const [loadError, setLoadError] = useState('')
  const [actionError, setActionError] = useState('')
  const [pending, setPending] = useState<string | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [after, setAfter] = useState<string | null>(null)
  const [next, setNext] = useState<string | null>(null)
  const [unconfirmed, setUnconfirmed] = useState(() => pendingTrainerOperations(scope))

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      setUnconfirmed(pendingTrainerOperations(scope))
      try {
        const credentials = cap.current ?? await api.getTrainerCapabilities()
        if (controller.signal.aborted || credentials.project_scope !== scope) return
        const page = await api.getTrainerSubmissions(credentials, controller.signal, after)
        if (controller.signal.aborted || page.project_scope !== scope) return
        cap.current = credentials
        setItems(page.items.filter(item => item.scope_id === scope))
        setNext(page.next_after_submission_id)
        setLoaded(true)
        setLoadError('')
      } catch (error) {
        if (controller.signal.aborted) return
        if (axios.isAxiosError(error) && error.response?.status === 403) cap.current = null
        setLoadError('Submission history is currently unavailable.')
      }
      if (!controller.signal.aborted) timer = setTimeout(read, 5000)
    }
    void read()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [scope, refresh, after])

  async function recover(receipt: TrainerSubmission) {
    const credentials = cap.current
    if (pending || credentials?.project_scope !== scope) return
    setPending(receipt.submission_id)
    setActionError('')
    try {
      await api.acknowledgeTrainerSubmission(credentials, receipt)
    } catch (error) {
      setActionError(failureMessage(error) || 'Recovery could not be confirmed.')
    } finally {
      setPending(null)
      setRefresh(value => value + 1)
    }
  }

  async function continuePreparation(receipt: TrainerSubmission, launch: boolean) {
    setPending(receipt.submission_id)
    setActionError('')
    try {
      const current = await api.getTrainerCapabilities()
      if (current.project_scope !== scope) return
      await api.continueTrainerPreparation(current, receipt, launch)
    } catch (error) {
      setActionError(failureMessage(error) || 'The preparation action could not be confirmed.')
    } finally {
      setPending(null)
      setRefresh(value => value + 1)
    }
  }

  function page(cursor: string | null) {
    setItems([])
    setLoaded(false)
    setNext(null)
    setAfter(cursor)
  }

  async function resolve(operation: PendingTrainerOperation, submit: boolean) {
    setPending(operation.intent.submission_id)
    setActionError('')
    try {
      const credentials = await api.getTrainerCapabilities()
      if (credentials.project_scope !== scope) return
      const receipt = await api.recoverTrainerOperation(credentials, operation, submit)
      if (receipt.run_id) follow(receipt.run_id)
    } catch {
      setActionError('The request remains unconfirmed. Its saved operation ID can be used again.')
    } finally {
      setPending(null)
      setRefresh(value => value + 1)
    }
  }

  return <section aria-label="Trainer submissions" className="space-y-2">
    <h2 className="text-xl font-semibold">Submission history</h2>
    {loadError && <p role="status">{loadError}</p>}
    {actionError && <p role="status">{actionError}</p>}
    {unconfirmed.map(operation => <article key={operation.intent.submission_id}
      className="rounded border border-gray-700 p-3 text-sm">
      <p>Unconfirmed {operation.kind} request <code>{operation.intent.submission_id}</code></p>
      <button className="btn-secondary mt-2" disabled={pending !== null}
        onClick={() => { void resolve(operation, false) }}>Check saved receipt</button>
      <button className="btn-secondary ml-2" disabled={pending !== null}
        onClick={() => { void resolve(operation, true) }}>Resend original request</button>
    </article>)}
    {loaded && items.length === 0 && <p>No durable submissions for this project.</p>}
    {items.map(receipt => (
      <article key={receipt.submission_id} className="rounded border border-gray-700 p-3 text-sm">
        <div className="font-semibold">{receipt.kind === 'retry' ? 'Training retry' :
          receipt.kind === 'training' ? 'Training' : 'Evaluation'} · {labels[receipt.status]}</div>
        <code className="text-xs">{receipt.submission_id}</code>
        <p>Created {new Date(receipt.created_at).toLocaleString()} · Updated {new Date(receipt.updated_at).toLocaleString()}</p>
        {receipt.preparation && <p>{receipt.preparation.completed} of {receipt.preparation.total} dataset files processed</p>}
        {receipt.error && <p className="text-amber-300">{describe(receipt.error)}</p>}
        {receipt.run_id && <button className="btn-secondary mt-2" onClick={() => follow(receipt.run_id!)}>
          Find associated run
        </button>}
        {receipt.retry_of && <button className="btn-secondary ml-2" onClick={() => follow(receipt.retry_of!)}>
          Find previous attempt
        </button>}
        {receipt.prepare_only && <Link className="btn-secondary" to={`/trainer?view=new&submission=${receipt.submission_id}`}>
          {receipt.experiment_name || 'Open experiment'}
        </Link>}
        {!receipt.prepare_only && receipt.kind === 'training' && (receipt.status === 'preparation_unverified' || receipt.status === 'preparation_ready') &&
          <button type="button" className="btn-secondary mt-2" disabled={pending !== null}
            onClick={() => { void continuePreparation(receipt, receipt.status === 'preparation_ready') }}>
            {receipt.status === 'preparation_ready' ? 'Start prepared training' : 'Resume dataset preparation'}
          </button>}
        {(receipt.status === 'preparation_unverified' || receipt.status === 'run_associated') &&
          <div className="mt-2">
            <p>Trainer checks whether the project owner has stopped before recording prelaunch recovery.</p>
            <button type="button" className="btn-secondary" disabled={pending !== null}
              onClick={() => { void recover(receipt) }}>
              {receipt.status === 'run_associated' ? 'Cancel unstarted run' : 'Record interrupted preparation'}
            </button>
          </div>}
      </article>
    ))}
    {after && <button className="btn-secondary" onClick={() => page(null)}>Newest submissions</button>}
    {next && <button className="btn-secondary ml-2" onClick={() => page(next)}>Older submissions</button>}
  </section>
}

export function TrainerRetry({ scope, run, follow }: { scope: string; run: TrainerRun; follow: (id: string) => void }) {
  const [id, setId] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState('')

  if (!run.submission_id || run.evaluation_source_run_id ||
      (run.state !== 'FAILED' && run.state !== 'CANCELLED')) return null
  if (run.state === 'FAILED' && !run.process_exit) {
    return <p className="mt-2 text-gray-400">Trainer requires verified cessation before retry.</p>
  }

  async function submit(submissionId: string) {
    setPending(true)
    setMessage('')
    try {
      const cap = await api.getTrainerCapabilities()
      if (cap.project_scope !== scope) return
      const receipt = await api.retryTrainerRun(cap, run, submissionId)
      if (receipt.scope_id !== scope || receipt.retry_of !== run.run_id) return
      if (receipt.run_id) follow(receipt.run_id)
      setId(null)
      setMessage('Retry receipt recorded. Follow the new attempt in submission history.')
    } catch (error) {
      setMessage(failureMessage(error) || 'Retry could not be confirmed. Check submission history.')
    } finally {
      setPending(false)
    }
  }

  return <div className="mt-2">
    {id ? <>
      <p>Retry training from its original initialization. Optimizer-state continuation is unavailable.</p>
      {run.plan_id && <p>Original plan <code className="break-all">{run.plan_id}</code></p>}
      <button className="btn-secondary" disabled={pending} onClick={() => { void submit(id) }}>Confirm retry</button>
      <button className="btn-secondary ml-2" disabled={pending} onClick={() => setId(null)}>Back</button>
    </> : <button className="btn-secondary" onClick={() => setId(crypto.randomUUID().replace(/-/g, ''))}>
      Retry training
    </button>}
    {message && <p role="status">{message}</p>}
  </div>
}
