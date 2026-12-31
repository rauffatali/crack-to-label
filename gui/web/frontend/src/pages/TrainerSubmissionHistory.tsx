import axios from 'axios'
import { useState } from 'react'
import { api, SUBMISSION_BUSY_MESSAGE, type TrainerRun } from '../api/client'

const messages: Record<string, string> = {
  provider_training_timeout: 'Framework execution reached its time limit.',
  provider_heartbeat_timeout: 'The framework stopped reporting progress within its heartbeat window.',
  provider_native_exit_timeout: 'The worker did not exit within its deadline after reporting results.',
  provider_staging_verification_timeout: 'Verifying staged output reached its time limit.',
  cancellation_requires_intervention: 'Trainer could not complete execution or cleanup safely. Check recovery status.',
  unsupported_preparation_geometry: "Dataset preparation could not safely reconcile the annotation geometry. Review ambiguous box/polygon pairs, multipart masks or unsupported image formats.", ambiguous_training_geometry_representations: "Some images contain mixed geometry without a unique instance correspondence.", invalid_training_source_geometry: "A selected annotation contains invalid geometry. Correct it and create a new snapshot.", duplicate_instance: "Some selected annotations have conflicting instance identities.",

  cuda_out_of_memory: "CUDA ran out of memory. Reduce batch size or image size, or enable AMP in a new experiment.",
  cuda_amp_incompatible: "The offline AMP compatibility check failed. Use full precision in a new experiment.",
  local_insufficient_memory: 'Insufficient available RAM for the sealed dataset and training worker.',
  local_worker_memory_limit: 'The requested model, resolution and batch exceed the native CPU worker memory budget.',
  local_insufficient_disk: 'Insufficient free space for the prepared dataset, workspace and checkpoints. Review Manage storage; existing results need not be deleted.',
  publication_capacity: 'Prepared dataset capacity reached for this execution profile. Review Manage storage for unreferenced datasets.',
  reclamation_preview_stale: 'Storage or experiment dependencies changed. Review a new cleanup preview.',
  reclamation_interrupted: 'Cleanup was interrupted. Preview the remaining artifacts to resume safely.',
  reclamation_unavailable: 'This run is not eligible for artifact cleanup.',
  checkpoint_payload_previously_reclaimed: 'Checkpoint payload was previously reclaimed under the advanced storage action.',
  pending_preparation: 'Finish or cancel the pending preparation first.',
  local_dataset_storage_limit: 'The sealed dataset exceeds the current 8 GiB local publication limit.',

  preparation_abandoned: 'The preparation owner stopped before a run was associated.',
  ownership_unverified: 'This backend cannot verify execution ownership. Check recovery in run history.',
  submission_busy: SUBMISSION_BUSY_MESSAGE,
  registry_invalid: 'The Model Lake registry failed validation. Check the backend log before retrying.',
  campaign_chronology_unverified: 'An operational campaign is active and its original evaluation must finish before this training starts.',
  submission_conflict: 'The operation changed. Check its current status before trying again.',
  recovery_requires_intervention: 'The run may have launched. Check recovery in run history.',
  retry_stale_revision: 'The original run changed. Refresh its history before retrying.',
  retry_ownership_unverified: 'Trainer cannot verify that the previous worker stopped.',
  retry_output_requires_intervention: 'The previous output needs manual intervention.',
  retry_ineligible: 'This run is ineligible for a linked retry.',
  retry_execution_changed: 'Trainer could not reconstruct the original execution commitment.',
  retry_initialization_changed: 'The original initialization has changed.',
  submission_capacity_exhausted: 'The project has reached its submission history limit.',
  history_deletion_stale: 'History changed. Review a new deletion preview.',
  history_deletion_preview_stale: 'The reviewed files or dependencies changed. Preview again before deleting.',
  history_deletion_object_changed: 'A run-owned file or directory changed. No unreviewed files will be removed.',
  history_deletion_output_unavailable: 'The original output directory is unavailable; deletion cannot be verified.',
  history_deletion_output_unverified: 'The retained output no longer matches the committed result. Deletion is blocked.',
  history_deletion_ownership_unverified: 'Trainer cannot verify ownership of the output directory.',
  history_deletion_pending: 'Finish the pending deletion before changing other history.',
  history_deletion_interrupted: 'Deletion was interrupted. Preview the remaining files to resume it safely.',
  history_deletion_capacity: 'The batch exceeds the durable deletion history limit. Try fewer attempts.',
  trainer_busy: 'Stop or finish the active Trainer operation before deleting its files.',
}

export function describe(code: string | null) {
  return code ? messages[code] ?? code.replace(/_/g, ' ') : ''
}

export function failureMessage(error: unknown) {
  return axios.isAxiosError(error) ? describe(error.response?.data?.detail?.code ?? null) : ''
}

export function TrainerRetry({ scope, run, follow, onChanged }: { scope: string; run: TrainerRun; follow: (id: string) => void; onChanged?:()=>void }) {
  const [id, setId] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState('')

  if (!run.submission_id || run.evaluation_source_run_id || run.evaluation_intake_id ||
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
      onChanged?.()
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
