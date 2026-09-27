import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { api } from '../api/client'
import {
  TRAINER_ACTIVITY_EVENT,
  TRAINER_WORKFLOW_EVENT,
  type TrainerActivityDetail,
  type TrainerWorkflowDetail,
} from '../api/installTrainerHttpPolicy'
import TrainingResultsWorkspace from '../components/TrainingResultsWorkspace'
import SnapshotWorkspace from '../components/trainer/SnapshotWorkspace'
import TrainerPreparationProgress from '../components/trainer/TrainerPreparationProgress'
import TrainingRecoveryPanel from '../components/trainer/TrainingRecoveryPanel'
import { TRAINER_RESYNC_EVENT } from '../lib/trainerSync'
import TrainerPageV2 from './TrainerPageV2'

type FinalizedIdentity = {
  specificationId: string
  specificationDigest: string
}

type HumanLoopHandoff = {
  handoff_id: string
  purpose: string
  parent_checkpoint_registry_id: string
}

const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'
const RETRYABLE_RUN_STATES = new Set(['FAILED', 'CANCELLED', 'INTERRUPTED', 'ORPHANED'])

function readHumanLoopHandoff(): HumanLoopHandoff | null {
  try {
    const raw = window.sessionStorage.getItem(HANDOFF_STORAGE_KEY)
    if (!raw) return null
    const value = JSON.parse(raw) as Partial<HumanLoopHandoff>
    if (
      value.purpose !== 'human-loop-adaptation'
      || typeof value.handoff_id !== 'string'
      || typeof value.parent_checkpoint_registry_id !== 'string'
    ) return null
    return value as HumanLoopHandoff
  } catch {
    return null
  }
}

function directRunIdFromSearch(search: string): string | null {
  try {
    return new URLSearchParams(search).get('run')?.trim() || null
  } catch {
    return null
  }
}

function writeUxDiagnostic(payload: Record<string, unknown>): void {
  void fetch('/api/trainer/ux-diagnostics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => undefined)
}

/**
 * Human Loop candidate training is lineage-sensitive. While its handoff is
 * active, Trainer is restricted to YOLO11 Segmentation and the exact parent
 * checkpoint frozen by Human Loop. Returning an empty checkpoint list when the
 * parent is missing is intentional: fail closed instead of silently training
 * from a different model. Normal Trainer sessions are unaffected.
 */
function HumanLoopTrainerPolicy() {
  useLayoutEffect(() => {
    const handoff = readHumanLoopHandoff()
    if (!handoff) return

    const originalCapabilities = api.getTrainerCapabilities
    const originalCheckpoints = api.getTrainingBaseCheckpoints

    api.getTrainerCapabilities = (async (...args: Parameters<typeof originalCapabilities>) => {
      const response = await originalCapabilities(...args)
      const modelFamilies = response.model_families.filter((family) => family.family_id === 'yolo11-segmentation')
      writeUxDiagnostic({
        event: 'human-loop-model-family-policy',
        handoff_id: handoff.handoff_id,
        segmentation_family_found: modelFamilies.length === 1,
        source: 'durable-human-loop-handoff',
      })
      return { ...response, model_families: modelFamilies }
    }) as typeof api.getTrainerCapabilities

    api.getTrainingBaseCheckpoints = (async (...args: Parameters<typeof originalCheckpoints>) => {
      const response = await originalCheckpoints(...args)
      if (args[0] !== 'yolo11-segmentation') return { ...response, checkpoints: [] }
      const parentId = handoff.parent_checkpoint_registry_id
      const checkpoints = response.checkpoints.filter((item) => item.registry_id === parentId)
      writeUxDiagnostic({
        event: 'human-loop-parent-checkpoint-policy',
        handoff_id: handoff.handoff_id,
        parent_checkpoint_found: checkpoints.length === 1,
        source: 'durable-human-loop-handoff',
      })
      return { ...response, checkpoints }
    }) as typeof api.getTrainingBaseCheckpoints

    return () => {
      api.getTrainerCapabilities = originalCapabilities
      api.getTrainingBaseCheckpoints = originalCheckpoints
    }
  }, [])
  return null
}

/**
 * The inner Trainer owns the authoritative specification/snapshot state while
 * the guided wrapper owns navigation. Browser events make the UI responsive,
 * but they are deliberately not trusted as the only source of truth here.
 *
 * This bridge listens before child passive effects run, remembers the exact
 * finalized specification, then reconciles that identity against the durable
 * backend snapshot registry. A missed event/HMR can therefore never leave a
 * READY snapshot stranded on Step 4.
 */
function TrainerWorkflowReconciler() {
  const finalizedRef = useRef<FinalizedIdentity | null>(null)
  const pausedForSplitRef = useRef(false)
  const lastDiagnosticSignatureRef = useRef('')

  useLayoutEffect(() => {
    const onWorkflow = (event: Event) => {
      const detail = (event as CustomEvent<TrainerWorkflowDetail>).detail
      if (!detail) return
      if (detail.type === 'specification-finalized') {
        finalizedRef.current = {
          specificationId: detail.specificationId,
          specificationDigest: detail.specificationDigest,
        }
        pausedForSplitRef.current = false
        writeUxDiagnostic({
          event: 'reconciler-specification-finalized',
          specification_id: detail.specificationId,
          specification_digest: detail.specificationDigest,
          source: 'workflow-event',
        })
      }
    }

    const onActivity = (event: Event) => {
      const detail = (event as CustomEvent<TrainerActivityDetail>).detail
      if (!detail || detail.mode !== 'inline') return
      if (
        detail.phase === 'start'
        && (detail.label === 'Updating split plan' || detail.label === 'Updating training split')
      ) {
        pausedForSplitRef.current = true
        writeUxDiagnostic({
          event: 'reconciler-paused-for-split',
          specification_id: finalizedRef.current?.specificationId ?? null,
          specification_digest: finalizedRef.current?.specificationDigest ?? null,
          source: 'activity-event',
        })
      }
    }

    window.addEventListener(TRAINER_WORKFLOW_EVENT, onWorkflow)
    window.addEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
    return () => {
      window.removeEventListener(TRAINER_WORKFLOW_EVENT, onWorkflow)
      window.removeEventListener(TRAINER_ACTIVITY_EVENT, onActivity)
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    const reconcile = async () => {
      const finalized = finalizedRef.current
      if (!finalized || pausedForSplitRef.current) return
      try {
        const response = await api.listTrainingSnapshots()
        if (cancelled) return
        const matching = response.snapshots
          .filter((snapshot) => (
            snapshot.specification_id === finalized.specificationId
            && snapshot.specification_digest === finalized.specificationDigest
          ))
          .sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at))[0]

        const diagnosticSignature = matching
          ? `${finalized.specificationId}|${matching.snapshot_id}|${matching.state}|${matching.updated_at}`
          : `${finalized.specificationId}|no-snapshot`
        if (diagnosticSignature !== lastDiagnosticSignatureRef.current) {
          lastDiagnosticSignatureRef.current = diagnosticSignature
          writeUxDiagnostic({
            event: matching ? 'backend-snapshot-reconciled' : 'backend-snapshot-not-found',
            specification_id: finalized.specificationId,
            specification_digest: finalized.specificationDigest,
            snapshot_id: matching?.snapshot_id ?? null,
            snapshot_state: matching?.state ?? null,
            current_snapshot_ready: matching?.state === 'READY',
            source: 'backend-registry',
          })
        }

        if (!matching) return

        window.dispatchEvent(new CustomEvent<TrainerWorkflowDetail>(TRAINER_WORKFLOW_EVENT, {
          detail: {
            type: 'specification-finalized',
            specificationId: finalized.specificationId,
            specificationDigest: finalized.specificationDigest,
          },
        }))
        window.dispatchEvent(new CustomEvent<TrainerWorkflowDetail>(TRAINER_WORKFLOW_EVENT, {
          detail: {
            type: 'snapshot-state',
            snapshotId: matching.snapshot_id,
            specificationId: matching.specification_id,
            state: matching.state,
          },
        }))
      } catch (error) {
        const diagnosticSignature = `error|${String(error)}`
        if (diagnosticSignature !== lastDiagnosticSignatureRef.current) {
          lastDiagnosticSignatureRef.current = diagnosticSignature
          writeUxDiagnostic({
            event: 'backend-reconciliation-error',
            specification_id: finalized.specificationId,
            specification_digest: finalized.specificationDigest,
            reason: String(error),
            source: 'backend-registry',
          })
        }
      }
    }

    void reconcile()
    const timer = window.setInterval(() => { void reconcile() }, 1000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [])

  return null
}

export default function TrainerPageV2Scrollable() {
  const navigate = useNavigate()
  const location = useLocation()
  const humanLoopHandoff = readHumanLoopHandoff()
  const [workspace, setWorkspace] = useState<'trainer' | 'snapshots'>('trainer')
  const [trainerRevision, setTrainerRevision] = useState(0)
  const directRunId = useMemo(() => directRunIdFromSearch(location.search), [location.search])
  const [hasRecoveryData, setHasRecoveryData] = useState(false)

  useEffect(() => {
    if (humanLoopHandoff || directRunId) return
    let active = true
    const refresh = async () => {
      try {
        const [runResponse, snapshotResponse] = await Promise.all([
          api.listTrainingRuns(),
          api.listTrainingSnapshots(),
        ])
        if (!active) return
        const hasRecoverableRun = runResponse.runs.some((run) => run.retryable && RETRYABLE_RUN_STATES.has(run.status))
        setHasRecoveryData(snapshotResponse.snapshots.length > 0 || hasRecoverableRun)
      } catch {
        // The main Trainer remains usable; this optional recovery entry simply
        // stays hidden until the backend can prove there is recovery data.
      }
    }
    void refresh()
    const onResync = () => { void refresh() }
    window.addEventListener(TRAINER_RESYNC_EVENT, onResync)
    return () => {
      active = false
      window.removeEventListener(TRAINER_RESYNC_EVENT, onResync)
    }
  }, [directRunId, humanLoopHandoff])

  return (
    <div className={`trainer-scroll-frame h-full min-h-0 overflow-y-auto overflow-x-hidden overscroll-contain ${humanLoopHandoff ? 'human-loop-handoff-locked' : ''}`}>
      <style>{`
        .trainer-scroll-frame > div {
          overflow-x: clip !important;
        }

        .trainer-stage-5.trainer-current-snapshot-ready
          [role="tabpanel"] > .space-y-4 > *:has(#local-training-heading) {
          display: block !important;
        }

        .trainer-stage-5.trainer-current-snapshot-ready.show-quick-check
          [role="tabpanel"] > .space-y-4 > *:has(#local-execution-heading) {
          display: block !important;
        }

        div:has(> .legacy-trainer-shell.trainer-stage-5)
          > .sticky.bottom-3 [role="status"] {
          display: none !important;
        }

        .trainer-preparation-progress-active
          .trainer-scroll-frame .sticky.bottom-3 [role="status"][aria-live="polite"] {
          display: none !important;
        }

        .trainer-preparation-progress-active
          .legacy-trainer-shell.trainer-stage-4
          section:has(#training-snapshot-heading) [role="status"] {
          display: none !important;
        }

        div:has(> .legacy-trainer-shell.trainer-stage-4 .trainer-snapshot-active)
          > .sticky.bottom-3 [role="status"],
        div:has(> .legacy-trainer-shell.trainer-stage-4 .trainer-snapshot-active)
          > .sticky.bottom-3 > .flex.items-center.justify-between > div {
          display: none !important;
        }

        /* Frozen Human Loop membership is immutable. The source selector and
           individual checkboxes are already disabled by TrainingDataPanel; hide
           the generic bulk mutation controls as a second fail-closed guard. */
        .human-loop-handoff-locked [data-testid="training-bulk-actions"],
        .human-loop-handoff-locked [data-testid="training-subset-actions"] {
          display: none !important;
        }
      `}</style>

      <HumanLoopTrainerPolicy />
      {directRunId ? (
        <div className="mx-auto w-full max-w-[1280px] px-3 py-4 sm:px-5 sm:py-6">
          <TrainingResultsWorkspace runId={directRunId} onClose={() => navigate('/trainer')} />
        </div>
      ) : !humanLoopHandoff && workspace === 'snapshots' ? (
        <SnapshotWorkspace onBack={() => setWorkspace('trainer')} />
      ) : (
        <>
          {humanLoopHandoff && (
            <div className="border-b border-blue-900/60 bg-blue-950/20 px-3 py-2.5 sm:px-5">
              <div className="mx-auto max-w-[1280px] text-sm text-blue-100">
                <strong>Human Loop candidate training.</strong> The frozen feedback dataset, YOLO11 Segmentation family, and exact parent checkpoint are locked for this handoff.
              </div>
            </div>
          )}

          <TrainerWorkflowReconciler />
          <TrainerPreparationProgress />
          <TrainerPageV2 key={trainerRevision} />

          {!humanLoopHandoff && hasRecoveryData && (
            <div className="mx-auto w-full max-w-[1280px] px-3 pb-8 sm:px-5">
              <details className="rounded-xl border border-gray-700/80 bg-gray-800/45">
                <summary className="cursor-pointer list-none px-4 py-3 text-sm font-medium text-gray-300 hover:text-gray-100">
                  Recovery & prepared training data
                  <span className="ml-2 text-xs font-normal text-gray-500">Open only when you need to resume previous work.</span>
                </summary>
                <div className="border-t border-gray-700/80 p-3 sm:p-4">
                  <div className="flex flex-col gap-3 rounded-xl border border-gray-700 bg-gray-900/35 p-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-gray-100">Use an existing training snapshot</p>
                      <p className="mt-0.5 text-xs leading-5 text-gray-400">Open a verified snapshot directly, or continue a preparation that was interrupted.</p>
                    </div>
                    <button
                      type="button"
                      className="btn-secondary min-h-11 shrink-0 px-4"
                      onClick={() => setWorkspace('snapshots')}
                    >
                      Open snapshots
                    </button>
                  </div>
                  <div className="mt-3">
                    <TrainingRecoveryPanel onRestarted={() => setTrainerRevision((value) => value + 1)} />
                  </div>
                </div>
              </details>
            </div>
          )}
        </>
      )}
    </div>
  )
}
