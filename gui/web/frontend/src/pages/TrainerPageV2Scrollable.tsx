import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { api } from '../api/client'
import {
  TRAINER_ACTIVITY_EVENT,
  TRAINER_WORKFLOW_EVENT,
  type TrainerActivityDetail,
  type TrainerWorkflowDetail,
} from '../api/installTrainerHttpPolicy'
import WorkflowStatusCard from '../components/miirag/WorkflowStatusCard'
import SnapshotWorkspace from '../components/trainer/SnapshotWorkspace'
import TrainerPreparationProgress from '../components/trainer/TrainerPreparationProgress'
import TrainingRecoveryPanel from '../components/trainer/TrainingRecoveryPanel'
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

function writeUxDiagnostic(payload: Record<string, unknown>): void {
  void fetch('/api/trainer/ux-diagnostics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => undefined)
}

/**
 * A Human Loop adaptation is lineage-sensitive: the resulting run must point
 * to the exact parent checkpoint frozen in the handoff. The legacy Trainer
 * chooses the first compatible checkpoint, so while a handoff is active we
 * order only that trusted checkpoint first. No checkpoint content or registry
 * state is modified, and normal Trainer sessions keep their original ordering.
 */
function HumanLoopCheckpointPolicy() {
  useLayoutEffect(() => {
    const handoff = readHumanLoopHandoff()
    if (!handoff) return
    const original = api.getTrainingBaseCheckpoints
    api.getTrainingBaseCheckpoints = (async (...args: Parameters<typeof original>) => {
      const response = await original(...args)
      if (args[0] !== 'yolo11-segmentation') return response
      const parentId = handoff.parent_checkpoint_registry_id
      const checkpoints = [...response.checkpoints].sort((left, right) => {
        const leftParent = left.registry_id === parentId ? 0 : 1
        const rightParent = right.registry_id === parentId ? 0 : 1
        return leftParent - rightParent
      })
      writeUxDiagnostic({
        event: 'human-loop-parent-checkpoint-policy',
        handoff_id: handoff.handoff_id,
        parent_checkpoint_found: checkpoints.some((item) => item.registry_id === parentId),
        source: 'durable-human-loop-handoff',
      })
      return { ...response, checkpoints }
    }) as typeof api.getTrainingBaseCheckpoints
    return () => {
      api.getTrainingBaseCheckpoints = original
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
  const [workspace, setWorkspace] = useState<'trainer' | 'snapshots'>('trainer')
  const [trainerRevision, setTrainerRevision] = useState(0)

  return (
    <div className="trainer-scroll-frame h-full min-h-0 overflow-y-auto overflow-x-hidden overscroll-contain">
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

        /* During the expensive pre-copy validation, the fixed preparation HUD
           has real image counters. Hide the snapshot panel's timer-only fallback
           so the user sees one authoritative progress source. */
        .trainer-preparation-progress-active
          .legacy-trainer-shell.trainer-stage-4
          section:has(#training-snapshot-heading) [role="status"] {
          display: none !important;
        }

        /* The snapshot panel owns status while its backend worker is active.
           Do not repeat an outdated create-snapshot instruction in the footer. */
        div:has(> .legacy-trainer-shell.trainer-stage-4 .trainer-snapshot-active)
          > .sticky.bottom-3 [role="status"],
        div:has(> .legacy-trainer-shell.trainer-stage-4 .trainer-snapshot-active)
          > .sticky.bottom-3 > .flex.items-center.justify-between > div {
          display: none !important;
        }
      `}</style>

      <HumanLoopCheckpointPolicy />
      {workspace === 'snapshots' ? (
        <SnapshotWorkspace onBack={() => setWorkspace('trainer')} />
      ) : (
        <>
          <div className="border-b border-gray-800 bg-gray-900 px-3 pt-3 sm:px-5">
            <div className="mx-auto max-w-[1280px] space-y-3 pb-3">
              <WorkflowStatusCard compact hideWhenUnavailable />
              <div className="flex flex-col gap-2 rounded-xl border border-gray-700 bg-gray-800/55 p-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <p className="text-sm font-medium text-gray-100">Already prepared training data?</p>
                  <p className="mt-0.5 text-xs leading-5 text-gray-400">Resume an interrupted snapshot or train directly from a verified one.</p>
                </div>
                <button
                  type="button"
                  className="btn-secondary min-h-11 shrink-0 px-4"
                  onClick={() => setWorkspace('snapshots')}
                >
                  Train from existing snapshot
                </button>
              </div>
            </div>
          </div>
          <TrainingRecoveryPanel onRestarted={() => setTrainerRevision((value) => value + 1)} />
          <TrainerWorkflowReconciler />
          <TrainerPreparationProgress />
          <TrainerPageV2 key={trainerRevision} />
        </>
      )}
    </div>
  )
}
