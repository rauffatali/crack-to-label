import { useEffect, useLayoutEffect, useRef } from 'react'

import { api } from '../api/client'
import {
  TRAINER_ACTIVITY_EVENT,
  TRAINER_WORKFLOW_EVENT,
  type TrainerActivityDetail,
  type TrainerWorkflowDetail,
} from '../api/installTrainerHttpPolicy'
import TrainerPreparationProgress from '../components/trainer/TrainerPreparationProgress'
import TrainerPageV2 from './TrainerPageV2'

type FinalizedIdentity = {
  specificationId: string
  specificationDigest: string
}

function writeUxDiagnostic(payload: Record<string, unknown>): void {
  void fetch('/api/trainer/ux-diagnostics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => undefined)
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
        // Never reconcile an older snapshot while a changed configuration is
        // being recomputed. A same-digest split response re-announces the
        // finalized specification and safely resumes reconciliation.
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

        // Re-announce the authoritative pair every poll. This is intentional:
        // if the outer wizard was remounted or cleared by a harmless refresh,
        // the next reconciliation heals it without asking the user to repeat
        // finalization or snapshot creation.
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
  return (
    <div className="trainer-scroll-frame h-full min-h-0 overflow-y-auto overflow-x-hidden overscroll-contain">
      <style>{`
        /* TrainerPageV2 clips horizontal overflow itself. overflow-x-hidden
           on that inner page can become a competing scroll container and
           prevent position: sticky from following this real vertical frame. */
        .trainer-scroll-frame > div {
          overflow-x: clip !important;
        }

        /* The guided surface must target Trainer areas semantically, not by
           fragile nth-child positions. Conditional preparation panels can
           otherwise make the real training section disappear. */
        .trainer-stage-5.trainer-current-snapshot-ready
          [role="tabpanel"] > .space-y-4 > *:has(#local-training-heading) {
          display: block !important;
        }

        .trainer-stage-5.trainer-current-snapshot-ready.show-quick-check
          [role="tabpanel"] > .space-y-4 > *:has(#local-execution-heading) {
          display: block !important;
        }

        /* Once Train is open, a late split-planning refresh is background
           housekeeping. Do not surface it as the user's active task. */
        div:has(> .legacy-trainer-shell.trainer-stage-5)
          > .sticky.bottom-3 [role="status"] {
          display: none !important;
        }

        /* The dedicated progress HUD carries real backend counters/timing for
           split/finalization. Hide the older generic inline spinner while it
           is active so users see one consistent source of truth. */
        .trainer-preparation-progress-active
          .trainer-scroll-frame .sticky.bottom-3 [role="status"][aria-live="polite"] {
          display: none !important;
        }
      `}</style>
      <TrainerWorkflowReconciler />
      <TrainerPreparationProgress />
      <TrainerPageV2 />
    </div>
  )
}
