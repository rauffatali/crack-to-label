import TrainerPreparationProgress from '../components/trainer/TrainerPreparationProgress'
import TrainerPageV2 from './TrainerPageV2'

export default function TrainerPageV2Scrollable() {
  return (
    <div className="trainer-scroll-frame h-full min-h-0 overflow-y-auto overflow-x-hidden overscroll-contain">
      <style>{`
        /* TrainerPageV2 clips horizontal overflow itself. `overflow-x-hidden`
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
      <TrainerPreparationProgress />
      <TrainerPageV2 />
    </div>
  )
}