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
      `}</style>
      <TrainerPageV2 />
    </div>
  )
}
