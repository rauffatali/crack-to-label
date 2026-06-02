import { useState } from 'react'
import ModalShell from './ModalShell'

type SampleImage = {
  src: string
  alt: string
}

type RuleCard = {
  label: string
  title: string
  guidance: string
  review?: string
  sampleImages?: SampleImage[]
}

const CORE_CLASSES: RuleCard[] = [
  {
    label: 'crack.fatigue',
    title: 'Fatigue / alligator cracking',
    guidance: 'Interconnected, load-related cracking, commonly in wheel paths. Mark the affected cracked region rather than every tiny internal crack.',
    review: 'Check against block cracking when the pattern is broad rectangular blocks rather than wheel-path alligator structure.',
    sampleImages: [{ src: '/protocol-samples/crack-fatigue-1.jpg', alt: 'Fatigue / alligator cracking samples' }],
  },
  {
    label: 'crack.block',
    title: 'Block cracking',
    guidance: 'Rectangular or block-like connected cracking. Treat the block-cracked region as the annotation target.',
    review: 'Do not merge with fatigue cracking unless the load-related alligator cue is visually clear.',
    sampleImages: [{ src: '/protocol-samples/crack-block-1.jpg', alt: 'Block cracking samples' }],
  },
  {
    label: 'crack.longitudinal',
    title: 'Longitudinal cracking',
    guidance: 'Cracks predominantly parallel to the road centerline or traffic direction. Use a thin polygon or tight box around the visible crack body.',
    sampleImages: [{ src: '/protocol-samples/crack-longitudinal-1.jpg', alt: 'Longitudinal cracking samples' }],
  },
  {
    label: 'crack.transverse',
    title: 'Transverse cracking',
    guidance: 'Cracks predominantly perpendicular to traffic direction. Keep separate from concrete joints unless visible crack damage is present.',
    sampleImages: [
      { src: '/protocol-samples/crack-transverse-1.jpg', alt: 'Transverse cracking diagram sample' },
      { src: '/protocol-samples/crack-transverse-2.jpg', alt: 'Transverse cracking photo samples' },
    ],
  },
  {
    label: 'crack.edge',
    title: 'Edge cracking',
    guidance: 'Cracking near and interacting with the pavement edge or shoulder. Use this only when the road edge relationship is visible.',
    sampleImages: [{ src: '/protocol-samples/crack-edge-1.jpg', alt: 'Edge cracking samples' }],
  },
  {
    label: 'crack.reflective',
    title: 'Reflection cracking',
    guidance: 'Cracking in asphalt overlay that follows underlying concrete joints. Use review when the joint-reflection evidence is not clear.',
    sampleImages: [{ src: '/protocol-samples/crack-reflective-1.jpg', alt: 'Reflection cracking samples' }],
  },
  {
    label: 'crack.diagonal',
    title: 'Diagonal / oblique crack',
    guidance: 'Use only when the crack is clearly diagonal. Otherwise classify it as longitudinal or transverse.',
    review: 'Optional / secondary class; keep for cases that are clearly diagonal and not better explained as another crack type.',
  },
  {
    label: 'pothole',
    title: 'Pothole',
    guidance: 'Bowl-shaped hole or depression with pavement surface loss. Prefer polygon or mask geometry; use one instance per distinct cavity.',
    review: 'Check against deteriorated patch when the damage is inside or caused by a repair area.',
    sampleImages: [{ src: '/protocol-samples/pothole-1.jpg', alt: 'Pothole samples' }],
  },
  {
    label: 'repair.patch',
    title: 'Patch',
    guidance: 'Visible removed, replaced, or added pavement material. Annotate the repair area separately from potholes or cracks unless they remain visibly exposed.',
    review: 'Use repair_condition as metadata to distinguish intact, deteriorated, or failed patch cases.',
    sampleImages: [{ src: '/protocol-samples/repair-patch-1.jpg', alt: 'Patch repair samples' }],
  },
  {
    label: 'repair.sealed',
    title: 'Sealing / crack sealant',
    guidance: 'Use when sealant or sealing material is visibly present on a crack, joint, or surface-treatment pattern.',
    review: 'Use for visible sealant/crack sealing when repair evidence is a target. If crack type is identifiable, add crack.* as metadata. Set repair_condition.',
    sampleImages: [{ src: '/protocol-samples/repair-sealed-1.jpg', alt: 'Sealing / crack sealant samples' }],
  },
  {
    label: 'deformation.rutting',
    title: 'Rutting',
    guidance: 'Longitudinal wheel-path depression. Since RGB-only images can be weak evidence, mark for review unless the deformation is visually reliable.',
    sampleImages: [{ src: '/protocol-samples/deformation-rutting-1.jpg', alt: 'Rutting samples' }],
  },
  {
    label: 'deformation.shoving',
    title: 'Shoving / corrugation',
    guidance: 'Localized displacement or wave-like pavement deformation. Use only with strong visual evidence.',
    sampleImages: [
      { src: '/protocol-samples/deformation-shoving-1.jpg', alt: 'Shoving / corrugation diagram sample' },
      { src: '/protocol-samples/deformation-shoving-2.jpg', alt: 'Shoving / corrugation photo samples' },
    ],
  },
  {
    label: 'surface.raveling',
    title: 'Raveling / fretting',
    guidance: 'Loss of binder, fines, or aggregate producing rough or pitted surface texture. Needs strict visual consistency.',
    sampleImages: [{ src: '/protocol-samples/surface-raveling-1.jpg', alt: 'Raveling / fretting samples' }],
  },
  {
    label: 'surface.bleeding',
    title: 'Bleeding / flushing',
    guidance: 'Excess bituminous binder, often shiny or dark. Treat cautiously because lighting and wetness can mimic it.',
    sampleImages: [{ src: '/protocol-samples/surface-bleeding-1.jpg', alt: 'Bleeding / flushing samples' }],
  },
]

const CONDITIONAL_CLASSES: RuleCard[] = [
  {
    label: 'edge.deterioration',
    title: 'Edge deterioration / dropoff',
    guidance: 'Damage or elevation difference at the lane or shoulder boundary. Include only when the edge defect is a target and visible.',
    sampleImages: [{ src: '/protocol-samples/edge-deterioration-1.jpg', alt: 'Edge deterioration / dropoff samples' }],
  },
  {
    label: 'joint.seal_damage',
    title: 'Joint seal damage',
    guidance: 'Concrete-specific joint damage such as failed seals or joint seal loss. Use only for concrete pavement workflows.',
    sampleImages: [{ src: '/protocol-samples/joint-seal-damage-1.jpg', alt: 'Joint seal damage samples' }],
  },
  {
    label: 'joint.spalling',
    title: 'Joint spalling',
    guidance: 'Concrete-specific chipping or breaking along slab joint edges. Use only when the joint is visible and the distress is clear.',
    sampleImages: [
      { src: '/protocol-samples/joint-spalling-1.jpg', alt: 'Longitudinal joint spalling samples' },
      { src: '/protocol-samples/joint-spalling-2.jpg', alt: 'Transverse joint spalling samples' },
    ],
  },
  {
    label: 'surface.scaling',
    title: 'Scaling / map cracking',
    guidance: 'Concrete-specific surface defect. Use only when scaling or map-like cracking is visible and consistent.',
    sampleImages: [{ src: '/protocol-samples/surface-scaling-1.jpg', alt: 'Scaling / map cracking samples' }],
  },
]

const SEVERITY_ROWS = [
  {
    family: 'Cracking',
    low: 'Thin or limited extent, little or no branching.',
    medium: 'Clear crack with moderate width, branching, or connected length.',
    high: 'Wide, dense, heavily branched, or associated with breakup.',
  },
  {
    family: 'Fatigue cracking',
    low: 'Early interconnected cracking in a small affected region.',
    medium: 'Clear network pattern over a moderate area.',
    high: 'Dense cracking with loose pieces, breakup, or severe surface failure.',
  },
  {
    family: 'Pothole',
    low: 'Small or shallow visible cavity.',
    medium: 'Moderate cavity with clear edge and surface loss.',
    high: 'Large or deep cavity with safety or maintenance concern.',
  },
  {
    family: 'Patch / sealed repair condition',
    low: 'Repair material mostly intact, with minor edge defects or intact sealant.',
    medium: 'Visible patch cracking, sealant deterioration, edge failure, or settlement.',
    high: 'Severe patch breakup, failed sealant, pothole formation, or failed repair.',
  },
  {
    family: 'Raveling / surface loss',
    low: 'Light aggregate loss or texture change.',
    medium: 'Noticeable material loss over a visible area.',
    high: 'Severe material loss, roughness, or widespread disintegration.',
  },
  {
    family: 'Rutting / deformation',
    low: 'Slight wheel-path depression visible.',
    medium: 'Clear deformation in the wheel path.',
    high: 'Severe depression or deformation likely affecting ride or safety.',
  },
]

const APPLY_ROWS = [
  {
    rule: 'Label structure',
    guidance: 'Use the class label plus geometry and attributes. Keep severity out of the class name.',
  },
  {
    rule: 'Uncertainty',
    guidance: 'When the class or severity is uncertain, set severity to unknown, enable review, and record candidate classes.',
  },
  {
    rule: 'Source labels',
    guidance: 'Original dataset labels are hints only. Final labels should follow visible evidence and the unified taxonomy.',
  },
  {
    rule: 'Non-damage cues',
    guidance: 'Do not label lane markings, tar streaks, shadows, or water as pavement damage.',
  },
]

const REVIEW_ROWS = [
  {
    trigger: 'Unclear subtype',
    action: 'Subtype cannot be confidently determined.',
  },
  {
    trigger: 'Weak evidence',
    action: 'Damage existence is uncertain or image quality prevents reliable annotation.',
  },
  {
    trigger: 'Conditional label',
    action: 'Classes such as rutting, bleeding, edge dropoff, or concrete-only joint distress are weak from image evidence.',
  },
  {
    trigger: 'Source conflict',
    action: 'Original labels conflict with visible evidence.',
  },
]

function RuleGrid({
  cards,
  onOpenSamples,
}: {
  cards: RuleCard[]
  onOpenSamples: (card: RuleCard) => void
}) {
  return (
    <div className="grid gap-2 md:grid-cols-2">
      {cards.map((item) => (
        <section key={item.label} className="flex flex-col rounded border border-gray-700/70 bg-gray-900/40 p-3">
          <div className="flex items-start justify-between gap-2">
            <h3 className="text-sm font-semibold text-gray-100">{item.title}</h3>
            <span className="shrink-0 rounded bg-blue-950/60 px-1.5 py-0.5 font-mono text-[10px] text-blue-200">
              {item.label}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-5 text-gray-300">{item.guidance}</p>
          {item.review && <p className="mt-2 text-xs leading-5 text-amber-200/90">{item.review}</p>}
          {item.sampleImages?.length ? (
            <div className="mt-auto flex justify-end pt-3">
              <button
                type="button"
                className="rounded border border-blue-900/60 bg-blue-950/30 px-2 py-1 text-[11px] font-medium text-blue-200 transition-colors hover:border-blue-700 hover:bg-blue-900/40 hover:text-blue-100"
                onClick={() => onOpenSamples(item)}
                aria-label={`See samples for ${item.title}`}
              >
                Samples
              </button>
            </div>
          ) : null}
        </section>
      ))}
    </div>
  )
}

export default function LabelingProtocolDialog({ onClose }: { onClose: () => void }) {
  const [sampleCard, setSampleCard] = useState<RuleCard | null>(null)
  const [sampleZoom, setSampleZoom] = useState(1)
  const openSamples = (card: RuleCard) => {
    setSampleCard(card)
    setSampleZoom(1)
  }

  return (
    <ModalShell title="Labeling Protocol Guidance" onClose={onClose} widthClass="w-[min(980px,95vw)]">
      <div className="space-y-5 text-sm text-gray-300">
        <section className="rounded border border-blue-900/50 bg-blue-950/20 p-3">
          <h3 className="text-sm font-semibold text-blue-100">How to apply it here</h3>
          <div className="mt-2 overflow-hidden rounded border border-blue-900/40">
            <table className="w-full border-collapse text-xs">
              <tbody>
                {APPLY_ROWS.map((row) => (
                  <tr key={row.rule} className="border-t border-blue-900/40 first:border-t-0 align-top">
                    <td className="w-36 bg-blue-950/30 px-3 py-2 font-medium text-blue-100">{row.rule}</td>
                    <td className="px-3 py-2 leading-5 text-gray-300">{row.guidance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-gray-500">Core Target Classes</h3>
          <RuleGrid cards={CORE_CLASSES} onOpenSamples={openSamples} />
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-gray-500">Conditional Classes</h3>
          <RuleGrid cards={CONDITIONAL_CLASSES} onOpenSamples={openSamples} />
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-gray-500">Annotation Formats</h3>
          <div className="grid gap-3 lg:grid-cols-3">
            <div className="rounded border border-gray-700/70 bg-gray-900/40 p-3">
              <h3 className="text-sm font-semibold text-gray-100">Bounding Boxes</h3>
              <p className="mt-1.5 text-xs leading-5">Draw the tightest box around the visible damage instance or region. Use one box per distinct instance and avoid large boxes that include clean pavement.</p>
            </div>
            <div className="rounded border border-gray-700/70 bg-gray-900/40 p-3">
              <h3 className="text-sm font-semibold text-gray-100">Polygons / Masks</h3>
              <p className="mt-1.5 text-xs leading-5">Draw one mask per distinct physical damage instance or connected distress region. Use ignore regions when the surface cannot be judged.</p>
            </div>
            <div className="rounded border border-gray-700/70 bg-gray-900/40 p-3">
              <h3 className="text-sm font-semibold text-gray-100">Split / Merge</h3>
              <p className="mt-1.5 text-xs leading-5">Separate disconnected cracks and distinct potholes. Keep branching crack structures together when physically connected.</p>
            </div>
          </div>
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-gray-500">Severity Reference</h3>
          <div className="overflow-x-auto rounded border border-gray-700/70">
            <table className="min-w-[720px] w-full border-collapse text-xs">
              <thead className="bg-gray-900/80 text-gray-400">
                <tr>
                  <th className="px-3 py-2 text-left font-semibold">Family</th>
                  <th className="px-3 py-2 text-left font-semibold">Low</th>
                  <th className="px-3 py-2 text-left font-semibold">Medium</th>
                  <th className="px-3 py-2 text-left font-semibold">High</th>
                </tr>
              </thead>
              <tbody>
                {SEVERITY_ROWS.map((row) => (
                  <tr key={row.family} className="border-t border-gray-700/70 align-top">
                    <td className="px-3 py-2 font-medium text-gray-200">{row.family}</td>
                    <td className="px-3 py-2 leading-5">{row.low}</td>
                    <td className="px-3 py-2 leading-5">{row.medium}</td>
                    <td className="px-3 py-2 leading-5">{row.high}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="rounded border border-amber-900/50 bg-amber-950/20 p-3">
          <h3 className="text-sm font-semibold text-amber-100">Review Triggers</h3>
          <div className="mt-2 overflow-hidden rounded border border-amber-900/40">
            <table className="w-full border-collapse text-xs">
              <tbody>
                {REVIEW_ROWS.map((row) => (
                  <tr key={row.trigger} className="border-t border-amber-900/40 first:border-t-0 align-top">
                    <td className="w-36 bg-amber-950/30 px-3 py-2 font-medium text-amber-100">{row.trigger}</td>
                    <td className="px-3 py-2 leading-5 text-gray-300">{row.action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
      {sampleCard?.sampleImages?.length ? (
        <div
          className="fixed bottom-5 right-5 z-[3000] flex max-h-[72vh] w-[min(560px,calc(100vw-40px))] flex-col overflow-hidden rounded-md border border-gray-700 bg-gray-900 shadow-2xl"
          role="dialog"
          aria-label={`Samples for ${sampleCard.title}`}
        >
          <div className="flex items-start justify-between gap-3 border-b border-gray-700 px-3 py-2">
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-gray-100">{sampleCard.title}</h3>
              <p className="mt-0.5 truncate font-mono text-[10px] text-blue-200">{sampleCard.label}</p>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                className="btn-secondary px-2 py-1 text-xs"
                onClick={() => setSampleZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
                disabled={sampleZoom <= 0.5}
                aria-label="Zoom samples out"
                title="Zoom out"
              >
                -
              </button>
              <button
                type="button"
                className="btn-secondary min-w-12 px-2 py-1 text-xs"
                onClick={() => setSampleZoom(1)}
                aria-label="Reset sample zoom"
                title="Reset zoom"
              >
                {Math.round(sampleZoom * 100)}%
              </button>
              <button
                type="button"
                className="btn-secondary px-2 py-1 text-xs"
                onClick={() => setSampleZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
                disabled={sampleZoom >= 2.5}
                aria-label="Zoom samples in"
                title="Zoom in"
              >
                +
              </button>
              <button
                type="button"
                className="btn-ghost btn-icon text-gray-400 hover:text-gray-100"
                onClick={() => setSampleCard(null)}
                aria-label="Close samples"
              >
                x
              </button>
            </div>
          </div>
          <div className="space-y-2 overflow-auto p-2">
            {sampleCard.sampleImages.map((sample) => (
              <img
                key={sample.src}
                src={sample.src}
                alt={sample.alt}
                className="max-w-none rounded border border-gray-700 bg-white"
                style={{ width: `${sampleZoom * 100}%` }}
                loading="lazy"
              />
            ))}
          </div>
        </div>
      ) : null}
    </ModalShell>
  )
}
