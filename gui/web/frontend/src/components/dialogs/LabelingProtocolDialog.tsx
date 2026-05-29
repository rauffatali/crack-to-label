import ModalShell from './ModalShell'

type RuleCard = {
  label: string
  title: string
  guidance: string
  review?: string
}

const CORE_CLASSES: RuleCard[] = [
  {
    label: 'crack.fatigue',
    title: 'Fatigue / alligator cracking',
    guidance: 'Interconnected, load-related cracking, commonly in wheel paths. Mark the affected cracked region rather than every tiny internal crack.',
    review: 'Check against block cracking when the pattern is broad rectangular blocks rather than wheel-path alligator structure.',
  },
  {
    label: 'crack.block',
    title: 'Block cracking',
    guidance: 'Rectangular or block-like connected cracking. Treat the block-cracked region as the annotation target.',
    review: 'Do not merge with fatigue cracking unless the load-related alligator cue is visually clear.',
  },
  {
    label: 'crack.longitudinal',
    title: 'Longitudinal cracking',
    guidance: 'Cracks predominantly parallel to the road centerline or traffic direction. Use a thin polygon or tight box around the visible crack body.',
  },
  {
    label: 'crack.transverse',
    title: 'Transverse cracking',
    guidance: 'Cracks predominantly perpendicular to traffic direction. Keep separate from concrete joints unless visible crack damage is present.',
  },
  {
    label: 'crack.edge',
    title: 'Edge cracking',
    guidance: 'Cracking near and interacting with the pavement edge or shoulder. Use this only when the road edge relationship is visible.',
  },
  {
    label: 'crack.reflective',
    title: 'Reflection cracking',
    guidance: 'Cracking in asphalt overlay that follows underlying concrete joints. Use review when the joint-reflection evidence is not clear.',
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
  },
  {
    label: 'repair.patch',
    title: 'Patch',
    guidance: 'Visible removed, replaced, or added pavement material. Annotate the repair area separately from potholes or cracks unless they remain visibly exposed.',
  },
  {
    label: 'repair.patch_deteriorated',
    title: 'Deteriorated patch',
    guidance: 'Patch area with visible cracking, edge failure, settlement, pothole formation, or failed repair. Keep separate from intact repair patches.',
  },
  {
    label: 'repair.sealed',
    title: 'Sealing / crack sealant',
    guidance: 'Use when sealant or sealing material is visibly present on a crack, joint, or surface-treatment pattern.',
    review: 'If only sealant is visible and the underlying damage is unknown, keep repair.sealed and set needs_review=true.',
  },
  {
    label: 'deformation.rutting',
    title: 'Rutting',
    guidance: 'Longitudinal wheel-path depression. Since RGB-only images can be weak evidence, mark for review unless the deformation is visually reliable.',
  },
  {
    label: 'deformation.shoving',
    title: 'Shoving / corrugation',
    guidance: 'Localized displacement or wave-like pavement deformation. Use only with strong visual evidence.',
  },
  {
    label: 'surface.raveling',
    title: 'Raveling / fretting',
    guidance: 'Loss of binder, fines, or aggregate producing rough or pitted surface texture. Needs strict visual consistency.',
  },
  {
    label: 'surface.bleeding',
    title: 'Bleeding / flushing',
    guidance: 'Excess bituminous binder, often shiny or dark. Treat cautiously because lighting and wetness can mimic it.',
  },
]

const CONDITIONAL_CLASSES: RuleCard[] = [
  {
    label: 'edge.deterioration',
    title: 'Edge deterioration / dropoff',
    guidance: 'Damage or elevation difference at the lane or shoulder boundary. Include only when the edge defect is a target and visible.',
  },
  {
    label: 'joint.seal_damage',
    title: 'Joint seal damage',
    guidance: 'Concrete-specific joint damage such as failed seals or joint seal loss. Use only for concrete pavement workflows.',
  },
  {
    label: 'joint.spalling',
    title: 'Joint spalling',
    guidance: 'Concrete-specific chipping or breaking along slab joint edges. Use only when the joint is visible and the distress is clear.',
  },
  {
    label: 'surface.scaling',
    title: 'Scaling / map cracking',
    guidance: 'Concrete-specific surface defect. Use only when scaling or map-like cracking is visible and consistent.',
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
    family: 'Patch / repair deterioration',
    low: 'Patch mostly intact with minor edge defects.',
    medium: 'Visible cracking, edge failure, or settlement.',
    high: 'Severe patch breakup, pothole formation, or failed repair.',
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

function RuleGrid({ cards }: { cards: RuleCard[] }) {
  return (
    <div className="grid gap-2 md:grid-cols-2">
      {cards.map((item) => (
        <section key={item.label} className="rounded border border-gray-700/70 bg-gray-900/40 p-3">
          <div className="flex items-start justify-between gap-2">
            <h3 className="text-sm font-semibold text-gray-100">{item.title}</h3>
            <span className="shrink-0 rounded bg-blue-950/60 px-1.5 py-0.5 font-mono text-[10px] text-blue-200">
              {item.label}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-5 text-gray-300">{item.guidance}</p>
          {item.review && <p className="mt-2 text-xs leading-5 text-amber-200/90">{item.review}</p>}
        </section>
      ))}
    </div>
  )
}

export default function LabelingProtocolDialog({ onClose }: { onClose: () => void }) {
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
          <RuleGrid cards={CORE_CLASSES} />
        </section>

        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-gray-500">Conditional Classes</h3>
          <RuleGrid cards={CONDITIONAL_CLASSES} />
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
    </ModalShell>
  )
}
