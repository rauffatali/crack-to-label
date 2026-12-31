import type { TrainerCapabilities } from '../../api/client'
import { effectiveImageSize } from '../../api/trainerResearchSettings'

type Choice = { profile: string; device: string; batch: number; size: number }
export function recommendTraining(cap: TrainerCapabilities | null, model: string,
  profile: string, device: string, count: number, epochs: number): Choice | null {
  if (!cap?.framework_available || !cap.hardware || !Number.isInteger(epochs) || epochs < 1) return null
  const target = cap.models.find(item => item.resource === model && item.checkpoint_supported)
  if (!target) return null
  const limits = cap.limits
  const population = Math.max(2, count)
  const options = Object.entries(cap.profiles).flatMap(([p, ids]) =>
    ids.filter(id => (!profile || profile === p) && (!device || device === id))
      .map(id => ({ profile: p, device: id })))
  options.sort((a, b) => Number(a.device === 'cpu') - Number(b.device === 'cpu') ||
    (cap.devices.find(d => d.id === b.device)?.free_mib ?? 0) - (cap.devices.find(d => d.id === a.device)?.free_mib ?? 0))
  for (const option of options) {
    const cpu = option.device === 'cpu'
    const trusted = option.profile === 'trusted-local-v1'
    const local = trusted && cap.local_research_version === 1
    const extended = !local && cpu && trusted && Boolean(limits.extended_research_epochs) &&
      (epochs > limits.trusted_research_epochs || population > (limits.research_max_images ?? 96))
    const maxEpochs = local ? limits.local_research_epochs ?? 500 : extended ? limits.extended_research_epochs! : trusted ? limits.trusted_research_epochs : limits.strict_research_epochs
    const maxImages = local ? limits.local_research_images ?? 10000 : extended ? limits.extended_research_images! : limits.research_max_images ?? 96
    if (population > maxImages || epochs > maxEpochs ||
        (extended && population * epochs > (limits.extended_research_image_epochs ?? 0))) continue
    const maxBatch = local ? limits.local_research_batch ?? 64 : cpu ? trusted ? limits.cpu_research_batch : limits.strict_research_batch : limits.cuda_research_batch
    const sizes = trusted && (cap.research_settings_version ?? 0) >= 2 ? cap.research_image_sizes ?? [96,128,160] : [96,128,160]
    const gpu = cap.devices.find(d => d.id === option.device)
    const freeRam = cap.hardware.available_memory_bytes
    const freeMib = freeRam == null ? null : freeRam / 1048576
    // Prefer spatial resolution up to 640 on a GPU, 320 on CPU, then batch.
    // These are starting suggestions, not estimates of model accuracy.
    const preferred = cpu ? (cap.hardware.cpu_threads ?? 0) >= 4 ? 320 : 160 : 640
    for (const size of [...sizes].filter(s => s <= preferred).sort((a,b) => b-a)) {
      const pixels = extended ? cap.extended_pixel_epoch_limit : cap.research_pixel_epoch_limit
      if (!local && size > 160 && (!pixels || population * epochs * effectiveImageSize(size)**2 > pixels)) continue
      for (let b = Math.min(maxBatch, Math.max(1, population - 1)); b >= 1; b--) {
        if (cpu) {
          const fits = target.research_cpu_requirements_by_size?.[String(size)]?.[b-1]
          const memory = target.research_cpu_memory_mib_by_size?.[String(size)]?.[b-1]
          if ((fits !== true) || memory == null || freeMib == null || memory + (local ? 2048 : 1024) > freeMib) continue
        } else {
          if (local && cap.local_cuda_policy_version === 1) {
            const estimated = target.local_cuda_estimated_mib_by_size?.[String(size)]?.[b-1]
            // Leave extra slack when suggesting settings; this is advisory only.
            if (estimated == null || !gpu || estimated > (gpu.free_mib ?? 0) * .85) continue
          } else {
            const required = target.research_gpu_requirements_by_size?.[String(size)]?.[b-1]
            if (!required || !gpu || (gpu.total_mib ?? 0) < required[0] || (gpu.free_mib ?? 0) < required[1]) continue
          }
        }
        return { ...option, batch: b, size }
      }
    }
  }
  return null
}

const gib = (bytes: number | null | undefined) => bytes == null ? 'Unknown' : (bytes / 1024**3).toFixed(1) + ' GiB'

export default function TrainerRecommendation({ cap, choice, count, onApply, disabled }: {
  cap: TrainerCapabilities | null; choice: Choice | null; count: number;
  onApply: (choice: Choice) => void; disabled: boolean
}) {
  if (!cap?.hardware) return null
  const detected = cap.devices.filter(d => d.id !== 'cpu')
  return <section aria-label="System-aware recommendation" className="space-y-3 rounded-lg border border-gray-700 bg-gray-900/50 p-4">
    <div className="flex flex-wrap justify-between items-start gap-3">
      <div>
        <h3 className="font-semibold">Recommended for this computer</h3>
        <p className="mt-1 text-xs text-gray-400">Based on detected resources, the chosen model and the current dataset selection. CUDA suggestions are estimates, not measured memory guarantees.</p>
      </div>
      <button type="button" className="btn-secondary" disabled={!choice || disabled} onClick={() => choice && onApply(choice)}>Apply recommendation</button>
    </div>
    <dl className="grid gap-3 sm:grid-cols-3 text-sm">
      <div><dt className="text-xs text-gray-400">CPU threads</dt><dd>{cap.hardware.cpu_threads ?? 'Unknown'}</dd></div>
      <div><dt className="text-xs text-gray-400">System RAM (available / total)</dt><dd>{gib(cap.hardware.available_memory_bytes)} / {gib(cap.hardware.total_memory_bytes)}</dd></div>
      <div><dt className="text-xs text-gray-400">GPU</dt><dd>{detected.length ? detected.map(d => d.label).join('; ') : 'No supported GPU detected'}</dd>
        {detected.map(d => <dd key={d.id} className="text-xs text-gray-400">{gib(d.free_mib == null ? null : d.free_mib * 1048576)} free VRAM</dd>)}</div>
    </dl>
    {choice ? <section aria-label="Suggested training settings" className="space-y-2 rounded-md border border-blue-500/30 bg-blue-950/25 p-3">
      <h4 className="text-sm font-semibold text-gray-200">Suggested training settings</h4>
      <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div><dt className="text-xs text-gray-400">Device</dt><dd className="text-lg font-semibold text-blue-200">{choice.device === 'cpu' ? 'CPU' : 'CUDA'}</dd></div>
        <div><dt className="text-xs text-gray-400">Batch size</dt><dd className="text-lg font-semibold tabular-nums text-blue-200">{choice.batch}</dd></div>
        <div><dt className="text-xs text-gray-400">Image size</dt><dd className="text-lg font-semibold tabular-nums text-blue-200">{choice.size} px</dd></div>
      </dl>
      {!count && <p className="text-xs text-gray-400">Provisional until training images are selected.</p>}
    </section>
      : <p className="text-sm text-amber-200">No fitting recommendation for the current model, compute and dataset settings. Refresh hardware information or adjust the selection.</p>}
    <p className="text-xs text-gray-400">Epochs and learning rate remain your research choices. Applying a suggestion does not start training.</p>
  </section>
}
