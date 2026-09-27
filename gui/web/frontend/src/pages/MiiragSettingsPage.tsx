import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useStore } from '../store'
import {
  getMiiragDashboard,
  miiragErrorMessage,
  updateMiiragProjectConfig,
} from '../api/miirag'
import type {
  MiiragDashboardResponse,
  MiiragOutcome,
  MiiragProjectConfigPatch,
} from '../types/miirag'

type FormState = {
  datasetProfile: string
  datasetPath: string
  enabled: boolean
  threshold: number
  minimumCorrected: number
  eligibleOutcomes: MiiragOutcome[]
  manualPromotion: boolean
  modelFamily: string
  pretrained: string
  trainFraction: number
  validationFraction: number
  testFraction: number
  splitSeed: number
  epochs: number
  imageSize: number
  batchSize: number
  device: string
  workers: number
  adaptationSeed: number
}

function formFromDashboard(dashboard: MiiragDashboardResponse): FormState {
  const config = dashboard.project.resolved
  const human = dashboard.human_loop ?? config.human_loop
  return {
    datasetProfile: config.dataset.profile,
    datasetPath: config.dataset.path ?? '',
    enabled: human.enabled,
    threshold: human.threshold,
    minimumCorrected: human.minimum_corrected,
    eligibleOutcomes: [...human.eligible_outcomes],
    manualPromotion: human.manual_promotion,
    modelFamily: config.model.family,
    pretrained: config.model.pretrained,
    trainFraction: config.baseline_split.train_fraction,
    validationFraction: config.baseline_split.validation_fraction,
    testFraction: config.baseline_split.test_fraction,
    splitSeed: config.baseline_split.seed,
    epochs: config.adaptation.epochs,
    imageSize: config.adaptation.image_size,
    batchSize: config.adaptation.batch_size,
    device: config.adaptation.device,
    workers: config.adaptation.workers ?? 0,
    adaptationSeed: config.adaptation.seed ?? 42,
  }
}

function Section({ title, description, children }: {
  title: string
  description?: string
  children: React.ReactNode
}) {
  return (
    <section className="rounded-lg border border-gray-700 bg-gray-800/70 p-4 shadow-panel">
      <div className="mb-4">
        <h2 className="text-sm font-semibold text-gray-100">{title}</h2>
        {description && <p className="mt-1 text-xs leading-relaxed text-gray-400">{description}</p>}
      </div>
      {children}
    </section>
  )
}

function Label({ text, hint, children }: {
  text: string
  hint?: string
  children: React.ReactNode
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-gray-300">{text}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] leading-relaxed text-gray-500">{hint}</span>}
    </label>
  )
}

function StatusCard({ label, value, detail, good }: {
  label: string
  value: string
  detail?: string
  good?: boolean
}) {
  return (
    <div className="rounded-lg border border-gray-700 bg-gray-800/80 px-4 py-3">
      <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">{label}</div>
      <div className={`mt-1 truncate text-sm font-semibold ${good === true ? 'text-emerald-300' : good === false ? 'text-amber-300' : 'text-gray-100'}`}>
        {value}
      </div>
      {detail && <div className="mt-1 truncate text-[11px] text-gray-500" title={detail}>{detail}</div>}
    </div>
  )
}

const inputClass = 'w-full rounded border border-gray-600 bg-gray-900 px-2.5 py-2 text-sm text-gray-100 outline-none transition focus:border-blue-500 focus:ring-1 focus:ring-blue-500/40'
const checkClass = 'h-4 w-4 rounded border-gray-600 bg-gray-900 text-blue-500 focus:ring-blue-500/40'
const OUTCOMES: { value: MiiragOutcome; label: string; description: string }[] = [
  { value: 'accepted', label: 'Accepted', description: 'Human kept the AI proposal.' },
  { value: 'corrected', label: 'Corrected', description: 'Human edited the AI proposal.' },
  { value: 'redrawn', label: 'Redrawn', description: 'Human substantially replaced the AI proposal.' },
  { value: 'rejected', label: 'Rejected', description: 'Keep for audit only; normally not supervised training data.' },
]

export default function MiiragPage() {
  const navigate = useNavigate()
  const addToast = useStore((s) => s.addToast)
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [form, setForm] = useState<FormState | null>(null)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await getMiiragDashboard()
      setDashboard(data)
      setForm(formFromDashboard(data))
    } catch (err) {
      setError(miiragErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const progress = useMemo(() => {
    const feedback = dashboard?.feedback
    if (!feedback || feedback.threshold <= 0) return 0
    return Math.max(0, Math.min(100, (feedback.eligible_records / feedback.threshold) * 100))
  }, [dashboard])

  const update = <K extends keyof FormState>(key: K, value: FormState[K]) => {
    setForm((current) => current ? { ...current, [key]: value } : current)
  }

  const toggleOutcome = (outcome: MiiragOutcome) => {
    if (!form) return
    const exists = form.eligibleOutcomes.includes(outcome)
    update(
      'eligibleOutcomes',
      exists
        ? form.eligibleOutcomes.filter((item) => item !== outcome)
        : [...form.eligibleOutcomes, outcome],
    )
  }

  const save = async () => {
    if (!form) return
    const sum = form.trainFraction + form.validationFraction + form.testFraction
    if (Math.abs(sum - 1) > 1e-9) {
      addToast('Train, validation and test fractions must sum to 1.0.', 'error', 4000)
      return
    }
    if (form.minimumCorrected > form.threshold) {
      addToast('Minimum corrected cannot be greater than the feedback threshold.', 'error', 4000)
      return
    }
    if (form.eligibleOutcomes.length === 0) {
      addToast('Select at least one eligible feedback outcome.', 'error', 4000)
      return
    }

    const patch: MiiragProjectConfigPatch = {
      dataset_profile: form.datasetProfile,
      dataset_path: form.datasetPath,
      enabled: form.enabled,
      threshold: form.threshold,
      minimum_corrected: form.minimumCorrected,
      eligible_outcomes: form.eligibleOutcomes,
      manual_promotion: form.manualPromotion,
      model_family: form.modelFamily,
      pretrained: form.pretrained,
      train_fraction: form.trainFraction,
      validation_fraction: form.validationFraction,
      test_fraction: form.testFraction,
      split_seed: form.splitSeed,
      epochs: form.epochs,
      image_size: form.imageSize,
      batch_size: form.batchSize,
      device: form.device,
      workers: form.workers,
      adaptation_seed: form.adaptationSeed,
    }

    setSaving(true)
    setError(null)
    try {
      await updateMiiragProjectConfig(patch)
      addToast('MIIRAG configuration saved', 'success', 2500)
      await load()
    } catch (err) {
      const message = miiragErrorMessage(err)
      setError(message)
      addToast(message, 'error', 5000)
    } finally {
      setSaving(false)
    }
  }

  if (loading && !dashboard) {
    return (
      <div className="min-h-screen bg-gray-900 text-gray-300 flex items-center justify-center">
        Loading MIIRAG…
      </div>
    )
  }

  if (!dashboard || !form) {
    return (
      <div className="min-h-screen bg-gray-900 p-6 text-gray-200">
        <div className="mx-auto max-w-3xl rounded-lg border border-red-800 bg-red-950/30 p-4">
          <div className="font-semibold text-red-200">MIIRAG could not load</div>
          <div className="mt-2 text-sm text-red-300">{error || 'Unknown error'}</div>
          <button className="btn-secondary mt-4" onClick={() => void load()}>Retry</button>
        </div>
      </div>
    )
  }

  const resolved = dashboard.project.resolved
  const profile = resolved.dataset_profile
  const human = dashboard.human_loop ?? resolved.human_loop
  const feedback = dashboard.feedback
  const guard = dashboard.capabilities?.feedback_train_split_guard ?? false
  const configuredPath = resolved.dataset.path || 'Not configured'
  const loadedPath = dashboard.dataset_path || 'No dataset loaded'
  const pathMismatch = dashboard.dataset_loaded
    && Boolean(resolved.dataset.path)
    && resolved.dataset.path.toLowerCase() !== (dashboard.dataset_path || '').toLowerCase()

  return (
    <div className="min-h-screen bg-gray-900 text-gray-200">
      <header className="sticky top-0 z-20 border-b border-gray-700 bg-gray-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-5 py-3">
          <button className="btn-secondary" onClick={() => navigate(dashboard.dataset_loaded ? '/annotate' : '/setup')}>
            ← {dashboard.dataset_loaded ? 'Annotate' : 'Setup'}
          </button>
          <div className="min-w-0 flex-1">
            <h1 className="text-base font-semibold text-gray-100">MIIRAG Experiment</h1>
            <p className="truncate text-xs text-gray-500">
              Configure the Human Loop, dataset and adaptation experiment without editing source code.
            </p>
          </div>
          <button className="btn-secondary" disabled={loading || saving} onClick={() => void load()}>
            Refresh
          </button>
          <button className="btn-primary" disabled={saving} onClick={() => void save()}>
            {saving ? 'Saving…' : 'Save Settings'}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 p-5">
        {error && (
          <div className="rounded-lg border border-red-800 bg-red-950/30 px-4 py-3 text-sm text-red-200">
            {error}
          </div>
        )}

        {pathMismatch && (
          <div className="rounded-lg border border-amber-700 bg-amber-950/30 px-4 py-3 text-sm text-amber-200">
            The configured dataset path differs from the dataset currently loaded in Crack-to-Label. Save your settings, then use Setup to load the configured dataset before collecting feedback.
          </div>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <StatusCard
            label="Dataset"
            value={dashboard.dataset_loaded ? 'Loaded' : 'Not loaded'}
            detail={loadedPath}
            good={dashboard.dataset_loaded}
          />
          <StatusCard
            label="Train-only guard"
            value={guard ? 'ACTIVE' : 'Not active'}
            detail={dashboard.capabilities?.feedback_split_source_digest || 'No frozen split guard is attached yet'}
            good={guard}
          />
          <StatusCard
            label="Active model"
            value={dashboard.active_model?.version_id || 'None'}
            detail={dashboard.active_model?.checkpoint_path}
            good={Boolean(dashboard.active_model)}
          />
          <StatusCard
            label="Human Loop"
            value={human.enabled ? 'Enabled' : 'Disabled'}
            detail={`Threshold ${human.threshold} · minimum corrected ${human.minimum_corrected}`}
            good={human.enabled}
          />
        </div>

        <Section
          title="Feedback progress"
          description="Progress is counted only from eligible unfrozen records for the currently active model."
        >
          {feedback ? (
            <div>
              <div className="flex items-end justify-between gap-4">
                <div>
                  <div className="text-2xl font-semibold text-gray-100">
                    {feedback.eligible_records} <span className="text-base font-normal text-gray-500">/ {feedback.threshold}</span>
                  </div>
                  <div className="mt-1 text-xs text-gray-400">
                    {feedback.corrected_records} corrected/redrawn · {feedback.available_records} available · {feedback.total_records} total recorded
                  </div>
                </div>
                <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${feedback.ready ? 'bg-emerald-900/60 text-emerald-200' : 'bg-gray-700 text-gray-300'}`}>
                  {feedback.ready ? 'READY TO FREEZE' : `${Math.round(progress)}%`}
                </span>
              </div>
              <div className="mt-4 h-2 overflow-hidden rounded-full bg-gray-700">
                <div className="h-full rounded-full bg-blue-500 transition-all" style={{ width: `${progress}%` }} />
              </div>
            </div>
          ) : (
            <p className="text-sm text-gray-400">
              Load a dataset with an active MIIRAG model to see live feedback progress.
            </p>
          )}
        </Section>

        <div className="grid gap-5 xl:grid-cols-2">
          <div className="space-y-5">
            <Section
              title="Dataset"
              description="Dataset paths are machine-local. Each teammate can use a different path without changing Git-tracked experiment settings."
            >
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="Dataset profile" hint={profile?.display_name || profile?.notes}>
                  <select className={inputClass} value={form.datasetProfile} onChange={(e) => update('datasetProfile', e.target.value)}>
                    {dashboard.project.profiles.map((name) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </Label>
                <Label text="Local dataset path" hint={`Saved only in ${dashboard.project.local_config_path}`}>
                  <input className={inputClass} value={form.datasetPath} onChange={(e) => update('datasetPath', e.target.value)} placeholder="C:\datasets\my-dataset" />
                </Label>
              </div>
              <div className="mt-4 flex flex-wrap items-center gap-3">
                <button className="btn-secondary" onClick={() => navigate('/setup')}>Open dataset setup</button>
                <span className="text-xs text-gray-500">Configured: {configuredPath}</span>
              </div>
            </Section>

            <Section
              title="Human Loop"
              description="These values are also synchronized to the currently loaded dataset when you save."
            >
              <div className="mb-4 flex items-center justify-between rounded border border-gray-700 bg-gray-900/50 px-3 py-2.5">
                <div>
                  <div className="text-sm font-medium text-gray-200">Enable Human Loop</div>
                  <div className="text-xs text-gray-500">Capture AI proposals and human review outcomes.</div>
                </div>
                <input type="checkbox" className={checkClass} checked={form.enabled} onChange={(e) => update('enabled', e.target.checked)} />
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="Feedback threshold" hint="Validated records required before a new adaptation batch can be frozen.">
                  <input type="number" min={1} className={inputClass} value={form.threshold} onChange={(e) => update('threshold', Number(e.target.value))} />
                </Label>
                <Label text="Minimum corrected/redrawn">
                  <input type="number" min={0} max={form.threshold} className={inputClass} value={form.minimumCorrected} onChange={(e) => update('minimumCorrected', Number(e.target.value))} />
                </Label>
              </div>
              <div className="mt-4">
                <div className="mb-2 text-xs font-medium text-gray-300">Eligible outcomes</div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {OUTCOMES.map((item) => (
                    <label key={item.value} className="flex cursor-pointer items-start gap-2 rounded border border-gray-700 bg-gray-900/40 p-2.5">
                      <input type="checkbox" className={`${checkClass} mt-0.5`} checked={form.eligibleOutcomes.includes(item.value)} onChange={() => toggleOutcome(item.value)} />
                      <span>
                        <span className="block text-xs font-medium text-gray-200">{item.label}</span>
                        <span className="mt-0.5 block text-[11px] leading-relaxed text-gray-500">{item.description}</span>
                      </span>
                    </label>
                  ))}
                </div>
              </div>
              <label className="mt-4 flex items-center gap-2 text-xs text-gray-300">
                <input type="checkbox" className={checkClass} checked={form.manualPromotion} onChange={(e) => update('manualPromotion', e.target.checked)} />
                Require manual model promotion
              </label>
            </Section>
          </div>

          <div className="space-y-5">
            <Section
              title="Baseline model and split"
              description="Keep these fixed once the scientific experiment begins. Changing the split after results exist invalidates fair comparisons."
            >
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="Model family">
                  <input className={inputClass} value={form.modelFamily} onChange={(e) => update('modelFamily', e.target.value)} />
                </Label>
                <Label text="Pretrained checkpoint">
                  <input className={inputClass} value={form.pretrained} onChange={(e) => update('pretrained', e.target.value)} />
                </Label>
              </div>
              <div className="mt-4 grid gap-4 sm:grid-cols-4">
                <Label text="Train">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} value={form.trainFraction} onChange={(e) => update('trainFraction', Number(e.target.value))} />
                </Label>
                <Label text="Validation">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} value={form.validationFraction} onChange={(e) => update('validationFraction', Number(e.target.value))} />
                </Label>
                <Label text="Test">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} value={form.testFraction} onChange={(e) => update('testFraction', Number(e.target.value))} />
                </Label>
                <Label text="Split seed">
                  <input type="number" className={inputClass} value={form.splitSeed} onChange={(e) => update('splitSeed', Number(e.target.value))} />
                </Label>
              </div>
              <div className="mt-2 text-[11px] text-gray-500">
                Current sum: {(form.trainFraction + form.validationFraction + form.testFraction).toFixed(2)}
              </div>
            </Section>

            <Section
              title="Adaptation training"
              description="These settings control future candidate fine-tuning. They do not automatically retrain the current model when saved."
            >
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <Label text="Epochs">
                  <input type="number" min={1} className={inputClass} value={form.epochs} onChange={(e) => update('epochs', Number(e.target.value))} />
                </Label>
                <Label text="Image size">
                  <input type="number" min={32} step={32} className={inputClass} value={form.imageSize} onChange={(e) => update('imageSize', Number(e.target.value))} />
                </Label>
                <Label text="Batch size">
                  <input type="number" min={1} className={inputClass} value={form.batchSize} onChange={(e) => update('batchSize', Number(e.target.value))} />
                </Label>
                <Label text="Device" hint="Examples: cpu, 0, mps">
                  <input className={inputClass} value={form.device} onChange={(e) => update('device', e.target.value)} />
                </Label>
                <Label text="Workers">
                  <input type="number" min={0} className={inputClass} value={form.workers} onChange={(e) => update('workers', Number(e.target.value))} />
                </Label>
                <Label text="Training seed">
                  <input type="number" className={inputClass} value={form.adaptationSeed} onChange={(e) => update('adaptationSeed', Number(e.target.value))} />
                </Label>
              </div>
            </Section>

            <Section title="Model registry" description="Lifecycle state remains dataset-scoped and auditable.">
              {dashboard.models.length ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="text-gray-500">
                      <tr>
                        <th className="pb-2 pr-3 font-medium">Version</th>
                        <th className="pb-2 pr-3 font-medium">Status</th>
                        <th className="pb-2 font-medium">Parent</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dashboard.models.map((model) => (
                        <tr key={model.version_id} className="border-t border-gray-700/70">
                          <td className="py-2 pr-3 font-mono text-gray-300">{model.version_id}</td>
                          <td className="py-2 pr-3">
                            <span className={`rounded px-1.5 py-0.5 ${model.status === 'active' ? 'bg-emerald-900/60 text-emerald-200' : model.status === 'candidate' ? 'bg-blue-900/60 text-blue-200' : 'bg-gray-700 text-gray-300'}`}>
                              {model.status}
                            </span>
                          </td>
                          <td className="py-2 font-mono text-gray-500">{model.parent_version || '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-sm text-gray-400">No MIIRAG model versions are registered for the loaded dataset yet.</p>
              )}
            </Section>
          </div>
        </div>

        <div className="rounded-lg border border-blue-900/70 bg-blue-950/20 px-4 py-3 text-xs leading-relaxed text-blue-200/90">
          <strong>Configuration rule:</strong> experiment parameters belong here or in YAML, not in Python source. Machine-specific values are stored in <code className="rounded bg-gray-900 px-1 py-0.5">.miirag/local.yaml</code> and are not committed to Git.
        </div>
      </main>
    </div>
  )
}
