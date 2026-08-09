import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useStore } from '../store'
import {
  getMiiragDashboard,
  getMiiragJobs,
  loadActiveMiiragModel,
  miiragErrorMessage,
  promoteMiiragCandidate,
  rejectMiiragCandidate,
  rollbackMiiragModel,
  startMiiragCreateCandidate,
  startMiiragEvaluateCandidate,
  startMiiragPrepare,
  startMiiragTrainV0,
  updateMiiragProjectConfig,
} from '../api/miirag'
import type {
  MiiragDashboardResponse,
  MiiragJob,
  MiiragModelVersion,
  MiiragOutcome,
  MiiragProjectConfigPatch,
} from '../types/miirag'

type FormState = {
  datasetProfile: string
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
  baselineEpochs: number
  baselineBatchSize: number
  baselineSeed: number
  adaptationEpochs: number
  adaptationBatchSize: number
  adaptationSeed: number
  device: string
}

const inputClass = 'w-full rounded border border-gray-600 bg-gray-900 px-2.5 py-2 text-sm text-gray-100 outline-none transition focus:border-blue-500 focus:ring-1 focus:ring-blue-500/40 disabled:cursor-not-allowed disabled:opacity-50'
const checkClass = 'h-4 w-4 rounded border-gray-600 bg-gray-900 text-blue-500 focus:ring-blue-500/40'
const OUTCOMES: { value: MiiragOutcome; label: string; description: string }[] = [
  { value: 'accepted', label: 'Accepted', description: 'Human kept the AI proposal.' },
  { value: 'corrected', label: 'Corrected', description: 'Human edited the proposal.' },
  { value: 'redrawn', label: 'Redrawn', description: 'Human substantially replaced the proposal.' },
  { value: 'rejected', label: 'Rejected', description: 'Audit only; normally excluded from supervised adaptation.' },
]

function Section({ title, description, children }: {
  title: string
  description?: string
  children: React.ReactNode
}) {
  return (
    <section className="rounded-xl border border-gray-700 bg-gray-800/70 p-4 shadow-panel">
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

function formFromDashboard(dashboard: MiiragDashboardResponse): FormState {
  const config = dashboard.project.resolved
  const human = dashboard.human_loop ?? config.human_loop
  const baseline = config.baseline_training ?? {
    epochs: 50,
    image_size: 640,
    batch_size: 2,
    device: config.adaptation.device,
    workers: 0,
    seed: 42,
  }
  const device = baseline.device === config.adaptation.device
    ? baseline.device
    : config.adaptation.device
  return {
    datasetProfile: config.dataset.profile,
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
    baselineEpochs: baseline.epochs,
    baselineBatchSize: baseline.batch_size,
    baselineSeed: baseline.seed ?? 42,
    adaptationEpochs: config.adaptation.epochs,
    adaptationBatchSize: config.adaptation.batch_size,
    adaptationSeed: config.adaptation.seed ?? 42,
    device,
  }
}

function isBaseline(model: MiiragModelVersion): boolean {
  return model.metadata?.baseline === true
}

export default function MiiragPage() {
  const navigate = useNavigate()
  const addToast = useStore((s) => s.addToast)
  const [dashboard, setDashboard] = useState<MiiragDashboardResponse | null>(null)
  const [jobs, setJobs] = useState<MiiragJob[]>([])
  const [form, setForm] = useState<FormState | null>(null)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fetchState = useCallback(async (resetForm = false) => {
    const [nextDashboard, nextJobs] = await Promise.all([
      getMiiragDashboard(),
      getMiiragJobs(),
    ])

    let resolvedDashboard = nextDashboard
    if (
      nextDashboard.dataset_loaded
      && nextDashboard.dataset_path
      && !nextDashboard.workflow.configured_path_matches_loaded
    ) {
      await updateMiiragProjectConfig({ dataset_path: nextDashboard.dataset_path })
      resolvedDashboard = await getMiiragDashboard()
    }

    setDashboard(resolvedDashboard)
    setJobs(nextJobs)
    setForm((current) => {
      if (resetForm || !dirty || !current) return formFromDashboard(resolvedDashboard)
      return current
    })
    if (resetForm) setDirty(false)
  }, [dirty])

  useEffect(() => {
    let mounted = true
    const initial = async () => {
      setLoading(true)
      setError(null)
      try {
        await fetchState(true)
      } catch (err) {
        if (mounted) setError(miiragErrorMessage(err))
      } finally {
        if (mounted) setLoading(false)
      }
    }
    void initial()
    return () => { mounted = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const running = useMemo(
    () => jobs.find((job) => job.status === 'queued' || job.status === 'running') ?? null,
    [jobs],
  )

  useEffect(() => {
    const delay = running ? 1500 : 6000
    const timer = window.setInterval(() => {
      void fetchState(false).catch(() => undefined)
    }, delay)
    return () => window.clearInterval(timer)
  }, [fetchState, running])

  const update = <K extends keyof FormState>(key: K, value: FormState[K]) => {
    setForm((current) => current ? { ...current, [key]: value } : current)
    setDirty(true)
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

  const applySettings = async () => {
    if (!dashboard || !form || !dashboard.dataset_path) return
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

    const managed = dashboard.hardware.device_defaults[form.device]
      ?? { image_size: 640, workers: 0 }
    const patch: MiiragProjectConfigPatch = {
      dataset_path: dashboard.dataset_path,
      dataset_profile: form.datasetProfile,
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
      baseline_epochs: form.baselineEpochs,
      baseline_batch_size: form.baselineBatchSize,
      baseline_device: form.device,
      baseline_image_size: managed.image_size,
      baseline_workers: managed.workers,
      baseline_seed: form.baselineSeed,
      epochs: form.adaptationEpochs,
      batch_size: form.adaptationBatchSize,
      device: form.device,
      image_size: managed.image_size,
      workers: managed.workers,
      adaptation_seed: form.adaptationSeed,
    }

    setSaving(true)
    try {
      await updateMiiragProjectConfig(patch)
      setDirty(false)
      addToast('Experiment settings applied. No training was started.', 'success', 3200)
      await fetchState(true)
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 5000)
    } finally {
      setSaving(false)
    }
  }

  const launch = async (
    kind: 'prepare' | 'train-v0' | 'create-v1' | 'evaluate-v1',
    candidateVersion?: string,
    retrain = false,
  ) => {
    setBusy(true)
    try {
      let job: MiiragJob
      if (kind === 'prepare') job = await startMiiragPrepare()
      else if (kind === 'train-v0') job = await startMiiragTrainV0(retrain)
      else if (kind === 'create-v1') job = await startMiiragCreateCandidate()
      else job = await startMiiragEvaluateCandidate(candidateVersion)
      setJobs((current) => [job, ...current.filter((item) => item.job_id !== job.job_id)])
      addToast(`${job.kind} started`, 'success', 2500)
      await fetchState(false)
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const promote = async (candidateVersion: string) => {
    if (!window.confirm(`Promote ${candidateVersion} and load it for inference?`)) return
    setBusy(true)
    try {
      await promoteMiiragCandidate(candidateVersion)
      await loadActiveMiiragModel()
      addToast('Candidate promoted. Loading the promoted checkpoint.', 'success', 3500)
      await fetchState(false)
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const reject = async (candidateVersion: string) => {
    if (!window.confirm(`Reject ${candidateVersion}? The active model will not change.`)) return
    setBusy(true)
    try {
      await rejectMiiragCandidate(candidateVersion)
      addToast('Candidate rejected. Active model unchanged.', 'success', 3000)
      await fetchState(false)
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  const rollback = async (targetVersion: string) => {
    if (!window.confirm(`Roll back to ${targetVersion} and load it for inference?`)) return
    setBusy(true)
    try {
      await rollbackMiiragModel(targetVersion)
      await loadActiveMiiragModel()
      addToast('Rollback completed. Loading restored checkpoint.', 'success', 3500)
      await fetchState(false)
    } catch (err) {
      addToast(miiragErrorMessage(err), 'error', 6000)
    } finally {
      setBusy(false)
    }
  }

  if (loading && !dashboard) {
    return <div className="flex h-full items-center justify-center bg-gray-900 text-gray-300">Loading MIIRAG…</div>
  }

  if (!dashboard || !form) {
    return (
      <div className="h-full overflow-y-auto bg-gray-900 p-6 text-gray-200">
        <div className="mx-auto max-w-3xl rounded-lg border border-red-800 bg-red-950/30 p-4">
          <div className="font-semibold text-red-200">MIIRAG could not load</div>
          <div className="mt-2 text-sm text-red-300">{error || 'Unknown error'}</div>
        </div>
      </div>
    )
  }

  if (!dashboard.dataset_loaded) {
    return (
      <div className="h-full overflow-y-auto bg-gray-900 text-gray-200">
        <main className="mx-auto flex min-h-full max-w-3xl items-center px-5 py-10">
          <div className="w-full rounded-2xl border border-gray-700 bg-gray-800/70 p-7 shadow-panel">
            <div className="text-xs font-semibold uppercase tracking-widest text-blue-300">Step 1 of the MIIRAG workflow</div>
            <h1 className="mt-2 text-2xl font-bold text-gray-50">Select and load a dataset first</h1>
            <p className="mt-3 text-sm leading-relaxed text-gray-400">
              Dataset selection belongs to Crack-to-Label Setup. MIIRAG starts from a reusable dataset-neutral profile and uses the exact dataset you load there.
            </p>
            <button className="btn-primary mt-6" onClick={() => navigate('/setup')}>Choose Dataset</button>
          </div>
        </main>
      </div>
    )
  }

  const feedback = dashboard.feedback
  const candidate = dashboard.models.find(
    (model) => model.status === 'candidate' && !isBaseline(model),
  ) ?? null
  const evaluation = candidate ? dashboard.evaluations[candidate.version_id] ?? null : null
  const baselineVersions = dashboard.models
    .filter(isBaseline)
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))
  const latestBaseline = baselineVersions[0] ?? null
  const hasModels = dashboard.models.length > 0
  const hasBaseline = Boolean(latestBaseline)
  const locked = busy || Boolean(running)
  const managed = dashboard.hardware.device_defaults[form.device]
    ?? { image_size: 640, workers: 0 }
  const familyOption = dashboard.model_options.families.find((item) => item.value === form.modelFamily)
  const supportedFamilies = dashboard.capabilities?.supported_training_families
    ?? dashboard.model_options.families.map((item) => item.value)
  const progress = feedback && feedback.threshold > 0
    ? Math.max(0, Math.min(100, (feedback.eligible_records / feedback.threshold) * 100))
    : 0
  const rollbackTarget = dashboard.models
    .filter(
      (model) => model.status === 'superseded'
        && model.model_family === dashboard.active_model?.model_family,
    )
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))[0] ?? null

  const retrainV0 = async () => {
    if (!hasBaseline) {
      await launch('train-v0')
      return
    }
    const activeName = dashboard.active_model?.version_id || latestBaseline?.version_id || 'current model'
    const okay = window.confirm(
      `Retrain V0 from the currently configured pretrained checkpoint?\n\n`
      + `Current active model: ${activeName}\n\n`
      + `MIIRAG will create a NEW versioned baseline and will not overwrite the existing checkpoint. `
      + `The current model stays active while training runs. Only after training and baseline evaluation succeed `
      + `will the new V0 become active; the previous model is preserved for rollback. Existing Human Loop feedback `
      + `remains stored under the model that produced it and will not be counted toward the new V0 feedback threshold.`,
    )
    if (!okay) return
    await launch('train-v0', undefined, true)
  }

  const currentStep = (() => {
    if (running) return {
      title: 'Operation in progress',
      description: running.message || running.kind,
      action: null as React.ReactNode,
    }
    if (!dashboard.workflow.prepared && !dashboard.active_model) return {
      title: 'Step 2 · Prepare the dataset',
      description: 'Audit the loaded dataset, freeze/reuse the baseline split, inspect masks and build the training view. Do this once before V0 training.',
      action: <button className="btn-primary" disabled={locked || dirty} onClick={() => void launch('prepare')}>Prepare Dataset</button>,
    }
    if (!dashboard.active_model) return {
      title: 'Step 3 · Train the V0 baseline',
      description: 'Review the Baseline V0 configuration below, apply any changes, then use its Train V0 button.',
      action: null as React.ReactNode,
    }
    if (candidate && !evaluation) return {
      title: 'Step 6 · Evaluate the V1 candidate',
      description: 'Compare V1 against the active baseline on the frozen validation split. The protected test split is not used for this decision.',
      action: <button className="btn-primary" disabled={locked} onClick={() => void launch('evaluate-v1', candidate.version_id)}>Evaluate V1</button>,
    }
    if (candidate && evaluation) return {
      title: evaluation.passed ? 'Step 7 · Candidate passed the frozen gate' : 'Step 7 · Candidate did not pass the frozen gate',
      description: evaluation.passed
        ? 'Review the validation result, then promote manually if you accept it.'
        : 'Keep the current active model or reject this candidate. Do not promote a failed candidate.',
      action: (
        <div className="flex flex-wrap gap-2">
          {evaluation.passed && <button className="btn-primary" disabled={locked} onClick={() => void promote(candidate.version_id)}>Promote + Load V1</button>}
          <button className="btn-secondary" disabled={locked} onClick={() => void reject(candidate.version_id)}>Reject Candidate</button>
        </div>
      ),
    }
    if (feedback?.ready) return {
      title: 'Step 5 · Feedback threshold reached',
      description: 'Freeze the ready Human Loop feedback and train a non-active V1 candidate from the exact active checkpoint.',
      action: <button className="btn-primary" disabled={locked || dirty} onClick={() => void launch('create-v1')}>Create V1 Candidate</button>,
    }
    return {
      title: 'Step 4 · Collect Human Loop feedback',
      description: `Review AI proposals in the annotator until ${feedback?.threshold ?? form.threshold} eligible training-split records are ready. Nothing needs to be clicked here while you are collecting feedback.`,
      action: <button className="btn-primary" onClick={() => navigate('/annotate')}>Open Annotator</button>,
    }
  })()

  return (
    <div className="h-full overflow-y-auto bg-gray-900 text-gray-200">
      <header className="sticky top-0 z-20 border-b border-gray-700 bg-gray-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-5 py-3">
          <button className="btn-secondary" onClick={() => navigate('/annotate')}>← Annotator</button>
          <div className="min-w-0 flex-1">
            <h1 className="text-base font-semibold text-gray-100">MIIRAG Experiment</h1>
            <p className="truncate text-xs text-gray-500">Loaded dataset → baseline V0 → Human Loop → V1 evaluation.</p>
          </div>
          <div className="hidden text-right sm:block">
            <div className={`text-[11px] font-medium ${dirty ? 'text-amber-300' : 'text-gray-500'}`}>{dirty ? 'Unsaved changes' : 'Settings applied'}</div>
            <div className="text-[10px] text-gray-600">Applying settings never starts training.</div>
          </div>
          <button className="btn-primary" disabled={!dirty || saving} onClick={() => void applySettings()}>
            {saving ? 'Applying…' : 'Apply Changes'}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 p-5 pb-10">
        {error && <div className="rounded-lg border border-red-800 bg-red-950/30 px-4 py-3 text-sm text-red-200">{error}</div>}
        {dirty && (
          <div className="rounded-lg border border-amber-800 bg-amber-950/25 px-4 py-3 text-xs text-amber-200">
            You changed experiment settings. Apply them before starting the next preparation/training operation.
          </div>
        )}

        <Section title={currentStep.title} description={currentStep.description}>
          {running && (
            <div className="mb-4 rounded border border-blue-800 bg-blue-950/30 px-3 py-2 text-xs text-blue-200">
              <span className="mr-2 inline-block h-2 w-2 animate-pulse rounded-full bg-blue-400" />
              {running.kind} is running. Keep the backend open until it finishes.
            </div>
          )}
          {currentStep.action}
          {rollbackTarget && !candidate && (
            <div className="mt-4 border-t border-gray-700 pt-3">
              <button className="btn-secondary text-xs" disabled={locked} onClick={() => void rollback(rollbackTarget.version_id)}>
                Roll back to {rollbackTarget.version_id}
              </button>
            </div>
          )}
        </Section>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <StatusCard label="Loaded dataset" value="Ready" detail={dashboard.dataset_path || undefined} good />
          <StatusCard
            label="Train-only guard"
            value={dashboard.capabilities?.feedback_train_split_guard ? 'ACTIVE' : 'Not active yet'}
            detail={dashboard.capabilities?.feedback_split_source_digest || 'Activates after a guarded V0 is registered'}
            good={dashboard.capabilities?.feedback_train_split_guard ?? false}
          />
          <StatusCard label="Active model" value={dashboard.active_model?.version_id || 'Not trained yet'} detail={dashboard.active_model?.checkpoint_path} good={Boolean(dashboard.active_model)} />
          <StatusCard label="Feedback" value={feedback ? `${feedback.eligible_records} / ${feedback.threshold}` : 'Not collecting yet'} detail={feedback ? `${feedback.corrected_records} corrected/redrawn` : undefined} good={feedback?.ready} />
        </div>

        <Section
          title="Baseline V0"
          description="V0 is always visible. You may train it initially or deliberately retrain it later without overwriting previous checkpoints."
        >
          <div className="grid gap-3 lg:grid-cols-[1fr_1fr_auto] lg:items-end">
            <div className="rounded border border-gray-700 bg-gray-900/40 p-3">
              <div className="text-[11px] uppercase tracking-wide text-gray-500">Latest baseline version</div>
              <div className="mt-1 font-mono text-xs font-semibold text-gray-200">{latestBaseline?.version_id || 'Not trained yet'}</div>
              <div className="mt-1 text-[11px] text-gray-500">
                {latestBaseline ? `Status: ${latestBaseline.status}` : 'Prepare the dataset before the first training run.'}
              </div>
            </div>
            <div className="rounded border border-gray-700 bg-gray-900/40 p-3">
              <div className="text-[11px] uppercase tracking-wide text-gray-500">Next V0 run</div>
              <div className="mt-1 text-xs text-gray-200">{form.pretrained} · {form.baselineEpochs} epochs · batch {form.baselineBatchSize} · {form.device}</div>
              <div className="mt-1 text-[11px] text-gray-500">Changing these settings affects only a future Train/Retrain V0 run.</div>
            </div>
            <button
              className={hasBaseline ? 'btn-secondary whitespace-nowrap' : 'btn-primary whitespace-nowrap'}
              disabled={!dashboard.workflow.prepared || locked || dirty || Boolean(candidate)}
              onClick={() => void retrainV0()}
              title={candidate ? 'Resolve the current V1 candidate before restarting the baseline.' : undefined}
            >
              {hasBaseline ? 'Retrain V0' : 'Train V0'}
            </button>
          </div>
          {hasBaseline && (
            <div className="mt-3 rounded border border-amber-900/60 bg-amber-950/20 px-3 py-2 text-[11px] leading-relaxed text-amber-200/90">
              Retraining starts from the selected pretrained checkpoint and the same frozen dataset split. It creates a new versioned baseline; the current active model remains usable during training and is preserved for rollback after a successful replacement. Existing feedback stays attached to the model that generated it and is not transferred to the new V0.
            </div>
          )}
        </Section>

        {feedback && (
          <Section title="Feedback progress" description="Only eligible, unfrozen records attributed to the active checkpoint are counted.">
            <div className="flex items-end justify-between gap-4">
              <div>
                <div className="text-2xl font-semibold text-gray-100">{feedback.eligible_records} <span className="text-base font-normal text-gray-500">/ {feedback.threshold}</span></div>
                <div className="mt-1 text-xs text-gray-400">{feedback.corrected_records} corrected/redrawn · {feedback.available_records} available · {feedback.total_records} total recorded</div>
              </div>
              <span className={`rounded-full px-2.5 py-1 text-xs font-semibold ${feedback.ready ? 'bg-emerald-900/60 text-emerald-200' : 'bg-gray-700 text-gray-300'}`}>{feedback.ready ? 'READY' : `${Math.round(progress)}%`}</span>
            </div>
            <div className="mt-4 h-2 overflow-hidden rounded-full bg-gray-700">
              <div className="h-full rounded-full bg-blue-500 transition-all" style={{ width: `${progress}%` }} />
            </div>
          </Section>
        )}

        <div className="grid gap-5 xl:grid-cols-2">
          <div className="space-y-5">
            <Section title="Current dataset" description="The dataset path comes only from Crack-to-Label Setup. The profile describes how MIIRAG interprets that loaded dataset.">
              <div className="rounded border border-gray-700 bg-gray-900/40 p-3">
                <div className="text-[11px] uppercase tracking-wide text-gray-500">Loaded path</div>
                <div className="mt-1 break-all font-mono text-xs text-gray-200">{dashboard.dataset_path}</div>
              </div>
              <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
                <Label text="Dataset profile" hint="Fresh MIIRAG setups default to the generic paired-binary-mask profile. Choose a dedicated profile only when a dataset needs custom layout/semantics or a pinned split.">
                  <select className={inputClass} value={form.datasetProfile} disabled={hasModels} onChange={(e) => update('datasetProfile', e.target.value)}>
                    {dashboard.project.profiles.map((name) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </Label>
                <button className="btn-secondary" onClick={() => navigate('/setup')}>Change Dataset</button>
              </div>
              {hasModels && <p className="mt-2 text-[11px] text-gray-500">Profile is locked because this dataset already has model history.</p>}
            </Section>

            <Section title="Human Loop" description="Controls how many reviewed proposals are required before V1 can be created.">
              <div className="mb-4 flex items-center justify-between rounded border border-gray-700 bg-gray-900/50 px-3 py-2.5">
                <div>
                  <div className="text-sm font-medium text-gray-200">Enable Human Loop</div>
                  <div className="text-xs text-gray-500">Capture AI proposals and human review outcomes.</div>
                </div>
                <input type="checkbox" className={checkClass} checked={form.enabled} onChange={(e) => update('enabled', e.target.checked)} />
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="Feedback threshold" hint="Eligible reviews required before V1 creation becomes available.">
                  <input type="number" min={1} className={inputClass} value={form.threshold} onChange={(e) => update('threshold', Number(e.target.value))} />
                </Label>
                <Label text="Minimum corrected/redrawn">
                  <input type="number" min={0} max={form.threshold} className={inputClass} value={form.minimumCorrected} onChange={(e) => update('minimumCorrected', Number(e.target.value))} />
                </Label>
              </div>
              <div className="mt-4 grid gap-2 sm:grid-cols-2">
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
              <label className="mt-4 flex items-center gap-2 text-xs text-gray-300">
                <input type="checkbox" className={checkClass} checked={form.manualPromotion} onChange={(e) => update('manualPromotion', e.target.checked)} />
                Require manual V1 promotion
              </label>
            </Section>
          </div>

          <div className="space-y-5">
            <Section title="Baseline V0 configuration" description="Dataset/split identity stays fixed after model history exists, while V0 training parameters remain editable for an explicit retraining run.">
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="Model family" hint={hasModels ? 'Locked for this established experiment. A different trainable family should start a new experiment.' : supportedFamilies.length === 1 ? 'Only one MIIRAG training adapter is currently registered.' : 'Only supported training adapters are listed.'}>
                  <select className={inputClass} value={form.modelFamily} disabled={hasModels} onChange={(e) => {
                    const family = e.target.value
                    const option = dashboard.model_options.families.find((item) => item.value === family)
                    update('modelFamily', family)
                    if (option?.pretrained?.length) update('pretrained', option.pretrained[0])
                  }}>
                    {dashboard.model_options.families.filter((item) => supportedFamilies.includes(item.value)).map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
                  </select>
                </Label>
                <Label text="Pretrained checkpoint" hint={hasModels ? 'You may select another checkpoint for the next Retrain V0 run; historical V0 metadata is not changed.' : 'Starting checkpoint for V0.'}>
                  <select className={inputClass} value={form.pretrained} onChange={(e) => update('pretrained', e.target.value)}>
                    {(familyOption?.pretrained ?? [form.pretrained]).map((item) => <option key={item} value={item}>{item}</option>)}
                  </select>
                </Label>
              </div>

              <div className="mt-4 grid gap-4 sm:grid-cols-4">
                <Label text="Train">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} disabled={hasModels} value={form.trainFraction} onChange={(e) => update('trainFraction', Number(e.target.value))} />
                </Label>
                <Label text="Validation">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} disabled={hasModels} value={form.validationFraction} onChange={(e) => update('validationFraction', Number(e.target.value))} />
                </Label>
                <Label text="Test">
                  <input type="number" min={0.01} max={0.98} step={0.01} className={inputClass} disabled={hasModels} value={form.testFraction} onChange={(e) => update('testFraction', Number(e.target.value))} />
                </Label>
                <Label text="Split seed">
                  <input type="number" className={inputClass} disabled={hasModels} value={form.splitSeed} onChange={(e) => update('splitSeed', Number(e.target.value))} />
                </Label>
              </div>
              {hasModels && <p className="mt-2 text-[11px] text-gray-500">Frozen split settings remain locked so retrained baselines stay directly comparable.</p>}

              <div className="mt-4 grid gap-4 sm:grid-cols-3">
                <Label text="V0 epochs" hint="Editable even after V0 exists; applies to the next retraining run.">
                  <input type="number" min={1} className={inputClass} value={form.baselineEpochs} onChange={(e) => update('baselineEpochs', Number(e.target.value))} />
                </Label>
                <Label text="V0 batch size">
                  <input type="number" min={1} className={inputClass} value={form.baselineBatchSize} onChange={(e) => update('baselineBatchSize', Number(e.target.value))} />
                </Label>
                <Label text="Compute device" hint={`Recommended: ${dashboard.hardware.recommended_device}.`}>
                  <select className={inputClass} value={form.device} onChange={(e) => update('device', e.target.value)}>
                    {dashboard.hardware.devices.map((device) => <option key={device.value} value={device.value}>{device.label}{device.value === dashboard.hardware.recommended_device ? ' · recommended' : ''}</option>)}
                  </select>
                </Label>
              </div>
              <div className="mt-3 rounded border border-blue-900/60 bg-blue-950/20 px-3 py-2 text-[11px] text-blue-200/80">
                Hardware-managed automatically for <strong>{form.device}</strong>: image size <strong>{managed.image_size}px</strong>, workers <strong>{managed.workers}</strong>. These values are stored with every run for reproducibility.
              </div>
            </Section>

            <Section title="V1 adaptation training" description="These settings apply only when Human Loop feedback reaches the configured threshold and a V1 candidate is created.">
              <div className="grid gap-4 sm:grid-cols-2">
                <Label text="V1 epochs"><input type="number" min={1} className={inputClass} value={form.adaptationEpochs} onChange={(e) => update('adaptationEpochs', Number(e.target.value))} /></Label>
                <Label text="V1 batch size"><input type="number" min={1} className={inputClass} value={form.adaptationBatchSize} onChange={(e) => update('adaptationBatchSize', Number(e.target.value))} /></Label>
              </div>
            </Section>
          </div>
        </div>

        <details className="rounded-xl border border-gray-700 bg-gray-800/60 p-4">
          <summary className="cursor-pointer text-sm font-semibold text-gray-200">Advanced experiment history</summary>
          <div className="mt-4">
            {dashboard.models.length ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-gray-500"><tr><th className="pb-2 pr-3 font-medium">Version</th><th className="pb-2 pr-3 font-medium">Status</th><th className="pb-2 pr-3 font-medium">Kind</th><th className="pb-2 font-medium">Parent</th></tr></thead>
                  <tbody>{dashboard.models.map((model) => (
                    <tr key={model.version_id} className="border-t border-gray-700/70">
                      <td className="py-2 pr-3 font-mono text-gray-300">{model.version_id}</td>
                      <td className="py-2 pr-3">{model.status}</td>
                      <td className="py-2 pr-3 text-gray-400">{isBaseline(model) ? 'V0 baseline' : 'V1 candidate/adaptation'}</td>
                      <td className="py-2 font-mono text-gray-500">{model.parent_version || '—'}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            ) : <p className="text-xs text-gray-500">No model history yet.</p>}
          </div>
        </details>
      </main>
    </div>
  )
}
