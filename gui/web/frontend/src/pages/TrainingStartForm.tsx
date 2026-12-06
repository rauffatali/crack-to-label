import { useEffect, useRef, useState, type FormEvent } from 'react'
import { api, type LakeVersion, type TrainerCapabilities, type TrainerRun, type TrainerSnapshotDetails, type TrainerSubmission } from '../api/client'
import { TrainerRetry } from './TrainerSubmissionHistory'
import { useSearchParams } from 'react-router-dom'
import { pendingTrainerOperations } from '../api/trainerPending'
import TrainingApprovalPanel from './TrainingApprovalPanel'

const stages = ['Name your model', 'Choose model', 'Data & settings', 'Prepare training', 'Train model']
const receiptId = /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/

const labelProfile = (profile: string) => profile === 'strict-linux-cpu-v1' ? 'Strict Linux CPU' : 'Trusted local'
const active = (job: TrainerSubmission | null) =>
  job !== null && ['preparing', 'cancel_requested', 'running'].includes(job.status)
const modelOf = (item: LakeVersion) =>
  item.family + item.scale + (item.task === 'instance_segmentation' ? '-seg' : '') + '.pt'

export default function TrainingStartForm({ onRun }: { onRun: (runId: string) => void }) {
  const [query] = useSearchParams()
  const [step, setStep] = useState(0)
  const stageHeading = useRef<HTMLHeadingElement>(null)
  useEffect(() => { stageHeading.current?.focus() }, [step])
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [savedId, setSavedId] = useState('')
  const [reopenId, setReopenId] = useState('')
  const [restoredScope, setRestoredScope] = useState('')
  const [cap, setCap] = useState<TrainerCapabilities | null>(null)
  const [images, setImages] = useState<Awaited<ReturnType<typeof api.getTrainerApprovedImages>> | null>(null)
  const [source, setSource] = useState('approved')
  const [snapshots, setSnapshots] = useState<string[]>([])
  const [snapshotId, setSnapshotId] = useState('')
  const [snapshot, setSnapshot] = useState<TrainerSnapshotDetails | null>(null)
  const [snapshotError, setSnapshotError] = useState('')
  const [split, setSplit] = useState<Record<string, 'train' | 'validation' | ''>>({})
  const [profile, setProfile] = useState('')
  const [device, setDevice] = useState('')
  const [model, setModel] = useState('')
  const [initialization, setInitialization] = useState('catalog')
  const [parents, setParents] = useState<LakeVersion[]>([])
  const [parentId, setParentId] = useState('')
  const [reference, setReference] = useState('')
  const [verifiedReference, setVerifiedReference] = useState('')
  const [workload, setWorkload] = useState('smoke')
  const [epochs, setEpochs] = useState(1)
  const [batch, setBatch] = useState(2)
  const [seed, setSeed] = useState(7)
  const [customRecipe, setCustomRecipe] = useState(false)
  const [recipe, setRecipe] = useState({ schema_version: 1, image_size: 160, optimizer: 'AdamW',
    learning_rate_ppm: 1000, horizontal_flip_ppm: 500000 })
  const [job, setJob] = useState<TrainerSubmission | null>(null)
  const [working, setWorking] = useState(false)
  const [message, setMessage] = useState('')

  async function refresh() {
    try {
      const candidate = /^managed:[0-9a-f]{32}\.(pt|pth)$/.test(reference) ? reference : undefined
      const [capabilities, approved] = await Promise.all([
        api.getTrainerCapabilities(candidate), api.getTrainerApprovedImages(112),
      ])
      setCap(capabilities)
      setVerifiedReference(capabilities.checkpoint_model ? candidate ?? '' : '')
      if (source === 'approved') {
        setSplit(previous => Object.fromEntries(approved.items
          .filter(item => previous[item.stable_image_id])
          .map(item => [item.stable_image_id, previous[item.stable_image_id]])))
      }
      setImages(approved)
      setMessage('')
    } catch {
      setMessage('Trainer capabilities or approved images are unavailable.')
    }
  }

  useEffect(() => { void refresh() }, [])

  useEffect(() => {
    if (!cap || restoredScope === cap.project_scope) return
    const scope = cap.project_scope
    const requested = query.get('submission')
    let saved = ''
    try {
      const draft = JSON.parse(localStorage.getItem('ctl:trainer:guided:' + scope) ?? '{}')
      if (typeof draft.name === 'string') setName(draft.name.slice(0, 80))
      if (typeof draft.description === 'string') setDescription(draft.description.slice(0, 500))
      if (typeof draft.model === 'string') setModel(draft.model)
      if (typeof draft.profile === 'string') setProfile(draft.profile)
      if (typeof draft.device === 'string') setDevice(draft.device)
      if (typeof draft.reference === 'string') setReference(draft.reference)
      if (typeof draft.verifiedReference === 'string') setVerifiedReference('')
      if (typeof draft.workload === 'string') setWorkload(draft.workload)
      if (Number.isInteger(draft.epochs)) setEpochs(draft.epochs)
      if (Number.isInteger(draft.batch)) setBatch(draft.batch)
      if (Number.isInteger(draft.seed)) setSeed(draft.seed)
      if (draft.source === 'snapshot') setSource('snapshot')
      if (typeof draft.snapshotId === 'string') setSnapshotId(draft.snapshotId)
      if (draft.split && typeof draft.split === 'object') setSplit(Object.fromEntries(
        Object.entries(draft.split).filter(([id, value]) => /^[0-9a-f]{64}$/.test(id) &&
          (value === 'train' || value === 'validation')) as [string, 'train' | 'validation'][]))
      if (draft.recipe && [96, 128, 160].includes(draft.recipe.image_size) &&
          ['SGD', 'AdamW'].includes(draft.recipe.optimizer) &&
          Number.isInteger(draft.recipe.learning_rate_ppm) && Number.isInteger(draft.recipe.horizontal_flip_ppm)) {
        setRecipe({ ...draft.recipe, schema_version: 1 })
        setCustomRecipe(draft.customRecipe === true)
      }
      saved = typeof draft.savedId === 'string' ? draft.savedId : ''
      const selectedParent = query.get('parent') ?? draft.parentId
      if (typeof selectedParent === 'string' && /^[0-9a-f]{64}$/.test(selectedParent)) {
        void selectInitialization('registered', selectedParent)
      }
    } catch { /* An unreadable draft can be replaced by a new one. */ }
    const id = requested ?? (query.has('parent') ? '' : saved)
    if (receiptId.test(id)) {
      setSavedId(id)
      setReopenId(id)
      setStep(3)
    }
    setRestoredScope(scope)
  }, [cap, restoredScope, query])

  useEffect(() => {
    if (!restoredScope) return
    try {
      localStorage.setItem('ctl:trainer:guided:' + restoredScope, JSON.stringify({
        name, description, model, profile, device, reference, workload, epochs, batch, seed, source,
        snapshotId, split, recipe, customRecipe, parentId, savedId,
      }))
    } catch { /* Durable submissions can still be recovered from history. */ }
  }, [restoredScope, name, description, model, profile, device, reference, workload, epochs, batch, seed,
    source, snapshotId, split, recipe, customRecipe, parentId, savedId])

  useEffect(() => {
    if (!cap || !reopenId || job) return
    let disposed = false
    void api.getTrainerSubmission(cap, reopenId).then(receipt => {
      if (!disposed && receipt.scope_id === cap.project_scope && receipt.submission_id === reopenId) setJob(receipt)
    }).catch(() => { if (!disposed) setMessage('Check or resend the saved preparation request.') })
    return () => { disposed = true }
  }, [cap, reopenId, job])

  useEffect(() => {
    if (!restoredScope || !/^managed:[0-9a-f]{32}\.(pt|pth)$/.test(reference)) return
    let active = true
    void api.getTrainerCapabilities(reference).then(value => {
      if (active && value.project_scope === restoredScope) {
        setCap(value)
        setVerifiedReference(value.checkpoint_model ? reference : '')
      }
    }).catch(() => { if (active) setVerifiedReference('') })
    return () => { active = false }
  }, [reference, restoredScope])

  useEffect(() => {
    if (job?.status === 'preparation_ready' || job?.run_id) setStep(4)
  }, [job?.status, job?.run_id])

  const projectScope = cap?.project_scope
  const controlToken = cap?.control_token
  useEffect(() => {
    if (source !== 'snapshot' || !projectScope || !controlToken) return
    const request = new AbortController()
    const authority = { project_scope: projectScope, control_token: controlToken }
    setSnapshotError('')
    void api.getTrainerStorage(authority, request.signal).then(result => {
      if (!request.signal.aborted && result.project_scope === projectScope) {
        setSnapshots(result.items.filter(item => item.kind === 'snapshot' && item.state === 'retained').map(item => item.id))
      }
    }).catch(() => {
      if (!request.signal.aborted) setSnapshotError('The project snapshot library is unavailable.')
    })
    return () => request.abort()
  }, [source, projectScope, controlToken])

  useEffect(() => {
    if (source !== 'snapshot' || !snapshotId || !projectScope || !controlToken) return
    const request = new AbortController()
    setSnapshotError('')
    void api.getTrainerSnapshot({ project_scope: projectScope, control_token: controlToken }, snapshotId, request.signal)
      .then(result => {
        if (!request.signal.aborted && result.project_scope === projectScope && result.snapshot_id === snapshotId) {
          setSnapshot(result)
        }
      }).catch(() => {
        if (!request.signal.aborted) setSnapshotError('The sealed snapshot could not be verified.')
      })
    return () => request.abort()
  }, [source, snapshotId, projectScope, controlToken])

  async function selectInitialization(value: string, selectedId?: string) {
    setInitialization(value)
    setParentId('')
    setMessage('')
    if (value !== 'registered') return
    setParents([])
    try {
      const current = await api.getTrainerCapabilities()
      if (current.project_scope !== cap?.project_scope) return
      const lake = await api.getModelLake(current)
      if (lake.scope !== current.project_scope) return
      const eligible = lake.versions.filter(item => item.status !== 'rejected' && !item.compatibility_error &&
        current.models.some(target => target.resource === modelOf(item) && target.checkpoint_supported))
      setParents(eligible)
      const selected = eligible.find(item => item.id === selectedId)
      if (selected) {
        setParentId(selected.id)
        setModel(modelOf(selected))
      }
      if (!eligible.length) setMessage('Register an eligible checkpoint in Model Lake first.')
    } catch {
      setMessage('Registered checkpoint inventory is unavailable.')
    }
  }

  useEffect(() => {
    if (!cap || !job || !active(job)) return
    let stopped = false
    const timer = setTimeout(async () => {
      try {
        const fresh = await api.getTrainerSubmission(cap, job.submission_id)
        if (stopped) return
        if (fresh.scope_id === cap.project_scope && fresh.submission_id === job.submission_id) setJob(fresh)
      } catch {
        if (!stopped) {
          setMessage('Submission status is unavailable. Check run history before submitting again.')
          setJob({ ...job })
        }
      }
    }, 1500)
    return () => { stopped = true; clearTimeout(timer) }
  }, [cap, job, onRun])

  const train = Object.keys(split).filter(id => split[id] === 'train')
  const validation = Object.keys(split).filter(id => split[id] === 'validation')
  const members = source === 'snapshot' ? snapshot?.members : images?.items
  const options = cap?.profiles[profile] ?? []
  const limits = cap?.limits
  const extended = workload === 'extended_research'
  const maxEpochs = (extended ? limits?.extended_research_epochs : workload === 'smoke' ? limits?.smoke_epochs : profile === 'strict-linux-cpu-v1'
    ? limits?.strict_research_epochs : limits?.trusted_research_epochs) ?? 1
  const maxBatch = (workload === 'smoke' ? limits?.smoke_batch : profile === 'strict-linux-cpu-v1'
    ? limits?.strict_research_batch : device === 'cpu' ? limits?.cpu_research_batch : limits?.cuda_research_batch) ?? 2
  const maxImages = (extended ? limits?.extended_research_images : workload === 'research'
    ? limits?.research_max_images : limits?.max_images) ?? 62
  const imageEpochLimit = limits?.extended_research_image_epochs
  const requirements = cap?.models.find(item => item.resource === model)?.gpu_requirements?.[workload]?.[batch - 1]
  const selectedDevice = cap?.devices.find(item => item.id === device)
  const insufficientGpu = device !== 'cpu' && requirements && selectedDevice &&
    ((selectedDevice.total_mib ?? 0) < requirements[0] || (selectedDevice.free_mib ?? 0) < requirements[1])
  const parent = parents.find(item => item.id === parentId)
  const initializationIssue = initialization === 'registered'
    ? (!parent || modelOf(parent) !== model ? 'Select a registered checkpoint.' : '')
    : (!model || cap?.checkpoint_model !== model || reference !== verifiedReference
      ? 'Select a model and verify its official checkpoint.' : '')
  const reason = active(job) ? 'A submission is active.'
    : !cap?.framework_available ? 'The pinned Trainer framework is unavailable.'
    : !options.includes(device) ? 'Choose an available execution profile and device.'
    : extended && (profile !== 'trusted-local-v1' || device !== 'cpu' || !limits?.extended_research_epochs)
      ? 'Extended research requires trusted local CPU.'
    : insufficientGpu ? `This workload needs ${requirements[0]} MiB CUDA capacity and ${requirements[1]} MiB free.`
    : initializationIssue ? initializationIssue
    : source === 'snapshot' && !snapshot ? 'Choose a verified snapshot.'
    : !train.length || !validation.length ? 'Assign approved images to both sets.'
    : train.length + validation.length > maxImages ? `Select at most ${maxImages} images for this workload.`
    : extended && imageEpochLimit && (train.length + validation.length) * epochs > imageEpochLimit
      ? `Reduce images or epochs to fit the combined limit of ${imageEpochLimit} image-epochs.`
    : !Number.isInteger(seed) || seed < 0 || seed > 2147483647 ? 'Enter a valid training seed.'
    : !Number.isInteger(epochs) || !Number.isInteger(batch) || epochs < 1 || epochs > maxEpochs || batch < 1 || batch > maxBatch ? 'Use values within the workload limits.'
    : ''

  async function selectCheckpoint(file: File) {
    if (!cap || !model) return
    setWorking(true)
    setReference('')
    setVerifiedReference('')
    setCap({ ...cap, checkpoint_model: null })
    try {
      const asset = cap.checkpoint_assets.find(item => item.model === model)
      if (!asset || file.size !== asset.bytes) throw new Error('Unexpected checkpoint size.')
      if (file.size <= 8 * 1024 * 1024) {
        const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer())),
          byte => byte.toString(16).padStart(2, '0')).join('')
        if (digest !== asset.sha256) throw new Error('This file does not match the official Trainer checkpoint.')
      }
      const uploaded = await api.uploadCustomWeights(file)
      if (!uploaded.path) throw new Error('The managed checkpoint could not be saved.')
      setReference(uploaded.path)
      const refreshed = await api.getTrainerCapabilities(uploaded.path)
      setCap(refreshed)
      setVerifiedReference(refreshed.checkpoint_model === model ? uploaded.path : '')
      setMessage(refreshed.checkpoint_model === model ? 'Official checkpoint verified.' : 'Checkpoint verification failed.')
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'The checkpoint could not be provisioned.')
    } finally {
      setWorking(false)
    }
  }

  async function start(event: FormEvent) {
    event.preventDefault()
    if (!cap || working || reason || savedId || step !== 3 || !name.trim()) return
    setWorking(true)
    setMessage('')
    const id = crypto.randomUUID().replace(/-/g, '')
    try {
      const selectedSnapshot = source === 'snapshot' ? snapshot?.snapshot_id
        : images ? await api.prepareTrainerSnapshot(images.inventory_token, [...train, ...validation]) : null
      if (!selectedSnapshot) return
      setSavedId(id)
      const values = { submission_id: id, prepare_only: true, experiment_name: name.trim(),
        ...(description.trim() ? { experiment_description: description.trim() } : {}), snapshot_id: selectedSnapshot, model, profile, workload, device,
        ...(initialization === 'registered' && parent
          ? { registered_parent: { version_id: parent.id, role: parent.role } }
          : { checkpoint_reference: reference }), epochs, batch_size: batch, training_seed: seed,
        ...(workload !== 'smoke' && customRecipe ? { research_settings: recipe } : {}),
        split: { kind: 'explicit', policy_version: 1, train_member_ids: train, validation_member_ids: validation } }
      const receipt = await api.submitTrainerRun(cap, values)
      setSavedId(receipt.submission_id)
      setJob(receipt)
    } catch {
      setMessage('Preparation could not be confirmed. Check the saved request before submitting again.')
    } finally {
      setWorking(false)
    }
  }

  async function cancelSubmission() {
    if (!cap || !job) return
    try {
      setJob(await api.getTrainerSubmission(cap, job.submission_id, true))
    } catch {
      setMessage('Preparation has advanced. Use the cancellation control on the run.')
    }
  }

  async function recover(resend = false) {
    if (!cap || !savedId || working) return
    setWorking(true)
    try {
      const current = await api.getTrainerCapabilities()
      if (current.project_scope !== cap.project_scope) throw new Error('Project changed')
      const pending = pendingTrainerOperations(current.project_scope).find(item =>
        item.kind === 'training' && item.intent.submission_id === savedId)
      const receipt = pending ? await api.recoverTrainerOperation(current, pending, resend)
        : await api.getTrainerSubmission(current, savedId)
      setCap(current)
      setJob(receipt)
      setMessage('')
    } catch { setMessage('The saved request has not been confirmed. Check Training runs for its status.') }
    finally { setWorking(false) }
  }

  async function advance(launch: boolean) {
    if (!cap || !job || working || job.scope_id !== cap.project_scope) return
    setWorking(true)
    try {
      setJob(await api.continueTrainerPreparation(cap, job, launch))
      setMessage('')
    } catch { setMessage('The request could not be confirmed. Check the current receipt before trying again.') }
    finally { setWorking(false) }
  }

  const nextBlocked = step === 0 ? !name.trim() : step === 1 ? Boolean(initializationIssue) : Boolean(reason)
  return (
    <section className="rounded-lg border border-gray-700 bg-gray-800/30 p-4 sm:p-6">
      <ol aria-label="Training stages" className="mb-5 grid gap-2 sm:grid-cols-5">
        {stages.map((label, index) => <li key={label} aria-current={index === step ? 'step' : undefined}
          className={'rounded-md border px-3 py-2 text-sm ' + (index === step
            ? 'border-blue-400 bg-blue-950 text-blue-100' : 'border-gray-700 text-gray-300')}>
          {label}{index < step ? <span className="sr-only"> completed</span> : null}
        </li>)}
      </ol>
      <h2 ref={stageHeading} tabIndex={-1} className="text-xl font-semibold">{stages[step]}</h2>
      <form className="mt-4 space-y-4" onSubmit={event => { void start(event) }}>
        {step === 0 && <div className="grid max-w-xl gap-4">
          <label>Experiment name<input className="input mt-1 block w-full" value={name} maxLength={80}
            onChange={event => setName(event.target.value)} /></label>
          <label>Description <span className="text-gray-400">(optional)</span>
            <textarea className="input mt-1 block w-full" value={description} maxLength={500}
              onChange={event => setDescription(event.target.value)} /></label>
        </div>}
        {step === 3 && <section className="space-y-2 rounded border border-gray-700 p-4">
          <p>Experiment {job?.experiment_name ?? name}</p>
          <p>{model} · {epochs} epochs · batch {batch} · seed {seed}</p>
          <p>{train.length} training images · {validation.length} validation images</p>
          <p>{source === 'snapshot' ? 'Existing immutable snapshot' : 'New snapshot from approved images'}</p>
          <details><summary>Initialization and dataset details</summary>
            <p className="break-all">{parent ? parent.id + ' · ' + parent.role : reference}</p>
            {snapshotId && <p className="break-all">{snapshotId}</p>}
          </details>
        </section>}
        <div hidden={step !== 2} className={step === 2 ? 'grid gap-3 md:grid-cols-3' : ''}>
          <label>Execution profile
            <select className="input mt-1 block w-full" aria-label="Execution profile" value={profile} onChange={event => {
              setProfile(event.target.value); setDevice('')
            }}>
              <option value="">Select a profile</option>
              {Object.entries(cap?.profiles ?? {}).map(([name, devices]) =>
                <option key={name} value={name} disabled={!devices.length}>
                  {labelProfile(name)}{!devices.length ? ' · unavailable on this host' : ''}
                </option>)}
            </select>
          </label>
          <label>Device
            <select className="input mt-1 block w-full" aria-label="Device" value={device}
              onChange={event => setDevice(event.target.value)}>
              <option value="">Select a device</option>
              {cap?.devices.map(item => <option key={item.id} value={item.id} disabled={!options.includes(item.id)}>
                {item.label}{!options.includes(item.id) ? ' · unavailable' : ''}
              </option>)}
            </select>
          </label>
        </div>
        <div hidden={step !== 1} className={step === 1 ? 'grid gap-3 md:grid-cols-3' : ''}>
          <label>Initialization
            <select className="input mt-1 block w-full" aria-label="Initialization" value={initialization}
              onChange={event => { void selectInitialization(event.target.value) }}>
              <option value="catalog">Official pretrained checkpoint</option>
              <option value="registered">Registered Model Lake checkpoint</option>
            </select>
          </label>
          {initialization === 'registered' ? <label>Registered checkpoint
            <select className="input mt-1 block w-full" aria-label="Registered checkpoint" value={parentId} onChange={event => {
              const next = parents.find(item => item.id === event.target.value)
              setParentId(next?.id ?? '')
              setModel(next ? modelOf(next) : '')
            }}>
              <option value="">Select a checkpoint</option>
              {parents.map(item => <option key={item.id} value={item.id}>
                {item.name || modelOf(item)} · {item.role} · {item.id.slice(0, 12)}
              </option>)}
            </select>
          </label> : <>
          <label>Model and task
            <select className="input mt-1 block w-full" aria-label="Model and task" value={model}
              onChange={event => setModel(event.target.value)}>
              <option value="">Select a model</option>
              {cap?.models.map(item => <option key={item.resource} value={item.resource} disabled={!item.checkpoint_supported}>
                {item.resource} · {item.resource.includes('-seg') ? 'Segmentation' : 'Detection'}
                {!item.checkpoint_supported ? ' · trusted checkpoint unavailable' : ''}
              </option>)}
            </select>
          </label>
          <label>Official checkpoint
            <input key={model} className="mt-1 block w-full text-sm" type="file" accept=".pt" disabled={!model || working}
              onChange={event => { const file = event.target.files?.[0]; if (file) void selectCheckpoint(file) }} />
          </label>
          <label>Managed checkpoint reference
            <input className="input mt-1 block w-full" value={reference} onChange={event => setReference(event.target.value)} />
          </label>
          </>}
        </div>
        <div hidden={step !== 2} className={step === 2 ? 'space-y-4' : ''}>
          <label>Workload
            <select className="input mt-1 block w-full" value={workload} onChange={event => setWorkload(event.target.value)}>
              <option value="smoke">Smoke qualification</option>
              <option value="research">Bounded research</option>
              {limits?.extended_research_epochs && <option value="extended_research"
                disabled={profile !== 'trusted-local-v1' || device !== 'cpu'}>Extended CPU research</option>}
            </select>
          </label>
          <div className="grid grid-cols-3 gap-2">
            <label>Epochs<input className="input block w-full" type="number" min="1" max={maxEpochs} value={epochs}
              onChange={event => setEpochs(event.target.valueAsNumber)} /></label>
            <label>Batch<input className="input block w-full" type="number" min="1" max={maxBatch} value={batch}
              onChange={event => setBatch(event.target.valueAsNumber)} /></label>
            <label>Seed<input className="input block w-full" type="number" min="0" max="2147483647" value={seed}
              onChange={event => setSeed(event.target.valueAsNumber)} /></label>
          </div>
        {workload !== 'smoke' && <fieldset className="space-y-2 rounded border border-gray-700 p-3">
          <label><input type="checkbox" checked={customRecipe} onChange={event => setCustomRecipe(event.target.checked)} />
            {' '}Customize research settings</label>
          {customRecipe && <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <label>Image size<select className="input block w-full" value={recipe.image_size}
              onChange={event => setRecipe({ ...recipe, image_size: Number(event.target.value) })}>
              {[96, 128, 160].map(size => <option key={size}>{size}</option>)}
            </select></label>
            <label>Optimizer<select className="input block w-full" value={recipe.optimizer}
              onChange={event => setRecipe({ ...recipe, optimizer: event.target.value })}>
              <option>SGD</option><option>AdamW</option>
            </select></label>
            <label>Learning rate<input className="input block w-full" type="number" step="0.000001"
              min="0.0001" max="0.02" required value={Number.isFinite(recipe.learning_rate_ppm) ? recipe.learning_rate_ppm / 1000000 : ''}
              onChange={event => setRecipe({ ...recipe, learning_rate_ppm: Math.round(event.target.valueAsNumber * 1000000) })} /></label>
            <label>Horizontal flip probability<input className="input block w-full" type="number" step="0.000001"
              min="0" max="1" required value={Number.isFinite(recipe.horizontal_flip_ppm) ? recipe.horizontal_flip_ppm / 1000000 : ''}
              onChange={event => setRecipe({ ...recipe, horizontal_flip_ppm: Math.round(event.target.valueAsNumber * 1000000) })} /></label>
          </div>}
        </fieldset>}
        {cap && <TrainingApprovalPanel scope={cap.project_scope} onApproval={refresh} />}
        <div className="grid gap-3 md:grid-cols-2">
          <label>Dataset source
            <select className="input mt-1 block w-full" value={source} disabled={working || active(job)} onChange={event => {
              setSource(event.target.value)
              setSplit({})
              setSnapshot(null)
              setSnapshotId('')
              setSnapshotError('')
            }}>
              <option value="approved">Approved project images</option>
              <option value="snapshot">Snapshot library</option>
            </select>
          </label>
          {source === 'snapshot' && <label>Sealed snapshot
            <select className="input mt-1 block w-full" value={snapshotId} disabled={working || active(job)}
              onChange={event => {
                setSnapshotId(event.target.value)
                setSnapshot(null)
                setSplit({})
              }}>
              <option value="">Select a snapshot</option>
              {snapshots.map(id => <option value={id} key={id}>{id}</option>)}
            </select>
          </label>}
        </div>
        {snapshotError && <p role="status">{snapshotError}</p>}
        {source === 'snapshot' && snapshot && <p className="text-sm">{snapshot.members.length} sealed images ·{' '}
          Classes {snapshot.class_map.map(item => item.label).join(', ')}</p>}
        <fieldset className="max-h-52 overflow-y-auto rounded border border-gray-700 px-2">
          <legend>Approved dataset split</legend>
          {source === 'approved' && !members?.length && <p className="p-2 text-sm">No approved images are available.</p>}
          {source === 'approved' && images && images.matched_count > images.items.length &&
            <p className="p-2 text-sm">Showing {images.items.length} of {images.matched_count} approved images.</p>}
          {members?.map(item => <label key={item.stable_image_id} className="flex items-center justify-between gap-3 p-2">
            <span className="break-all text-sm">{item.normalized_rel_path}</span>
            <select className="input" aria-label={item.normalized_rel_path} value={split[item.stable_image_id] ?? ''}
              onChange={event => setSplit({ ...split, [item.stable_image_id]: event.target.value as '' | 'train' | 'validation' })}>
              <option value="">Exclude</option><option value="train">Training</option>
              <option value="validation">Validation</option>
            </select>
          </label>)}
        </fieldset>
        {members?.length ? <p className="text-sm">{train.length} training · {validation.length} validation</p> : null}
        {extended && imageEpochLimit && <p className="text-sm">Extended CPU permits up to {maxImages} images,{' '}
          {maxEpochs} epochs, and {imageEpochLimit} image-epochs per run.</p>}
        </div>
        <div className="sticky bottom-0 flex flex-wrap gap-3 border-t border-gray-700 bg-gray-900 py-3">
          {step > 0 && !savedId && <button type="button" className="btn-secondary" onClick={() => setStep(step - 1)}>Back</button>}
          {step < 3 && <button type="button" className="btn-primary" disabled={nextBlocked}
            onClick={() => setStep(step + 1)}>Continue</button>}
          {step === 3 && !savedId && <button type="submit" className="btn-primary"
            disabled={working || Boolean(reason)}>Prepare training</button>}
          {job?.status === 'preparation_unverified' && <button type="button" className="btn-primary" disabled={working}
            onClick={() => { void advance(false) }}>Resume preparation</button>}
          {step === 4 && job?.status === 'preparation_ready' && <button type="button" className="btn-primary" disabled={working}
            onClick={() => { void advance(true) }}>Start training</button>}
          {job?.run_id && <button type="button" className="btn-primary" onClick={() => onRun(job.run_id!)}>
            {job.status === 'finished' ? 'Open verified results' : 'Open run progress'}
          </button>}
          {savedId && (job === null || message) && <button type="button" className="btn-secondary" disabled={working}
            onClick={() => { void recover() }}>Check saved request</button>}
          {savedId && job === null && <button type="button" className="btn-secondary" disabled={working}
            onClick={() => { void recover(true) }}>Resend saved preparation</button>}
          {job && ['cancelled', 'failed', 'interrupted', 'finished'].includes(job.status) &&
            <button type="button" className="btn-secondary" onClick={() => {
              setJob(null); setSavedId(''); setReopenId(''); setStep(0); setMessage('')
            }}>New experiment</button>}
          <button type="button" className="btn-secondary" disabled={working || active(job)} onClick={() => { void refresh() }}>
            Refresh
          </button>
          {job?.status === 'preparing' && <button type="button" className="btn-secondary"
            onClick={() => { void cancelSubmission() }}>Cancel preparation</button>}
        </div>
        {profile === 'trusted-local-v1' && <p className="text-sm text-gray-400">
          Training uses the application account. Storage and GPU usage are sampled.
        </p>}
        {step === 1 && initializationIssue && <p>{initializationIssue}</p>}
        {(step === 2 || step === 3 && !savedId) && reason && <p className="text-sm text-gray-400">{reason}</p>}
        {job && <p role="status">Submission {job.status.replace(/_/g, ' ')}{job.error ? ` · ${job.error}` : ''}</p>}
        {job?.preparation && <p>{job.preparation.completed} of {job.preparation.total} dataset files processed</p>}
        {cap && job?.run_id && <GuidedRun key={job.run_id} cap={cap} id={job.run_id} onRun={onRun} />}
        {message && <p role="status">{message}</p>}
      </form>
    </section>
  )
}

function GuidedRun({ cap, id, onRun }: { cap: TrainerCapabilities; id: string; onRun: (id: string) => void }) {
  const [run, setRun] = useState<TrainerRun | null>(null)
  const [failed, setFailed] = useState(false)
  const [cancelPending, setCancelPending] = useState(false)
  const scope = cap.project_scope
  useEffect(() => {
    const request = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const fresh = await api.getTrainerRun(scope, id, request.signal)
        if (request.signal.aborted || fresh.run_id !== id) return
        setRun(fresh)
        setFailed(false)
        if (['SUCCEEDED', 'FAILED', 'CANCELLED', 'INTERRUPTED'].includes(fresh.state)) return
      } catch {
        if (request.signal.aborted) return
        setFailed(true)
      }
      timer = setTimeout(read, 2000)
    }
    void read()
    return () => { request.abort(); clearTimeout(timer) }
  }, [scope, id])
  if (!run) return failed ? <p role="status">Run details are temporarily unavailable.</p> : null
  return <section className="space-y-2 rounded border border-gray-700 p-3" aria-label="Execution progress">
    <p role="status">{run.state.replace(/_/g, ' ')} · {run.progress.completed} of {run.progress.total} epochs</p>
    <p className="text-sm text-gray-400">Created {new Date(run.created_at).toLocaleString()}
      {run.process_exit ? ` · Worker exited ${new Date(run.process_exit.observed_at).toLocaleString()}` : ''}</p>
    {failed && <p role="status">Check run history for current execution status.</p>}
    {['STARTING', 'RUNNING'].includes(run.state) && <button type="button" className="btn-secondary"
      disabled={cancelPending} onClick={async () => {
        setCancelPending(true)
        try { await api.cancelTrainerRun(scope, run) }
        catch { setFailed(true) }
        finally { setCancelPending(false) }
      }}>Cancel run</button>}
    <TrainerRetry scope={scope} run={run} follow={onRun} />
  </section>
}
