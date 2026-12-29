import {labelProfile,labelDevice} from '../components/trainer/computeLabels'
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import axios from 'axios'
import { api, canRetryTrainerPreparation, type TrainerSavedIntent, type LakeVersion, type LakeOperationalCampaign, type StoredWeights, type TrainerCapabilities, type TrainerCandidate, type TrainerCandidateInventory, type TrainerCandidateScan, type TrainerSnapshotDetails, type TrainerStorageItem, type TrainerPreviousSplit, type TrainerSubmission, type PartitionCatalog, type PartitionSummary, type PartitionRole } from '../api/client'
import LocalTrainingPanel from '../components/trainer/LocalTrainingPanel'
import {PreparationPhases,PendingPreparationProgress,type PendingPreparation} from '../components/trainer/TrainerPreparationProgress'
import { Link, useSearchParams } from 'react-router-dom'
import { clearTrainerOperation, pendingTrainerOperations } from '../api/trainerPending'
import TrainingSourceImport from './TrainingApprovalPanel'
import TrainingDataPanel, { isHeldOutCandidate, isTrainingExcluded } from '../components/trainer/TrainingDataPanel'
import { advancedSettings, defaultAdvancedRecipe, effectiveImageSize, researchImageSizes,
  validAdvancedRecipe, type AdvancedRecipe, type ResearchRecipe } from '../api/trainerResearchSettings'
import { TrainerRefreshButton, TrainingProgressRail } from '../components/trainer/TrainerPresentation'
import TrainerModelCatalog from '../components/trainer/TrainerModelCatalog'
import PartitionPlanner from '../components/trainer/PartitionPlanner'
import SplitMembershipReview from '../components/trainer/SplitMembershipReview'
import TrainerDatasetPicker from '../components/trainer/TrainerDatasetPicker'
import AdaptationComposition, { CompositionMembership } from '../components/trainer/AdaptationComposition'
import {newestDatasetFirst} from '../api/trainerDatasetLabels'
import TrainingReviewDetails from '../components/trainer/TrainingReviewDetails'
import HeldOutSnapshotPicker from '../components/trainer/HeldOutSnapshotPicker'
import { describe } from './TrainerSubmissionHistory'
import TrainerRecommendation, { recommendTraining } from '../components/trainer/TrainerRecommendation'

const stages = ['Name your model', 'Choose model', 'Data & settings', 'Prepare training', 'Train model']
const stageHelp = [
  'Give your experiment a name you will recognize in the Trainer library.',
  'Choose the model family and size for your training task.',
  'Configure the checkpoint, training data and settings for the selected model.',
  'Review the configuration, verify the prepared data, and start training when ready.',
  'Follow the recorded progress of the associated training run.',
]
type Review = {
  scope: string; id: string; name: string; model: string; epochs: number; batch: number;
  seed: number; train: number; validation: number; profile: string; device: string;
  tensorId?:string; initialization: string; checkpoint: string; snapshot: string; workload: string;
  sourceMembers: string[];
  settings?: ResearchRecipe;
  resumeSource?: TrainerSavedIntent['resume_source'];
}

function savedReview(intent: TrainerSavedIntent): Review {
  return { scope: intent.project_scope, id: intent.submission_id,
    name: intent.experiment_name ?? 'Saved experiment', model: intent.model,
    epochs: intent.epochs, batch: intent.batch_size, seed: intent.training_seed,
    train: intent.split.train_member_ids.length, validation: intent.split.validation_member_ids.length,
    sourceMembers: [...intent.split.train_member_ids,...intent.split.validation_member_ids],
    profile: intent.profile, device: intent.device, workload: intent.workload, snapshot: intent.snapshot_id,
    tensorId: intent.tensor_parent?.version_id, settings: intent.research_settings, resumeSource:intent.resume_source,
    initialization: intent.tensor_parent ? 'Imported numeric weights · '+intent.tensor_parent.version_id : intent.resume_source ? 'Stateful continuation ('+(intent.resume_source.source_recovery_sha256?'interrupted recovery':intent.resume_source.target_partition_id?'expanded dataset':'original dataset')+')' : intent.registered_parent ? 'Previously trained model (' + intent.registered_parent.role + ')' : 'Pretrained weights (COCO)',
    checkpoint: intent.tensor_parent?.sha256 ?? intent.resume_source?.source_run_id ?? intent.registered_parent?.version_id ?? intent.checkpoint_reference ?? '',
  }
}

function PreparationProgress({ job, launching=false }: { job: TrainerSubmission;launching?:boolean }) {
  const ready = job.status === 'preparation_ready' && !launching
  return <section aria-label="Preparation status" className="space-y-3 rounded-md border border-gray-700 bg-gray-900/50 p-4 sm:p-5">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="text-base font-semibold">{launching || job.status==='preparing'&&job.preparation_activity?.mode==='launch' ? 'Starting training' : ready ? 'Ready to train' : job.status === 'preparing' && !job.run_id ? 'Preparing dataset' : job.status === 'preparation_unverified'
        ? 'Preparation interrupted' : canRetryTrainerPreparation(job) ? 'Dataset preparation ' + job.status : 'Recorded submission'}</h3>
      <span className={`rounded-full border px-2.5 py-1 text-xs capitalize ${ready
        ? 'border-emerald-700/60 bg-emerald-950/40 text-emerald-200' : 'border-gray-600 bg-gray-800 text-gray-200'}`}>{launching?'Launch requested':job.status==='preparing'&&job.preparation_activity?.mode==='launch'?'Starting':job.status.replace(/_/g, ' ')}</span>
    </div>
    <p role="status" className="text-sm text-gray-300">{launching?'Waiting for launch confirmation':'Submission '+job.status.replace(/_/g, ' ')}{job.error ? ` · ${({cuda_out_of_memory: "CUDA ran out of memory. Reduce batch size or resolution, or enable AMP and create a new experiment.", cuda_amp_incompatible: "AMP compatibility check failed. Choose full precision and create a new experiment.", unsupported_preparation_geometry: "Dataset preparation could not safely reconcile the annotation geometry. Review ambiguous box/polygon pairs, multipart masks or unsupported image formats.", ambiguous_training_geometry_representations: "Some images contain mixed geometry without a unique instance correspondence.", invalid_training_source_geometry: "A selected annotation contains invalid geometry. Correct it and create a new snapshot.", duplicate_instance: "Some selected annotations have conflicting instance identities.", local_insufficient_memory: "Insufficient available RAM", local_worker_memory_limit: "CPU worker memory budget exceeded", local_insufficient_disk: "Insufficient free disk space", local_dataset_storage_limit: "Dataset exceeds local publication limit"} as Record<string,string>)[job.error] ?? job.error}` : ''}</p>
    <PreparationPhases job={job} launching={launching}/>
    {job.preparation_retry_of && <p className="text-xs text-gray-400">
      Linked preparation retry. <Link className="text-blue-300 underline" to={`/trainer?view=new&submission=${job.preparation_retry_of}`}>Open previous attempt</Link>.
    </p>}
    {canRetryTrainerPreparation(job) && <p className="text-sm text-gray-300">Your saved configuration and sealed dataset are preserved. Retry preparation without changing them, or edit the configuration before preparing again.</p>}
    {ready && <p className="text-sm text-emerald-200">Dataset preparation is verified. Training has not started; use Start training when you are ready.</p>}
    {job.status === 'preparation_unverified' && <p className="text-sm text-amber-200">Resume the saved preparation to verify the remaining inputs. This will not launch training.</p>}
  </section>
}
function readError(label: string, error: unknown) {
  if (axios.isAxiosError(error)) {
    const status = error.response?.status
    const code: unknown = error.response?.data?.detail?.code
    const safeCode = typeof code === 'string' && /^[a-z0-9_]{1,80}$/.test(code) ? ': ' + code : ''
    return status ? `Could not load ${label} (HTTP ${status}${safeCode}). Use Refresh to retry.`
      : `Could not load ${label}${error.code === 'ECONNABORTED' ? ' (request timed out)' : ''}. Use Refresh to retry.`
  }
  return `Could not load ${label}. Use Refresh to retry.`
}
const receiptId = /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/


const active = (job: TrainerSubmission | null) =>
  job !== null && ['preparing', 'cancel_requested', 'running'].includes(job.status)
const modelOf = (item: LakeVersion) =>
  item.family + item.scale + (item.task === 'instance_segmentation' ? '-seg' : '') + '.pt'

export default function TrainingStartForm({ onRun, onResults, wizardKey }: { onRun: (runId: string) => void; onResults: (runId: string) => void; wizardKey: string }) {
  const [query, setQuery] = useSearchParams()
  const cycle = query.get('cycle')
  const draftKey = (scope: string) => 'ctl:trainer:guided:' + scope +
    (cycle && /^[a-f0-9]{32}$/.test(cycle) ? ':cycle:' + cycle : '')
  const [wizardStep, setStep] = useState(0)
  const stageHeading = useRef<HTMLHeadingElement>(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  // Draft restoration may finish after the user starts naming an experiment.
  const earlyIdentityEdits = useRef({ name: false, description: false })
  const [savedId, setSavedId] = useState('')
  const [reopenId, setReopenId] = useState('')
  const [editingFrom, setEditingFrom] = useState('')
  const [restoredScope, setRestoredScope] = useState('')
  const [checkingDraftStage, setCheckingDraftStage] = useState(!query.has('submission') && !query.has('parent'))
  const [receiptLoading, setReceiptLoading] = useState(false)
  const [cap, setCap] = useState<TrainerCapabilities | null>(null)
  const [partitionCatalog, setPartitionCatalog] = useState<PartitionCatalog | null>(null)
  const [partitionError, setPartitionError] = useState('')
  const [partitionBusy, setPartitionBusy] = useState(false)
  const [partitionLoading, setPartitionLoading] = useState(false)
  const partitionRequest = useRef<AbortController | null>(null)
  const [images, setImages] = useState<Awaited<ReturnType<typeof api.getTrainerDataCandidates>> | null>(null)
  const [source, setSource] = useState('approved')
  const [snapshots, setSnapshots] = useState<string[]>([])
  const [snapshotItems,setSnapshotItems]=useState<TrainerStorageItem[]>([])
  const [snapshotId, setSnapshotId] = useState('')
  const [snapshot, setSnapshot] = useState<TrainerSnapshotDetails | null>(null)
  const [snapshotError, setSnapshotError] = useState('')
  const [split, setSplit] = useState<Record<string, 'train' | 'validation' | 'selected' | ''>>({})
  const [profile, setProfile] = useState('')
  const [device, setDevice] = useState('')
  const [model, setModel] = useState('')
  const [modelChoicePending, setModelChoicePending] = useState(false)
  const [initialization, setInitialization] = useState('catalog')
  const [tensors, setTensors] = useState<StoredWeights[]>([])
  const [trustedDigest, setTrustedDigest] = useState('')
  const [parents, setParents] = useState<LakeVersion[]>([])
  const [parentId, setParentId] = useState('')
  const initializationRequest = useRef(0)
  const [reference, setReference] = useState('')
  const [verifiedReference, setVerifiedReference] = useState('')
  const [acquiringCheckpoint, setAcquiringCheckpoint] = useState(false)
  const [checkpointError, setCheckpointError] = useState('')
  const [checkpointAttempt, setCheckpointAttempt] = useState(0)
  const [epochs, setEpochs] = useState(1)
  const [batch, setBatch] = useState(2)
  const [seed, setSeed] = useState(7)
  const [customRecipe, setCustomRecipe] = useState(false)
  const [recipe, setRecipe] = useState({ schema_version: 1, image_size: 160, optimizer: 'AdamW',
    learning_rate_ppm: 1000, horizontal_flip_ppm: 500000 })
  const [amp, setAmp] = useState(false)
  const [advancedRecipe, setAdvancedRecipe] = useState<AdvancedRecipe>({ ...defaultAdvancedRecipe })
  const [job, setJob] = useState<TrainerSubmission | null>(null)
  const [submittedReview, setSubmittedReview] = useState<Review | null>(null)
  const [working, setWorking] = useState(false)
  const [launching, setLaunching] = useState(false)
  const [pendingPreparation,setPendingPreparation] = useState<PendingPreparation|null>(null)
  const [refreshing, setRefreshing] = useState(true)
  const [capabilityError, setCapabilityError] = useState('')
  const [inventoryLoading, setInventoryLoading] = useState(false)
  const [scanProgress, setScanProgress] = useState<TrainerCandidateScan | null>(null)
  const inventoryCache = useRef<TrainerCandidateInventory | null>(null)
  const inventoryScope = useRef('')
  const attemptedScope = useRef('')
  const runningScan = useRef<{ scope: string; id: string } | null>(null)
  const pendingScanCancel = useRef<Promise<void> | null>(null)
  const [datasetBusy, setDatasetBusy] = useState(false)
  const [validationPercent, setValidationPercent] = useState(20)
  const [splitPolicy, setSplitPolicy] = useState('generated')
  const [splitError, setSplitError] = useState('')
  const [inventoryError, setInventoryError] = useState('')
  const capabilityRequest = useRef<AbortController | null>(null)
  const inventoryRequest = useRef<AbortController | null>(null)
  const [message, setMessage] = useState('')
  // A saved experiment remains in Prepare until its project-bound receipt
  // identifies a run. Readiness and file counts do not prove execution.
  const boundJob = cap && job && job.scope_id === cap.project_scope &&
    job.submission_id === savedId ? job : null
  const monitoredRunId = boundJob?.run_id ?? null
  const step = monitoredRunId ? 4 : savedId ? 3 : wizardStep
  const restoring = (!restoredScope && (receiptId.test(query.get('submission') ?? '') || checkingDraftStage)) ||
    receiptLoading
  useEffect(() => { if (!restoring) stageHeading.current?.focus() }, [step, restoring])

  async function refresh() {
    capabilityRequest.current?.abort()
    const request = new AbortController()
    capabilityRequest.current = request
    setRefreshing(true)
    setCapabilityError('')
    try {
      const candidate = /^managed:[0-9a-f]{32}\.(pt|pth)$/.test(reference) ? reference : undefined
      const capabilities = await api.getTrainerCapabilities(candidate, request.signal)
      if (request.signal.aborted) return
      if (restoredScope && capabilities.project_scope !== restoredScope) {
        setCapabilityError('Project changed. Reopen Trainer before continuing.')
        return
      }
      setCap(capabilities)
      setVerifiedReference(capabilities.checkpoint_model ? candidate ?? '' : '')
    } catch (error) {
      if (!request.signal.aborted) setCapabilityError(readError('training capabilities', error))
    } finally {
      if (!request.signal.aborted) setRefreshing(false)
    }
  }

  function publishInventory(data: TrainerCandidateInventory) {
    inventoryCache.current = data
    setImages(data)
  }

  async function stopInventory(showMessage = false) {
    inventoryRequest.current?.abort()
    inventoryRequest.current = null
    const scan = runningScan.current
    runningScan.current = null
    setInventoryLoading(false)
    if (showMessage) setInventoryError('Dataset scan cancelled. Refresh to continue.')
    if (scan) {
      const cancellation = api.cancelTrainerCandidateScan(scan.scope, scan.id).catch(() => undefined)
      pendingScanCancel.current = cancellation
      await cancellation
      if (pendingScanCancel.current === cancellation) pendingScanCancel.current = null
    }
  }

  async function refreshInventory(scope: string, force = false) {
    if (inventoryRequest.current && !inventoryRequest.current.signal.aborted) return
    const request = new AbortController()
    inventoryRequest.current = request
    attemptedScope.current = scope
    setInventoryLoading(true)
    setInventoryError('')
    setScanProgress(null)
    const previous = inventoryCache.current
    const previousIdentities = new Map(previous?.items.map(item => [item.stable_image_id, item.current_raw_identity]) ?? [])
    const reconcile = (rows: TrainerCandidate[], complete: boolean) => {
      const present = new Set(rows.map(row => row.stable_image_id))
      const invalid = new Set(rows.filter(row => row.eligible !== true || isHeldOutCandidate(row.normalized_rel_path) ||
        (previousIdentities.has(row.stable_image_id) && previousIdentities.get(row.stable_image_id) !== row.current_raw_identity))
        .map(row => row.stable_image_id))
      setSplit(old => {
        const entries = Object.entries(old).filter(([id]) => !invalid.has(id) && (!complete || present.has(id)))
        return entries.length === Object.keys(old).length ? old : Object.fromEntries(entries)
      })
    }
    try {
      if (cap?.candidate_scan_version === 1) {
        if (pendingScanCancel.current) await pendingScanCancel.current
        if (request.signal.aborted) return
        // Keep the start response long enough to cancel a newly created server
        // scan even when the user leaves before its identifier arrives.
        const started = await api.startTrainerCandidateScan(scope, force)
        if (request.signal.aborted) {
          if (!(inventoryRequest.current && !inventoryRequest.current.signal.aborted && inventoryScope.current === scope))
            void api.cancelTrainerCandidateScan(scope, started.scan_id).catch(() => undefined)
          return
        }
        runningScan.current = { scope, id: started.scan_id }
        const items: TrainerCandidate[] = []
        let after = 0
        while (!request.signal.aborted) {
          const status = await api.readTrainerCandidateScan(scope, started.scan_id, after, request.signal)
          if (request.signal.aborted) return
          if (status.scan_id !== started.scan_id || status.dataset_binding !== started.dataset_binding ||
              status.next_after !== after + status.items.length || status.next_after > status.candidate_count)
            throw new Error('Dataset scan response changed.')
          if (status.state === 'failed' || status.state === 'cancelled')
            throw new Error(status.error ? 'Dataset readiness check failed: ' + status.error : 'Dataset scan cancelled.')
          items.push(...status.items)
          after = status.next_after
          const complete = status.state === 'complete' && after === status.candidate_count
          // New rows reconcile old choices once, before the user can interact
          // with those rows. Later batches do not undo a new explicit choice.
          if (status.items.length) reconcile(status.items, false)
          for (const row of status.items) previousIdentities.delete(row.stable_image_id)
          if (complete) reconcile(items, true)
          setScanProgress(status)
          publishInventory({ dataset_binding: status.dataset_binding, scan_id: status.scan_id,
            complete, matched_count: items.length, items: [...items] })
          if (complete) {
            runningScan.current = null
            return
          }
          if (after >= status.candidate_count) await new Promise(resolve => setTimeout(resolve, 300))
        }
      } else {
        const approved = await api.getTrainerDataCandidates(request.signal)
        const currentScope = await api.getTrainerProject(request.signal)
        if (request.signal.aborted) return
        if (currentScope !== scope) throw new Error('Project changed while reading approved images.')
        reconcile(approved.items, true)
        publishInventory({ ...approved, complete: true })
      }
    } catch (error) {
      if (!request.signal.aborted) {
        setInventoryError(error instanceof Error && !axios.isAxiosError(error) ? error.message : readError('approved images', error))
        const scan = runningScan.current
        runningScan.current = null
        if (scan) void api.cancelTrainerCandidateScan(scan.scope, scan.id).catch(() => undefined)
      }
    } finally {
      if (inventoryRequest.current === request) {
        inventoryRequest.current = null
        setInventoryLoading(false)
      }
    }
  }

  useEffect(() => {
    void refresh()
    return () => capabilityRequest.current?.abort()
  }, [])

  // Determine whether a project-scoped draft needs restoration without waiting for compute capabilities.
  useEffect(() => {
    if (!checkingDraftStage || restoredScope) return
    const request = new AbortController()
    void api.getTrainerProject(request.signal).then(scope => {
      if (request.signal.aborted) return
      try {
        const draft = JSON.parse(localStorage.getItem(draftKey(scope)) ?? '{}')
        if (!receiptId.test(typeof draft.savedId === 'string' ? draft.savedId : '') &&
            !receiptId.test(typeof draft.editingFrom === 'string' ? draft.editingFrom : '') && query.get('return')!=='datasets') setCheckingDraftStage(false)
      } catch { setCheckingDraftStage(false) }
    }).catch(error => {
      if (!request.signal.aborted && axios.isAxiosError(error) && error.response?.status === 404)
        setCheckingDraftStage(false)
    })
    return () => request.abort()
  }, [checkingDraftStage, restoredScope])

  // Keep the gallery and in-flight request across wizard navigation. A
  // different active project never inherits the preceding project's cache.
  useEffect(() => {
    if (inventoryScope.current !== restoredScope) {
      void stopInventory()
      inventoryScope.current = restoredScope
      attemptedScope.current = ''
      inventoryCache.current = null
      setImages(null)
      setScanProgress(null)
      setInventoryError('')
    }
    if (step === 2 && source === 'approved' && restoredScope &&
        cap?.project_scope === restoredScope && attemptedScope.current !== restoredScope)
      void refreshInventory(restoredScope)
  }, [step, source, restoredScope, cap?.project_scope, cap?.candidate_scan_version])

  useEffect(() => () => {
    inventoryRequest.current?.abort()
    const scan = runningScan.current
    if (scan) void api.cancelTrainerCandidateScan(scan.scope, scan.id).catch(() => undefined)
  }, [])

  useEffect(() => {
    if (!cap || restoredScope === cap.project_scope) return
    const scope = cap.project_scope
    const requested = query.get('submission')
    let saved = '', editing = ''
    try {
      const draft = JSON.parse(localStorage.getItem(draftKey(scope)) ?? '{}')
      if (!earlyIdentityEdits.current.name && typeof draft.name === 'string') setName(draft.name.slice(0, 80))
      if (!earlyIdentityEdits.current.description && typeof draft.description === 'string') setDescription(draft.description.slice(0, 500))
      if (typeof draft.model === 'string') setModel(draft.model)
      if (typeof draft.profile === 'string') setProfile(draft.profile)
      if (typeof draft.device === 'string') setDevice(draft.device)
      if (typeof draft.reference === 'string') setReference(draft.reference)
      if (typeof draft.verifiedReference === 'string') setVerifiedReference('')
      if (draft.initialization === 'upload') setInitialization('upload')
      if (Number.isInteger(draft.epochs)) setEpochs(draft.epochs)
      if (Number.isInteger(draft.batch)) setBatch(draft.batch)
      if (Number.isInteger(draft.seed)) setSeed(draft.seed)
      if (draft.source === 'snapshot') setSource('snapshot')
      if (typeof draft.snapshotId === 'string') setSnapshotId(draft.snapshotId)
      if (draft.split && typeof draft.split === 'object') setSplit(Object.fromEntries(
        Object.entries(draft.split).filter(([id, value]) => /^[0-9a-f]{64}$/.test(id) &&
          (value === 'train' || value === 'validation' || value === 'selected')) as [string, 'train' | 'validation' | 'selected'][]))
      if (draft.recipe && researchImageSizes.some(size => size === draft.recipe.image_size) &&
          ['SGD', 'AdamW'].includes(draft.recipe.optimizer) &&
          Number.isInteger(draft.recipe.learning_rate_ppm) && Number.isInteger(draft.recipe.horizontal_flip_ppm)) {
        setRecipe({ schema_version: 1, image_size: draft.recipe.image_size, optimizer: draft.recipe.optimizer,
          learning_rate_ppm: draft.recipe.learning_rate_ppm, horizontal_flip_ppm: draft.recipe.horizontal_flip_ppm })
        if (draft.advancedRecipe && validAdvancedRecipe(draft.advancedRecipe)) setAdvancedRecipe(
          Object.fromEntries(advancedSettings.map(field => [field.key, draft.advancedRecipe[field.key]])) as AdvancedRecipe)
        setCustomRecipe(draft.customRecipe === true)
        setAmp(draft.amp === true)
      }
      saved = typeof draft.savedId === 'string' ? draft.savedId : ''
      if (typeof draft.editingFrom === 'string' && receiptId.test(draft.editingFrom)) {
        editing = draft.editingFrom
        setEditingFrom(editing)
        if (typeof draft.validationPercent === 'number') setValidationPercent(draft.validationPercent)
      }
      const handoff = query.get('scope') === scope && /^[a-f0-9]{64}$/.test(query.get('snapshot') ?? '')
        && /^[a-f0-9]{64}$/.test(query.get('parent') ?? '')
      if (handoff && !requested) {
        setSource('snapshot')
        setSnapshotId(query.get('snapshot')!)
        setSnapshots(old => old.includes(query.get('snapshot')!) ? old : [query.get('snapshot')!, ...old])
        setSplit({})
      }
      const selectedParent = (query.has('snapshot') && !handoff ? null : query.get('parent')) ?? draft.parentId
      if (typeof selectedParent === 'string' && /^[0-9a-f]{64}$/.test(selectedParent)) {
        void selectInitialization(!query.has('parent') && draft.initialization==='tensor' ? 'tensor' : 'registered', selectedParent)
      }
    } catch { /* An unreadable draft can be replaced by a new one. */ }
    const id = requested ?? (query.has('parent') ? '' : saved)
    if (receiptId.test(id)) {
      setSavedId(id)
      setReopenId(id)
      setReceiptLoading(true)
      setStep(3)
    } else if ((editing || query.get('return')==='datasets') && !query.has('parent')) {
      setStep(2)
    }
    earlyIdentityEdits.current = { name: false, description: false }
    setRestoredScope(scope)
  }, [cap, restoredScope, query])

  useEffect(() => {
    if (!restoredScope) return
    try {
      localStorage.setItem(draftKey(restoredScope), JSON.stringify({
        name, description, model, profile, device, reference, initialization, epochs, batch, seed, source,
        snapshotId, split, recipe, customRecipe, advancedRecipe, amp, parentId, savedId, editingFrom, validationPercent,
      }))
    } catch { /* Durable submissions can still be recovered from history. */ }
  }, [restoredScope, name, description, model, profile, device, reference, initialization, epochs, batch, seed,
    source, snapshotId, split, recipe, customRecipe, advancedRecipe, amp, parentId, savedId, editingFrom, validationPercent])

  useEffect(() => {
    if (!cap || !reopenId || job) return
    let disposed = false
    void api.getTrainerSubmission(cap, reopenId).then(receipt => {
      if (disposed) return
      if (receipt.scope_id !== cap.project_scope || receipt.submission_id !== reopenId)
        throw new Error('Saved receipt identity mismatch.')
      setReceiptLoading(false)
      setJob(receipt)
    }).catch(async issue => {
      if (disposed) return
      // A missing receipt alone is not sufficient: lost responses and
      // temporary failures must retain the saved operation for recovery.
      if (!query.has('submission') && axios.isAxiosError(issue) &&
          issue.response?.status === 409 && issue.response.data?.detail?.code === 'run_not_found') {
        try {
          const history = await api.getTrainerHistoryArchive(cap)
          if (disposed) return
          const removed = [...(history.deleted ?? []), ...(history.pending_deletion ?? [])]
            .some(entry => entry.kind === 'submission' && entry.id === reopenId)
          if (removed) {
            // The exact operation has a durable deletion authorization and
            // cannot be replayed. Leave every other pending request intact.
            const pending = pendingTrainerOperations(cap.project_scope)
              .find(operation => operation.intent.submission_id === reopenId)
            if (pending) clearTrainerOperation(pending)
            setSavedId(''); setReopenId(''); setEditingFrom('')
            setSubmittedReview(null); setName(''); setDescription('')
            setStep(0); setMessage(''); setReceiptLoading(false)
            return
          }
        } catch { /* Keep unresolved requests when deletion cannot be verified. */ }
      }
      if (!disposed) {
        setReceiptLoading(false)
        setMessage('Check or resend the saved preparation request.')
      }
    })
    return () => { disposed = true }
  }, [cap, reopenId, job, query])

  useEffect(() => {
    if (!cap || cap.preparation_recovery_version !== 1 || !savedId ||
        job?.prepare_only !== true || job.scope_id !== cap.project_scope || job.submission_id !== savedId) return
    const request = new AbortController()
    void api.getTrainerSavedConfiguration(cap, savedId, request.signal).then(intent => {
      if (!request.signal.aborted) setSubmittedReview(savedReview(intent))
    }).catch(() => { /* Keep the receipt visible; never substitute a draft. */ })
    return () => request.abort()
  }, [cap, savedId, job?.prepare_only, job?.scope_id, job?.submission_id])

  useEffect(() => {
    if (initialization !== 'upload' || !restoredScope || !/^managed:[0-9a-f]{32}\.(pt|pth)$/.test(reference)) return
    let active = true
    void api.getTrainerCapabilities(reference).then(value => {
      if (active && value.project_scope === restoredScope) {
        setCap(value)
        setVerifiedReference(value.checkpoint_model ? reference : '')
      }
    }).catch(() => { if (active) setVerifiedReference('') })
    return () => { active = false }
  }, [reference, restoredScope, initialization])

  const projectScope = cap?.project_scope
  const controlToken = cap?.control_token
  const catalogAvailable = Boolean(cap?.checkpoint_assets.some(item => item.model === model))
  async function refreshPartitions() {
    if (!cap || cap.partition_planner_version !== 1) return
    partitionRequest.current?.abort()
    const request = new AbortController()
    partitionRequest.current = request
    setPartitionLoading(true); setPartitionError('')
    try {
      const result = await api.getTrainerPartitions(cap,request.signal)
      if (request.signal.aborted) return
      if (result.project_scope !== cap.project_scope) throw new Error('Project changed.')
      setPartitionCatalog(result)
      if (!editingFrom) setSplit(old => Object.fromEntries(Object.entries(old).flatMap(([id,role]) => {
        const fixed = result.roles[id]
        return fixed === 'test' || fixed === 'excluded' ? [] : [[id, role && fixed ? fixed : role]]
      })))
    } catch (issue) {
      if (!request.signal.aborted) setPartitionError('Frozen partition reservations could not be verified. Refresh before training.')
      throw issue
    } finally { if (!request.signal.aborted) setPartitionLoading(false) }
  }
  useEffect(() => {
    setPartitionCatalog(null);setPartitionError('');setPartitionLoading(false)
    if (cap?.partition_planner_version === 1 && projectScope === restoredScope) void refreshPartitions().catch(()=>undefined)
    return () => partitionRequest.current?.abort()
  }, [projectScope,controlToken,restoredScope,cap?.partition_planner_version])

  const partitionRoles = useMemo<Record<string, PartitionRole>>(()=>partitionCatalog && partitionCatalog.project_scope === projectScope ? partitionCatalog.roles : {},[partitionCatalog,projectScope])
  const frozenPlan = source === 'snapshot' ? partitionCatalog?.items.find(plan=>plan.training_snapshot_id===snapshotId) : undefined
  function useFrozenPartition(plan: PartitionSummary) {
    if (inventoryRequest.current) void stopInventory()
    setSource('snapshot')
    setSnapshots(old=>old.includes(plan.training_snapshot_id)?old:[plan.training_snapshot_id,...old])
    setSnapshot(null);setSnapshotId(plan.training_snapshot_id);setSnapshotError('');setSplitError('')
    setSplit(Object.fromEntries([...plan.train_member_ids.map(id=>[id,'train'] as const),
      ...plan.validation_member_ids.map(id=>[id,'validation'] as const)]))
  }
  useEffect(() => {
    if (step !== 2 || initialization !== 'catalog' || !model || !catalogAvailable ||
        !projectScope || !controlToken || projectScope !== restoredScope || savedId) return
    const request = new AbortController()
    setAcquiringCheckpoint(true)
    setCheckpointError('')
    setReference('')
    setVerifiedReference('')
    void (async () => {
      try {
        const authority = { project_scope: projectScope, control_token: controlToken }
        const result = await api.acquireTrainerCheckpoint(authority, model, request.signal)
        if (result.project_scope !== projectScope || result.model !== model) throw new Error('Checkpoint response changed.')
        const verified = await api.getTrainerCapabilities(result.reference, request.signal)
        if (request.signal.aborted) return
        if (verified.project_scope !== projectScope || verified.checkpoint_model !== model) throw new Error('Checkpoint identity mismatch.')
        setCap(verified)
        setReference(result.reference)
        setVerifiedReference(result.reference)
      } catch (error) {
        if (!request.signal.aborted) setCheckpointError(readError('pretrained weights', error))
      } finally {
        if (!request.signal.aborted) setAcquiringCheckpoint(false)
      }
    })()
    return () => { request.abort(); setAcquiringCheckpoint(false) }
  }, [step, initialization, model, catalogAvailable, projectScope, controlToken, restoredScope, savedId, checkpointAttempt])

  useEffect(() => {
    if (!cap || profile || !restoredScope) return
    const available = Object.entries(cap.profiles).filter(([, devices]) => devices.length)
    if (available.length === 1) setProfile(available[0][0])
  }, [cap, profile, restoredScope])
  useEffect(() => {
    if (source !== 'snapshot' || !projectScope || !controlToken) return
    const request = new AbortController()
    const authority = { project_scope: projectScope, control_token: controlToken }
    setSnapshotError('');setSnapshotItems([])
    void api.getTrainerStorage(authority, request.signal).then(result => {
      if (!request.signal.aborted && result.project_scope === projectScope) {
        const items=result.items.filter(item=>item.kind==='snapshot' && item.details?.composition_kind!=='independent_test').sort(newestDatasetFirst)
        setSnapshotItems(items);setSnapshots(items.filter(item=>item.state==='retained').map(item=>item.id))
      }
    }).catch(() => {
      if (!request.signal.aborted) setSnapshotError('The project snapshot library is unavailable.')
    })
    return () => request.abort()
  }, [source, projectScope, controlToken])

  useEffect(() => {
    if(source!=='snapshot'||savedId||!snapshotId||restoredScope!==projectScope)return
    const removed=snapshotItems.find(item=>item.id===snapshotId&&['reclaimed','interrupted'].includes(item.state))
    if(removed){setSnapshotId('');setSnapshot(null);setSplit({});setSplitError('The previously selected snapshot was reclaimed or cleanup is incomplete. Select another dataset.')}
  },[source,savedId,snapshotId,snapshotItems,restoredScope,projectScope])

  useEffect(() => {
    if (source !== 'snapshot' || !snapshotId || !projectScope || !controlToken) return
    const request = new AbortController()
    setSnapshotError('')
    void api.getTrainerSnapshot({ project_scope: projectScope, control_token: controlToken }, snapshotId, request.signal)
      .then(result => {
        if (!request.signal.aborted && result.project_scope === projectScope && result.snapshot_id === snapshotId) {
          setSnapshot(result)
          if (result.composition?.kind === 'adaptation') setSplit(Object.fromEntries(
            Object.entries(result.composition.members).map(([id, row]) => [id, row.role])))
        }
      }).catch(() => {
        if (!request.signal.aborted) setSnapshotError('The sealed snapshot could not be verified.')
      })
    return () => request.abort()
  }, [source, snapshotId, projectScope, controlToken])

  async function selectInitialization(value: string, selectedId?: string) {
    const request = ++initializationRequest.current
    setInitialization(value)
    setCheckpointError('')
    setReference('')
    setVerifiedReference('')
    setParentId('')
    setMessage('')
    setTrustedDigest('')
    setTensors([])
    if (value === 'tensor') {
      setProfile('trusted-local-v1')
      setDevice('cpu')
    } else if (value !== 'registered') return
    setParents([])
    try {
      const current = await api.getTrainerCapabilities()
      if (request !== initializationRequest.current || current.project_scope !== cap?.project_scope) return
      const lake = await api.getModelLake(current)
      if (request !== initializationRequest.current || lake.scope !== current.project_scope) return
      if (value==='tensor') {
        const rows=(lake.intake??[]).filter(row=>row.tensor_training)
        setTensors(rows)
        const selected=rows.find(row=>row.id===selectedId)
        if (selected) {
          setParentId(selected.id)
          setModel(selected.resource??'yolov8n.pt')
        }
        if (!rows.length) setMessage('Store compatible numeric weights or convert a checkpoint in Models on Windows.')
        return
      }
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
      if (request === initializationRequest.current) setMessage('Registered checkpoint inventory is unavailable.')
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
  const rawRows = useMemo<TrainerCandidate[] | undefined>(()=>source === 'snapshot' ? snapshot?.members.map(item => ({ ...item, eligible: true, state: 'prepared' }))
    : source === 'approved' ? images?.items : undefined,[source,snapshot,images?.items])
  const rows = useMemo(()=>Object.keys(partitionRoles).length ? rawRows?.map(row=>({...row,partition_role:partitionRoles[row.stable_image_id]})) : rawRows,[rawRows,partitionRoles])
  const members = rows?.filter(item => item.eligible === true)
  const pathParts = (path: string) => path.toLowerCase().split(/[\\/]/).slice(0, -1)
  const candidates = (members ?? []).filter(item => !isTrainingExcluded(item))
  const selectedCandidates = candidates.filter(item => Boolean(split[item.stable_image_id]))
  const pendingSplit = selectedCandidates.some(item => split[item.stable_image_id] === 'selected')
  const selectedCount = selectedCandidates.length
  const partialReady = Boolean(images?.dataset_binding && images.scan_id === scanProgress?.scan_id &&
    !inventoryError && (!inventoryLoading || scanProgress?.state === 'running' || scanProgress?.state === 'complete'))
  const recommendation = recommendTraining(cap, model, profile, device, selectedCount, epochs)
  const options = cap?.profiles[profile] ?? []
  const limits = cap?.limits
  // The execution recipe is an internal admission fact, not a user-facing mode.
  const importing = initialization==='tensor'
  const adaptation = importing ? cap?.tensor_adaptation?.[model] : undefined
  const tensor = importing ? tensors.find(row=>row.id===parentId) : undefined
  const localResearch = !importing && profile === 'trusted-local-v1' && cap?.local_research_version === 1
  const localCpu = profile === 'trusted-local-v1' && device === 'cpu'
  const extendedAvailable = !importing && localCpu && Boolean(limits?.extended_research_epochs)
  const researchEpochs = (profile === 'strict-linux-cpu-v1'
    ? limits?.strict_research_epochs : limits?.trusted_research_epochs) ?? 3
  const researchImages = limits?.research_max_images ?? 96
  const extended = !localResearch && extendedAvailable && (epochs > researchEpochs || selectedCount > researchImages)
  const workload = importing ? (adaptation ? 'research' : 'smoke') : localResearch ? 'local_research' : extended ? 'extended_research' : 'research'
  const maxEpochs = importing ? (adaptation ? researchEpochs : 3) : localResearch ? limits?.local_research_epochs ?? 500 : extendedAvailable ? limits!.extended_research_epochs! : researchEpochs
  const maxBatch = importing ? 2 : localResearch ? limits?.local_research_batch ?? 64 : (profile === 'strict-linux-cpu-v1'
    ? limits?.strict_research_batch : device === 'cpu' ? limits?.cpu_research_batch : limits?.cuda_research_batch) ?? 2
  const maxImages = importing ? 62 : localResearch ? limits?.local_research_images ?? 10000 : extendedAvailable ? limits?.extended_research_images ?? researchImages : researchImages
  const imageEpochLimit = limits?.extended_research_image_epochs
  const expandedSettings = !importing && (cap?.research_settings_version ?? 0) >= 2 && profile === 'trusted-local-v1'
  const localCuda = localResearch && device !== 'cpu' && Boolean(device) && cap?.local_cuda_policy_version === 1
  const supportedSizes = expandedSettings ? cap?.research_image_sizes ?? [96, 128, 160] : [96, 128, 160]
  const baseRecipe = customRecipe ? recipe : { schema_version: 1, image_size: recipe.image_size,
    optimizer: 'AdamW', learning_rate_ppm: 1000, horizontal_flip_ppm: 500000 }
  const effectiveRecipe: ResearchRecipe = adaptation ?? (localCuda
    ? { ...baseRecipe, ...(customRecipe ? advancedRecipe : defaultAdvancedRecipe), schema_version: 3, amp }
    : expandedSettings && (recipe.image_size > 160 || customRecipe)
      ? { ...baseRecipe, ...(customRecipe ? advancedRecipe : defaultAdvancedRecipe), schema_version: 2 } : baseRecipe)
  const effectiveSize = effectiveImageSize(effectiveRecipe.image_size)
  const pixelLimit = localResearch ? undefined : extended ? cap?.extended_pixel_epoch_limit : cap?.research_pixel_epoch_limit
  const modelCapability = cap?.models.find(item => item.resource === model)
  const requirements = importing ? undefined : localResearch || effectiveRecipe.schema_version === 2
    ? modelCapability?.research_gpu_requirements_by_size?.[String(effectiveRecipe.image_size)]?.[batch - 1]
    : modelCapability?.gpu_requirements?.[workload]?.[batch - 1]
  const cpuWorkingMiB = modelCapability?.research_cpu_memory_mib_by_size?.[String(effectiveRecipe.image_size)]?.[batch - 1]
  const availableRam = cap?.hardware?.available_memory_bytes
  const insufficientCpu = device === 'cpu' && (localResearch
    ? (cpuWorkingMiB != null && availableRam != null && (cpuWorkingMiB + 2048) * 1048576 > availableRam) || modelCapability?.research_cpu_requirements_by_size?.[String(effectiveRecipe.image_size)]?.[batch - 1] === false
    : effectiveRecipe.schema_version === 2 && modelCapability?.research_cpu_requirements_by_size?.[String(effectiveRecipe.image_size)]?.[batch - 1] === false)
  const selectedDevice = cap?.devices.find(item => item.id === device)
  const cudaEstimate = localCuda ? modelCapability?.local_cuda_estimated_mib_by_size?.[String(effectiveRecipe.image_size)]?.[batch - 1] : undefined
  const cudaFree = localCuda ? selectedDevice?.free_mib : undefined
  const insufficientGpu = !localCuda && device !== 'cpu' && requirements && selectedDevice &&
    ((selectedDevice.total_mib ?? 0) < requirements[0] || (selectedDevice.free_mib ?? 0) < requirements[1])
  const parent = parents.find(item => item.id === parentId)
  const modelIssue = capabilityError || (!cap ? 'Loading training capabilities.'
    : modelChoicePending ? 'Confirm the selected model variant.'
    : !cap.models.some(item => item.resource === model && item.checkpoint_supported) ? 'Select an available model family and size.' : '')
  const matchingParents = parents.filter(item => modelOf(item) === model)
  const selectedAsset = cap?.checkpoint_assets.find(item => item.model === model)
  const initializationIssue = importing
    ? (!tensor || model!==(tensor.resource??'yolov8n.pt') || !localCpu ? 'Select compatible tensors for the selected model and local CPU training.'
      : trustedDigest!==tensor.sha256 ? 'Confirm the weight source and ordered class mapping.' : '')
    : initialization === 'registered'
    ? (!parent || modelOf(parent) !== model ? 'Select a registered checkpoint matching the chosen model.'
      : snapshot?.composition?.kind === 'adaptation' && snapshot.composition.parent.version_id !== parent.id
        ? 'Select the registered checkpoint pinned by this composition.' : '')
    : (!model || !reference || cap?.checkpoint_model !== model || reference !== verifiedReference
      ? acquiringCheckpoint ? 'Acquiring and verifying pretrained weights...'
        : checkpointError || 'Verify the checkpoint for the selected model.' : '')
  const reason = active(job) ? 'A submission is active.'
    : datasetBusy || partitionBusy || partitionLoading ? 'Wait for dataset readiness and partition operations to complete.'
    : partitionError ? partitionError
    : capabilityError ? capabilityError
    : !cap?.framework_available ? 'The pinned Trainer framework is unavailable.'
    : !options.includes(device) ? 'Choose an available execution profile and device.'
    : extended && (profile !== 'trusted-local-v1' || device !== 'cpu' || !limits?.extended_research_epochs)
      ? 'Extended research requires the local CPU profile.'
    : localCuda && cudaFree === 0 ? 'The selected GPU currently reports no free VRAM. Free GPU memory and refresh hardware information.'
    : insufficientGpu ? `This configuration needs ${requirements[0]} MiB CUDA capacity and ${requirements[1]} MiB free.`
    : insufficientCpu ? 'The configured model, image size and batch need more than the available CPU worker memory budget.'
    : !importing && !supportedSizes.includes(recipe.image_size) ? 'Choose an image size supported by this execution profile.'
    : effectiveRecipe.schema_version === 2 && pixelLimit && (train.length + validation.length) * epochs * effectiveSize ** 2 > pixelLimit
      ? 'Reduce image count, epochs or image size to fit the combined execution limit.'
    : modelIssue ? modelIssue
    : initializationIssue ? initializationIssue
    : source === 'source' ? 'Import and approve source annotations in Saved App Output before continuing.'
    : source === 'snapshot' && !snapshot ? 'Choose a verified snapshot.'
    : source === 'approved' && ((inventoryLoading && !partialReady) || !images || inventoryError)
      ? inventoryError || 'Waiting for approved images.'
    : Object.values(split).filter(Boolean).length > selectedCount ? 'Some selected images are still being checked or are unavailable. Review the selection.'
    : pendingSplit ? 'Create a train/validation split for the selected images.'
    : selectedCandidates.some(row=>row.partition_role && split[row.stable_image_id]!==row.partition_role) ? 'The selection must respect frozen partition roles.'
    : !train.length || !validation.length ? 'Select training images and create a train/validation split.'
    : selectedCount > maxImages ? (localResearch ? `The current dataset format supports up to ${maxImages.toLocaleString()} images per run.` : `This execution profile currently supports ${maxImages} images per run. Choose the local profile for larger runs.`)
    : extended && imageEpochLimit && (train.length + validation.length) * epochs > imageEpochLimit
      ? `Reduce images or epochs to fit the combined limit of ${imageEpochLimit} image-epochs.`
    : !Number.isInteger(seed) || seed < 0 || seed > 2147483647 ? 'Enter a valid training seed.'
    : !Number.isInteger(epochs) || epochs < 1 || epochs > maxEpochs ? `Enter 1 to ${maxEpochs} epochs for the selected execution profile.`
    : !Number.isInteger(batch) || batch < 1 || batch > maxBatch ? `Enter a batch size from 1 to ${maxBatch} for the selected device.`
    : !Number.isInteger(effectiveRecipe.learning_rate_ppm) || effectiveRecipe.learning_rate_ppm < 100 || effectiveRecipe.learning_rate_ppm > 20000 ||
      !Number.isInteger(effectiveRecipe.horizontal_flip_ppm) || effectiveRecipe.horizontal_flip_ppm < 0 || effectiveRecipe.horizontal_flip_ppm > 1000000
      || (effectiveRecipe.schema_version >= 2 && !validAdvancedRecipe(effectiveRecipe))
      ? 'Enter valid advanced training settings.' : ''

  function reuseSavedSplit(previous:TrainerPreviousSplit){
    if(!snapshot||snapshot.snapshot_id!==snapshotId||source!=='snapshot'||step!==2||working||active(job))return
    const assignments=[...previous.train_member_ids.map(id=>[id,'train'] as const),
      ...previous.validation_member_ids.map(id=>[id,'validation'] as const)]
    const allowed=new Set(candidates.map(row=>row.stable_image_id))
    if(!previous.train_member_ids.length||!previous.validation_member_ids.length||
        new Set(assignments.map(([id])=>id)).size!==assignments.length||
        assignments.some(([id,role])=>!allowed.has(id)||partitionRoles[id]&&partitionRoles[id]!==role)){
      setSplitError('The saved split conflicts with the current eligible images or frozen partition roles. Review membership.');return
    }
    setSplit(Object.fromEntries(assignments));setSplitError('')
    setValidationPercent(Math.min(50,Math.max(5,Math.round(100*previous.validation_member_ids.length/assignments.length))))
  }

  function selectCandidates(mode: 'first' | 'all' | 'clear', count?: number) {
    setSplitError('')
    if (mode === 'clear') { setSplit({}); return }
    if (mode === 'first' && (!Number.isSafeInteger(count) || count! < 1)) {
      setSplitError('Enter a positive whole number of images.')
      return
    }
    const selected = mode === 'all' ? candidates : candidates.slice(0, count)
    setSplit(Object.fromEntries(selected.map(item => [item.stable_image_id, item.partition_role === 'train' || item.partition_role === 'validation' ? item.partition_role : 'selected'])))
  }

  function changeDataSource(value: string) {
    if (source === value) return
    if (value === 'source' && inventoryRequest.current) {
      void stopInventory()
      attemptedScope.current = ''
    }
    if (source === 'snapshot' || value === 'snapshot') setSplit({})
    setSource(value)
    setSnapshot(null)
    setSnapshotId('')
    setSnapshotError('')
    setSplitError('')
  }

  function invalidateSplit() {
    setSplit(previous => Object.fromEntries(Object.entries(previous)
      .filter(([, value]) => Boolean(value)).map(([id]) => [id, partitionRoles[id] === 'train' || partitionRoles[id] === 'validation' ? partitionRoles[id] : 'selected'])))
    setSplitError('')
  }

  async function generateSplit() {
    setSplitError('')
    if (selectedCandidates.length < 2) {
      setSplitError('Select at least two training candidates first.')
      return
    }
    if (splitPolicy === 'existing') {
      const proposed: Record<string, 'train' | 'validation'> = {}
      for (const item of selectedCandidates) {
        if (item.partition_role === 'train' || item.partition_role === 'validation') {
          proposed[item.stable_image_id] = item.partition_role
          continue
        }
        const parts = pathParts(item.normalized_rel_path)
        const isTrain = parts.some(part => ['train', 'training'].includes(part))
        const isVal = parts.some(part => ['val', 'valid', 'validation'].includes(part))
        if (isTrain === isVal) {
          setSplitError('Some selected images do not have an unambiguous train or validation folder. Generate a split or adjust membership manually.')
          return
        }
        proposed[item.stable_image_id] = isTrain ? 'train' : 'validation'
      }
      if (!Object.values(proposed).includes('train') || !Object.values(proposed).includes('validation')) {
        setSplitError('Select images from both existing train and validation folders.')
        return
      }
      setSplit(proposed)
      return
    }
    if (!Number.isInteger(validationPercent) || validationPercent < 5 || validationPercent > 50 ||
        !Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
      setSplitError('Choose a valid validation percentage and seed.')
      return
    }
    setWorking(true)
    try {
      const ranked = await Promise.all(selectedCandidates.map(async item => {
        const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(
          JSON.stringify(['trainer-ui-explicit-split-v1', seed, item.stable_image_id])))
        return { id: item.stable_image_id, rank: Array.from(new Uint8Array(bytes), x => x.toString(16).padStart(2, '0')).join('') }
      }))
      ranked.sort((a, b) => a.rank.localeCompare(b.rank) || a.id.localeCompare(b.id))
      const count = Math.min(ranked.length - 1, Math.max(1, Math.round(ranked.length * validationPercent / 100)))
      const fixed = ranked.filter(item=>['train','validation'].includes(partitionRoles[item.id]??''))
      const unfixed = ranked.filter(item=>!partitionRoles[item.id])
      const remainingVal = Math.min(unfixed.length,Math.max(0,count-fixed.filter(item=>partitionRoles[item.id]==='validation').length))
      setSplit(Object.fromEntries([...fixed.map(item=>[item.id,partitionRoles[item.id] as 'train'|'validation'] as const),
        ...unfixed.map((item,index)=>[item.id,index<remainingVal?'validation':'train'] as const)]))
    } catch {
      setSplitError('Could not generate the split.')
    } finally { setWorking(false) }
  }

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
      if (refreshed.project_scope !== cap.project_scope) throw new Error('Project changed.')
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
    if (!cap || working || refreshing || reason || savedId || step !== 3 || !name.trim()) return
    setWorking(true)
    setMessage('')
    const id = crypto.randomUUID().replace(/-/g, '')
    const startedAt=Date.now()
    setPendingPreparation({stage:source==='approved'?'snapshot':'submit',startedAt,existingSnapshot:source==='snapshot'})
    try {
      let selectedSnapshot = source === 'snapshot' ? snapshot?.snapshot_id : undefined
      if (source === 'approved' && images) {
        if (images.dataset_binding && cap.candidate_scan_version === 1) {
          const byId = new Map(images.items.map(row => [row.stable_image_id, row]))
          const selected = [...train, ...validation].map(id => byId.get(id))
          if (selected.some(row => !row)) throw new Error('Selected images changed.')
          if (inventoryRequest.current) {
            await stopInventory()
            // The chosen subset is explicit; unfinished global selection is
            // never materialized. Returning to Configure may resume the scan.
          }
          selectedSnapshot = await api.prepareSelectedTrainerSnapshot(cap.project_scope, images.dataset_binding,
            selected as TrainerCandidate[], localResearch ? 600_000 : undefined)
        } else if (images.inventory_token) {
          selectedSnapshot = await api.prepareTrainerSnapshot(images.inventory_token, [...train, ...validation])
        }
      }
      if (!selectedSnapshot) return
      setPendingPreparation({stage:'submit',startedAt,existingSnapshot:source==='snapshot'})
      setSavedId(id)
      const values = { submission_id: id, prepare_only: true, experiment_name: name.trim(),
        ...(description.trim() ? { experiment_description: description.trim() } : {}), snapshot_id: selectedSnapshot, model, profile, workload, device,
        ...(tensor ? { tensor_parent:{version_id:tensor.id, sha256:tensor.sha256, trust_acknowledged:true} }
          : initialization === 'registered' && parent
          ? { registered_parent: { version_id: parent.id, role: parent.role } }
          : { checkpoint_reference: reference }), epochs, batch_size: batch, training_seed: seed,
        ...(importing && !adaptation ? {} : {research_settings: effectiveRecipe}),
        split: { kind: 'explicit', policy_version: 1, train_member_ids: train, validation_member_ids: validation } }
      setSubmittedReview({
        tensorId: tensor?.id, scope: cap.project_scope, id, name: values.experiment_name, model: values.model,
        epochs: values.epochs, batch: values.batch_size, seed: values.training_seed,
        train: values.split.train_member_ids.length, validation: values.split.validation_member_ids.length,
        sourceMembers: [...values.split.train_member_ids,...values.split.validation_member_ids],
        profile: values.profile, device: values.device, workload: values.workload, snapshot: selectedSnapshot, settings: importing ? adaptation : effectiveRecipe,
        initialization: tensor ? "Imported numeric weights · "+tensor.id : parent && initialization === 'registered' ? `${parent.name || modelOf(parent)} · ${parent.role}` : 'Pretrained weights (COCO)',
        checkpoint: tensor ? tensor.sha256 : parent && initialization === 'registered' ? parent.id : reference,
      })
      const receipt = await api.submitTrainerRun(cap, values)
      setSavedId(receipt.submission_id)
      setJob(receipt)
    } catch (error) {
      const code = axios.isAxiosError(error) ? error.response?.data?.detail?.code : null
      if (['stale_inventory', 'dataset_changed', 'source_changed', 'approval_changed', 'class_map_changed'].includes(code)) {
        setInventoryError('Selected annotations or approvals changed. Refresh dataset readiness and review the selection.')
        setMessage('Dataset verification failed. Return to Configure and refresh before preparing again.')
      } else setMessage('Preparation could not be confirmed. Check the saved request before submitting again.')
    } finally {
      setPendingPreparation(null)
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

  async function retryPreparation() {
    if (!cap || !job || working || !canRetryTrainerPreparation(job) || job.scope_id !== cap.project_scope) return
    setWorking(true)
    setStep(3)
    setMessage('')
    try {
      const receipt = await api.retryTrainerPreparation(cap, job)
      setSavedId(receipt.submission_id)
      setReopenId(receipt.submission_id)
      setJob(receipt)
      setSubmittedReview(previous => previous?.id === job.submission_id
        ? { ...previous, id: receipt.submission_id } : null)
      setEditingFrom('')
      // An explicit URL makes the successor reopenable even if browser storage
      // is lost. Repeated retry of the old URL is idempotent on the server.
      setQuery({ view: 'new', submission: receipt.submission_id, ...(cycle ? {cycle} : {}) }, { replace: true, state: { trainerWizardKey: wizardKey } })
    } catch (issue) {
      setMessage('Retry could not be confirmed. Retry preparation again to find or create the same linked attempt. ' +
        (axios.isAxiosError(issue) ? String(issue.response?.data?.detail?.code ?? '') : ''))
    } finally { setWorking(false) }
  }

  async function editConfiguration() {
    if (!cap || !job || working || !canRetryTrainerPreparation(job) || job.scope_id !== cap.project_scope) return
    setWorking(true)
    setMessage('')
    try {
      const intent = await api.getTrainerSavedConfiguration(cap, job.submission_id)
      if (intent.resume_source) {
        setSavedId(''); setReopenId(''); setJob(null); setSubmittedReview(null)
        setQuery({ view: 'new', resume: intent.resume_source.source_run_id }, { replace: true, state: { trainerResumeEdit: intent } })
        return
      }
      const settings = intent.research_settings
      const restoredRecipe = { schema_version: 1, image_size: settings?.image_size ?? 160,
        optimizer: settings?.optimizer ?? 'AdamW', learning_rate_ppm: settings?.learning_rate_ppm ?? 1000,
        horizontal_flip_ppm: settings?.horizontal_flip_ppm ?? 500000 }
      const restoredAdvanced = Object.fromEntries(advancedSettings.map(field =>
        [field.key, settings?.[field.key] ?? field.defaultValue])) as AdvancedRecipe
      const restoredSplit = Object.fromEntries([
        ...intent.split.train_member_ids.map(id => [id, 'train'] as const),
        ...intent.split.validation_member_ids.map(id => [id, 'validation'] as const),
      ])
      const restoredPercent = Math.min(50, Math.max(5, Math.round(
        intent.split.validation_member_ids.length / Object.keys(restoredSplit).length * 100)))
      const draft = { name: intent.experiment_name ?? '', description: intent.experiment_description ?? '',
        model: intent.model, profile: intent.profile, device: intent.device, epochs: intent.epochs,
        batch: intent.batch_size, seed: intent.training_seed, source: 'snapshot',
        snapshotId: intent.snapshot_id, split: restoredSplit, recipe: restoredRecipe,
        customRecipe: Boolean(settings), advancedRecipe: restoredAdvanced, amp: settings?.amp === true,
        // Official initialization may have come from acquisition or upload;
        // keep the exact saved managed checkpoint rather than reacquiring it.
        initialization: intent.tensor_parent ? 'tensor' : intent.registered_parent ? 'registered' : 'upload',
        reference: intent.checkpoint_reference ?? '', parentId: intent.tensor_parent?.version_id ?? intent.registered_parent?.version_id ?? '',
        savedId: '', editingFrom: job.submission_id, validationPercent: restoredPercent }
      let persisted = true
      try { localStorage.setItem(draftKey(cap.project_scope), JSON.stringify(draft)) }
      catch { persisted = false }
      ++initializationRequest.current
      setName(draft.name); setDescription(draft.description); setModel(draft.model); setModelChoicePending(false)
      setProfile(draft.profile); setDevice(draft.device); setEpochs(draft.epochs); setBatch(draft.batch); setSeed(draft.seed)
      setRecipe(restoredRecipe); setAdvancedRecipe(restoredAdvanced); setCustomRecipe(draft.customRecipe); setAmp(draft.amp)
      setSource('snapshot'); setSnapshot(null); setSnapshotId(draft.snapshotId); setSnapshots(old => old.includes(draft.snapshotId) ? old : [draft.snapshotId, ...old])
      setSplit(restoredSplit); setSplitPolicy('generated'); setValidationPercent(restoredPercent)
      setSplitError(''); setSnapshotError(''); setCheckpointError('')
      setInitialization(draft.initialization); setReference(draft.reference); setVerifiedReference('')
      setParentId(draft.parentId); setJob(null); setSavedId(''); setReopenId(''); setSubmittedReview(null)
      setEditingFrom(draft.editingFrom); setStep(2)
      if (persisted && query.has('submission')) {
        // Reopen the editable draft so its checkpoint and snapshot are verified again.
        setQuery({ view: 'new', ...(cycle ? {cycle} : {}) }, { replace: true })
      } else {
        if (intent.tensor_parent) void selectInitialization('tensor', draft.parentId)
        else if (intent.registered_parent) void selectInitialization('registered', draft.parentId)
        if (!persisted) setMessage('Configuration restored. Browser storage is unavailable; changes may not survive reopening.')
      }
    } catch (issue) { setMessage(readError('saved configuration', issue)) }
    finally { setWorking(false) }
  }

  const evaluationRequest = useRef<AbortController|null>(null)
  const [originalDataset,setOriginalDataset] = useState<'training_validation'|'independent_test'>('training_validation')
  const [originalSnapshot,setOriginalSnapshot] = useState('')
  const [originalSnapshotBusy,setOriginalSnapshotBusy] = useState(false)
  const [reservedCampaign,setReservedCampaign] = useState<LakeOperationalCampaign>()
  useEffect(()=>{
    setReservedCampaign(undefined)
    if(!cap||!savedId||boundJob?.status!=='preparation_ready'||!submittedReview?.tensorId)return
    const controller=new AbortController()
    api.getModelLake(cap,controller.signal).then(lake=>{
      if(controller.signal.aborted)return
      const record=lake.operational_campaigns?.find(row=>row.preparation_id===savedId&&row.status!=='closed')
      setReservedCampaign(record)
    }).catch(()=>{if(!controller.signal.aborted)setMessage('Could not inspect the current operational reservation. It will be rechecked before evaluation.')})
    return()=>controller.abort()
  },[cap?.project_scope,cap?.control_token,savedId,boundJob?.status,submittedReview?.tensorId])
  useEffect(()=>{
    setOriginalDataset('training_validation')
    setOriginalSnapshot('')
    setOriginalSnapshotBusy(false)
    return ()=>evaluationRequest.current?.abort()
  },[savedId,cap?.project_scope,wizardKey])
  const originalHeldOutReady = !!reservedCampaign || originalDataset==='training_validation' ||
    (cap?.held_out_evaluation_version===1 && /^[0-9a-f]{64}$/.test(originalSnapshot))

  async function evaluateWeights() {
    if (!cap || working || originalSnapshotBusy || !originalHeldOutReady || !frozen?.tensorId || boundJob?.status!=='preparation_ready') return
    const controller = new AbortController()
    evaluationRequest.current = controller
    setWorking(true)
    try {
      const prepared = await api.getTrainerSavedConfiguration(cap,savedId,controller.signal)
      if (controller.signal.aborted) return
      if (prepared.tensor_parent?.version_id!==frozen.tensorId || prepared.tensor_parent.sha256!==frozen.checkpoint ||
          prepared.snapshot_id!==frozen.snapshot) throw new Error('Preparation changed')
      const lake=await api.getModelLake(cap,controller.signal)
      if(controller.signal.aborted)return
      if(lake.scope!==cap.project_scope)throw new Error('Project changed')
      const reservation=lake.operational_campaigns?.find(row=>row.preparation_id===savedId&&row.status!=='closed')
      if(reservation&&(reservation.anchor.id!==frozen.tensorId||reservation.anchor.sha256!==frozen.checkpoint))
        throw new Error('Reserved anchor changed')
      const dataset=reservation?'independent_test':originalDataset
      const snapshot=reservation?.test_snapshot_id??originalSnapshot
      await api.submitTrainerEvaluation(cap, {
        submission_id:crypto.randomUUID().replace(/-/g,''), preparation:prepared,
        profile:'trusted-local-v1', device:'cpu', dataset,
        ...(dataset==='independent_test'?{snapshot_id:snapshot}:{}),
        settings:reservation?.settings??{image_size:96, batch_size:2, confidence_ppm:1000, iou_ppm:450000,
          seed:19, precision:'fp32', max_detections:32},
      })
      if (!controller.signal.aborted) setQuery({view:'runs'})
    } catch {
      if (!controller.signal.aborted) setMessage('Evaluation could not be confirmed. Check Training runs for the saved request before retrying.')
    } finally { if (!controller.signal.aborted) setWorking(false) }
  }

  async function advance(launch: boolean) {
    if (!cap || !job || working || job.scope_id !== cap.project_scope || job.submission_id !== savedId ||
        (launch && (job.status !== 'preparation_ready' || job.run_id))) return
    setWorking(true)
    setLaunching(launch)
    try {
      const receipt = await api.continueTrainerPreparation(cap, job, launch)
      if (receipt.scope_id !== cap.project_scope || receipt.submission_id !== job.submission_id ||
          !Number.isInteger(receipt.revision) || receipt.revision < job.revision ||
          (job.run_id && receipt.run_id !== job.run_id))
        throw new Error('Prepared receipt identity mismatch.')
      setJob(receipt)
      setMessage('')
    } catch { setMessage('The request could not be confirmed. Check the current receipt before trying again.') }
    finally { setLaunching(false); setWorking(false) }
  }

  function selectModel(resource: string) {
    if (working || refreshing || capabilityError || resource === model || !cap?.models.some(item => item.resource === resource && item.checkpoint_supported)) return
    setModel(resource)
    setReference('')
    setVerifiedReference('')
    setMessage('')
    if (initialization === 'tensor') void selectInitialization('catalog')
    else if (initialization === 'registered') void selectInitialization('registered')
    else { ++initializationRequest.current; setParentId('') }
  }

  // Naming needs no capability or inventory read. Later stages still wait for
  // refreshed backend state; explicit receipt reopening keeps its existing gate.
  const nextBlocked = working || datasetBusy || (refreshing && (step !== 0 || query.has('submission'))) ||
    (step === 0 ? !name.trim() : step === 1 ? Boolean(modelIssue) : Boolean(reason))
  const frozen = submittedReview?.scope === cap?.project_scope && submittedReview?.id === savedId &&
    (!job || job.submission_id === savedId) ? submittedReview : null
  const review = savedId ? frozen : {
    name, model, epochs, batch, seed, train: train.length, validation: validation.length, profile, device, workload, settings: importing ? adaptation : effectiveRecipe,
    initialization: tensor ? "Imported numeric weights · "+tensor.id : initialization === 'registered' && parent ? `${parent.name || modelOf(parent)} · ${parent.role}` : 'Pretrained weights (COCO)',
    checkpoint: tensor ? tensor.sha256 : initialization === 'registered' && parent ? parent.id : reference,
    snapshot: snapshotId || 'New snapshot from approved images',
  }
  function advancedFields(fields: readonly typeof advancedSettings[number][]) {
    return fields.map(field => <label key={field.key}>{field.label}
      <input aria-label={field.label} className="input mt-1 block w-full" type="number" min="0"
        max={field.max} step="0.000001"
        value={Number.isFinite(advancedRecipe[field.key]) ? advancedRecipe[field.key] / 1000000 : ''}
        onChange={event => setAdvancedRecipe(current => ({ ...current,
          [field.key]: Math.round(event.target.valueAsNumber * 1000000) }))} />
    </label>)
  }
  const experimentTitle = savedId ? job?.experiment_name ?? frozen?.name ?? 'Saved experiment' : name || 'New experiment'
  if (restoring) return <section className="panel flex items-start justify-between gap-3 p-4" aria-busy={!capabilityError}>
    <p role="status" className="text-sm text-gray-300">{capabilityError || 'Restoring saved experiment...'}</p>
    {capabilityError && <TrainerRefreshButton disabled={refreshing} onRefresh={() => { void refresh() }} />}
  </section>
  const configurationReview = <section aria-label={savedId ? 'Prepared experiment' : 'Experiment configuration'}
    className="space-y-4 rounded-md border border-gray-700 bg-gray-900/50 p-4 sm:p-5">
    <div>
      <p className="text-xs font-medium uppercase tracking-wide text-gray-400">{savedId ? 'Saved experiment' : 'Review your configuration'}</p>
      <h3 className="mt-1 break-words text-lg font-semibold">{experimentTitle}</h3>
      {savedId && job?.experiment_description && <p className="mt-1 break-words text-sm text-gray-300">{job.experiment_description}</p>}
    </div>
    {review ? <>
      <dl className="grid grid-cols-2 gap-3 text-sm lg:grid-cols-4">
        <div><dt className="text-xs text-gray-400">Model</dt><dd className="mt-1 break-words font-medium">{review.model}</dd></div>
        <div><dt className="text-xs text-gray-400">Training / validation</dt><dd className="mt-1 font-medium tabular-nums">{review.train} / {review.validation} images</dd></div>
        <div><dt className="text-xs text-gray-400">{'resumeSource' in review&&review.resumeSource?'Additional epochs / batch':'Epochs / batch'}</dt><dd className="mt-1 font-medium tabular-nums">{review.epochs} / {review.batch}</dd></div>
        <div><dt className="text-xs text-gray-400">Compute</dt><dd className="mt-1 break-words font-medium">{labelProfile(review.profile)} · {labelDevice(review.device,cap?.devices)}</dd></div>
      </dl>
      {review.settings?.schema_version === 3 && <p className="text-sm text-gray-300">Precision: {review.settings.amp ? "Automatic mixed precision (AMP)" : "Full precision (FP32)"}</p>}
      <div className="border-t border-gray-700 pt-3 text-sm">
        <p className="text-xs text-gray-400">Initialization</p>
        <p className="mt-1 break-words">{review.initialization}</p>
        {'resumeSource' in review&&review.resumeSource&&<p className="mt-1 text-xs text-gray-400">Source run: <Link className="text-blue-300 underline" to={`/trainer?view=${review.resumeSource.source_recovery_sha256?'runs':'results'}&run=${review.resumeSource.source_run_id}`}>{review.resumeSource.source_run_id.slice(0,12)}</Link>. Only additional epochs are planned.</p>}
      </div>
      {frozen?.tensorId && boundJob?.status==='preparation_ready' && <section aria-label="Imported model validation" className="space-y-2 text-sm">
        <p>Evaluate the original weights before training. Original-domain retention remains unknown.</p>
        {reservedCampaign?<div className="space-y-1">
          <p>Reserved operational target: {reservedCampaign.test_snapshot_id.slice(0,12)}</p>
          <p>{reservedCampaign.settings.image_size} px, confidence {reservedCampaign.settings.confidence_ppm/1e6}, IoU {reservedCampaign.settings.iou_ppm/1e6}, max detections {reservedCampaign.settings.max_detections}, batch {reservedCampaign.settings.batch_size}, seed {reservedCampaign.settings.seed}, CPU FP32, fixed-square letterboxing and single-label NMS.</p>
          <p>Evaluate the original on this exact target before starting training. Extra submissions may invalidate eligibility.</p>
        </div>:<>
        <label className="block text-sm">Original weights evaluation dataset
          <select className="input block w-full" value={originalDataset} disabled={working||originalSnapshotBusy}
            onChange={event=>setOriginalDataset(event.target.value==='independent_test'?'independent_test':'training_validation')}>
            <option value="training_validation">Saved validation split</option>
            {cap?.held_out_evaluation_version===1&&<option value="independent_test">Frozen held-out test set</option>}
          </select>
        </label>
        {originalDataset==='independent_test'&&cap&&<HeldOutSnapshotPicker key={savedId+cap.project_scope}
          scope={cap.project_scope} capability={cap} excluded={frozen.sourceMembers} value={originalSnapshot}
          onChange={setOriginalSnapshot} onBusyChange={setOriginalSnapshotBusy} disabled={working}
          limit={frozen.workload==='smoke'?62:95}/>}
        <p className="text-xs text-gray-400">{originalDataset==='independent_test'?
          'Reuse the same snapshot and evaluation settings for the adapted checkpoint. This is a technical comparison, not proof of acquisition independence or retention.':
          'Validation results alone cannot establish independent performance.'}</p>
        <p>Windows CPU · FP32 · 96 px · batch 2 · confidence 0.001 · NMS IoU 0.45 · maximum 32 detections · seed 19</p>
        </>}
        <button type="button" className="btn-secondary min-h-11" disabled={working||originalSnapshotBusy||!originalHeldOutReady} onClick={()=>void evaluateWeights()}>Evaluate original weights</button>
      </section>}
      {review.workload==='smoke' && <p className="text-sm">96 px · SGD · no warmup · FP32 · fresh optimizer</p>}
      <TrainingReviewDetails checkpoint={review.checkpoint} checkpointLabel={'resumeSource' in review&&review.resumeSource?'Source run ID':'Checkpoint'} snapshot={review.snapshot}
        seed={review.seed} settings={review.settings}/>
      {savedId && <p className="text-xs text-gray-400">Saved configuration. The backend owns the accepted immutable request.</p>}
    </> : <p className="text-sm text-gray-300">{job ? 'Saved configuration is locked. The receipt confirms this experiment identity and preparation status, but does not return the full configuration.' : 'Saved request found. Check the receipt before continuing.'} No settings from another draft are shown.</p>}
    {savedId && <details className="text-sm"><summary className="cursor-pointer text-gray-400">Submission identity</summary><code className="break-all">{savedId}</code></details>}
  </section>
  return (
    <section className="space-y-4">
      <TrainingProgressRail step={step} locked={Boolean(savedId)} busy={working || datasetBusy} onStep={setStep} />
      <form className="space-y-4" onSubmit={event => { void start(event) }}>
        <div className="panel space-y-4 p-4">
          <header className="flex flex-wrap items-start justify-between gap-3 border-b border-gray-700 pb-4">
            <div className="min-w-0">
              <p className="text-xs font-semibold uppercase tracking-widest text-blue-300">Step {step + 1}</p>
              <h2 ref={stageHeading} tabIndex={-1} className="mt-1 scroll-mt-2 text-xl font-semibold text-gray-100">{stages[step]}</h2>
              {monitoredRunId ? <p className="mt-1 break-words text-sm text-gray-300">
                <span className="font-medium">{job?.experiment_name ?? frozen?.name ?? 'Training run'}</span> · Follow recorded training progress.
              </p> : <p className="mt-1 max-w-2xl text-sm leading-6 text-gray-400">{stageHelp[step]}</p>}
            </div>
            <div className="flex max-w-full items-start gap-2">
              <TrainerRefreshButton disabled={refreshing || working || datasetBusy || acquiringCheckpoint || active(job) || (step === 2 && source === 'approved' && inventoryLoading)}
                onRefresh={() => {
                  void refresh()
                  if (step === 2 && source === 'approved' && restoredScope) void refreshInventory(restoredScope)
                }} />
            </div>
          </header>
          {step === 0 && <div className="grid max-w-2xl gap-5 py-2">
            <label className="text-sm font-medium">Experiment name<input className="input mt-2 block min-h-12 w-full text-base" value={name} maxLength={80}
              placeholder="e.g. Road crack detection experiment" onChange={event => {
                if (!restoredScope) earlyIdentityEdits.current.name = true
                setName(event.target.value)
              }} />
              <span className="mt-1.5 block text-xs font-normal text-gray-400">Use a clear name that describes the dataset or research purpose.</span></label>
            <label className="text-sm font-medium">Description <span className="font-normal text-gray-400">(optional)</span>
              <textarea className="input mt-2 block min-h-24 w-full" value={description} maxLength={500}
                placeholder="Record the experiment's aim or relevant context" onChange={event => {
                  if (!restoredScope) earlyIdentityEdits.current.description = true
                  setDescription(event.target.value)
                }} /></label>
          </div>}
          {step >= 3 && !monitoredRunId && <div className="flex min-w-0 flex-col gap-4">
            <div className="order-2 lg:order-1">{configurationReview}</div>
            {(pendingPreparation&&!job||job) && <div className="order-1 lg:order-2">
              {pendingPreparation&&!job&&<PendingPreparationProgress pending={pendingPreparation}/>}
              {job&&<PreparationProgress job={job} launching={launching}/>}
            </div>}
          </div>}
          {step === 1 && <TrainerModelCatalog models={cap?.models ?? []} selected={model}
            disabled={working || refreshing} loading={refreshing || (!cap && !capabilityError)} error={capabilityError} onSelect={selectModel} onPendingChange={setModelChoicePending} />}
          <div hidden={step !== 2} className={step === 2 ? 'grid gap-3 rounded-md border border-gray-700 bg-gray-900/50 p-4 md:grid-cols-2' : ''}>
            <div className="md:col-span-2">
              <h3 className="font-semibold">Checkpoint initialization</h3>
              <p className="mt-1 text-sm text-gray-400">Selected model: <strong className="text-gray-200">{model || 'Not selected'}</strong></p>
            </div>
            <label>Initialization
              <select className="input mt-1 block w-full" aria-label="Initialization" value={initialization} disabled={working}
                onChange={event => { void selectInitialization(event.target.value) }}>
                <option value="catalog">Pretrained weights (COCO)</option>
                <option value="upload">Upload checkpoint</option>
                <option value="registered">Previously trained model</option>
                <option value="tensor">Imported or converted tensor weights</option>
              </select>
            </label>
            {importing ? <>
              <label>Imported tensor weights
                <select className="input mt-1 block w-full" aria-label="Imported tensor weights" value={parentId}
                  disabled={working} onChange={event=>{setParentId(event.target.value);setTrustedDigest('')}}>
                  <option value="">Select stored weights</option>
                  {tensors.filter(row=>(row.resource??'yolov8n.pt')===model).map(row=><option key={row.id} value={row.id}>{row.name} · {row.sha256.slice(0,12)}</option>)}
                </select>
              </label>
              <div className="space-y-2 text-sm md:col-span-2">
                <p>Windows CPU tensor initialization. Upstream training data is unknown. Candidate weights must pass full pinned graph, class order, tensor-state and capacity checks before training.</p>
                {tensor && <><p className="break-all font-mono">{tensor.sha256}</p>
                  <label className="flex items-start gap-2"><input type="checkbox" checked={trustedDigest===tensor.sha256}
                    onChange={event=>setTrustedDigest(event.target.checked?tensor.sha256:'')}/>
                    I trust these exact weights and confirm the class mapping for this project.</label></>}
              </div>
            </> : initialization === 'registered' ? <>
              <p className="md:col-span-2 text-sm text-gray-400">Fine-tune a compatible best or last checkpoint registered in Model Lake from a completed training run.</p>
              <label>Previously trained checkpoint
                <select className="input mt-1 block w-full" aria-label="Previously trained checkpoint" value={parentId} disabled={working}
                  onChange={event => setParentId(matchingParents.find(item => item.id === event.target.value)?.id ?? '')}>
                  <option value="">Select a checkpoint</option>
                  {matchingParents.map(item => <option key={item.id} value={item.id}>
                    {item.name || modelOf(item)} · {item.role} · {item.id.slice(0, 12)}
                  </option>)}
                </select>
              </label>
              {!matchingParents.length && <p className="md:col-span-2 text-sm text-gray-400">No compatible trained model found in this project's Model Lake. Register a checkpoint from a completed training run first, or use pretrained weights.</p>}
            </> : <>
              <div className="md:col-span-2 rounded-md border border-gray-700 bg-gray-900/50 p-3 space-y-3">
                <div>
                  <p className="text-sm text-gray-300"><strong className="text-gray-100">{model}</strong>
                    {selectedAsset && <span className="text-xs text-gray-400"> · {(selectedAsset.bytes / (1024 * 1024)).toFixed(1)} MiB</span>}</p>
                  <p className="mt-1 text-xs text-gray-400">{initialization === 'catalog'
                    ? 'Official COCO weights. The verified checkpoint is reused locally or downloaded when needed.'
                     : editingFrom && reference ? 'The saved official checkpoint is retained. Upload matching official weights only if you want to replace it.'
                    : 'Upload matching official weights from any filename. Other external training checkpoints require a separate trust-validation workflow.'}</p>
                </div>
                {initialization === 'upload' && <label className="block text-sm">Checkpoint file
                  <input aria-label="Checkpoint file" key={model} className="mt-2 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-gray-700 file:px-3 file:py-2 file:text-sm file:font-medium file:text-gray-100" type="file" accept=".pt,.pth" disabled={!model || working}
                    onChange={event => { const file = event.target.files?.[0]; if (file) void selectCheckpoint(file) }} />
                </label>}
                <p role="status" className={`text-sm ${initializationIssue ? 'text-gray-400' : 'text-green-300'}`}>
                  {acquiringCheckpoint ? 'Checking local weights / downloading...' : initializationIssue ? 'Checkpoint not verified yet.' : 'Official checkpoint verified.'}
                </p>
                {checkpointError && <p role="alert" className="text-sm text-amber-300">{checkpointError}</p>}
                {initialization === 'catalog' && checkpointError && <button type="button" className="btn-secondary"
                  onClick={() => setCheckpointAttempt(value => value + 1)}>Retry acquisition</button>}
              </div>
            </>}
          </div>
          <div hidden={step !== 2} className={step === 2 ? 'grid gap-3 rounded-md border border-gray-700 bg-gray-900/50 p-4 md:grid-cols-2' : ''}>
            <div className="md:col-span-2"><h3 className="font-semibold">Compute</h3><p className="mt-1 text-sm text-gray-400">Choose an available execution profile and device.</p></div>
            <label>Execution profile
              <select className="input mt-1 block w-full" aria-label="Execution profile" disabled={importing} value={profile} onChange={event => {
                setProfile(event.target.value); setDevice('')
              }}>
                <option value="">Select a profile</option>
                {Object.entries(cap?.profiles ?? {}).filter(([name, devices]) => devices.length || name === profile).map(([name, devices]) =>
                  <option key={name} value={name} disabled={!devices.length}>
                    {labelProfile(name)}{!devices.length ? ' · unavailable on this host' : ''}
                  </option>)}
              </select>
            </label>
            <label>Device
              <select className="input mt-1 block w-full" aria-label="Device" disabled={importing} value={device}
                onChange={event => setDevice(event.target.value)}>
                <option value="">Select a device</option>
                {cap?.devices.map(item => <option key={item.id} value={item.id} disabled={!options.includes(item.id)}>
                  {item.label}{!options.includes(item.id) ? ' · unavailable' : ''}
                </option>)}
              </select>
            </label>
          </div>
          <div hidden={step !== 2} className={step === 2 ? 'space-y-4' : ''}>
            <section className="space-y-4 rounded-md border border-gray-700 bg-gray-900/50 p-4">
            <div><h3 className="font-semibold">Training settings</h3></div>
            {adaptation ? <p className="text-sm text-gray-300">Fresh AdamW · 160 px · learning rate 0.0001 · weight decay 0.0005 · no warmup, flips or mosaic · FP32. Validate retention independently.</p> : importing ? <p className="text-sm text-gray-300">Fixed CPU recipe · 96 px · SGD · initial learning rate 0.01 · no warmup · horizontal flip 0.5 · mosaic 1.0 · FP32</p> : <TrainerRecommendation cap={cap} choice={recommendation} count={selectedCount}
              disabled={working || refreshing || datasetBusy || Boolean(savedId)}
              onApply={choice => { setProfile(choice.profile); setDevice(choice.device); setBatch(choice.batch);
                setRecipe(current => ({ ...current, image_size: choice.size })) }} />}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <label>Epochs<input className="input mt-1 block w-full" type="number" min="1" max={maxEpochs} value={Number.isFinite(epochs) ? epochs : ''}
                onChange={event => setEpochs(event.target.valueAsNumber)} /></label>
              <label>Batch size<input className="input mt-1 block w-full" type="number" min="1" max={maxBatch} value={Number.isFinite(batch) ? batch : ''}
                onChange={event => setBatch(event.target.valueAsNumber)} /></label>
              {!importing && <label>Image size<select aria-label="Image size" className="input mt-1 block w-full" value={recipe.image_size}
                onChange={event => setRecipe({ ...recipe, image_size: Number(event.target.value) })}>
                {!supportedSizes.includes(recipe.image_size) && <option value={recipe.image_size} disabled>{recipe.image_size} (unavailable)</option>}
                {supportedSizes.map(size => <option key={size} value={size}>{size}</option>)}
              </select></label>}
              <label>Seed<input className="input mt-1 block w-full" type="number" min="0" max="2147483647" value={Number.isFinite(seed) ? seed : ''}
                onChange={event => { setSeed(event.target.valueAsNumber); if (splitPolicy === 'generated') invalidateSplit() }} /></label>
            </div>
            {localCuda && <section aria-label="CUDA memory and precision" className="space-y-2 rounded-md border border-gray-700 bg-gray-900/35 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={amp}
                  onChange={event => setAmp(event.target.checked)} />Automatic mixed precision (AMP)</label>
                {cudaEstimate != null && <span className="text-sm tabular-nums text-gray-300">Estimated VRAM: {(cudaEstimate/1024).toFixed(2)} GiB{cudaFree != null ? ` / ${(cudaFree/1024).toFixed(2)} GiB free` : ''}</span>}
              </div>
              <p className="text-xs text-gray-400">{amp ? 'AMP can improve speed and reduce memory. The actual model is checked offline before training.' : 'Full precision (FP32). Enable AMP to reduce memory and potentially accelerate training.'}</p>
              {cudaEstimate != null && cudaFree != null && cudaEstimate > cudaFree
                ? <p role="status" className="text-xs text-amber-300">Estimated memory exceeds currently free VRAM. You can try this configuration; a CUDA out-of-memory error will stop the run without changing your parameters.</p>
                : <p className="text-xs text-gray-400">Advisory estimate, calibrated on a small YOLOv8n training run. Actual memory depends on the model, annotation density and validation. AMP savings are not assumed.</p>}
            </section>}
            {!importing && effectiveSize !== recipe.image_size && <p className="text-xs text-gray-400">The model uses a stride-aligned size of {effectiveSize}px.</p>}
            {!importing && <fieldset className="space-y-3 rounded border border-gray-700 p-3">
              <label className="flex items-center gap-2"><input type="checkbox" checked={customRecipe} onChange={event => setCustomRecipe(event.target.checked)} />
                Customize advanced settings</label>
              {!customRecipe ? <p className="text-xs text-gray-400">AdamW · learning rate 0.001 · horizontal flip 0.5</p>
              : <div className="space-y-4">
                <fieldset className="space-y-2 border-t border-gray-700 pt-3">
                  <legend className="pr-3 text-base font-semibold text-blue-300">Optimization</legend>
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <label>Optimizer<select aria-label="Optimizer" className="input mt-1 block w-full" value={recipe.optimizer}
                      onChange={event => setRecipe({ ...recipe, optimizer: event.target.value })}>
                      <option>SGD</option><option>AdamW</option>
                    </select></label>
                    <label>Learning rate<input className="input mt-1 block w-full" type="number" step="0.000001"
                      min="0.0001" max="0.02" required value={Number.isFinite(recipe.learning_rate_ppm) ? recipe.learning_rate_ppm / 1000000 : ''}
                      onChange={event => setRecipe({ ...recipe, learning_rate_ppm: Math.round(event.target.valueAsNumber * 1000000) })} /></label>
                    {expandedSettings && advancedFields(advancedSettings.filter(field => field.key === 'momentum_ppm' || field.key === 'weight_decay_ppm'))}
                  </div>
                </fieldset>
                <fieldset className="space-y-4 border-t border-gray-700 pt-3">
                  <legend className="pr-3 text-base font-semibold text-blue-300">Data augmentation</legend>
                  <div className="space-y-3">
                    <h4 className="text-sm font-semibold text-teal-300">Geometric transformations</h4>
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <label>Horizontal flip probability<input className="input mt-1 block w-full" type="number" step="0.000001"
                      min="0" max="1" required value={Number.isFinite(recipe.horizontal_flip_ppm) ? recipe.horizontal_flip_ppm / 1000000 : ''}
                      onChange={event => setRecipe({ ...recipe, horizontal_flip_ppm: Math.round(event.target.valueAsNumber * 1000000) })} /></label>
                    {expandedSettings && advancedFields(advancedSettings.filter(field => ['vertical_flip_ppm', 'degrees_ppm', 'translate_ppm', 'scale_ppm'].includes(field.key)))}
                    </div>
                  </div>
                  {expandedSettings && <>
                    {[{ title: 'Colour and lighting', fields: advancedSettings.filter(field => ['hsv_h_ppm','hsv_s_ppm','hsv_v_ppm'].includes(field.key)) },
                      { title: 'Image mixing', fields: advancedSettings.filter(field => ['mosaic_ppm','mixup_ppm'].includes(field.key)) }].map(group =>
                      <div key={group.title} className="space-y-3">
                        <h4 className="text-sm font-semibold text-teal-300">{group.title}</h4>
                        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">{advancedFields(group.fields)}</div>
                      </div>)}
                  </>}
                </fieldset>
              </div>}
            </fieldset>}
          </section>
          <section aria-label="Training data" className="panel p-4">
            <div>
              <h3 className="text-lg font-semibold text-gray-100">Training data</h3>
              <p className="mt-1 max-w-3xl text-sm text-gray-400">Saved annotations must be approved for training. Final model-specific compatibility is checked before preparation.</p>
            </div>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <fieldset className="min-w-0">
                <legend className="sr-only">Annotation source</legend>
                <div className="grid w-full grid-cols-2 rounded-lg border border-gray-700 bg-gray-900 p-1 sm:inline-grid sm:w-auto sm:min-w-[24rem]">
                  {[{ value: 'approved', label: 'Saved App Output', count: images?.matched_count }, { value: 'source', label: 'Source dataset', count: null }].map(option =>
                    <button key={option.value} type="button" disabled={working || datasetBusy || partitionBusy || partitionLoading || active(job)}
                      aria-pressed={source === option.value}
                      aria-label={option.value === 'approved' ? option.label + ', ' + (option.count == null ? 'candidate count loading' : option.count + ' candidates') : 'Source dataset (import required)'}
                      className={['flex min-w-0 items-center justify-center gap-2 rounded-md px-2.5 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-blue-400',
                        source === option.value ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-gray-700'].join(' ')}
                      onClick={() => changeDataSource(option.value)}>
                      <span className="truncate">{option.label}</span>
                      <span aria-hidden="true" className={['min-w-6 rounded-full px-1.5 py-0.5 text-center text-xs tabular-nums',
                        source === option.value ? 'bg-blue-800/70 text-blue-100' : 'bg-gray-800 text-gray-400'].join(' ')}>
                        {option.value === 'source' ? 'Import' : option.count ?? '…'}
                      </span>
                    </button>)}
                </div>
              </fieldset>
              <button type="button" className="btn-secondary text-xs" aria-pressed={source === 'snapshot'}
                disabled={working || datasetBusy || partitionBusy || partitionLoading || active(job)} onClick={() => changeDataSource(source === 'snapshot' ? 'approved' : 'snapshot')}>
                {source === 'snapshot' ? 'Use current dataset' : 'Reuse a prepared dataset'}
              </button>
            </div>
            {step === 2 && source === 'source' && cap && <TrainingSourceImport key={cap.project_scope} scope={cap.project_scope}
              onBusyChange={setDatasetBusy} onImported={() => { setSource('approved'); setSplitError(''); void refreshInventory(cap.project_scope) }} />}
            {step === 2 && cap && initialization === 'registered' && parent && <AdaptationComposition
              key={cap.project_scope + parent.id} authority={cap} parent={parent}
              disabled={working || datasetBusy || partitionLoading || active(job)} onBusy={setPartitionBusy}
              onUse={(id, receipt) => {
                if (inventoryRequest.current) void stopInventory()
                setSource('snapshot'); setSnapshot(null); setSnapshotId(id)
                setSnapshots(old => old.includes(id) ? old : [id, ...old])
                setSplit(Object.fromEntries(Object.entries(receipt.members).map(([key, row]) => [key, row.role])))
                setSplitError(''); setSnapshotError('')
              }}/>}
            {source === 'snapshot' && <TrainerDatasetPicker ids={snapshots} items={snapshotItems}
              selected={snapshotId} snapshot={snapshot} disabled={working||datasetBusy||partitionBusy||partitionLoading||active(job)||step!==2}
              onSelect={id=>{setSnapshotId(id);setSnapshot(null);setSplit({});setSplitError('')}}
              onReuse={reuseSavedSplit}/>}
            {source === 'snapshot' && snapshot?.composition?.kind === 'adaptation' && <CompositionMembership receipt={snapshot.composition}/>}
            {source !== 'source' && snapshot?.composition?.kind !== 'adaptation' && cap && <TrainingDataPanel key={source + ':' + cap.project_scope}
              rows={rows} prepared={source === 'snapshot'} scope={cap.project_scope} selected={split}
              loading={source === 'approved' && inventoryLoading} error={source === 'snapshot' ? snapshotError : inventoryError}
              scan={source === 'approved' ? scanProgress : null}
              complete={source === 'snapshot' || Boolean(images?.complete)}
              partialReady={source === 'approved' && partialReady}
              modernPreview={cap.candidate_scan_version === 1}
              batchApprovalBinding={source === 'approved' && cap.reviewed_approval_version === 1 ? images?.dataset_binding : undefined}
              onCancel={() => { void stopInventory(true) }}
              onResume={() => { void refreshInventory(cap.project_scope) }}
              onFullRescan={() => { void refreshInventory(cap.project_scope, true) }}
              disabled={working || datasetBusy || partitionBusy || partitionLoading || Boolean(partitionError) || active(job) || step !== 2} maxImages={localResearch ? undefined : maxImages} onSelect={selectCandidates}
              onToggle={(id, value) => { setSplitError(''); setSplit(previous => ({ ...previous, [id]: value ?
                (partitionRoles[id] === 'train' || partitionRoles[id] === 'validation' ? partitionRoles[id] : 'selected') : '' })) }}
              onApproval={async () => { await refreshInventory(cap.project_scope) }} onBusyChange={setDatasetBusy} />}
          </section>
          {source !== 'source' && snapshot?.composition?.kind !== 'adaptation' && <section aria-label="Split plan" className="panel p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-lg font-semibold text-gray-100">Split and snapshot plan</h3>
                <p className="mt-1 text-sm text-gray-400">Review deterministic membership before preparing the training snapshot.</p>
              </div>
              <span className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200" aria-live="polite">
                {selectedCount < 2 ? 'Select candidates' : pendingSplit ? 'Split not created' : train.length && validation.length ? 'Split ready' : 'Split incomplete'}
              </span>
            </div>
            {cap?.partition_planner_version === 1 && <PartitionPlanner key={'partitions:'+cap.project_scope}
              cap={cap} catalog={partitionCatalog} refreshCatalog={refreshPartitions} catalogError={partitionError}
              rows={images?.items ?? []} selectedIds={selectedCandidates.map(row=>row.stable_image_id)} binding={images?.dataset_binding}
              snapshotId={source === 'snapshot' ? snapshot?.snapshot_id : undefined} complete={Boolean(images?.complete)}
              disabled={working || datasetBusy || partitionLoading || active(job) || step !== 2}
              onUse={useFrozenPartition} onBusyChange={setPartitionBusy}
              onRefreshReadiness={async()=>{await refreshInventory(cap.project_scope)}}/>}
            {frozenPlan && <p className="mt-3 text-sm text-blue-200">Using frozen partition {frozenPlan.partition_id.slice(0,12)} - {frozenPlan.counts.test} held-out test images reserved.</p>}
            {cap?.partition_planner_version === 1 && !frozenPlan && <p className="mt-3 text-xs text-gray-400">The controls below create a train/validation-only split. Open the reusable partition planner above to reserve a test set before training.</p>}
            {selectedCount < 2 ? <div className="mt-3 rounded-md border border-gray-700 bg-gray-900/35 p-3 text-sm text-gray-300">Select at least two eligible training candidates above.</div> : <>
              <fieldset className="mt-4 grid grid-cols-1 gap-3 border-t border-gray-700 pt-3 sm:grid-cols-2 lg:grid-cols-4">
                <legend className="pr-3 text-sm font-semibold text-gray-200">Split controls</legend>
                <label className="text-xs text-gray-400">Split policy
                  <select aria-label="Split policy" className="input mt-1 w-full" value={splitPolicy} disabled={working || datasetBusy || partitionBusy || partitionLoading}
                    onChange={event => { setSplitPolicy(event.target.value); invalidateSplit() }}>
                    <option value="existing">Respect existing dataset split</option>
                    <option value="generated">Generate deterministic split</option>
                  </select>
                </label>
                <label className="text-xs text-gray-400">Validation percent
                  <input aria-label="Validation (%)" type="number" className="input mt-1 w-full" min="5" max="50"
                    disabled={step !== 2 || working || datasetBusy || partitionBusy || partitionLoading || splitPolicy !== 'generated'} value={Number.isFinite(validationPercent) ? validationPercent : ''}
                    onChange={event => { setValidationPercent(event.target.valueAsNumber); invalidateSplit() }} />
                </label>
                <label className="text-xs text-gray-400">Deterministic seed
                  <input aria-label="Split seed" type="number" className="input mt-1 w-full" min="0" max="2147483647"
                    disabled={step !== 2 || working || datasetBusy || partitionBusy || partitionLoading || splitPolicy !== 'generated'}
                    value={Number.isFinite(seed) ? seed : ''} onChange={event => { setSeed(event.target.valueAsNumber); invalidateSplit() }} />
                </label>
                <div className="flex items-end">
                  <button type="button" className="btn-primary min-h-10 w-full" disabled={working || datasetBusy || partitionBusy || partitionLoading || (inventoryLoading && !partialReady) || Boolean(inventoryError && source === 'approved')}
                    onClick={() => { void generateSplit() }}>Create split</button>
                </div>
              </fieldset>
              <p className="mt-2 text-xs text-gray-400">{splitPolicy === 'existing' ? 'Uses explicit train and validation folder names. Unclassified images must be assigned manually.' : 'Uses the shared training seed for repeatable assignment.'} Images in test or testing folders are excluded. Keep any other independent test data out of the selection.</p>
              {splitError && <p role="alert" className="mt-2 text-xs text-amber-200">{splitError}</p>}
              <div className="mt-3">
                <SplitMembershipReview rows={selectedCandidates} split={split}
                  disabled={working || datasetBusy || partitionBusy || partitionLoading || active(job) || step !== 2}
                  onChange={(id, role) => { setSplitError(''); setSplit(previous => ({ ...previous, [id]: role })) }}/>
              </div>
            </>}
          </section>}
          </div>
          {editingFrom && step === 2 && !savedId && <p className="rounded-md border border-blue-800/60 bg-blue-950/20 p-3 text-sm text-blue-200">
            Configuration restored from the previous preparation, including its sealed snapshot and split.
            Review your changes, then prepare again. The earlier attempt remains in history.
          </p>}
          {step === 2 && profile === 'trusted-local-v1' && <p className="text-sm text-gray-400">
            Training uses the application account. Storage and GPU usage are sampled.
          </p>}
          {step === 1 && !refreshing && !capabilityError && modelIssue && <p className="text-sm text-gray-400">{modelIssue}</p>}
          {(step === 2 || step === 3 && !savedId) && reason && !(step === 2 && reason === inventoryError) && <p className="rounded-md border border-gray-700 bg-gray-900/50 p-3 text-sm text-gray-300">{reason}</p>}
          {cap && job && monitoredRunId && <>
            <LocalTrainingPanel key={monitoredRunId} scope={cap.project_scope} id={monitoredRunId} onFollow={onRun} />
            {job.error && <p role="status" className="break-words text-sm text-amber-200">{describe(job.error)}</p>}
            <details key={'configuration:' + monitoredRunId} className="rounded-md border border-gray-700 px-3 py-2 text-sm">
              <summary className="cursor-pointer font-medium text-gray-300">Accepted configuration and submission</summary>
              <div className="mt-3 space-y-3">
                {configurationReview}
                <PreparationProgress job={job} />
              </div>
            </details>
          </>}
          {message && <p role="status" className="rounded-md border border-gray-700 bg-gray-900/50 p-3 text-sm text-gray-200">{message}</p>}
        </div>
        <div className="panel sticky bottom-4 z-30 flex flex-wrap items-center gap-2 p-3 shadow-lg">
          {step > 0 && !savedId && <button type="button" className="btn-secondary min-h-11" disabled={working || datasetBusy || partitionBusy || partitionLoading} onClick={() => setStep(step - 1)}>Back</button>}
          {step < 3 && <button type="button" className="btn-primary min-h-11 sm:order-last sm:ml-auto" disabled={nextBlocked}
            onClick={() => setStep(step + 1)}>Continue</button>}
          {step === 3 && !savedId && <button type="submit" className="btn-primary min-h-11 sm:order-last sm:ml-auto"
            disabled={working || refreshing || Boolean(reason)}>{working ? 'Preparing request…' : 'Prepare training'}</button>}
          {job?.status === 'preparation_unverified' && <button type="button" className="btn-primary" disabled={working}
            onClick={() => { void advance(false) }}>Resume preparation</button>}
          {step === 3 && boundJob?.status === 'preparation_ready' && !monitoredRunId && <button type="button" className="btn-primary" disabled={working}
            onClick={() => { void advance(true) }}>{launching ? 'Starting training…' : 'Start training'}</button>}
          {job?.run_id && <button type="button" className="btn-primary" onClick={() => (job.status === 'finished' ? onResults : onRun)(job.run_id!)}>
            {job.status === 'finished' ? 'Open verified results' : 'Open run progress'}
          </button>}
          {savedId && (job === null || message) && <button type="button" className="btn-secondary" disabled={working}
            onClick={() => { void recover() }}>Check saved request</button>}
          {savedId && job === null && <button type="button" className="btn-secondary" disabled={working}
            onClick={() => { void recover(true) }}>Resend saved preparation</button>}
          {cap?.preparation_recovery_version === 1 && canRetryTrainerPreparation(job) && <>
            <button type="button" className="btn-primary min-h-11" disabled={working || refreshing}
              onClick={() => { void retryPreparation() }}>Retry preparation</button>
            <button type="button" className="btn-secondary min-h-11" disabled={working || refreshing}
              onClick={() => { void editConfiguration() }}>Edit configuration</button>
          </>}
          {job && ['cancelled', 'failed', 'interrupted', 'finished'].includes(job.status) &&
            <button type="button" className="btn-secondary" disabled={working} onClick={() => {
              setJob(null); setSavedId(''); setReopenId(''); setSubmittedReview(null); setName(''); setDescription(''); setEditingFrom(''); setStep(0); setMessage('')
              if (query.has('submission') && restoredScope) {
                try {
                  const draft = JSON.parse(localStorage.getItem(draftKey(restoredScope)) ?? '{}')
                  localStorage.setItem(draftKey(restoredScope), JSON.stringify({ ...draft,
                    name: '', description: '', savedId: '', editingFrom: '' }))
                  setQuery({ view: 'new', ...(cycle ? {cycle} : {}) }, { replace: true })
                } catch { /* Leave the editable page open if draft storage failed. */ }
              }
            }}>New experiment</button>}
          {job?.status === 'preparing' && !job.run_id && <button type="button" className="btn-secondary"
            onClick={() => { void cancelSubmission() }}>Cancel preparation</button>}
        </div>
      </form>
    </section>
  )
}
