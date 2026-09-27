import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from 'react'
import { Link } from 'react-router-dom'

import { api } from '../api/client'
import { IcoFilter } from '../components/icons/Icons'
import TrainingDataPanel, {
  type TrainingDataContext,
} from '../components/trainer/TrainingDataPanel'
import SnapshotPlanningPanel from '../components/trainer/SnapshotPlanningPanel'
import SnapshotMaterializationPanel from '../components/trainer/SnapshotMaterializationPanel'
import LocalExecutionPanel from '../components/trainer/LocalExecutionPanel'
import LocalTrainingPanel from '../components/trainer/LocalTrainingPanel'
import TrainingRunsPanel from '../components/trainer/TrainingRunsPanel'
import {
  compareBackendIds,
  compareTaskIds,
  formatBackend,
  formatTask,
} from '../lib/modelPresentation'
import { loadWebSession } from '../lib/sessionPersistence'
import {
  clearTrainerDraftRestoreRequest,
  currentHumanLoopHandoffId,
  loadTrainerDraft,
  peekTrainerDraft,
  requestTrainerDraftRestore,
  saveTrainerDraft,
} from '../lib/trainerDraftPersistence.mjs'
import type {
  TrainerCapabilitiesResponse,
  TrainingAdapterParametersResponse,
  TrainingConfigurationRecommendationResponse,
  TrainingCompatibilityItem,
  TrainingDraftValidationResponse,
  TrainingBaseCheckpointAcquisition,
  TrainingBaseCheckpointReference,
  TrainingSnapshotPlanResponse,
  TrainingSnapshotPreflightSummary,
  TrainingSnapshotRecord,
  TrainingSnapshotVerifyResponse,
  TrainingSplitPolicy,
  TrainerFamilyCapability,
  TrainingStatus,
} from '../types'

type TrainerTab = 'new-training' | 'training-runs'
type DraftRestoreState = 'available' | 'restored' | 'none'

const TABS: ReadonlyArray<{ id: TrainerTab; label: string }> = [
  { id: 'new-training', label: 'New Training' },
  { id: 'training-runs', label: 'Training Runs' },
]

const STATUS_CLASSES: Record<TrainingStatus, string> = {
  available: 'border-green-600/60 bg-green-900/30 text-green-200',
  planning_available: 'border-cyan-600/60 bg-cyan-900/30 text-cyan-200',
  planned: 'border-blue-600/60 bg-blue-900/30 text-blue-200',
  experimental: 'border-purple-600/60 bg-purple-900/30 text-purple-200',
  unsupported: 'border-gray-600 bg-gray-800 text-gray-300',
}

const STATUS_PRIORITY: Readonly<Record<TrainingStatus, number>> = {
  available: 0,
  planning_available: 1,
  experimental: 2,
  planned: 3,
  unsupported: 4,
}

const ALL_CATEGORIES = 'all'

const ACTIVE_SNAPSHOT_STATES = new Set<TrainingSnapshotRecord['state']>([
  'QUEUED',
  'REVALIDATING',
  'STAGING',
  'COPYING_IMAGES',
  'WRITING_ANNOTATIONS',
  'WRITING_MANIFESTS',
  'VERIFYING',
  'PROMOTING',
  'CANCELLING',
])

function displayIdentifier(value: string): string {
  return value
    .split(/[-_]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

function formatMemory(value: number | null): string {
  if (!value || value <= 0) return 'Unknown'
  return `${(value / (1024 ** 3)).toFixed(1)} GiB`
}

function draftParameterSummary(parameters: Record<string, unknown>): string {
  const parts: string[] = []
  if (parameters.model_size != null) parts.push(`size ${String(parameters.model_size)}`)
  if (parameters.epochs != null) parts.push(`${String(parameters.epochs)} epochs`)
  if (parameters.image_size != null) parts.push(`${String(parameters.image_size)}px`)
  if (parameters.batch_size != null) parts.push(`batch ${String(parameters.batch_size)}`)
  if (parameters.device != null) parts.push(`device ${String(parameters.device)}`)
  return parts.length > 0 ? parts.join(' · ') : 'Saved editable settings available'
}

function validatedRestoredParameters(
  schema: TrainingAdapterParametersResponse,
  saved: Record<string, unknown>,
): Record<string, unknown> {
  const output: Record<string, unknown> = {}
  for (const [name, field] of Object.entries(schema.fields)) {
    if (!(name in saved)) continue
    const value = saved[name]
    if (field.type === 'enum') {
      const allowed = field.allowed_values ?? []
      if (typeof value === 'string' && allowed.includes(value)) output[name] = value
      continue
    }
    if (field.type === 'boolean') {
      if (typeof value === 'boolean') output[name] = value
      continue
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) continue
    if (field.minimum !== undefined && value < field.minimum) continue
    if (field.maximum !== undefined && value > field.maximum) continue
    if (field.multiple_of && Math.abs(value / field.multiple_of - Math.round(value / field.multiple_of)) > 1e-9) continue
    output[name] = value
  }
  return output
}

function familyTasks(family: TrainerFamilyCapability): string[] {
  return Array.from(new Set([
    ...family.supported_training_tasks,
    ...family.supported_inference_tasks,
  ]))
}

function backendIds(families: TrainerFamilyCapability[]): string[] {
  const firstIndex = new Map<string, number>()
  families.forEach((family, index) => {
    if (!firstIndex.has(family.framework_id)) firstIndex.set(family.framework_id, index)
  })
  return Array.from(firstIndex.keys()).sort((left, right) => (
    compareBackendIds(left, right)
    || (firstIndex.get(left) ?? 0) - (firstIndex.get(right) ?? 0)
  ))
}

function familiesForBackend(
  families: TrainerFamilyCapability[],
  backendId: string,
): TrainerFamilyCapability[] {
  return backendId === 'all'
    ? families
    : families.filter((family) => family.framework_id === backendId)
}

function categoryIds(
  families: TrainerFamilyCapability[],
  backendId: string,
): string[] {
  const firstIndex = new Map<string, number>()
  familiesForBackend(families, backendId).forEach((family) => {
    familyTasks(family).forEach((task) => {
      if (!firstIndex.has(task)) firstIndex.set(task, firstIndex.size)
    })
  })
  return Array.from(firstIndex.keys()).sort((left, right) => (
    compareTaskIds(left, right)
    || (firstIndex.get(left) ?? 0) - (firstIndex.get(right) ?? 0)
  ))
}

function bestBackendId(families: TrainerFamilyCapability[], ids: string[]): string {
  return [...ids].sort((left, right) => {
    const leftPriority = Math.min(
      ...families
        .filter((family) => family.framework_id === left)
        .map((family) => STATUS_PRIORITY[family.training_status]),
    )
    const rightPriority = Math.min(
      ...families
        .filter((family) => family.framework_id === right)
        .map((family) => STATUS_PRIORITY[family.training_status]),
    )
    return leftPriority - rightPriority || ids.indexOf(left) - ids.indexOf(right)
  })[0] ?? ''
}

function bestCategoryId(
  families: TrainerFamilyCapability[],
  backendId: string,
  ids: string[],
): string {
  const backendFamilies = familiesForBackend(families, backendId)
  return [...ids].sort((left, right) => {
    const leftPriority = Math.min(
      ...backendFamilies
        .filter((family) => familyTasks(family).includes(left))
        .map((family) => STATUS_PRIORITY[family.training_status]),
    )
    const rightPriority = Math.min(
      ...backendFamilies
        .filter((family) => familyTasks(family).includes(right))
        .map((family) => STATUS_PRIORITY[family.training_status]),
    )
    return leftPriority - rightPriority || ids.indexOf(left) - ids.indexOf(right)
  })[0] ?? ''
}

function StatusBadge({ status }: { status: TrainingStatus }) {
  return (
    <span
      className={`inline-flex rounded-full border px-2 py-0.5 text-xs font-medium ${STATUS_CLASSES[status]}`}
      aria-label={`Training status: ${status}`}
    >
      {displayIdentifier(status)}
    </span>
  )
}

function FamilyCard({
  family,
  categoryIds,
  selected,
  onSelect,
}: {
  family: TrainerFamilyCapability
  categoryIds: string[]
  selected: boolean
  onSelect: () => void
}) {
  const selectable = Boolean(family.training_adapter_id)
  return (
    <article className={[
      'rounded-lg border bg-gray-900/50 p-3 min-w-0',
      selected ? 'border-blue-400 ring-2 ring-blue-500/40' : 'border-gray-700',
    ].join(' ')}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="font-semibold text-gray-100 break-words">{family.display_name}</h3>
          <p className="text-xs text-gray-400 mt-0.5">{formatBackend(family.framework_id)}</p>
        </div>
        <div className="flex flex-wrap justify-end gap-1">
          <StatusBadge status={family.training_status} />
          {family.experimental && family.training_status !== 'experimental' && (
            <span className="inline-flex rounded-full border border-purple-600/60 bg-purple-900/30 px-2 py-0.5 text-xs font-medium text-purple-200">
              Experimental integration
            </span>
          )}
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-xs">
        <dt className="text-gray-500">Category</dt>
        <dd className="text-gray-300 break-words">
          {categoryIds.length > 0 ? categoryIds.map(formatTask).join(', ') : 'Unspecified'}
        </dd>
        <dt className="text-gray-500">Local</dt>
        <dd className="text-gray-300">{family.local_training_supported ? 'Available' : 'Unavailable'}</dd>
        <dt className="text-gray-500">Remote</dt>
        <dd className="text-gray-300">{family.remote_training_supported ? 'Available' : 'Unavailable'}</dd>
      </dl>

      {family.unavailable_reason && (
        <p className="mt-3 text-xs leading-relaxed text-gray-400">
          {family.unavailable_reason}
        </p>
      )}
      {selectable ? (
        <button
          type="button"
          className={selected ? 'btn-primary mt-3 w-full' : 'btn-secondary mt-3 w-full'}
          aria-pressed={selected}
          onClick={onSelect}
        >
          {selected ? 'Selected model' : `Select ${family.display_name}`}
        </button>
      ) : (
        <p className="mt-3 text-xs text-gray-500">
          Inspectable only — no planning adapter is registered.
        </p>
      )}
    </article>
  )
}

function TrainingDraftSection({
  family,
  context,
  schema,
  parameters,
  recommendation,
  onParameterChange,
  onApplyRecommendation,
  draft,
  stale,
  validating,
  error,
  onValidate,
}: {
  family: TrainerFamilyCapability | null
  context: TrainingDataContext | null
  schema: TrainingAdapterParametersResponse | null
  parameters: Record<string, unknown>
  recommendation: TrainingConfigurationRecommendationResponse | null
  onParameterChange: (name: string, value: unknown) => void
  onApplyRecommendation: () => void
  draft: TrainingDraftValidationResponse | null
  stale: boolean
  validating: boolean
  error: string | null
  onValidate: () => void
}) {
  const selectedCount = context?.selectedCandidateIds.length ?? 0
  const state = validating
    ? 'validating'
    : stale
      ? 'stale'
      : draft?.draft_state
        ?? (!family ? 'needs_model' : selectedCount === 0 ? 'needs_candidates' : 'empty')
  const summary = draft
  const isSegmentation = family?.family_id === 'yolo11-segmentation'
  const proposedInstanceCount = isSegmentation
    ? summary?.instance_counts.total_proposed_instances
    : summary?.instance_counts.total_proposed_boxes
  return (
    <section className="panel p-4" aria-labelledby="training-draft-heading">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="training-draft-heading" className="text-lg font-semibold text-gray-100">
            Training draft
          </h2>
          <p className="mt-1 text-sm text-gray-400">
            {!family
              ? 'Select a supported training model to evaluate compatibility.'
              : selectedCount === 0
                ? 'Select training candidates to build a draft.'
                : 'Validate current candidates against the selected planning adapter.'}
          </p>
        </div>
        <span className="rounded-full border border-gray-600 px-2.5 py-1 text-xs text-gray-200">
          Status: {displayIdentifier(state)}
        </span>
      </div>

      <dl className="mt-4 grid grid-cols-[minmax(7rem,auto)_minmax(0,1fr)] gap-x-3 gap-y-2 rounded-md bg-gray-900/35 p-3 text-sm sm:grid-cols-[auto_minmax(6rem,1fr)_auto_minmax(6rem,1fr)] lg:grid-cols-[auto_minmax(6rem,1fr)_auto_minmax(6rem,1fr)_auto_minmax(6rem,1fr)] [&>dd]:font-medium [&>dd]:text-gray-100">
        <dt className="text-gray-500">Model</dt><dd>{family?.display_name ?? 'Not selected'}</dd>
        <dt className="text-gray-500">Annotation source</dt>
        <dd>{context ? displayIdentifier(context.annotationSource) : 'Not selected'}</dd>
        <dt className="text-gray-500">Selected images</dt><dd>{selectedCount}</dd>
        <dt className="text-gray-500">Compatible</dt><dd>{summary?.compatible_candidates ?? '—'}</dd>
        <dt className="text-gray-500">Warnings</dt><dd>{summary?.warning_candidates ?? '—'}</dd>
        <dt className="text-gray-500">Incompatible</dt><dd>{summary?.incompatible_candidates ?? '—'}</dd>
        <dt className="text-gray-500">Classes</dt><dd>{summary?.class_map.length ?? '—'}</dd>
        <dt className="text-gray-500">{isSegmentation ? 'Segmentation instances' : 'Box instances'}</dt><dd>{proposedInstanceCount ?? '—'}</dd>
        <dt className="text-gray-500">Confirmed empty</dt><dd>{summary?.confirmed_empty_images ?? '—'}</dd>
      </dl>

      {schema && family && (
        <fieldset className="mt-4 border-t border-gray-700 pt-3">
          <legend className="text-sm font-semibold text-gray-200">Recommended parameters</legend>
          {recommendation && (
            <div className="mt-2 rounded-md border border-cyan-700/50 bg-cyan-950/20 p-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <p className="text-sm font-semibold text-cyan-100">System-aware recommendation</p>
                  <p className="mt-1 text-xs text-gray-400">
                    A conservative starting point based on this computer. You can still override every value.
                  </p>
                </div>
                <button type="button" className="btn-secondary text-xs" onClick={onApplyRecommendation}>
                  Reapply recommendation
                </button>
              </div>
              <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-xs sm:grid-cols-4">
                <div><dt className="text-gray-500">Accelerator</dt><dd className="font-medium text-gray-100">{recommendation.detected_hardware.accelerator.name}</dd></div>
                <div><dt className="text-gray-500">System memory</dt><dd className="font-medium text-gray-100">{formatMemory(recommendation.detected_hardware.total_memory_bytes)}</dd></div>
                <div><dt className="text-gray-500">Available memory</dt><dd className="font-medium text-gray-100">{formatMemory(recommendation.detected_hardware.available_memory_bytes)}</dd></div>
                <div><dt className="text-gray-500">CPU threads</dt><dd className="font-medium text-gray-100">{recommendation.detected_hardware.cpu_count ?? 'Unknown'}</dd></div>
              </dl>
              <p className="mt-3 text-xs text-gray-300">
                Recommended now: {String(recommendation.recommended_parameters.device)} device,
                {' '}batch {String(recommendation.recommended_parameters.batch_size)},
                {' '}image {String(recommendation.recommended_parameters.image_size)},
                {' '}workers {String(recommendation.recommended_parameters.workers)},
                {' '}AMP {recommendation.recommended_parameters.amp ? 'on' : 'off'}.
              </p>
              {recommendation.rationale.map((reason) => (
                <p key={reason} className="mt-1 text-xs text-gray-400">• {reason}</p>
              ))}
              {recommendation.warnings.map((warning) => (
                <p key={warning} className="mt-1 text-xs text-amber-300">{warning}</p>
              ))}
            </div>
          )}
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(schema.fields)
              .filter(([name, field]) => !field.advanced && !['validation_percent', 'seed'].includes(name))
              .map(([name, field]) => (
              <label key={name} className="text-xs text-gray-400">
                {displayIdentifier(name)}
                {field.type === 'enum' ? (
                  <select
                    className="input mt-1 w-full"
                    value={String(parameters[name] ?? field.default)}
                    onChange={(event) => onParameterChange(name, event.target.value)}
                  >
                    {field.allowed_values?.map((value) => (
                      <option key={value} value={value}>{displayIdentifier(value)}</option>
                    ))}
                  </select>
                ) : field.type === 'boolean' ? (
                  <select
                    className="input mt-1 w-full"
                    value={String(parameters[name] ?? field.default)}
                    onChange={(event) => onParameterChange(name, event.target.value === 'true')}
                  >
                    <option value="true">Yes</option>
                    <option value="false">No</option>
                  </select>
                ) : (
                  <input
                    className="input mt-1 w-full"
                    type="number"
                    min={field.minimum}
                    max={field.maximum}
                    step={field.multiple_of ?? 1}
                    value={Number(parameters[name] ?? field.default)}
                    onChange={(event) => onParameterChange(name, Number(event.target.value))}
                  />
                )}
              </label>
              ))}
          </div>
          <details className="mt-4 rounded-md border border-gray-700 p-3">
            <summary className="cursor-pointer text-sm font-semibold text-gray-200">
              Advanced parameters
            </summary>
            <p className="mt-1 text-xs text-gray-400">
              Conservative defaults are recommended; overrides remain bounded by the adapter.
            </p>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {Object.entries(schema.fields)
                .filter(([name, field]) => field.advanced || name === 'seed')
                .map(([name, field]) => (
                <label key={name} className="text-xs text-gray-400">
                  {displayIdentifier(name)}
                  {field.type === 'boolean' ? (
                    <select
                      className="input mt-1 w-full"
                      value={String(parameters[name] ?? field.default)}
                      onChange={(event) => onParameterChange(name, event.target.value === 'true')}
                    >
                      <option value="true">Yes</option>
                      <option value="false">No</option>
                    </select>
                  ) : (
                    <input
                      className="input mt-1 w-full"
                      type="number"
                      min={field.minimum}
                      max={field.maximum}
                      step={field.multiple_of ?? 1}
                      value={Number(parameters[name] ?? field.default)}
                      onChange={(event) => onParameterChange(name, Number(event.target.value))}
                    />
                  )}
                  {field.recommendation && <span className="mt-1 block">{field.recommendation}</span>}
                </label>
                ))}
            </div>
          </details>
        </fieldset>
      )}

      {summary && (
        <div className="mt-4 grid items-stretch gap-3 lg:grid-cols-2">
          <div className="rounded-md border border-gray-700 p-3">
            <h3 className="text-sm font-semibold">Annotation representation</h3>
            <dl className="mt-2 grid grid-cols-[1fr_auto] gap-1 text-xs">
              {isSegmentation ? (
                <>
                  <dt>Explicit polygons</dt><dd>{summary.representation_image_counts.explicit_polygons ?? 0} images</dd>
                  <dt>Binary masks</dt><dd>{summary.representation_image_counts.binary_masks ?? 0} images</dd>
                  <dt>Confirmed empty</dt><dd>{summary.representation_image_counts.confirmed_empty ?? 0} images</dd>
                  <dt>Incompatible</dt><dd>{summary.representation_image_counts.incompatible ?? 0} images</dd>
                  <dt>Explicit polygon instances</dt><dd>{summary.instance_counts.explicit_polygons ?? 0}</dd>
                  <dt>Mask-derived contour instances</dt><dd>{summary.instance_counts.binary_masks ?? 0}</dd>
                </>
              ) : (
                <>
                  <dt>Explicit boxes</dt><dd>{summary.representation_image_counts.explicit_boxes ?? 0} images</dd>
                  <dt>Boxes derived from polygons</dt><dd>{summary.representation_image_counts.derived_from_polygons ?? 0} images</dd>
                  <dt>Boxes derived from masks</dt><dd>{summary.representation_image_counts.derived_from_instance_masks ?? 0} images</dd>
                  <dt>Confirmed empty</dt><dd>{summary.representation_image_counts.confirmed_empty ?? 0} images</dd>
                  <dt>Incompatible</dt><dd>{summary.representation_image_counts.incompatible ?? 0} images</dd>
                  <dt>Explicit box instances</dt><dd>{summary.instance_counts.explicit_boxes ?? 0}</dd>
                  <dt>Derived box instances</dt><dd>{summary.instance_counts.derived_boxes ?? 0}</dd>
                </>
              )}
            </dl>
          </div>
          <div className="rounded-md border border-gray-700 p-3">
            <h3 className="text-sm font-semibold">Class map preview</h3>
            <ol className="mt-2 grid grid-cols-1 gap-x-5 gap-y-1 text-xs sm:grid-cols-2">
              {summary.class_map.map((item) => (
                <li key={item.class_id} className="min-w-0 truncate">
                  <span className="inline-block w-7 text-gray-500">{item.class_id}</span>{item.name}
                </li>
              ))}
            </ol>
          </div>
        </div>
      )}

      {error && <p className="mt-3 text-sm text-red-300" role="alert">{error}</p>}
      {summary?.warnings.map((warning) => (
        <p key={warning} className="mt-2 text-xs text-amber-300">Draft warning: {warning}</p>
      ))}
      {summary?.draft_state === 'valid' && !stale && (
        <div className="mt-3 rounded-md border border-green-700/60 bg-green-900/20 p-3 text-sm text-green-100">
          <p>Draft is ready for split and snapshot planning.</p>
          <p className="mt-1">A verified snapshot, compatible environment, and policy-approved local checkpoint are still required before execution.</p>
        </div>
      )}
      <button
        type="button"
        className="btn-primary mt-4"
        disabled={!family || selectedCount === 0 || validating || !schema}
        onClick={onValidate}
      >
        {validating ? 'Validating draft…' : draft ? 'Refresh validation' : 'Validate training draft'}
      </button>
    </section>
  )
}

function NewTrainingPanel({
  loading,
  error,
  capabilities,
  onRetry,
}: {
  loading: boolean
  error: string | null
  capabilities: TrainerCapabilitiesResponse | null
  onRetry: () => void
}) {
  const filterPanelId = useId()
  const initialSession = useRef(loadWebSession()).current
  const initialHandoffId = useRef(currentHumanLoopHandoffId()).current
  const availableTrainerDraft = useRef(
    peekTrainerDraft(initialSession?.datasetPath ?? '', initialHandoffId),
  ).current
  const restoredTrainerDraft = useRef(
    loadTrainerDraft(initialSession?.datasetPath ?? '', initialHandoffId),
  ).current
  const restoredParameters = useRef<Record<string, unknown> | null>(
    restoredTrainerDraft?.parameters ?? null,
  )
  const [draftRestoreState, setDraftRestoreState] = useState<DraftRestoreState>(
    restoredTrainerDraft ? 'restored' : availableTrainerDraft ? 'available' : 'none',
  )
  const [filtersExpanded, setFiltersExpanded] = useState(false)
  const [selectedBackendId, setSelectedBackendId] = useState(
    restoredTrainerDraft?.selectedBackendId ?? '',
  )
  const [selectedCategoryId, setSelectedCategoryId] = useState(
    restoredTrainerDraft?.selectedCategoryId ?? '',
  )
  const [selectedFamilyId, setSelectedFamilyId] = useState<string | null>(
    restoredTrainerDraft?.selectedFamilyId ?? null,
  )
  const [dataContext, setDataContext] = useState<TrainingDataContext | null>(null)
  const [parameterSchema, setParameterSchema] =
    useState<TrainingAdapterParametersResponse | null>(null)
  const [parameterRecommendation, setParameterRecommendation] =
    useState<TrainingConfigurationRecommendationResponse | null>(null)
  const [parameters, setParameters] = useState<Record<string, unknown>>({})
  const [draft, setDraft] = useState<TrainingDraftValidationResponse | null>(null)
  const [draftStale, setDraftStale] = useState(false)
  const [draftBusy, setDraftBusy] = useState(false)
  const [draftError, setDraftError] = useState<string | null>(null)
  const [splitPolicy, setSplitPolicy] = useState<TrainingSplitPolicy>(
    restoredTrainerDraft?.splitPolicy ?? 'generated_deterministic',
  )
  const [baseCheckpoints, setBaseCheckpoints] =
    useState<TrainingBaseCheckpointReference[]>([])
  const [checkpointAcquisitions, setCheckpointAcquisitions] =
    useState<TrainingBaseCheckpointAcquisition[]>([])
  const [checkpointAcquisitionBusy, setCheckpointAcquisitionBusy] = useState(false)
  const [checkpointAcquisitionError, setCheckpointAcquisitionError] =
    useState<string | null>(null)
  const [baseCheckpointId, setBaseCheckpointId] = useState<string | null>(
    restoredTrainerDraft?.baseCheckpointId ?? null,
  )
  const [snapshotPlan, setSnapshotPlan] = useState<TrainingSnapshotPlanResponse | null>(null)
  const [snapshotPlanning, setSnapshotPlanning] = useState(false)
  const [snapshotError, setSnapshotError] = useState<string | null>(null)
  const [snapshotPreflight, setSnapshotPreflight] =
    useState<TrainingSnapshotPreflightSummary | null>(null)
  const [finalizingSpecification, setFinalizingSpecification] = useState(false)
  const [finalizedDigest, setFinalizedDigest] = useState<string | null>(null)
  const [finalizedStaleReason, setFinalizedStaleReason] = useState<string | null>(null)
  const [materializedSnapshot, setMaterializedSnapshot] =
    useState<TrainingSnapshotRecord | null>(null)
  const [snapshotVerification, setSnapshotVerification] =
    useState<TrainingSnapshotVerifyResponse | null>(null)
  const [materializationBusy, setMaterializationBusy] = useState(false)
  const [materializationError, setMaterializationError] = useState<string | null>(null)
  const validatedContextKey = useRef<string | null>(null)
  const splitControlsLocked = (
    snapshotPlanning
    || finalizingSpecification
    || materializationBusy
    || Boolean(
      materializedSnapshot
      && ACTIVE_SNAPSHOT_STATES.has(materializedSnapshot.state),
    )
  )

  useEffect(() => {
    if (restoredTrainerDraft) clearTrainerDraftRestoreRequest()
  }, [restoredTrainerDraft])

  useEffect(() => {
    let active = true
    void api.listTrainingSnapshots()
      .then((response) => {
        if (!active || response.snapshots.length === 0) return
        setMaterializedSnapshot(
          response.snapshots.find((item) => ACTIVE_SNAPSHOT_STATES.has(item.state))
          ?? response.snapshots[0],
        )
      })
      .catch(() => {
        // Snapshot discovery is supplementary until a specification is finalized.
      })
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (!materializedSnapshot) return
    if (!ACTIVE_SNAPSHOT_STATES.has(materializedSnapshot.state)) return
    let active = true
    const poll = window.setInterval(() => {
      void api.getTrainingSnapshot(materializedSnapshot.snapshot_id)
        .then((record) => {
          if (active) setMaterializedSnapshot(record)
        })
        .catch((caught: unknown) => {
          if (!active) return
          setMaterializationError(
            (caught as { friendlyMessage?: string })?.friendlyMessage
            ?? 'Snapshot progress could not be refreshed.',
          )
        })
    }, 750)
    return () => {
      active = false
      window.clearInterval(poll)
    }
  }, [materializedSnapshot?.snapshot_id, materializedSnapshot?.state])

  const families = capabilities?.model_families ?? []
  const selectedFamily = families.find((family) => family.family_id === selectedFamilyId) ?? null
  const restoreFamily = availableTrainerDraft?.selectedFamilyId
    ? families.find((family) => family.family_id === availableTrainerDraft.selectedFamilyId) ?? null
    : null
  const availableBackendIds = useMemo(() => backendIds(families), [families])
  const effectiveBackendId = (
    selectedBackendId === 'all' || availableBackendIds.includes(selectedBackendId)
  )
    ? selectedBackendId
    : bestBackendId(families, availableBackendIds)
  const availableCategoryIds = useMemo(
    () => categoryIds(families, effectiveBackendId),
    [families, effectiveBackendId],
  )
  const preferredCategoryId = bestCategoryId(
    families,
    effectiveBackendId,
    availableCategoryIds,
  ) || ALL_CATEGORIES
  const effectiveCategoryId = (
    selectedCategoryId === ALL_CATEGORIES || availableCategoryIds.includes(selectedCategoryId)
  )
    ? selectedCategoryId
    : preferredCategoryId

  useEffect(() => {
    if (!capabilities || families.length === 0) return
    if (selectedBackendId !== effectiveBackendId) {
      setSelectedBackendId(effectiveBackendId)
    }
    if (selectedCategoryId !== effectiveCategoryId) {
      setSelectedCategoryId(effectiveCategoryId)
    }
  }, [
    capabilities,
    effectiveBackendId,
    effectiveCategoryId,
    families.length,
    selectedBackendId,
    selectedCategoryId,
  ])

  useEffect(() => {
    if (selectedFamilyId && !families.some((family) => (
      family.family_id === selectedFamilyId && Boolean(family.training_adapter_id)
    ))) {
      setSelectedFamilyId(null)
      setDraft(null)
      setParameterSchema(null)
      setSnapshotPlan(null)
      setFinalizedDigest(null)
      setFinalizedStaleReason(null)
    }
  }, [families, selectedFamilyId])

  useEffect(() => {
    const adapterId = selectedFamily?.training_adapter_id
    if (!adapterId) {
      setParameterSchema(null)
      setParameterRecommendation(null)
      setParameters({})
      return
    }
    let active = true
    void Promise.all([
      api.getTrainingAdapterParameters(adapterId),
      api.getTrainingConfigurationRecommendation(adapterId).catch(() => null),
    ])
      .then(([schema, recommendation]) => {
        if (!active) return
        const defaults = Object.fromEntries(
          Object.entries(schema.fields).map(([name, field]) => [name, field.default]),
        )
        const restoreApplies = restoredTrainerDraft?.selectedFamilyId === selectedFamily.family_id
        const saved = restoreApplies && restoredParameters.current
          ? validatedRestoredParameters(schema, restoredParameters.current)
          : {}
        if (restoreApplies) restoredParameters.current = null
        setParameterSchema(schema)
        setParameterRecommendation(recommendation)
        setParameters({
          ...defaults,
          ...(recommendation?.recommended_parameters ?? {}),
          ...saved,
        })
      })
      .catch(() => {
        if (!active) return
        setParameterSchema(null)
        setParameterRecommendation(null)
        setDraftError('Training parameters could not be loaded.')
      })
    return () => { active = false }
  }, [selectedFamily?.family_id, selectedFamily?.training_adapter_id])

  const refreshBaseCheckpoints = useCallback(async () => {
    const familyId = selectedFamily?.family_id
    if (!familyId) {
      setBaseCheckpoints([])
      setCheckpointAcquisitions([])
      setBaseCheckpointId(null)
      return
    }
    const response = await api.getTrainingBaseCheckpoints(familyId)
    setBaseCheckpoints(response.checkpoints)
    setCheckpointAcquisitions(response.acquisitions)
  }, [selectedFamily?.family_id])

  useEffect(() => {
    let active = true
    void refreshBaseCheckpoints()
      .catch(() => {
        if (!active) return
        setBaseCheckpoints([])
        setCheckpointAcquisitions([])
      })
    return () => { active = false }
  }, [refreshBaseCheckpoints])

  const acquisitionActive = checkpointAcquisitions.some(
    (item) => item.status === 'downloading' || item.status === 'cancelling',
  )
  useEffect(() => {
    if (!acquisitionActive) return
    let active = true
    const poll = window.setInterval(() => {
      void refreshBaseCheckpoints().catch(() => {
        if (active) {
          setCheckpointAcquisitionError('Checkpoint download progress could not be refreshed.')
        }
      })
    }, 750)
    return () => {
      active = false
      window.clearInterval(poll)
    }
  }, [acquisitionActive, refreshBaseCheckpoints])

  useEffect(() => {
    if (parameters.pretrained === false) {
      setBaseCheckpointId(null)
      return
    }
    const modelSize = String(parameters.model_size ?? 'nano')
    const compatible = baseCheckpoints.filter((item) => (
      item.model_size === modelSize
      && item.availability_status === 'available'
      && item.compatibility_status === 'compatible'
    ))
    if (!compatible.some((item) => item.registry_id === baseCheckpointId)) {
      setBaseCheckpointId(compatible[0]?.registry_id ?? null)
    }
  }, [baseCheckpointId, baseCheckpoints, parameters.model_size, parameters.pretrained])

  const handleDataContext = useCallback((next: TrainingDataContext) => {
    setDataContext(next)
    const key = JSON.stringify([
      next.annotationSource,
      next.classMapDigest,
      [...next.selectedCandidateIds].sort(),
    ])
    if (validatedContextKey.current && validatedContextKey.current !== key) {
      setDraftStale(true)
      setSnapshotPlan(null)
      setSnapshotError(null)
      if (finalizedDigest) {
        setFinalizedStaleReason(
          'Candidate selection, annotation source, approval, or class-map context changed.',
        )
      }
    }
  }, [finalizedDigest])

  useEffect(() => {
    if (draftRestoreState === 'available') return
    const datasetPath = initialSession?.datasetPath?.trim()
    if (!datasetPath || !dataContext) return
    saveTrainerDraft({
      datasetPath,
      handoffId: initialHandoffId,
      selectedBackendId: effectiveBackendId,
      selectedCategoryId: effectiveCategoryId,
      selectedFamilyId,
      annotationSource: dataContext.annotationSource,
      selectedCandidateIds: dataContext.selectedCandidateIds,
      parameters,
      splitPolicy,
      baseCheckpointId,
    })
  }, [
    baseCheckpointId,
    dataContext,
    draftRestoreState,
    effectiveBackendId,
    effectiveCategoryId,
    initialHandoffId,
    initialSession?.datasetPath,
    parameters,
    selectedFamilyId,
    splitPolicy,
  ])

  const compatibilityById = useMemo(
    () => new Map<string, TrainingCompatibilityItem>(
      (draft?.items ?? []).map((item) => [item.stable_id, item]),
    ),
    [draft?.items],
  )

  const validateDraft = async (
    parameterOverride: Record<string, unknown> = parameters,
  ): Promise<TrainingDraftValidationResponse | null> => {
    if (!selectedFamily || !dataContext) return null
    setDraftBusy(true)
    setDraftError(null)
    try {
      const result = await api.validateTrainingDraft({
        family_id: selectedFamily.family_id,
        annotation_source: dataContext.annotationSource,
        selected_candidate_ids: dataContext.selectedCandidateIds,
        parameters: parameterOverride,
        result_page_size: 500,
      })
      setDraft(result)
      setDraftStale(false)
      validatedContextKey.current = JSON.stringify([
        dataContext.annotationSource,
        dataContext.classMapDigest,
        [...dataContext.selectedCandidateIds].sort(),
      ])
      return result
    } catch (caught: unknown) {
      setDraftError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Training draft validation failed.',
      )
      return null
    } finally {
      setDraftBusy(false)
    }
  }

  useEffect(() => {
    if (
      !selectedFamily?.training_adapter_id
      || !dataContext
      || draft?.draft_state !== 'valid'
      || draftStale
    ) {
      setSnapshotPlanning(false)
      if (!draft || draftStale) setSnapshotPlan(null)
      return
    }
    let active = true
    const timer = window.setTimeout(() => {
      setSnapshotPlanning(true)
      setSnapshotError(null)
      setSnapshotPreflight(null)
      void api.planTrainingSnapshot({
        family_id: selectedFamily.family_id,
        adapter_id: selectedFamily.training_adapter_id!,
        annotation_source: dataContext.annotationSource,
        selected_candidate_ids: dataContext.selectedCandidateIds,
        parameters,
        draft_digest: draft.draft_digest,
        split_policy: splitPolicy,
        base_checkpoint_registry_id: parameters.pretrained === false
          ? null
          : baseCheckpointId,
        membership_page_size: 100,
      }).then((result) => {
        if (!active) return
        setSnapshotPlan(result)
        setSnapshotPreflight(null)
        const nextDigest = result.specification.integrity.specification_digest
        if (finalizedDigest && finalizedDigest !== nextDigest) {
          setFinalizedStaleReason(
            'Split policy, seed, validation percentage, checkpoint, or current data changed.',
          )
        }
      }).catch((caught: unknown) => {
        if (!active) return
        setSnapshotPlan(null)
        const detail = (
          caught as {
            response?: {
              data?: {
                detail?: {
                  preflight?: TrainingSnapshotPreflightSummary
                }
              }
            }
          }
        )?.response?.data?.detail
        setSnapshotPreflight(
          detail?.preflight && typeof detail.preflight === 'object'
            ? detail.preflight
            : null,
        )
        setSnapshotError(
          (caught as { friendlyMessage?: string })?.friendlyMessage
          ?? 'Snapshot split planning failed.',
        )
      }).finally(() => {
        if (active) setSnapshotPlanning(false)
      })
    }, 200)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [
    baseCheckpointId,
    dataContext,
    draft,
    draftStale,
    parameters,
    selectedFamily,
    splitPolicy,
  ])

  const changePlanningParameter = (
    name: 'validation_percent' | 'seed',
    value: number,
  ) => {
    if (splitControlsLocked) return
    const nextParameters = { ...parameters, [name]: value }
    setParameters(nextParameters)
    setDraftStale(true)
    setSnapshotPlan(null)
    if (finalizedDigest) {
      setFinalizedStaleReason(`${displayIdentifier(name)} changed.`)
    }
    void validateDraft(nextParameters)
  }

  const changeSplitPolicy = (value: TrainingSplitPolicy) => {
    if (splitControlsLocked) return
    setSplitPolicy(value)
    if (finalizedDigest) setFinalizedStaleReason('Split policy changed.')
  }

  const changeBaseCheckpoint = (value: string | null) => {
    if (splitControlsLocked) return
    setBaseCheckpointId(value)
    if (finalizedDigest) setFinalizedStaleReason('Base checkpoint changed.')
  }

  const acquireBaseCheckpoint = async (modelSize: 'nano' | 'small') => {
    const familyId = selectedFamily?.family_id
    if (familyId !== 'yolo11-detection' && familyId !== 'yolo11-segmentation') return
    setCheckpointAcquisitionBusy(true)
    setCheckpointAcquisitionError(null)
    try {
      await api.acquireTrainingBaseCheckpoint({
        family_id: familyId,
        model_size: modelSize,
      })
      await refreshBaseCheckpoints()
    } catch (caught: unknown) {
      setCheckpointAcquisitionError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Checkpoint download could not be started.',
      )
    } finally {
      setCheckpointAcquisitionBusy(false)
    }
  }

  const cancelBaseCheckpointAcquisition = async (modelSize: 'nano' | 'small') => {
    setCheckpointAcquisitionBusy(true)
    setCheckpointAcquisitionError(null)
    try {
      await api.cancelTrainingBaseCheckpointAcquisition(modelSize)
      await refreshBaseCheckpoints()
    } catch (caught: unknown) {
      setCheckpointAcquisitionError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Checkpoint download could not be cancelled.',
      )
    } finally {
      setCheckpointAcquisitionBusy(false)
    }
  }

  const finalizeSpecification = async () => {
    if (
      !snapshotPlan?.ready_for_materialization
      || !selectedFamily?.training_adapter_id
      || !dataContext
      || !draft
    ) return
    setFinalizingSpecification(true)
    setSnapshotError(null)
    try {
      const result = await api.finalizeTrainingSnapshotSpecification({
        family_id: selectedFamily.family_id,
        adapter_id: selectedFamily.training_adapter_id,
        annotation_source: dataContext.annotationSource,
        selected_candidate_ids: dataContext.selectedCandidateIds,
        parameters,
        draft_digest: draft.draft_digest,
        split_policy: splitPolicy,
        base_checkpoint_registry_id: parameters.pretrained === false
          ? null
          : baseCheckpointId,
        expected_specification_digest:
          snapshotPlan.specification.integrity.specification_digest,
        membership_page_size: 100,
      })
      if (result.specification_state !== 'valid') {
        setSnapshotPlan(result)
        setFinalizedStaleReason('The specification changed during final validation.')
        return
      }
      setSnapshotPlan(result)
      setFinalizedDigest(result.specification.integrity.specification_digest)
      setFinalizedStaleReason(null)
    } catch (caught: unknown) {
      setSnapshotError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Snapshot specification could not be finalized.',
      )
    } finally {
      setFinalizingSpecification(false)
    }
  }

  const createImmutableSnapshot = async () => {
    if (
      !snapshotPlan?.ready_for_materialization
      || !selectedFamily?.training_adapter_id
      || !dataContext
      || !draft
      || !finalizedDigest
      || finalizedStaleReason
    ) return
    setMaterializationBusy(true)
    setMaterializationError(null)
    setSnapshotVerification(null)
    try {
      const record = await api.materializeTrainingSnapshot({
        family_id: selectedFamily.family_id,
        adapter_id: selectedFamily.training_adapter_id,
        annotation_source: dataContext.annotationSource,
        selected_candidate_ids: dataContext.selectedCandidateIds,
        parameters,
        draft_digest: draft.draft_digest,
        split_policy: splitPolicy,
        base_checkpoint_registry_id: parameters.pretrained === false
          ? null
          : baseCheckpointId,
        expected_specification_digest: finalizedDigest,
        membership_page_size: 100,
        specification_id: snapshotPlan.specification.specification_id,
        specification_digest: finalizedDigest,
        confirmation: true,
      })
      setMaterializedSnapshot(record)
    } catch (caught: unknown) {
      setMaterializationError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Immutable snapshot creation could not be started.',
      )
    } finally {
      setMaterializationBusy(false)
    }
  }

  const cancelImmutableSnapshot = async () => {
    if (!materializedSnapshot) return
    setMaterializationBusy(true)
    setMaterializationError(null)
    try {
      setMaterializedSnapshot(
        await api.cancelTrainingSnapshot(materializedSnapshot.snapshot_id),
      )
    } catch (caught: unknown) {
      setMaterializationError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Snapshot cancellation failed safely.',
      )
    } finally {
      setMaterializationBusy(false)
    }
  }

  const retryImmutableSnapshot = async () => {
    if (!materializedSnapshot) return
    setMaterializationBusy(true)
    setMaterializationError(null)
    setSnapshotVerification(null)
    try {
      setMaterializedSnapshot(
        await api.retryTrainingSnapshot(materializedSnapshot.snapshot_id),
      )
    } catch (caught: unknown) {
      setMaterializationError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Snapshot retry could not be started.',
      )
    } finally {
      setMaterializationBusy(false)
    }
  }

  const verifyImmutableSnapshot = async () => {
    if (!materializedSnapshot) return
    setMaterializationBusy(true)
    setMaterializationError(null)
    try {
      setSnapshotVerification(
        await api.verifyTrainingSnapshot(materializedSnapshot.snapshot_id),
      )
    } catch (caught: unknown) {
      setMaterializationError(
        (caught as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Snapshot integrity verification failed safely.',
      )
    } finally {
      setMaterializationBusy(false)
    }
  }

  const selectFamily = (family: TrainerFamilyCapability) => {
    if (!family.training_adapter_id) return
    setSelectedFamilyId(family.family_id)
    setDraft(null)
    setDraftStale(false)
    setDraftError(null)
    setSnapshotPlan(null)
    setSnapshotError(null)
    setFinalizedDigest(null)
    setFinalizedStaleReason(null)
    validatedContextKey.current = null
  }

  const filteredFamilies = useMemo(() => (
    familiesForBackend(families, effectiveBackendId)
      .filter((family) => (
        effectiveCategoryId === ALL_CATEGORIES
        || familyTasks(family).includes(effectiveCategoryId)
      ))
      .filter((family, index, matches) => (
        matches.findIndex((candidate) => candidate.family_id === family.family_id) === index
      ))
      .sort((left, right) => (
        STATUS_PRIORITY[left.training_status] - STATUS_PRIORITY[right.training_status]
        || families.indexOf(left) - families.indexOf(right)
      ))
  ), [effectiveBackendId, effectiveCategoryId, families])

  const handleBackendChange = (backendId: string) => {
    setSelectedBackendId(backendId)
    const nextCategories = categoryIds(families, backendId)
    setSelectedCategoryId((current) => (
      current === ALL_CATEGORIES || nextCategories.includes(current)
        ? current
        : bestCategoryId(families, backendId, nextCategories) || ALL_CATEGORIES
    ))
  }

  const resetFilters = () => {
    const initialBackendId = bestBackendId(families, availableBackendIds)
    const initialCategoryIds = categoryIds(families, initialBackendId)
    setSelectedBackendId(initialBackendId)
    setSelectedCategoryId(
      bestCategoryId(families, initialBackendId, initialCategoryIds) || ALL_CATEGORIES,
    )
  }

  const restorePreviousSetup = () => {
    if (!requestTrainerDraftRestore()) {
      setDraftError('The saved setup could not be restored from this browser session.')
      return
    }
    window.location.reload()
  }

  const startFresh = () => {
    clearTrainerDraftRestoreRequest()
    setDraftRestoreState('none')
  }

  if (loading) {
    return <div className="panel p-4 text-sm text-gray-300" role="status">Loading Trainer capabilities…</div>
  }

  if (error) {
    return (
      <div className="rounded-lg border border-red-700/60 bg-red-900/20 p-4" role="alert">
        <h2 className="font-semibold text-red-100">Trainer capabilities could not be loaded</h2>
        <p className="mt-1 text-sm text-red-200">{error}</p>
        <button type="button" className="btn-secondary mt-3" onClick={onRetry}>
          Retry
        </button>
      </div>
    )
  }

  if (!capabilities) return null

  if (families.length === 0) {
    return (
      <section className="panel p-5" aria-labelledby="trainer-empty-heading">
        <h2 id="trainer-empty-heading" className="text-lg font-semibold text-gray-100">
          Choose training model
        </h2>
        <p className="mt-2 text-sm text-gray-400">
          No models are currently registered for Trainer.
        </p>
      </section>
    )
  }

  return (
    <div className="space-y-4">
      {draftRestoreState === 'available' && availableTrainerDraft && (
        <section className="rounded-lg border border-blue-700/50 bg-blue-950/20 p-4 text-sm text-blue-100" aria-labelledby="previous-training-setup-heading">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
            <div className="min-w-0">
              <strong id="previous-training-setup-heading" className="text-base">Previous training setup available</strong>
              <p className="mt-1 text-xs leading-5 text-blue-100/75">
                We found an unfinished configuration for this dataset{initialHandoffId ? ' and Human Loop cycle' : ''}. The normal wizard is shown by default; restore only if you want to continue those choices.
              </p>
              <dl className="mt-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1.5 rounded-md border border-blue-800/50 bg-gray-950/25 p-3 text-xs sm:grid-cols-[auto_minmax(8rem,1fr)_auto_minmax(8rem,1fr)]">
                <dt className="text-blue-200/60">Model</dt>
                <dd className="font-medium text-gray-100">{restoreFamily?.display_name ?? (availableTrainerDraft.selectedFamilyId ? displayIdentifier(availableTrainerDraft.selectedFamilyId) : 'Not selected')}</dd>
                <dt className="text-blue-200/60">Training data</dt>
                <dd className="font-medium text-gray-100">{initialHandoffId ? 'Frozen Human Loop feedback batch' : `${availableTrainerDraft.selectedCandidateIds.length} selected image${availableTrainerDraft.selectedCandidateIds.length === 1 ? '' : 's'}`}</dd>
                <dt className="text-blue-200/60">Settings</dt>
                <dd className="font-medium text-gray-100 sm:col-span-3">{draftParameterSummary(availableTrainerDraft.parameters)}</dd>
              </dl>
              {initialHandoffId && (
                <p className="mt-2 text-xs text-blue-100/70">
                  Human Loop lineage, the parent checkpoint and the frozen feedback dataset remain locked whether you restore or start fresh.
                </p>
              )}
            </div>
            <div className="flex shrink-0 flex-wrap gap-2">
              <button type="button" className="btn-primary" onClick={restorePreviousSetup}>Restore previous setup</button>
              <button type="button" className="btn-secondary" onClick={startFresh}>Start fresh</button>
            </div>
          </div>
        </section>
      )}

      {draftRestoreState === 'restored' && restoredTrainerDraft && (
        <section className="rounded-lg border border-emerald-700/50 bg-emerald-950/20 p-3 text-sm text-emerald-100" role="status">
          <div className="flex items-start justify-between gap-3">
            <div>
              <strong>Previous setup restored.</strong>
              <p className="mt-1 text-xs text-emerald-200/80">
                Your saved model choice and editable settings are back. Review them before continuing; Human Loop lineage constraints stay unchanged.
              </p>
            </div>
            <button type="button" className="btn-ghost px-2 py-1 text-xs" onClick={() => setDraftRestoreState('none')}>Dismiss</button>
          </div>
        </section>
      )}

      <section className="panel p-4" aria-labelledby="trainer-model-heading">
        <div>
          <h2 id="trainer-model-heading" className="text-lg font-semibold text-gray-100">
            Choose training model
          </h2>
          <p className="text-sm text-gray-400">
            Select an operational model family compatible with the training task and dataset annotations.
          </p>
          {capabilities.unavailable_reasons.length > 0 && (
            <ul className="mt-3 list-disc space-y-1 rounded-md border border-amber-700/60 bg-amber-950/20 p-3 pl-8 text-xs text-amber-100">
              {capabilities.unavailable_reasons.map((reason) => <li key={reason}>{reason}</li>)}
            </ul>
          )}
          {selectedFamily && !filteredFamilies.some((family) => (
            family.family_id === selectedFamily.family_id
          )) && (
            <p className="mt-2 text-sm text-blue-200">
              Selected model: {selectedFamily.display_name}
            </p>
          )}
        </div>

        <button
          type="button"
          className={[
            'btn-secondary mt-4 inline-flex items-center gap-2 px-3 py-2',
            'focus-visible:ring-2 focus-visible:ring-blue-400 focus-visible:ring-offset-2',
            'focus-visible:ring-offset-gray-900',
          ].join(' ')}
          aria-expanded={filtersExpanded}
          aria-controls={filterPanelId}
          onClick={() => setFiltersExpanded((expanded) => !expanded)}
        >
          <IcoFilter />
          <span>Filters</span>
          <span aria-hidden="true">{filtersExpanded ? '▴' : '▾'}</span>
        </button>

        <div
          id={filterPanelId}
          hidden={!filtersExpanded}
          className="mt-3 rounded-lg border border-gray-700 bg-gray-900/40 p-3"
        >
          <div className="flex items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-gray-200">Filters</h3>
            <button type="button" className="btn-ghost px-2 py-1 text-xs" onClick={resetFilters}>
              Reset
            </button>
          </div>

          <div className="mt-3 inline-grid w-full grid-cols-1 gap-3 sm:w-auto sm:grid-cols-[minmax(12rem,20rem)_minmax(12rem,20rem)]">
            <div className="min-w-0">
              <label className="label-text" htmlFor="trainer-backend-filter">Backend</label>
              <select
                id="trainer-backend-filter"
                className="input mt-1 w-full"
                value={effectiveBackendId}
                onChange={(event) => handleBackendChange(event.target.value)}
              >
                <option value="all">All</option>
                {availableBackendIds.map((backendId) => (
                  <option key={backendId} value={backendId}>{formatBackend(backendId)}</option>
                ))}
              </select>
            </div>

            <div className="min-w-0">
              <label className="label-text" htmlFor="trainer-category-filter">Category</label>
              <select
                id="trainer-category-filter"
                className="input mt-1 w-full"
                value={effectiveCategoryId}
                onChange={(event) => setSelectedCategoryId(event.target.value)}
              >
                <option value={ALL_CATEGORIES}>All</option>
                {availableCategoryIds.map((categoryId) => (
                  <option key={categoryId} value={categoryId}>{formatTask(categoryId)}</option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <section className="mt-5" aria-labelledby="trainer-available-models-heading">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <h3 id="trainer-available-models-heading" className="text-base font-semibold text-gray-100">
              Available models
            </h3>
            <p className="text-sm text-gray-400" aria-live="polite" aria-atomic="true">
              {filteredFamilies.length} {filteredFamilies.length === 1 ? 'model' : 'models'}
            </p>
          </div>
          {filteredFamilies.length > 0 ? (
            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {filteredFamilies.map((family) => (
                <FamilyCard
                  key={family.family_id}
                  family={family}
                  categoryIds={
                    effectiveCategoryId === ALL_CATEGORIES
                      ? familyTasks(family)
                      : [effectiveCategoryId]
                  }
                  selected={selectedFamilyId === family.family_id}
                  onSelect={() => selectFamily(family)}
                />
              ))}
            </div>
          ) : (
            <p className="mt-3 rounded-lg border border-gray-700 bg-gray-900/50 p-4 text-sm text-gray-400">
              No models match the current filters.
            </p>
          )}
        </section>
      </section>

      <TrainingDataPanel
        compatibilityById={compatibilityById}
        onContextChange={handleDataContext}
      />

      <TrainingDraftSection
        family={selectedFamily}
        context={dataContext}
        schema={parameterSchema}
        parameters={parameters}
        recommendation={parameterRecommendation}
        onParameterChange={(name, value) => {
          setParameters((current) => ({ ...current, [name]: value }))
          if (draft) {
            setDraftStale(true)
            setSnapshotPlan(null)
          }
          if (finalizedDigest) {
            setFinalizedStaleReason(`${displayIdentifier(name)} changed.`)
          }
        }}
        onApplyRecommendation={() => {
          if (!parameterRecommendation) return
          setParameters((current) => ({
            ...current,
            ...parameterRecommendation.recommended_parameters,
          }))
          if (draft) {
            setDraftStale(true)
            setSnapshotPlan(null)
          }
          if (finalizedDigest) {
            setFinalizedStaleReason('Machine-aware recommendation reapplied.')
          }
        }}
        draft={draft}
        stale={draftStale}
        validating={draftBusy}
        error={draftError}
        onValidate={() => { void validateDraft() }}
      />

      {draft?.draft_state === 'valid' && !draftStale && (
        <SnapshotPlanningPanel
          draft={draft}
          draftStale={draftStale}
          parameters={parameters}
          splitPolicy={splitPolicy}
          onSplitPolicyChange={changeSplitPolicy}
          onPlanningParameterChange={changePlanningParameter}
          checkpoints={baseCheckpoints}
          baseCheckpointId={baseCheckpointId}
          onBaseCheckpointChange={changeBaseCheckpoint}
          acquisitions={checkpointAcquisitions}
          acquisitionBusy={checkpointAcquisitionBusy}
          acquisitionError={checkpointAcquisitionError}
          onAcquireCheckpoint={(modelSize) => { void acquireBaseCheckpoint(modelSize) }}
          onCancelAcquisition={(modelSize) => { void cancelBaseCheckpointAcquisition(modelSize) }}
          plan={snapshotPlan}
          planning={snapshotPlanning}
          error={snapshotError}
          preflight={snapshotPreflight}
          controlsLocked={splitControlsLocked}
          finalizedDigest={finalizedDigest}
          finalizedStaleReason={finalizedStaleReason}
          finalizing={finalizingSpecification}
          onFinalize={() => { void finalizeSpecification() }}
        />
      )}

      <SnapshotMaterializationPanel
        plan={snapshotPlan}
        finalizedDigest={finalizedDigest}
        finalizedStaleReason={finalizedStaleReason}
        snapshot={materializedSnapshot}
        verification={snapshotVerification}
        busy={materializationBusy}
        error={materializationError}
        onCreate={() => { void createImmutableSnapshot() }}
        onCancel={() => { void cancelImmutableSnapshot() }}
        onRetry={() => { void retryImmutableSnapshot() }}
        onVerify={() => { void verifyImmutableSnapshot() }}
      />
      <LocalExecutionPanel
        snapshot={materializedSnapshot}
        verification={snapshotVerification}
      />
      <LocalTrainingPanel
        snapshot={materializedSnapshot}
        verification={snapshotVerification}
        parameters={parameters}
        checkpointReferenceId={baseCheckpointId}
        classCount={draft?.class_map.length ?? null}
      />
    </div>
  )
}

export default function TrainerPage() {
  const [activeTab, setActiveTab] = useState<TrainerTab>('new-training')
  const [loading, setLoading] = useState(true)
  const [capabilities, setCapabilities] = useState<TrainerCapabilitiesResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([])
  const idPrefix = useId()

  const loadCapabilities = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      setCapabilities(await api.getTrainerCapabilities())
    } catch (err: unknown) {
      const message = (err as { friendlyMessage?: string })?.friendlyMessage
        ?? 'Trainer capabilities are temporarily unavailable.'
      setCapabilities(null)
      setError(message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadCapabilities()
  }, [loadCapabilities])

  const selectTab = (tab: TrainerTab, focus = false) => {
    setActiveTab(tab)
    if (focus) {
      requestAnimationFrame(() => {
        tabRefs.current[TABS.findIndex((item) => item.id === tab)]?.focus()
      })
    }
  }

  const handleTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>) => {
    const current = TABS.findIndex((item) => item.id === activeTab)
    let next = current
    if (event.key === 'ArrowRight') next = (current + 1) % TABS.length
    else if (event.key === 'ArrowLeft') next = (current - 1 + TABS.length) % TABS.length
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = TABS.length - 1
    else return
    event.preventDefault()
    selectTab(TABS[next].id, true)
  }

  return (
    <div className="h-[100dvh] overflow-y-auto overflow-x-hidden bg-gray-900 px-3 py-4 text-gray-200 sm:px-4 sm:py-6">
      <main className="max-w-[1400px] mx-auto space-y-5 pb-6">
        <nav className="flex flex-wrap items-center gap-3" aria-label="Primary pages">
          <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">← Annotator</Link>
          <Link to="/analytics" className="btn-ghost text-sm text-gray-400 py-1.5 px-2">Analytics</Link>
          <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">Setup</Link>
        </nav>

        <header>
          <h1 className="text-3xl font-semibold text-gray-100">Trainer</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-400">
            Train supported model families on compatible datasets with machine-aware configuration, live progress, and reproducible run history.
          </p>
        </header>

        <div
          role="tablist"
          aria-label="Trainer sections"
          className="flex w-full flex-wrap gap-1 rounded-lg border border-gray-700 bg-gray-800 p-1 sm:w-fit"
        >
          {TABS.map((tab, index) => (
            <button
              key={tab.id}
              ref={(node) => { tabRefs.current[index] = node }}
              id={`${idPrefix}-${tab.id}-tab`}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              aria-controls={`${idPrefix}-${tab.id}-panel`}
              tabIndex={activeTab === tab.id ? 0 : -1}
              onClick={() => selectTab(tab.id)}
              onKeyDown={handleTabKeyDown}
              className={[
                'min-w-0 flex-1 rounded-md px-3 py-2 text-sm font-medium outline-none sm:flex-none',
                'focus-visible:ring-2 focus-visible:ring-blue-400 focus-visible:ring-offset-2 focus-visible:ring-offset-gray-900',
                activeTab === tab.id
                  ? 'bg-blue-600 text-white'
                  : 'text-gray-300 hover:bg-gray-700 hover:text-white',
              ].join(' ')}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div
          id={`${idPrefix}-new-training-panel`}
          role="tabpanel"
          aria-labelledby={`${idPrefix}-new-training-tab`}
          tabIndex={activeTab === 'new-training' ? 0 : -1}
          hidden={activeTab !== 'new-training'}
          className="outline-none focus-visible:ring-2 focus-visible:ring-blue-400 rounded-lg"
        >
          <NewTrainingPanel
            loading={loading}
            error={error}
            capabilities={capabilities}
            onRetry={() => { void loadCapabilities() }}
          />
        </div>
        {activeTab === 'training-runs' && (
          <div
            id={`${idPrefix}-training-runs-panel`}
            role="tabpanel"
            aria-labelledby={`${idPrefix}-training-runs-tab`}
            tabIndex={0}
            className="outline-none focus-visible:ring-2 focus-visible:ring-blue-400 rounded-lg"
          >
            <TrainingRunsPanel />
          </div>
        )}
      </main>
    </div>
  )
}
