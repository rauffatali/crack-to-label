import { advancedSettings, researchImageSizes, validAdvancedRecipe } from './trainerResearchSettings'
export type TrainerOperationKind = 'training' | 'evaluation' | 'retry'

export interface PendingTrainerOperation {
  schema: 1;
  scope: string;
  kind: TrainerOperationKind;
  intent: Record<string, unknown> & { submission_id: string; project_scope: string };
}

const uuid = /^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$/
const sha = /^[0-9a-f]{64}$/
const deviceId = /^(cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$/
const prefix = 'ctl:trainer:pending:v1:'
const allowed: Record<TrainerOperationKind, readonly string[]> = {
  training: ['snapshot_id', 'split', 'model', 'profile', 'workload', 'device', 'checkpoint_reference',
    'registered_parent', 'tensor_parent', 'resume_source', 'research_settings', 'epochs', 'batch_size', 'training_seed',
    'experiment_name', 'experiment_description', 'prepare_only'],
  evaluation: ['preparation', 'source_run_id', 'checkpoint_role', 'model_version_id', 'dataset', 'snapshot_id', 'profile', 'device', 'settings'],
  retry: ['source_run_id', 'expected_revision'],
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function bounded(value: unknown, min: number, max: number) {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max
}

function isSha(value: unknown): value is string {
  return typeof value === 'string' && sha.test(value)
}

function validSplit(value: unknown, extended: boolean, local = false) {
  if (!isRecord(value) || Object.keys(value).length !== 4 || value.kind !== 'explicit' || value.policy_version !== 1) return false
  const { train_member_ids: train, validation_member_ids: validation } = value
  const subsetLimit = local ? 9999 : extended ? 111 : 95
  if (!Array.isArray(train) || !Array.isArray(validation) ||
      train.length < 1 || train.length > subsetLimit || validation.length < 1 ||
      validation.length > subsetLimit || local && train.length + validation.length > 10000 || extended && train.length + validation.length > 112) return false
  const members: unknown[] = [...train, ...validation]
  return members.every(isSha) && new Set(members).size === members.length
}

export function validEvaluationSettings(value: unknown) {
  if (value === undefined) return true
  if (!isRecord(value)) return false
  const ranges: Record<string, [number, number]> = {
    image_size: [96, 320], batch_size: [1, 2], confidence_ppm: [1, 1000000], pixel_confidence_ppm: [1, 1000000],
    iou_ppm: [1, 1000000], max_detections: [1, 300], seed: [0, 4294967295],
  }
  return Object.entries(value).every(([key, setting]) => {
    if (key === 'precision') return setting === 'fp32'
    if (key === 'inference_profile') return setting === 'square_letterbox_v1'
    if (key === 'shape_metrics') {
      if (!isRecord(setting) || Object.keys(setting).length !== 3 || setting.schema_version !== 1 ||
          !bounded(setting.boundary_tolerance_pixels, 1, 10) || !Array.isArray(setting.cldice_labels)) return false
      const labels = setting.cldice_labels
      return labels.length <= 16 && labels.every(label => typeof label === 'string' && label.length > 0 &&
        label.length <= 256 && label.trim() === label) && new Set(labels).size === labels.length
    }
    const range = Object.prototype.hasOwnProperty.call(ranges, key) ? ranges[key] : undefined
    return range !== undefined && bounded(setting, ...range) &&
      (key !== 'image_size' || Number(setting) % 32 === 0)
  })
}

function validResearchSettings(value: unknown) {
  if (!isRecord(value) || (value.optimizer !== 'SGD' && value.optimizer !== 'AdamW') ||
      !bounded(value.learning_rate_ppm, 100, 20000) || !bounded(value.horizontal_flip_ppm, 0, 1000000)) return false
  if (value.schema_version === 1) return Object.keys(value).length === 5 &&
    bounded(value.image_size, 96, 160) && Number(value.image_size) % 32 === 0
  return (value.schema_version === 2 || value.schema_version === 3 && typeof value.amp === "boolean") &&
    Object.keys(value).length === 5 + advancedSettings.length + (value.schema_version === 3 ? 1 : 0) &&
    researchImageSizes.some(size => size === value.image_size) &&
    validAdvancedRecipe(value)
}

function validResume(value:unknown){
  if(!isRecord(value)||typeof value.source_run_id!=='string'||!uuid.test(value.source_run_id))return false
  const keys=Object.keys(value).sort().join(',')
  if(keys==='source_recovery_sha256,source_run_id')return isSha(value.source_recovery_sha256)
  if(keys==='source_output_sha256,source_run_id')return isSha(value.source_output_sha256)
  return keys==='source_output_sha256,source_partition_id,source_run_id,target_partition_id'&&
    isSha(value.source_output_sha256)&&isSha(value.source_partition_id)&&isSha(value.target_partition_id)&&value.source_partition_id!==value.target_partition_id
}
function valid(value: unknown, scope: string): value is PendingTrainerOperation {
  if (!isRecord(value) || Object.keys(value).length !== 4 || value.schema !== 1 || value.scope !== scope ||
      !sha.test(scope) || !isRecord(value.intent)) return false
  const { kind, intent } = value
  if (kind !== 'training' && kind !== 'evaluation' && kind !== 'retry') return false
  if (intent.project_scope !== scope || typeof intent.submission_id !== 'string' || !uuid.test(intent.submission_id) ||
      Object.keys(intent).some(key => key !== 'submission_id' && key !== 'project_scope' && !allowed[kind].includes(key))) return false
  if (kind === 'evaluation' && intent.preparation !== undefined) {
    const prepared=intent.preparation
    const datasetValid=(intent.dataset==='training_validation'&&Object.keys(intent).length===7&&!('snapshot_id' in intent)) ||
      (intent.dataset==='independent_test'&&Object.keys(intent).length===8&&isSha(intent.snapshot_id))
    return datasetValid && isRecord(prepared) && isRecord(prepared.tensor_parent) &&
      prepared.submission_id!==intent.submission_id && valid({schema:1,scope,kind:'training',intent:prepared},scope) &&
      intent.device==='cpu' && intent.profile==='trusted-local-v1' && validEvaluationSettings(intent.settings)
  }
  if (kind !== 'training' && (typeof intent.source_run_id !== 'string' || !uuid.test(intent.source_run_id))) return false
  if (kind === 'retry') return bounded(intent.expected_revision, 1, 65535)
  if (intent.profile !== 'strict-linux-cpu-v1' && intent.profile !== 'trusted-local-v1') return false
  if (typeof intent.device !== 'string' || !deviceId.test(intent.device) ||
      (intent.profile === 'strict-linux-cpu-v1' && intent.device !== 'cpu')) return false
  if (kind === 'training') {
    const parent = intent.registered_parent
    const extended = intent.workload === 'extended_research'
    const local = intent.workload === 'local_research'
    const resume=intent.resume_source
    const tensor = intent.tensor_parent
    const initializationValid = tensor!==undefined
      ? isRecord(tensor) && Object.keys(tensor).length===3 && isSha(tensor.version_id) && isSha(tensor.sha256) &&
        tensor.trust_acknowledged===true && parent===undefined && resume===undefined && intent.checkpoint_reference===undefined &&
        intent.prepare_only===true && intent.profile==='trusted-local-v1' && intent.device==='cpu' &&
        (intent.workload==='smoke' && bounded(intent.epochs,1,3) ||
          intent.workload==='research' && validResearchSettings(intent.research_settings)) && bounded(intent.batch_size,1,2)
      : resume!==undefined
      ? local&&intent.profile==='trusted-local-v1'&&parent===undefined&&intent.checkpoint_reference===undefined&&validResume(resume)
      : parent === undefined
      ? typeof intent.checkpoint_reference === 'string' && /^managed:[0-9a-f]{32}\.(pt|pth)$/.test(intent.checkpoint_reference)
      : intent.checkpoint_reference === undefined && isRecord(parent) && Object.keys(parent).length === 2 &&
        isSha(parent.version_id) && (parent.role === 'best' || parent.role === 'last')
    return (intent.prepare_only === undefined || intent.prepare_only === true) &&
      ([['experiment_name', 80], ['experiment_description', 500]] as const).every(([key, limit]) => {
        const text = intent[key]
        return text === undefined || typeof text === 'string' && text.trim().length > 0 && text.length <= limit
      }) && isSha(intent.snapshot_id) && validSplit(intent.split, extended, local) &&
      typeof intent.model === 'string' && /^[a-z0-9-]{1,61}\.pt$/.test(intent.model) &&
      initializationValid &&
      (intent.workload === 'smoke' || intent.workload === 'research' ||
        (local && intent.profile === 'trusted-local-v1') ||
        (extended && intent.profile === 'trusted-local-v1' && intent.device === 'cpu')) &&
      (intent.research_settings === undefined ||
        intent.workload !== 'smoke' && validResearchSettings(intent.research_settings) &&
        ((!isRecord(intent.research_settings) || intent.research_settings.schema_version !== 3) || local && intent.profile === "trusted-local-v1" && intent.device !== "cpu")) &&
      bounded(intent.epochs, 1, local ? 500 : extended ? 24 : 20) &&
      bounded(intent.batch_size, 1, local ? 64 : 4) && bounded(intent.training_seed, 0, 2147483647)
  }
  return (intent.checkpoint_role === 'best' || intent.checkpoint_role === 'last') &&
    (intent.model_version_id == null || isSha(intent.model_version_id)) &&
    (intent.dataset === 'independent_test' ? isSha(intent.snapshot_id) :
      intent.dataset === 'training_validation' && intent.snapshot_id == null) &&
    validEvaluationSettings(intent.settings)
}

export function pendingTrainerOperations(scope: string): PendingTrainerOperation[] {
  try {
    const encoded = localStorage.getItem(prefix + scope)
    if (!encoded || encoded.length > 1048576) return []
    const records: unknown = JSON.parse(encoded)
    if (!Array.isArray(records) || records.length > 8) return []
    return records.filter(value => valid(value, scope))
  } catch {
    return []
  }
}

function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']'
  if (isRecord(value)) return '{' + Object.keys(value).filter(key => value[key] !== undefined).sort()
    .map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}'
  return JSON.stringify(value) ?? 'null'
}

export function reserveTrainerOperation(scope: string, kind: TrainerOperationKind, wire: object) {
  const operation = { schema: 1, scope, kind, intent: { ...wire, project_scope: scope } }
  if (!valid(operation, scope)) throw new Error('Invalid Trainer request.')
  const queued = pendingTrainerOperations(scope)
  const origin=(intent:Record<string,unknown>)=>isRecord(intent.preparation)?intent.preparation.submission_id:isRecord(intent.resume_source)?intent.resume_source.source_run_id:intent.source_run_id
  const match = queued.find(entry => entry.kind === kind &&
    origin(entry.intent) === origin(operation.intent) &&
    entry.intent.model_version_id === operation.intent.model_version_id)
  if (match) {
    const withoutId = (entry: PendingTrainerOperation) => ({ ...entry.intent, submission_id: null })
    if (canonical(withoutId(match)) !== canonical(withoutId(operation))) {
      throw new Error('Resolve the unconfirmed request in Trainer submission history before changing its settings.')
    }
    return match
  }
  const encoded = JSON.stringify([...queued, operation])
  if (queued.length >= 8 || encoded.length > 1048576) throw new Error('Trainer has too many unconfirmed requests.')
  localStorage.setItem(prefix + scope, encoded)
  return operation
}

export function clearTrainerOperation(operation: PendingTrainerOperation) {
  const key = prefix + operation.scope
  const remaining = pendingTrainerOperations(operation.scope)
    .filter(entry => entry.intent.submission_id !== operation.intent.submission_id)
  if (remaining.length) localStorage.setItem(key, JSON.stringify(remaining))
  else localStorage.removeItem(key)
}
