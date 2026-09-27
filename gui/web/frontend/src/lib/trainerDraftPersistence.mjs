const STORAGE_KEY = 'crackToLabel.trainerDraft.v1'
const RESTORE_REQUEST_KEY = 'crackToLabel.trainerDraft.restoreRequested.v1'
const HANDOFF_STORAGE_KEY = 'miiragTrainerHandoff'
const SCHEMA_VERSION = 1
const FINAL_HANDOFF_STATUSES = new Set(['cancelled', 'candidate_registered'])

function storageOrNull(storage) {
  if (storage) return storage
  try {
    return globalThis.sessionStorage ?? null
  } catch {
    return null
  }
}

export function comparableTrainerDatasetPath(value) {
  const normalized = String(value ?? '').trim().replace(/\\/g, '/').replace(/\/+$/, '')
  return /^[A-Za-z]:\//.test(normalized) ? normalized.toLowerCase() : normalized
}

export function currentHumanLoopHandoffId(storage) {
  const target = storageOrNull(storage)
  if (!target) return null
  try {
    const raw = target.getItem(HANDOFF_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw)
    const id = typeof parsed?.handoff_id === 'string' ? parsed.handoff_id.trim() : ''
    const purpose = String(parsed?.purpose ?? '').trim()
    const status = String(parsed?.status ?? '').trim().toLowerCase()
    if (!id || purpose !== 'human-loop-adaptation' || FINAL_HANDOFF_STATUSES.has(status)) {
      return null
    }
    return id
  } catch {
    return null
  }
}

function cleanStringArray(value) {
  if (!Array.isArray(value)) return []
  const output = []
  const seen = new Set()
  for (const raw of value) {
    const item = String(raw ?? '').trim()
    if (!item || seen.has(item)) continue
    seen.add(item)
    output.push(item)
  }
  return output
}

function cleanParameters(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}
  return { ...value }
}

function normaliseDraft(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  if (Number(value.schemaVersion) !== SCHEMA_VERSION) return null
  const datasetPath = String(value.datasetPath ?? '').trim()
  if (!datasetPath) return null
  const annotationSource = value.annotationSource === 'source_dataset'
    ? 'source_dataset'
    : 'app_output'
  const splitPolicy = value.splitPolicy === 'respect_existing'
    ? 'respect_existing'
    : 'generated_deterministic'
  return {
    schemaVersion: SCHEMA_VERSION,
    datasetPath,
    handoffId: typeof value.handoffId === 'string' && value.handoffId.trim()
      ? value.handoffId.trim()
      : null,
    selectedBackendId: String(value.selectedBackendId ?? '').trim(),
    selectedCategoryId: String(value.selectedCategoryId ?? '').trim(),
    selectedFamilyId: typeof value.selectedFamilyId === 'string' && value.selectedFamilyId.trim()
      ? value.selectedFamilyId.trim()
      : null,
    annotationSource,
    selectedCandidateIds: cleanStringArray(value.selectedCandidateIds),
    parameters: cleanParameters(value.parameters),
    splitPolicy,
    baseCheckpointId: typeof value.baseCheckpointId === 'string' && value.baseCheckpointId.trim()
      ? value.baseCheckpointId.trim()
      : null,
    savedAt: typeof value.savedAt === 'string' ? value.savedAt : new Date().toISOString(),
  }
}

function matchingDraft(datasetPath, handoffId = null, storage) {
  const target = storageOrNull(storage)
  if (!target) return null
  try {
    const raw = target.getItem(STORAGE_KEY)
    if (!raw) return null
    const draft = normaliseDraft(JSON.parse(raw))
    if (!draft) {
      target.removeItem(STORAGE_KEY)
      return null
    }
    if (
      comparableTrainerDatasetPath(draft.datasetPath)
      !== comparableTrainerDatasetPath(datasetPath)
    ) return null
    const expectedHandoff = typeof handoffId === 'string' && handoffId.trim()
      ? handoffId.trim()
      : null
    if (draft.handoffId !== expectedHandoff) return null
    return draft
  } catch {
    return null
  }
}

/**
 * Inspect a compatible draft without applying it. Trainer uses this to offer a
 * restore action while keeping the normal configuration wizard as the default.
 */
export function peekTrainerDraft(datasetPath, handoffId = null, storage) {
  return matchingDraft(datasetPath, handoffId, storage)
}

/**
 * Load a compatible draft only after the user explicitly requested restoration.
 * This prevents a stale browser draft from silently becoming the visible Trainer
 * configuration on every entry/reload.
 */
export function loadTrainerDraft(datasetPath, handoffId = null, storage) {
  const target = storageOrNull(storage)
  if (!target) return null
  try {
    if (target.getItem(RESTORE_REQUEST_KEY) !== '1') return null
  } catch {
    return null
  }
  return matchingDraft(datasetPath, handoffId, target)
}

export function requestTrainerDraftRestore(storage) {
  const target = storageOrNull(storage)
  if (!target) return false
  try {
    target.setItem(RESTORE_REQUEST_KEY, '1')
    return true
  } catch {
    return false
  }
}

export function clearTrainerDraftRestoreRequest(storage) {
  const target = storageOrNull(storage)
  if (!target) return
  try {
    target.removeItem(RESTORE_REQUEST_KEY)
  } catch {
    // Browser storage is best effort only.
  }
}

export function saveTrainerDraft(value, storage) {
  const target = storageOrNull(storage)
  if (!target) return false
  try {
    const normalized = normaliseDraft({
      ...value,
      schemaVersion: SCHEMA_VERSION,
      savedAt: new Date().toISOString(),
    })
    if (!normalized) return false
    target.setItem(STORAGE_KEY, JSON.stringify(normalized))
    return true
  } catch {
    return false
  }
}

export function clearTrainerDraft(storage) {
  const target = storageOrNull(storage)
  if (!target) return
  try {
    target.removeItem(STORAGE_KEY)
    target.removeItem(RESTORE_REQUEST_KEY)
  } catch {
    // Browser storage is best effort only.
  }
}

export {
  STORAGE_KEY as TRAINER_DRAFT_STORAGE_KEY,
  RESTORE_REQUEST_KEY as TRAINER_DRAFT_RESTORE_REQUEST_KEY,
}
