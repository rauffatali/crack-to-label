import assert from 'node:assert/strict'

import {
  TRAINER_DRAFT_RESTORE_REQUEST_KEY,
  TRAINER_DRAFT_STORAGE_KEY,
  clearTrainerDraftRestoreRequest,
  currentHumanLoopHandoffId,
  loadTrainerDraft,
  peekTrainerDraft,
  requestTrainerDraftRestore,
  saveTrainerDraft,
} from '../src/lib/trainerDraftPersistence.mjs'

class MemoryStorage {
  constructor() { this.values = new Map() }
  getItem(key) { return this.values.has(key) ? this.values.get(key) : null }
  setItem(key, value) { this.values.set(key, String(value)) }
  removeItem(key) { this.values.delete(key) }
}

const draft = {
  datasetPath: 'C:\\Users\\Nassim\\dataset',
  handoffId: null,
  selectedBackendId: 'ultralytics',
  selectedCategoryId: 'instance_segmentation',
  selectedFamilyId: 'yolo11-segmentation',
  annotationSource: 'app_output',
  selectedCandidateIds: ['image-a', 'image-b'],
  parameters: { image_size: 1024, epochs: 20, workers: 0 },
  splitPolicy: 'generated_deterministic',
  baseCheckpointId: 'builtin:yolo11-segmentation:nano',
}

{
  const storage = new MemoryStorage()
  assert.equal(saveTrainerDraft(draft, storage), true)

  const available = peekTrainerDraft('c:\\users\\nassim\\dataset\\', null, storage)
  assert.ok(available)
  assert.equal(available.selectedFamilyId, 'yolo11-segmentation')

  // Merely finding a compatible draft must not silently apply it.
  assert.equal(loadTrainerDraft('c:\\users\\nassim\\dataset\\', null, storage), null)

  assert.equal(requestTrainerDraftRestore(storage), true)
  assert.equal(storage.getItem(TRAINER_DRAFT_RESTORE_REQUEST_KEY), '1')
  const restored = loadTrainerDraft('c:\\users\\nassim\\dataset\\', null, storage)
  assert.ok(restored)
  assert.equal(restored.selectedFamilyId, 'yolo11-segmentation')
  assert.deepEqual(restored.selectedCandidateIds, ['image-a', 'image-b'])
  assert.equal(restored.parameters.image_size, 1024)
  assert.equal(restored.splitPolicy, 'generated_deterministic')

  clearTrainerDraftRestoreRequest(storage)
  assert.equal(loadTrainerDraft(draft.datasetPath, null, storage), null)
}

{
  const storage = new MemoryStorage()
  saveTrainerDraft(draft, storage)
  requestTrainerDraftRestore(storage)
  assert.equal(peekTrainerDraft('D:\\different-dataset', null, storage), null)
  assert.equal(loadTrainerDraft('D:\\different-dataset', null, storage), null)
}

{
  const storage = new MemoryStorage()
  saveTrainerDraft({ ...draft, handoffId: 'handoff-old' }, storage)
  requestTrainerDraftRestore(storage)
  assert.equal(peekTrainerDraft(draft.datasetPath, 'handoff-new', storage), null)
  assert.equal(loadTrainerDraft(draft.datasetPath, 'handoff-new', storage), null)
}

{
  const storage = new MemoryStorage()
  storage.setItem('miiragTrainerHandoff', JSON.stringify({
    handoff_id: 'handoff-live',
    purpose: 'human-loop-adaptation',
    status: 'prepared',
  }))
  assert.equal(currentHumanLoopHandoffId(storage), 'handoff-live')
  storage.setItem('miiragTrainerHandoff', JSON.stringify({
    handoff_id: 'handoff-live',
    purpose: 'human-loop-adaptation',
    status: 'cancelled',
  }))
  assert.equal(currentHumanLoopHandoffId(storage), null)
}

{
  const storage = new MemoryStorage()
  storage.setItem(TRAINER_DRAFT_STORAGE_KEY, '{broken json')
  assert.equal(peekTrainerDraft(draft.datasetPath, null, storage), null)
  assert.equal(loadTrainerDraft(draft.datasetPath, null, storage), null)
}

console.log('Trainer draft persistence behavior: PASS')
