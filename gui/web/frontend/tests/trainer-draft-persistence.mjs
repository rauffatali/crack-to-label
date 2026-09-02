import assert from 'node:assert/strict'

import {
  TRAINER_DRAFT_STORAGE_KEY,
  currentHumanLoopHandoffId,
  loadTrainerDraft,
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
  const restored = loadTrainerDraft('c:\\users\\nassim\\dataset\\', null, storage)
  assert.ok(restored)
  assert.equal(restored.selectedFamilyId, 'yolo11-segmentation')
  assert.deepEqual(restored.selectedCandidateIds, ['image-a', 'image-b'])
  assert.equal(restored.parameters.image_size, 1024)
  assert.equal(restored.splitPolicy, 'generated_deterministic')
}

{
  const storage = new MemoryStorage()
  saveTrainerDraft(draft, storage)
  assert.equal(loadTrainerDraft('D:\\different-dataset', null, storage), null)
}

{
  const storage = new MemoryStorage()
  saveTrainerDraft({ ...draft, handoffId: 'handoff-old' }, storage)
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
  assert.equal(loadTrainerDraft(draft.datasetPath, null, storage), null)
}

console.log('Trainer draft persistence behavior: PASS')
