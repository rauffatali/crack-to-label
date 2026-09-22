import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'
import type { Page } from '@playwright/test'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

const defaultSettings = {
  mask: {
    polygon_detail: 3,
    polygon_min_area: 50,
    use_connected_components: false,
    connectivity: 8,
    min_area_px: 100,
    gap_closing: 2,
  },
  ai: {
    min_area: 500,
    confidence: 0.25,
    iou_threshold: 0.45,
  },
} as const

const emptyAnnotations = {
  boxes: [] as [number, number, number, number][],
  box_labels: [] as string[],
  polygons: [] as [number, number][][],
  polygon_labels: [] as string[],
}

const stats = {
  total_images: 1,
  annotated_images: 0,
  formats: [] as string[],
}

export const trainerCapabilities = {
  schema_version: 2,
  trainer_status: 'planning_available',
  model_families: [
    {
      capability_schema_version: 1,
      family_id: 'yolo26-detection',
      display_name: 'YOLO26 Detection',
      framework_id: 'ultralytics',
      inference_supported: true,
      training_status: 'unsupported',
      training_adapter_id: null,
      supported_inference_tasks: ['object_detection'],
      supported_training_tasks: [],
      required_annotation_representations: [],
      supported_base_checkpoint_kinds: ['pytorch_checkpoint'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
      unavailable_reason_code: 'no_training_adapter',
      unavailable_reason: 'No operational training adapter is registered for this family.',
    },
    {
      capability_schema_version: 1,
        family_id: 'yolo11-detection',
      display_name: 'YOLO11 Detection',
      framework_id: 'ultralytics',
      inference_supported: true,
        training_status: 'planning_available',
        training_adapter_id: 'ultralytics-yolo-detection',
      supported_inference_tasks: ['object_detection'],
      supported_training_tasks: ['object_detection'],
      required_annotation_representations: ['boxes'],
      supported_base_checkpoint_kinds: ['pytorch_checkpoint'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
        unavailable_reason_code: 'no_training_executor',
        unavailable_reason: 'Planning adapter is available; training execution is unavailable because no executor is registered.',
    },
    {
      capability_schema_version: 1,
      family_id: 'yolov8-detection',
      display_name: 'YOLOv8 Detection',
      framework_id: 'ultralytics',
      inference_supported: true,
      training_status: 'unsupported',
      training_adapter_id: null,
      supported_inference_tasks: ['object_detection'],
      supported_training_tasks: [],
      required_annotation_representations: [],
      supported_base_checkpoint_kinds: ['pytorch_checkpoint'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
      unavailable_reason_code: 'no_training_adapter',
      unavailable_reason: 'No operational training adapter is registered for this family.',
    },
    {
      capability_schema_version: 1,
      family_id: 'yolo11-segmentation',
      display_name: 'YOLO11 Segmentation',
      framework_id: 'ultralytics',
      inference_supported: true,
      training_status: 'unsupported',
      training_adapter_id: null,
      supported_inference_tasks: ['instance_segmentation'],
      supported_training_tasks: [],
      required_annotation_representations: [],
      supported_base_checkpoint_kinds: ['pytorch_checkpoint'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
      unavailable_reason_code: 'no_training_adapter',
      unavailable_reason: 'No operational training adapter is registered for this family.',
    },
    {
      capability_schema_version: 1,
      family_id: 'mask2former',
      display_name: 'Mask2Former',
      framework_id: 'huggingface-transformers',
      inference_supported: true,
      training_status: 'unsupported',
      training_adapter_id: null,
      supported_inference_tasks: ['semantic_segmentation', 'instance_segmentation'],
      supported_training_tasks: [],
      required_annotation_representations: [],
      supported_base_checkpoint_kinds: ['hugging_face_repository'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
      unavailable_reason_code: 'no_training_adapter',
      unavailable_reason: 'No operational training adapter is registered for this family.',
    },
    {
      capability_schema_version: 1,
      family_id: 'sam',
      display_name: 'Segment Anything',
      framework_id: 'meta',
      inference_supported: true,
      training_status: 'unsupported',
      training_adapter_id: null,
      supported_inference_tasks: ['instance_segmentation'],
      supported_training_tasks: [],
      required_annotation_representations: [],
      supported_base_checkpoint_kinds: ['pytorch_state_dict'],
      local_training_supported: false,
      remote_training_supported: false,
      experimental: false,
      unavailable_reason_code: 'no_training_adapter',
      unavailable_reason: 'No operational training adapter is registered for this family.',
    },
  ],
    registered_training_adapters: ['ultralytics-yolo-detection'],
  registered_executors: ['local'],
  dry_run_available: true,
  can_start_training: false,
  unavailable_reasons: [
      'Planning is available, but no training executor is registered.',
  ],
} as const

export const trainerReadiness = {
  schema_version: 2,
  dataset_loaded: false,
  annotation_source: 'app_output',
  class_map_digest: null,
  total_images: 0,
  candidate_images: 0,
  annotated_images: 0,
  approved_images: 0,
  approvable_images: 0,
  revokable_images: 0,
  eligible_images: 0,
  warning_images: 0,
  stale_approval_images: 0,
  confirmed_empty_images: 0,
  ineligible_images: 0,
  representation_counts: { boxes: 0, polygons: 0, masks: 0, confirmed_empty: 0 },
  ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
  page: 1,
  page_size: 25,
  total_pages: 0,
  items: [],
} as const

function readTinyPng(): Buffer {
  return fs.readFileSync(path.join(__dirname, 'fixtures', 'tiny.png'))
}

/**
 * Intercept `/api/*` so the Vite dev server never forwards to a real backend.
 * Keeps CI deterministic while still exercising the full SPA + canvas image load.
 */
export async function installMockBackend(
  page: Page,
  statsOverride: Record<string, unknown> = {},
): Promise<void> {
  const tinyPng = readTinyPng()
  const validateJobId = 'e2e-validate-job'
  const exportJobId = 'e2e-export-job'
  let responseStats: Record<string, unknown> = { ...stats, ...statsOverride }
  let snapshotRecord: Record<string, unknown> | null = null
  let snapshotPolls = 0
  let runRecord: Record<string, unknown> | null = null
  let runPolls = 0

  await page.route(
    (url) => url.pathname.startsWith('/api/'),
    async (route) => {
      const req = route.request()
      const method = req.method()
      const url = new URL(req.url())
      const p = url.pathname

      const json = (body: unknown, status = 200) =>
        route.fulfill({
          status,
          contentType: 'application/json',
          body: JSON.stringify(body),
        })

      const bytes = (buf: Buffer, contentType: string, status = 200) =>
        route.fulfill({ status, contentType, body: buf })

      try {
        if (p === '/api/health' && method === 'GET') {
          return json({ status: 'ok', version: 'e2e-mock' })
        }

        if (p === '/api/settings' && method === 'GET') {
          return json(defaultSettings)
        }

        if (p === '/api/settings' && method === 'PUT') {
          const raw = req.postDataJSON() as typeof defaultSettings
          return json(raw ?? defaultSettings)
        }

        if (p === '/api/trainer/capabilities' && method === 'GET') {
          return json(trainerCapabilities)
        }

        if (
          p === '/api/trainer/adapters/ultralytics-yolo-detection/parameters'
          && method === 'GET'
        ) {
          return json({
            schema_version: 1,
            adapter_id: 'ultralytics-yolo-detection',
            additional_properties: false,
            fields: {
              base_model_family: { type: 'enum', allowed_values: ['YOLO11'], default: 'YOLO11' },
              model_size: { type: 'enum', allowed_values: ['nano', 'small', 'medium'], default: 'nano' },
              image_size: { type: 'integer', minimum: 320, maximum: 1536, multiple_of: 32, default: 640 },
              epochs: { type: 'integer', minimum: 1, maximum: 500, default: 100 },
              validation_percent: { type: 'integer', minimum: 5, maximum: 50, default: 20 },
              seed: { type: 'integer', minimum: 0, maximum: 2147483647, default: 42 },
              pretrained: { type: 'boolean', default: true },
              batch_size: { type: 'integer', minimum: 1, maximum: 64, default: 4, advanced: true },
              workers: { type: 'integer', minimum: 0, maximum: 8, default: 0, advanced: true },
              device: { type: 'enum', allowed_values: ['cpu', 'cuda:0'], default: 'cpu' },
              amp: { type: 'boolean', default: false, advanced: true },
              patience: { type: 'integer', minimum: 0, maximum: 100, default: 50, advanced: true },
            },
          })
        }

        if (p === '/api/trainer/base-checkpoints' && method === 'GET') {
          return json({
            schema_version: 1,
            family_id: 'yolo11-detection',
            download_available: true,
            acquisitions: [{
              schema_version: 1,
              acquisition_id: null,
              family_id: 'yolo11-detection',
              model_size: 'nano',
              registry_id: 'builtin:yolo11-detection:nano',
              display_name: 'YOLO11 Nano',
              status: 'available',
              progress: 1,
              downloaded_bytes: 5_500_000,
              total_bytes: 5_500_000,
              cancellable: false,
              retryable: false,
              error_code: null,
              safe_error_message: null,
              checkpoint: null,
            }, {
              schema_version: 1,
              acquisition_id: null,
              family_id: 'yolo11-detection',
              model_size: 'small',
              registry_id: 'builtin:yolo11-detection:small',
              display_name: 'YOLO11 Small',
              status: 'missing',
              progress: 0,
              downloaded_bytes: 0,
              total_bytes: null,
              cancellable: false,
              retryable: false,
              error_code: null,
              safe_error_message: null,
              checkpoint: null,
            }],
            checkpoints: [{
              schema_version: 1,
              registry_id: 'builtin:yolo11-detection:nano',
              display_name: 'YOLO11 Nano — local',
              checkpoint_kind: 'pytorch_checkpoint',
              framework: 'ultralytics',
              task: 'object_detection',
              family_id: 'yolo11-detection',
              model_size: 'nano',
              file_size_bytes: 5_500_000,
              sha256: 'a'.repeat(64),
              trust_category: 'USER_PROVIDED_AND_LOCALLY_HASHED',
              availability_status: 'available',
              compatibility_status: 'compatible',
              checksum_status: 'local_hash_calculated',
              from_scratch: false,
              blocking_reasons: [],
            }],
          })
        }

        if (p === '/api/trainer/draft/validate' && method === 'POST') {
          const request = req.postDataJSON() as {
            family_id: string
            annotation_source: 'app_output' | 'source_dataset'
            selected_candidate_ids: string[]
            parameters: Record<string, unknown>
          }
          return json({
            schema_version: 1,
            family_id: request.family_id,
            adapter_id: 'ultralytics-yolo-detection',
            annotation_source: request.annotation_source,
            selection_digest_inputs: {
              class_map_digest: 'mock-digest',
              readiness_schema_version: 2,
              readiness_ordering_version: 1,
            },
            selected_candidates: request.selected_candidate_ids.length,
            compatible_candidates: request.selected_candidate_ids.length,
            directly_compatible_candidates: request.selected_candidate_ids.length,
            warning_candidates: 0,
            incompatible_candidates: 0,
            confirmed_empty_images: 0,
            class_map: [{ class_id: 0, name: 'crack' }],
            class_map_errors: [],
            representation_image_counts: {
              explicit_boxes: request.selected_candidate_ids.length,
              derived_from_polygons: 0,
              derived_from_instance_masks: 0,
              confirmed_empty: 0,
              incompatible: 0,
            },
            instance_counts: {
              explicit_boxes: request.selected_candidate_ids.length,
              derived_boxes: 0,
              total_proposed_boxes: request.selected_candidate_ids.length,
            },
            result_page: 1,
            result_page_size: 500,
            result_total_pages: request.selected_candidate_ids.length ? 1 : 0,
            items: request.selected_candidate_ids.map((stableId, index) => ({
              stable_id: stableId,
              image_id: index,
              rel_path: `images/${index}.png`,
              status: 'compatible',
              provenance: 'EXPLICIT_BOX',
              proposed_box_count: 1,
              explicit_box_count: 1,
              derived_box_count: 0,
              reason_codes: ['EXPLICIT_BOXES_VALID'],
              reasons: ['Valid class-resolved explicit boxes are directly compatible.'],
            })),
            draft_state: request.selected_candidate_ids.length ? 'valid' : 'needs_candidates',
            draft_digest: `sha256:${'d'.repeat(64)}`,
            parameters: request.parameters,
            base_checkpoint_local: false,
            warnings: ['A local YOLO11 base checkpoint will be required before snapshot execution.'],
            errors: [],
            can_start_training: false,
            execution_available: false,
            status_message: 'Draft is ready for split and snapshot planning.',
            execution_message: 'Training execution is not available yet.',
          })
        }

        if (
          (p === '/api/trainer/split/plan'
            || p === '/api/trainer/snapshot-specification/validate')
          && method === 'POST'
        ) {
          const request = req.postDataJSON() as {
            selected_candidate_ids: string[]
            parameters: Record<string, unknown>
            split_policy: 'respect_existing' | 'generated_deterministic'
            base_checkpoint_registry_id: string | null
          }
          const count = request.selected_candidate_ids.length
          const validation = Math.max(1, Math.round(count * Number(
            request.parameters.validation_percent ?? 20,
          ) / 100))
          const train = Math.max(1, count - validation)
          const specificationDigest = `sha256:${'e'.repeat(64)}`
          const checkpointMissing = request.parameters.pretrained !== false
            && !request.base_checkpoint_registry_id
          const state = checkpointMissing ? 'needs_review' : 'valid'
          return json({
            schema_version: 1,
            specification_state: state,
            ready_for_materialization: state === 'valid',
            status_message: state === 'valid'
              ? 'Ready for immutable snapshot materialization.'
              : 'Snapshot specification needs review.',
            recommended_policy: 'generated_deterministic',
            available_policies: ['respect_existing', 'generated_deterministic'],
            existing_split_counts: { unsplit: count },
            split_summary: {
              policy: request.split_policy,
              seed: Number(request.parameters.seed ?? 42),
              validation_percent: Number(request.parameters.validation_percent ?? 20),
              training_images: train,
              validation_images: validation,
              excluded_images: 0,
              confirmed_empty_train: 1,
              confirmed_empty_validation: 1,
            },
            class_coverage: [{
              training_index: 0,
              name: 'crack',
              train_images: train,
              validation_images: validation,
              train_instances: train * 2,
              validation_instances: validation * 2,
            }],
            warnings: [{
              code: 'RARE_CLASS',
              message: 'A rare class needs review.',
            }],
            blocking_reasons: checkpointMissing ? [{
              code: 'BASE_CHECKPOINT_REQUIRED',
              message: 'Base checkpoint required.',
            }] : [],
            membership_page: 1,
            membership_page_size: 100,
            membership_total: count,
            membership_total_pages: count ? 1 : 0,
            membership: [],
            specification: {
              schema_version: 1,
              specification_id: `snapshot-spec-${'e'.repeat(24)}`,
              draft_digest: `sha256:${'d'.repeat(64)}`,
              dataset_id: `sha256:${'f'.repeat(64)}`,
              model_family_id: 'yolo11-detection',
              training_adapter_id: 'ultralytics-yolo-detection',
              annotation_source: 'app_output',
              selected_candidate_ids: request.selected_candidate_ids,
              included_candidate_ids: request.selected_candidate_ids,
              excluded_candidates: [],
              split_policy: {
                policy: request.split_policy,
                version: 1,
                seed: Number(request.parameters.seed ?? 42),
                validation_percent: Number(request.parameters.validation_percent ?? 20),
                mixed_unsplit_behavior: 'block_preserve_existing',
                test_behavior: 'exclude',
              },
              train_candidate_ids: request.selected_candidate_ids.slice(0, train),
              validation_candidate_ids: request.selected_candidate_ids.slice(train),
              class_map: [{
                training_index: 0,
                application_class_id: 0,
                name: 'crack',
                normalized_name: 'crack',
                source_label_identity: 'application_class:0',
              }],
              parameters: request.parameters,
              representation_summary: {
                selected_count: count,
                included_count: count,
                excluded_count: 0,
              },
              conversion_policy: { version: 1 },
              base_checkpoint_reference: checkpointMissing ? {
                schema_version: 1,
                registry_id: null,
                display_name: 'YOLO11 Nano — local',
                checkpoint_kind: 'pytorch_checkpoint',
                framework: 'ultralytics',
                task: 'object_detection',
                family_id: 'yolo11-detection',
                model_size: 'nano',
                file_size_bytes: 0,
                sha256: null,
                trust_category: 'USER_PROVIDED_AND_LOCALLY_HASHED',
                availability_status: 'missing',
                compatibility_status: 'unknown',
                checksum_status: 'not_checked',
                from_scratch: false,
                blocking_reasons: ['BASE_CHECKPOINT_REQUIRED'],
              } : {
                schema_version: 1,
                registry_id: request.base_checkpoint_registry_id,
                display_name: 'YOLO11 Nano — local',
                checkpoint_kind: 'pytorch_checkpoint',
                framework: 'ultralytics',
                task: 'object_detection',
                family_id: 'yolo11-detection',
                model_size: 'nano',
                file_size_bytes: 5_500_000,
                sha256: 'a'.repeat(64),
                trust_category: 'USER_PROVIDED_AND_LOCALLY_HASHED',
                availability_status: 'available',
                compatibility_status: 'compatible',
                checksum_status: 'local_hash_calculated',
                from_scratch: false,
                blocking_reasons: [],
              },
              estimated_storage: {
                estimate_version: 1,
                precision: 'conservative_estimate',
                selected_image_bytes: 8_000_000,
                expected_copied_image_bytes: 8_000_000,
                source_annotation_bytes: 20_000,
                canonical_annotation_bytes: 25_000,
                manifest_metadata_bytes: 65_536,
                temporary_staging_bytes: 8_200_000,
                framework_export_allowance_bytes: 65_536,
                safety_margin_bytes: 67_108_864,
                recommended_free_bytes: 84_000_000,
                available_free_bytes: 240_000_000_000,
                volume_inspectable: true,
                root_expected_writable: true,
                sufficient: true,
              },
              snapshot_root: {
                policy_id: 'app_managed_training_data_v1',
                relative_future_directory: 'spec-mock',
                contained: true,
                directory_created: false,
              },
              integrity: {
                canonical_serialization: 'utf8-json-sort-keys-compact-v1',
                candidate_integrity: [],
                class_map_digest: `sha256:${'1'.repeat(64)}`,
                parameter_digest: `sha256:${'2'.repeat(64)}`,
                split_manifest_digest: `sha256:${'3'.repeat(64)}`,
                base_checkpoint_checksum: 'a'.repeat(64),
                specification_digest: specificationDigest,
              },
              state,
              warnings: [],
              blocking_reasons: [],
              created_at: '2026-07-26T00:00:00Z',
            },
            planning_metrics_ms: {
              split_planning: 0.2,
              class_summary: 0.1,
              hash_resolution: 0.4,
              checkpoint_checksum_validation: 0.1,
              storage_estimate: 0.1,
              complete_specification_validation: 1.2,
            },
            can_start_training: false,
            snapshot_created: false,
            run_created: false,
            process_started: false,
          })
        }

        if (p === '/api/trainer/snapshots/materialize' && method === 'POST') {
          const request = req.postDataJSON() as {
            specification_id: string
            specification_digest: string
            selected_candidate_ids: string[]
          }
          snapshotPolls = 0
          snapshotRecord = {
            snapshot_id: `snapshot-${'e'.repeat(24)}`,
            specification_id: request.specification_id,
            specification_digest: request.specification_digest,
            dataset_id: `sha256:${'f'.repeat(64)}`,
            model_family_id: 'yolo11-detection',
            training_adapter_id: 'ultralytics-yolo-detection',
            annotation_source: 'app_output',
            state: 'QUEUED',
            current_stage: 'queued',
            candidate_count: request.selected_candidate_ids.length,
            train_count: 8,
            validation_count: 2,
            confirmed_empty_count: 0,
            estimated_bytes: 8_000_000,
            materialized_bytes: 0,
            total_files: 26,
            completed_files: 0,
            total_bytes: 8_000_000,
            completed_bytes: 0,
            current_split: null,
            current_candidate_display_name: null,
            created_at: '2026-07-26T00:00:00Z',
            started_at: '2026-07-26T00:00:00Z',
            updated_at: '2026-07-26T00:00:00Z',
            completed_at: null,
            elapsed_seconds: 0,
            estimated_remaining_seconds: 3,
            failure_code: null,
            failure_message: null,
            manifest_relative_path: null,
            integrity_status: 'pending',
            content_digest: null,
            cancellable: true,
            attempt_id: 'mock-attempt',
            residual_staging: false,
            performance_metrics_ms: {},
            can_start_training: false,
            run_created: false,
            process_started: false,
          }
          return json(snapshotRecord, 202)
        }

        if (p === '/api/trainer/snapshots' && method === 'GET') {
          return json({
            schema_version: 1,
            snapshots: snapshotRecord ? [snapshotRecord] : [],
            can_start_training: false,
          })
        }

        const snapshotMatch = p.match(/^\/api\/trainer\/snapshots\/([^/]+)$/)
        if (snapshotMatch && method === 'GET') {
          if (!snapshotRecord) return json({ detail: 'Snapshot not found.' }, 404)
          snapshotPolls += 1
          snapshotRecord = snapshotPolls < 2
            ? {
                ...snapshotRecord,
                state: 'COPYING_IMAGES',
                current_stage: 'copying_images',
                completed_files: 8,
                completed_bytes: 4_000_000,
                current_split: 'train',
                current_candidate_display_name: 'candidate-4.png',
                elapsed_seconds: 1,
                estimated_remaining_seconds: 1,
              }
            : {
                ...snapshotRecord,
                state: 'READY',
                current_stage: 'ready',
                completed_files: 26,
                completed_bytes: 8_000_000,
                materialized_bytes: 8_120_000,
                current_split: null,
                current_candidate_display_name: null,
                completed_at: '2026-07-26T00:00:02Z',
                elapsed_seconds: 2,
                estimated_remaining_seconds: 0,
                manifest_relative_path: 'manifest.json',
                integrity_status: 'verified',
                content_digest: `sha256:${'9'.repeat(64)}`,
                cancellable: false,
              }
          return json(snapshotRecord)
        }

        const snapshotActionMatch = p.match(
          /^\/api\/trainer\/snapshots\/([^/]+)\/(cancel|retry|verify)$/,
        )
        if (snapshotActionMatch) {
          if (!snapshotRecord) return json({ detail: 'Snapshot not found.' }, 404)
          const action = snapshotActionMatch[2]
          if (action === 'verify' && method === 'GET') {
            return json({
              snapshot_id: snapshotRecord.snapshot_id,
              verified: true,
              integrity_status: 'verified',
              content_digest: snapshotRecord.content_digest,
              file_count: 26,
              total_bytes: 8_120_000,
              error: null,
              can_start_training: false,
            })
          }
          if (action === 'cancel' && method === 'POST') {
            snapshotRecord = {
              ...snapshotRecord,
              state: 'CANCELLED',
              current_stage: 'cancelled',
              cancellable: false,
              failure_code: 'CANCELLED_BY_USER',
              failure_message: 'Snapshot creation was cancelled safely.',
            }
            return json(snapshotRecord)
          }
          if (action === 'retry' && method === 'POST') {
            snapshotPolls = 0
            snapshotRecord = {
              ...snapshotRecord,
              state: 'QUEUED',
              current_stage: 'queued',
              cancellable: true,
              failure_code: null,
              failure_message: null,
            }
            return json(snapshotRecord, 202)
          }
        }

        if (p === '/api/trainer/local-preflight' && method === 'GET') {
          return json({
            schema_version: 1,
            state: 'SUPPORTED_WITH_WARNINGS',
            reason_codes: ['INFERENCE_UNLOAD_REQUIRED_FOR_REAL_TRAINING'],
            warnings: [{
              code: 'INFERENCE_UNLOAD_REQUIRED_FOR_REAL_TRAINING',
              message: 'Real local training would require unloading the active SAM 3 model. No model will be unloaded during this dry run.',
            }],
            python: { executable_identity: 'python.exe', version: '3.12.0' },
            platform: 'Windows',
            application_worker_module_available: true,
            process_launch_supported: true,
            run_root_writable: true,
            snapshot_root_readable: true,
            free_disk_bytes: 240_000_000_000,
            total_memory_bytes: 32_000_000_000,
            available_memory_bytes: 16_000_000_000,
            cpu_count: 16,
            cuda: { availability: 'UNKNOWN', initialized: false },
            gpu: { identity: null, total_vram_bytes: null, free_vram_bytes: null },
            active_inference: { active_model: 'SAM 3', active_requests: 0 },
            framework_metadata: { torch_version: '2.7', ultralytics_version: null, metadata_only: true },
            training_environment_identity: {
              worker_protocol_version: '1',
              local_executor_version: '1.0',
            },
            duration_ms: 2.3,
            dry_run_supported: true,
            training_supported: false,
            can_start_training: false,
          })
        }

        if (p === '/api/trainer/local-training-preflight' && method === 'POST') {
          const request = req.postDataJSON() as {
            parameters: Record<string, unknown>
          }
          return json({
            schema_version: 1,
            state: 'REQUIRES_INFERENCE_UNLOAD',
            reason_codes: [],
            warnings: [{
              code: 'INFERENCE_UNLOAD_CONFIRMATION_REQUIRED',
              message: 'The active SAM 3 inference model must be explicitly unloaded before GPU training.',
            }],
            python: { executable_identity: 'python.exe', version: '3.12.0' },
            platform: 'Windows',
            application_worker_module_available: true,
            process_launch_supported: true,
            run_root_writable: true,
            snapshot_root_readable: true,
            free_disk_bytes: 240_000_000_000,
            estimated_required_disk_bytes: 384_000_000,
            total_memory_bytes: 32_000_000_000,
            available_memory_bytes: 16_000_000_000,
            cpu_count: 16,
            cuda: { availability: 'AVAILABLE', initialized: false, device_count: 1 },
            gpu: { index: 0, name: 'Mock GPU', total_vram_bytes: 8_000_000_000, free_vram_bytes: 7_000_000_000 },
            active_inference: { active_model: 'SAM 3', active_requests: 0 },
            framework_metadata: { torch_version: '2.8.0+cu126', ultralytics_version: '8.4.2', metadata_only: true },
            checkpoint: { registry_id: 'builtin:yolo11-detection:nano', checksum_status: 'verified' },
            offline_required: true,
            network_required: false,
            training_supported: true,
            can_start_training: true,
            inference_unload_required: true,
            requested_device: request.parameters.device,
          })
        }

        if (p === '/api/trainer/runs' && method === 'POST') {
          const request = req.postDataJSON() as {
            snapshot_id: string
            model_family_id: string
            training_adapter_id: string
            execution_mode?: 'structured_dry_run' | 'ultralytics-detection-training-v1'
            parameters?: Record<string, unknown>
          }
          const realTraining = request.execution_mode === 'ultralytics-detection-training-v1'
          runPolls = 0
          runRecord = {
            run_id: `train-run-${'a'.repeat(36)}`,
            display_name: realTraining ? 'YOLO11 Nano local training' : 'Execution dry run mock-run',
            schema_version: 1,
            snapshot_id: request.snapshot_id,
            snapshot_content_digest: `sha256:${'9'.repeat(64)}`,
            snapshot_specification_digest: `sha256:${'e'.repeat(64)}`,
            model_family_id: request.model_family_id,
            training_adapter_id: request.training_adapter_id,
            executor_id: 'local',
            execution_mode: request.execution_mode ?? 'structured_dry_run',
            status: 'CREATED',
            created_at: '2026-07-26T00:00:03Z',
            updated_at: '2026-07-26T00:00:03Z',
            completed_at: null,
            current_attempt_id: null,
            parameter_digest: `sha256:${'2'.repeat(64)}`,
            checkpoint_reference_id: 'builtin:yolo11-detection:nano',
            error_code: null,
            safe_error_message: null,
            current_stage: 'created',
            latest_safe_message: 'Execution record created.',
            attempts: [],
            heartbeat_health: 'not_started',
            cancellable: false,
            retryable: false,
            dry_run: !realTraining,
            model_training_performed: false,
            can_start_training: false,
            current_epoch: null,
            total_epochs: realTraining ? Number(request.parameters?.epochs ?? 1) : null,
            latest_metrics: {},
            best_metric: null,
            checkpoint_state: realTraining ? 'pending' : 'not_applicable',
            parameters: request.parameters ?? {},
            previous_inference: realTraining ? { model: 'SAM 3', size: 'large', weights: 'pretrained' } : null,
            model_registered: false,
            model_activated: false,
            training_lease: realTraining ? { device: 'cuda:0', release_state: 'acquired' } : null,
          }
          return json(runRecord, 201)
        }

        if (p === '/api/trainer/runs' && method === 'GET') {
          if (runRecord?.status === 'RUNNING') {
            runPolls += 1
            if (runPolls >= 4) {
              runRecord = {
                ...runRecord,
                status: 'COMPLETED',
                current_stage: 'completed',
                latest_safe_message: runRecord.dry_run
                  ? 'Execution infrastructure validated. No model training was performed.'
                  : 'Training completed with verified checkpoints and metrics. No model was registered or activated.',
                heartbeat_health: 'healthy',
                completed_at: '2026-07-26T00:00:05Z',
                cancellable: false,
                retryable: false,
                model_training_performed: !runRecord.dry_run,
                current_epoch: runRecord.dry_run ? null : 1,
                latest_metrics: runRecord.dry_run ? {} : {
                  precision: 0.81, recall: 0.74, map50: 0.79, map50_95: 0.52,
                },
                best_metric: runRecord.dry_run ? null : 0.52,
                checkpoint_state: runRecord.dry_run ? 'not_applicable' : 'verified',
                training_lease: runRecord.dry_run ? null : { device: 'cuda:0', release_state: 'completed' },
                attempts: runRecord.attempts.map((attempt, index) => (
                  index === runRecord!.attempts.length - 1
                    ? {
                        ...attempt,
                        status: 'COMPLETED',
                        completed_at: '2026-07-26T00:00:05Z',
                        exit_code: 0,
                        artifact_manifest_digest: `sha256:${'8'.repeat(64)}`,
                      }
                    : attempt
                )),
              }
            }
          }
          return json({
            schema_version: 1,
            runs: runRecord ? [runRecord] : [],
            can_start_training: false,
          })
        }

        const runMatch = p.match(/^\/api\/trainer\/runs\/([^/]+)$/)
        if (runMatch && method === 'GET') {
          if (!runRecord) return json({ detail: 'Run not found.' }, 404)
          runPolls += 1
          runRecord = runPolls < 4
            ? {
                ...runRecord,
                status: 'RUNNING',
                current_stage: runRecord.dry_run ? 'validating_annotations' : 'training',
                latest_safe_message: runRecord.dry_run ? 'Validating canonical annotations.' : 'Epoch 1 completed.',
                heartbeat_health: 'healthy',
                current_epoch: runRecord.dry_run ? null : 1,
                latest_metrics: runRecord.dry_run ? {} : {
                  precision: 0.81, recall: 0.74, map50: 0.79, map50_95: 0.52,
                },
              }
            : {
                ...runRecord,
                status: 'COMPLETED',
                current_stage: 'completed',
                latest_safe_message: runRecord.dry_run
                  ? 'Execution infrastructure validated. No model training was performed.'
                  : 'Training completed with verified checkpoints and metrics. No model was registered or activated.',
                heartbeat_health: 'healthy',
                completed_at: '2026-07-26T00:00:05Z',
                cancellable: false,
                retryable: false,
                model_training_performed: !runRecord.dry_run,
                current_epoch: runRecord.dry_run ? null : 1,
                best_metric: runRecord.dry_run ? null : 0.52,
                checkpoint_state: runRecord.dry_run ? 'not_applicable' : 'verified',
                training_lease: runRecord.dry_run ? null : { device: 'cuda:0', release_state: 'completed' },
              }
          return json(runRecord)
        }

        const runActionMatch = p.match(
          /^\/api\/trainer\/runs\/([^/]+)\/(start-dry-run|start-local-training|cancel|retry|reconcile)$/,
        )
        if (runActionMatch && method === 'POST') {
          if (!runRecord) return json({ detail: 'Run not found.' }, 404)
          const action = runActionMatch[2]
          if (action === 'cancel') {
            runRecord = {
              ...runRecord,
              status: 'CANCELLED',
              current_stage: 'cancelled',
              latest_safe_message: 'Execution dry run was cancelled.',
              attempts: runRecord.attempts.map((attempt, index) => (
                index === runRecord!.attempts.length - 1
                  ? { ...attempt, status: 'CANCELLED', completed_at: '2026-07-26T00:00:04Z' }
                  : attempt
              )),
              cancellable: false,
              retryable: true,
            }
          } else {
            runPolls = 0
            const nextAttempt = {
              attempt_id: `attempt-${action === 'retry' ? 'b' : 'a'}`,
              status: 'RUNNING',
              created_at: '2026-07-26T00:00:03Z',
              started_at: '2026-07-26T00:00:03Z',
              heartbeat_at: '2026-07-26T00:00:03Z',
              completed_at: null,
              exit_code: null,
              failure_code: null,
              safe_failure_message: null,
              execution_bundle_digest: `sha256:${'7'.repeat(64)}`,
              artifact_manifest_digest: null,
            }
            runRecord = {
              ...runRecord,
              status: 'RUNNING',
              current_stage: 'worker_started',
              latest_safe_message: runRecord.dry_run ? 'Dry-run worker started.' : 'Real local training worker started.',
              heartbeat_health: 'healthy',
              current_attempt_id: nextAttempt.attempt_id,
              attempts: action === 'retry'
                ? [...runRecord.attempts, nextAttempt]
                : [nextAttempt],
              cancellable: true,
              retryable: false,
            }
          }
          return json(runRecord, action === 'cancel' ? 200 : 202)
        }

        const runLogsMatch = p.match(/^\/api\/trainer\/runs\/([^/]+)\/logs$/)
        if (runLogsMatch && method === 'GET') {
          return json({
            run_id: runRecord?.run_id,
            stream: 'stderr',
            tail: 'bounded safe log tail',
            truncated: false,
          })
        }

        const runEventsMatch = p.match(/^\/api\/trainer\/runs\/([^/]+)\/events$/)
        if (runEventsMatch && method === 'GET') {
          return json({
            schema_version: 1,
            run_id: runRecord?.run_id,
            events: [],
            next_cursor: 0,
          })
        }

        if (p === '/api/trainer/readiness' && method === 'GET') {
          return json({
            ...trainerReadiness,
            annotation_source: url.searchParams.get('annotation_source') ?? 'app_output',
          })
        }

        if (p === '/api/trainer/readiness/selection' && method === 'GET') {
          return json({
            annotation_source: url.searchParams.get('annotation_source') ?? 'app_output',
            mode: url.searchParams.get('mode') ?? 'all',
            requested_count: url.searchParams.get('count')
              ? Number(url.searchParams.get('count'))
              : null,
            available_selectable: 0,
            skipped_ineligible: 0,
            stable_ids: [],
            ordering: { key: 'normalized_relative_path', direction: 'ascending', version: 1 },
            message: null,
          })
        }

        if (p === '/api/ai/config' && method === 'GET') {
          return json({ config: null })
        }

        if (p === '/api/ai/status' && method === 'GET') {
          return json({
            loaded: false,
            loading: false,
            model: null,
            progress: 0,
            message: '',
            prompt_family: 'none',
            supports_prompt: false,
            supports_box_prompt: false,
            supports_text_prompt: false,
            supports_point_prompt: false,
            supports_mask_prompt: false,
            supports_interactive_prompt: false,
          })
        }

        if (p === '/api/export/formats' && method === 'GET') {
          return json({ formats: ['yolo_bbox', 'yolo_seg', 'coco'] })
        }

        if (p === '/api/export/sync' && method === 'POST') {
          return json({ job_id: exportJobId })
        }

        if (p === `/api/export/status/${exportJobId}` && method === 'GET') {
          const totalImages = Number(responseStats.total_images ?? 1)
          responseStats = {
            ...responseStats,
            app_annotated_images: 1,
            has_app_output: true,
            app_progress: {
              processed_images: 1,
              remaining_images: Math.max(0, totalImages - 1),
              progress_percent: totalImages > 0 ? (100 / totalImages) : 0,
              formats: ['YOLO_SEG'],
              bbox_files: 0,
              polygon_files: 1,
              mask_files: 0,
              total_boxes: 0,
              total_polygons: 1,
              formats_breakdown: { YOLO_SEG: { count: 1, polygons: 1 } },
            },
          }
          return json({
            progress: 1,
            message: 'Export complete (mock).',
            done: true,
            error: null,
          })
        }

        if (p === '/api/dataset/info' && method === 'GET') {
          return json({
            path: 'D:\\\\e2e\\\\fixture\\\\dataset',
            name: 'dataset',
            total_images: Number(responseStats.total_images ?? 1),
            labels: ['crack'],
            stats: responseStats,
          })
        }

        if (p === '/api/dataset/validate' && method === 'POST') {
          return json({
            valid: true,
            message: 'Dataset structure is valid (mock).',
            stats: responseStats,
          })
        }

        if (p === '/api/dataset/validate-async' && method === 'POST') {
          return json({ job_id: validateJobId })
        }

        if (p === `/api/dataset/validate-status/${validateJobId}` && method === 'GET') {
          return json({
            progress: 1,
            message: 'Dataset structure is valid (mock).',
            done: true,
            error: null,
            stats: responseStats,
          })
        }

        if (p === '/api/dataset/load' && method === 'POST') {
          return json({
            success: true,
            message: 'Dataset loaded (mock).',
            images: [
              {
                id: 1,
                filename: 'tiny.png',
                rel_path: 'images/tiny.png',
              },
            ],
            labels: ['crack'],
            stats: responseStats,
          })
        }

        const imageDetail = {
          id: 1,
          filename: 'tiny.png',
          rel_path: 'images/tiny.png',
          width: 1,
          height: 1,
          has_mask: false,
        }

        if (p === '/api/images/1' && method === 'GET') {
          return json(imageDetail)
        }

        const annotationsRe = /^\/api\/images\/(\d+)\/annotations$/
        const annMatch = p.match(annotationsRe)
        if (annMatch && method === 'GET') {
          return json(emptyAnnotations)
        }
        if (annMatch && method === 'PUT') {
          return json({ success: true })
        }

        if (p === '/api/images/1/content' && method === 'GET') {
          return bytes(tinyPng, 'image/png')
        }

        // Optional: mask / bounded candidate thumbnail.
        if (
          (p === '/api/images/1/mask' || /^\/api\/images\/\d+\/thumbnail$/.test(p))
          && method === 'GET'
        ) {
          return bytes(tinyPng, 'image/png')
        }

        console.warn(`[e2e mock] unhandled ${method} ${p}`)
        return route.fulfill({ status: 501, body: `E2E mock: unhandled ${method} ${p}` })
      } catch (e) {
        console.error('[e2e mock] error', e)
        return route.fulfill({ status: 500, body: String(e) })
      }
    },
  )
}
