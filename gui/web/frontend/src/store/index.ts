import { create } from 'zustand';
import { subscribeWithSelector } from 'zustand/middleware';
import { api, isStaleAIPredictionError } from '../api/client';
import type {
  ImageInfo,
  ImageDetail,
  AnnotationData,
  BoxAnnotation,
  PolygonAnnotation,
  ClientAnnotations,
  HistorySnapshot,
  Tool,
  AIStatus,
  AIConfig,
  Settings,
  DatasetStats,
  AnnotationFilterState,
  ReviewImageSummary,
  Toast,
  ToastSeverity,
  PolygonMergeCandidate,
  AnnotationProvenance,
  AIRuntimeIdentity,
  FeedbackSave,
  DetectCapture,
  FeedbackShape,
} from '../types';
import { persistCurrentImage, persistDatasetLoaded } from '../lib/sessionPersistence';
import { orderSamPreviewPolygons } from '../lib/samPreviewGeometry';

// ─── Helpers ─────────────────────────────────────────────────────────────────

const MAX_HISTORY = 50;
let navigateRequestSeq = 0;
let indexRequest: AbortController | undefined;

function invalidateIndex() {
  indexRequest?.abort();
  indexRequest = undefined;
  return { reviewStatus: 'idle' as const };
}

const comparisonDefaults = { pins: [] as number[], page: 0, scroll: 0, crop: false, others: false, size: 240 };

function uuid(): string {
  return crypto.randomUUID();
}

function normalizeInstanceId(value: unknown): number | undefined {
  const n = Number(value);
  if (!Number.isFinite(n)) return undefined;
  const i = Math.trunc(n);
  return i > 0 ? i : undefined;
}

const DEFAULT_SEVERITY = 'unknown';
const DEFAULT_VISIBILITY = 'unknown';
const DEFAULT_CONFIDENCE = 'unknown';
const DEFAULT_REPAIR_CONDITION = 'unknown';
const DEFAULT_CRACK_TYPE = 'unknown';
const DEFAULT_REVIEW_STATUS: 'reviewed' | 'not_reviewed' = 'not_reviewed';
const DEFAULT_FILTERS: AnnotationFilterState = {
  search: '',
  classLabel: '__all__',
  reviewStatus: 'all',
  severity: 'all',
  confidence: 'all',
};

function normalizeAttrValue(value: unknown, fallback: string): string {
  const text = (value ?? '').toString().trim();
  return text || fallback;
}

function isRepairClass(label: unknown): boolean {
  const text = String(label ?? '').trim();
  return text === 'repair.patch' || text === 'repair.sealed';
}

function isSealRepairClass(label: unknown): boolean {
  return String(label ?? '').trim() === 'repair.sealed';
}

function normalizeReviewStatus(value: unknown): 'reviewed' | 'not_reviewed' {
  return String(value ?? '').trim().toLowerCase() === 'reviewed' ? 'reviewed' : 'not_reviewed';
}

function normalizeCandidateClasses(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of value) {
    const text = String(raw ?? '').trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    out.push(text);
  }
  return out;
}

function markHumanModified<T extends { provenance?: AnnotationProvenance }>(item: T): T {
  if (!item.provenance?.ai_assisted) return item;
  return { ...item, provenance: { ...item.provenance, human_modified: true, human_confirmed: true } };
}

function safeModelId(value: unknown): string | null {
  const text = String(value ?? '').trim().replace(/\\/g, '/').split('/').pop() ?? '';
  return text ? `model:${text.slice(0, 160)}` : null;
}

function isDefaultFilterState(filters: AnnotationFilterState): boolean {
  return (
    filters.classLabel === '__all__'
    && filters.reviewStatus === 'all'
    && filters.severity === 'all'
    && filters.confidence === 'all'
  );
}

function imageMatchesFilters(
  image: ImageInfo,
  summary: ReviewImageSummary | undefined,
  filters: AnnotationFilterState,
): boolean {
  const query = (filters.search ?? '').trim().toLowerCase().replace(/\\/g, '/');
  if (query && !image.filename.toLowerCase().includes(query)
      && !image.rel_path.toLowerCase().replace(/\\/g, '/').includes(query)) return false;
  if (isDefaultFilterState(filters)) return true;
  const labels = summary?.labels || [];
  if (
    filters.classLabel !== '__all__'
    && !labels.some((v) => String(v || '').trim() === filters.classLabel)
  ) return false;

  if (filters.reviewStatus === 'needs_review' && !summary?.has_needs_review) return false;
  if (filters.reviewStatus === 'unresolved' && !summary?.has_unresolved_review) return false;
  if (filters.reviewStatus === 'reviewed' && !summary?.has_reviewed) return false;

  if (
    filters.severity !== 'all'
    && !(summary?.severities || []).some((v) => String(v || '').trim() === filters.severity)
  ) return false;
  if (
    filters.confidence !== 'all'
    && !(summary?.confidences || []).some((v) => String(v || '').trim() === filters.confidence)
  ) return false;

  return true;
}

function summarizeImageFromShapes(
  imageId: number,
  relPath: string,
  boxes: BoxAnnotation[],
  polygons: PolygonAnnotation[],
): ReviewImageSummary {
  const labels = new Set<string>();
  const severities = new Set<string>();
  const confidences = new Set<string>();
  let hasNeedsReview = false;
  let hasUnresolved = false;
  let hasReviewed = false;

  for (const b of boxes) {
    const label = String(b.label ?? '').trim();
    if (label) labels.add(label);
    severities.add(normalizeAttrValue(b.severity, DEFAULT_SEVERITY));
    confidences.add(normalizeAttrValue(b.confidence, DEFAULT_CONFIDENCE));
    const needs = Boolean(b.needs_review);
    const status = normalizeReviewStatus(b.review_status);
    hasNeedsReview = hasNeedsReview || needs;
    hasUnresolved = hasUnresolved || (needs && status !== 'reviewed');
    hasReviewed = hasReviewed || status === 'reviewed';
  }
  for (const p of polygons) {
    const label = String(p.label ?? '').trim();
    if (label) labels.add(label);
    severities.add(normalizeAttrValue(p.severity, DEFAULT_SEVERITY));
    confidences.add(normalizeAttrValue(p.confidence, DEFAULT_CONFIDENCE));
    const needs = Boolean(p.needs_review);
    const status = normalizeReviewStatus(p.review_status);
    hasNeedsReview = hasNeedsReview || needs;
    hasUnresolved = hasUnresolved || (needs && status !== 'reviewed');
    hasReviewed = hasReviewed || status === 'reviewed';
  }

  return {
    image_id: imageId,
    rel_path: relPath,
    labels: Array.from(labels).sort((a, b) => a.localeCompare(b)),
    severities: Array.from(severities).sort((a, b) => a.localeCompare(b)),
    confidences: Array.from(confidences).sort((a, b) => a.localeCompare(b)),
    has_needs_review: hasNeedsReview,
    has_unresolved_review: hasUnresolved,
    has_reviewed: hasReviewed,
  };
}

function maxInstanceId(boxes: BoxAnnotation[], polygons: PolygonAnnotation[]): number {
  let maxId = 0;
  for (const b of boxes) {
    const id = normalizeInstanceId(b.instance_id);
    if (id && id > maxId) maxId = id;
  }
  for (const p of polygons) {
    const id = normalizeInstanceId(p.instance_id);
    if (id && id > maxId) maxId = id;
  }
  return maxId;
}

/**
 * Predicate for shapes an object-level attribute edit applies to: the
 * selection plus every shape sharing an instance id with it, so all parts of
 * a multi-polygon crack (and its box) get the same severity etc.
 */
function instanceScope(
  boxes: BoxAnnotation[],
  polygons: PolygonAnnotation[],
): (shape: { selected?: boolean; instance_id?: number }) => boolean {
  const ids = new Set<number>();
  for (const shape of [...boxes, ...polygons]) {
    if (!shape.selected) continue;
    const id = normalizeInstanceId(shape.instance_id);
    if (id) ids.add(id);
  }
  return (shape) => {
    if (shape.selected) return true;
    const id = normalizeInstanceId(shape.instance_id);
    return id !== undefined && ids.has(id);
  };
}

function selectedInstanceId(boxes: BoxAnnotation[], polygons: PolygonAnnotation[]): number | undefined {
  const ids = new Set<number>();
  boxes.forEach((b) => {
    if (!b.selected) return;
    const id = normalizeInstanceId(b.instance_id);
    if (id) ids.add(id);
  });
  polygons.forEach((p) => {
    if (!p.selected) return;
    const id = normalizeInstanceId(p.instance_id);
    if (id) ids.add(id);
  });
  if (ids.size !== 1) return undefined;
  return Array.from(ids)[0];
}

function mostFrequentNonEmptyLabel(labels: string[]): string {
  const counts = new Map<string, number>();
  for (const raw of labels) {
    const label = (raw ?? '').toString().trim();
    if (!label) continue;
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  let best = '';
  let bestCount = 0;
  for (const [label, count] of counts.entries()) {
    if (count > bestCount) {
      best = label;
      bestCount = count;
    }
  }
  return best;
}

function mostFrequentValue(values: string[], fallback: string): string {
  const counts = new Map<string, number>();
  for (const raw of values) {
    const value = normalizeAttrValue(raw, fallback);
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  // An unset part should not outvote a part the annotator set explicitly.
  if (counts.size > 1) counts.delete(fallback);
  let best = fallback;
  let bestCount = -1;
  for (const [value, count] of counts.entries()) {
    if (count > bestCount) {
      best = value;
      bestCount = count;
    }
  }
  return best;
}

function dedupeBoxes(boxes: BoxAnnotation[]): BoxAnnotation[] {
  const out: BoxAnnotation[] = []
  const seen = new Map<string, number>()
  for (const box of boxes) {
    const x1 = Number(box.x1 ?? 0)
    const y1 = Number(box.y1 ?? 0)
    const x2 = Number(box.x2 ?? 0)
    const y2 = Number(box.y2 ?? 0)
    const key = [
      Math.min(x1, x2).toFixed(6),
      Math.min(y1, y2).toFixed(6),
      Math.max(x1, x2).toFixed(6),
      Math.max(y1, y2).toFixed(6),
    ].join('|')
    const existing = seen.get(key)
    if (existing !== undefined) {
      const currentLabel = String(out[existing]?.label ?? '').trim()
      const nextLabel = String(box.label ?? '').trim()
      if (!currentLabel && nextLabel) {
        out[existing] = { ...out[existing], label: box.label }
      }
      continue
    }
    seen.set(key, out.length)
    out.push(box)
  }
  return out
}

function dedupePolygons(polygons: PolygonAnnotation[]): PolygonAnnotation[] {
  const out: PolygonAnnotation[] = []
  const seen = new Map<string, number>()
  for (const polygon of polygons) {
    const pts = polygon.points
      .map(([x, y]) => `${Number(x ?? 0).toFixed(3)},${Number(y ?? 0).toFixed(3)}`)
      .join(';')
    const key = pts
    const existing = seen.get(key)
    if (existing !== undefined) {
      const currentLabel = String(out[existing]?.label ?? '').trim()
      const nextLabel = String(polygon.label ?? '').trim()
      if (!currentLabel && nextLabel) {
        out[existing] = { ...out[existing], label: polygon.label }
      }
      continue
    }
    seen.set(key, out.length)
    out.push(polygon)
  }
  return out
}

function synthesizeInstanceBoxes(boxes: BoxAnnotation[], polygons: PolygonAnnotation[]): BoxAnnotation[] {
  let nextId = maxInstanceId(boxes, polygons) + 1;
  const normBoxes: BoxAnnotation[] = boxes.map((b) => {
    const parsed = normalizeInstanceId(b.instance_id);
    if (parsed) return { ...b, instance_id: parsed };
    const assigned = nextId++;
    return { ...b, instance_id: assigned };
  });
  const normPolys: PolygonAnnotation[] = polygons.map((p) => {
    const parsed = normalizeInstanceId(p.instance_id);
    if (parsed) return { ...p, instance_id: parsed };
    const assigned = nextId++;
    return { ...p, instance_id: assigned };
  });

  if (normPolys.length === 0) {
    return normBoxes;
  }

  const existingBoxIds = new Set<number>();
  const existingBoxes = normBoxes.map((b) => {
    const id = normalizeInstanceId(b.instance_id);
    if (id) existingBoxIds.add(id);
    return {
      id,
      x1: Math.min(b.x1, b.x2),
      y1: Math.min(b.y1, b.y2),
      x2: Math.max(b.x1, b.x2),
      y2: Math.max(b.y1, b.y2),
    };
  });

  const matchesExistingBox = (x1: number, y1: number, x2: number, y2: number): boolean => {
    const width = Math.max(0, x2 - x1);
    const height = Math.max(0, y2 - y1);
    if (width <= 0 || height <= 0) return false;
    const areaA = width * height;
    for (const box of existingBoxes) {
      const ix1 = Math.max(x1, box.x1);
      const iy1 = Math.max(y1, box.y1);
      const ix2 = Math.min(x2, box.x2);
      const iy2 = Math.min(y2, box.y2);
      const interW = Math.max(0, ix2 - ix1);
      const interH = Math.max(0, iy2 - iy1);
      if (interW <= 0 || interH <= 0) continue;
      const inter = interW * interH;
      const areaB = Math.max(0, box.x2 - box.x1) * Math.max(0, box.y2 - box.y1);
      const iouDenom = Math.max(1, areaA + areaB - inter);
      const iou = inter / iouDenom;
      const coverA = inter / Math.max(1, areaA);
      const coverB = inter / Math.max(1, areaB);
      if (iou >= 0.85 || (coverA >= 0.85 && coverB >= 0.85)) return true;
    }
    return false;
  };

  type Group = {
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
    labels: string[];
    severity: string[];
    visibility: string[];
    confidence: string[];
    repairCondition: string[];
    crackType: string[];
    needsReview: boolean[];
    candidateClasses: string[][];
    reviewStatus: string[];
  };
  const groups = new Map<number, Group>();
  for (const p of normPolys) {
    const iid = normalizeInstanceId(p.instance_id);
    if (!iid || p.points.length < 3) continue;
    let g = groups.get(iid);
    if (!g) {
      const [x0, y0] = p.points[0];
      g = {
        minX: x0,
        minY: y0,
        maxX: x0,
        maxY: y0,
        labels: [],
        severity: [],
        visibility: [],
        confidence: [],
        repairCondition: [],
        crackType: [],
        needsReview: [],
        candidateClasses: [],
        reviewStatus: [],
      };
      groups.set(iid, g);
    }
    for (const [x, y] of p.points) {
      if (x < g.minX) g.minX = x;
      if (y < g.minY) g.minY = y;
      if (x > g.maxX) g.maxX = x;
      if (y > g.maxY) g.maxY = y;
    }
    g.labels.push(p.label ?? '');
    g.severity.push(normalizeAttrValue(p.severity, DEFAULT_SEVERITY));
    g.visibility.push(normalizeAttrValue(p.visibility, DEFAULT_VISIBILITY));
    g.confidence.push(normalizeAttrValue(p.confidence, DEFAULT_CONFIDENCE));
    g.repairCondition.push(normalizeAttrValue(p.repair_condition, DEFAULT_REPAIR_CONDITION));
    g.crackType.push(normalizeAttrValue(p.crack_type, DEFAULT_CRACK_TYPE));
    g.needsReview.push(Boolean(p.needs_review));
    g.candidateClasses.push(normalizeCandidateClasses(p.candidate_classes));
    g.reviewStatus.push(normalizeReviewStatus(p.review_status));
  }

  const out = [...normBoxes];
  for (const [iid, g] of groups.entries()) {
    if (!(g.maxX > g.minX && g.maxY > g.minY)) continue;
    if (existingBoxIds.has(iid) || matchesExistingBox(g.minX, g.minY, g.maxX, g.maxY)) continue;
    out.push({
      id: uuid(),
      x1: g.minX,
      y1: g.minY,
      x2: g.maxX,
      y2: g.maxY,
      label: mostFrequentNonEmptyLabel(g.labels),
      severity: mostFrequentValue(g.severity, DEFAULT_SEVERITY),
      visibility: mostFrequentValue(g.visibility, DEFAULT_VISIBILITY),
      confidence: mostFrequentValue(g.confidence, DEFAULT_CONFIDENCE),
      repair_condition: mostFrequentValue(g.repairCondition, DEFAULT_REPAIR_CONDITION),
      crack_type: mostFrequentValue(g.crackType, DEFAULT_CRACK_TYPE),
      needs_review: g.needsReview.some(Boolean),
      candidate_classes: normalizeCandidateClasses(g.candidateClasses[0] ?? []),
      review_status: g.reviewStatus.some((s) => normalizeReviewStatus(s) === 'reviewed') ? 'reviewed' : 'not_reviewed',
      instance_id: iid,
      selected: false,
    });
  }
  return out;
}

/** Convert backend AnnotationData → client BoxAnnotation[] + PolygonAnnotation[] */
export function fromBackend(data: AnnotationData, allowedLabels: string[] | null): ClientAnnotations {
  const allowed = allowedLabels && allowedLabels.length ? new Set(allowedLabels) : null;
  const norm = (lbl: string) => {
    const x = (lbl ?? '').toString();
    if (!x) return '';
    if (!allowed) return x;
    return allowed.has(x) ? x : '';
  };

  const boxes: BoxAnnotation[] = data.boxes.map((b, i) => ({
    id: uuid(),
    x1: b[0],
    y1: b[1],
    x2: b[2],
    y2: b[3],
    label: norm(data.box_labels[i] ?? ''),
    instance_id: normalizeInstanceId(data.box_instance_ids?.[i]),
    severity: normalizeAttrValue(data.box_severity?.[i], DEFAULT_SEVERITY),
    visibility: normalizeAttrValue(data.box_visibility?.[i], DEFAULT_VISIBILITY),
    confidence: normalizeAttrValue(data.box_confidence?.[i], DEFAULT_CONFIDENCE),
    repair_condition: normalizeAttrValue(data.box_repair_condition?.[i], DEFAULT_REPAIR_CONDITION),
    crack_type: normalizeAttrValue(data.box_crack_type?.[i], DEFAULT_CRACK_TYPE),
    needs_review: Boolean(data.box_needs_review?.[i]),
    candidate_classes: normalizeCandidateClasses(data.box_candidate_classes?.[i]),
    review_status: normalizeReviewStatus(data.box_review_status?.[i]),
    provenance: normalizeProvenance(data.box_provenance?.[i]),
    selected: false,
  }));

  const polygons: PolygonAnnotation[] = data.polygons.map((pts, i) => ({
    id: uuid(),
    points: pts as [number, number][],
    label: norm(data.polygon_labels[i] ?? ''),
    instance_id: normalizeInstanceId(data.polygon_instance_ids?.[i]),
    severity: normalizeAttrValue(data.polygon_severity?.[i], DEFAULT_SEVERITY),
    visibility: normalizeAttrValue(data.polygon_visibility?.[i], DEFAULT_VISIBILITY),
    confidence: normalizeAttrValue(data.polygon_confidence?.[i], DEFAULT_CONFIDENCE),
    repair_condition: normalizeAttrValue(data.polygon_repair_condition?.[i], DEFAULT_REPAIR_CONDITION),
    crack_type: normalizeAttrValue(data.polygon_crack_type?.[i], DEFAULT_CRACK_TYPE),
    needs_review: Boolean(data.polygon_needs_review?.[i]),
    candidate_classes: normalizeCandidateClasses(data.polygon_candidate_classes?.[i]),
    review_status: normalizeReviewStatus(data.polygon_review_status?.[i]),
    provenance: normalizeProvenance(data.polygon_provenance?.[i]),
    selected: false,
  }));

  const dedupedBoxes = dedupeBoxes(boxes);
  const dedupedPolygons = dedupePolygons(polygons);

  // Backward compatibility for payloads without explicit instance ids.
  let nextId = maxInstanceId(dedupedBoxes, dedupedPolygons) + 1;
  for (const b of dedupedBoxes) {
    if (normalizeInstanceId(b.instance_id)) continue;
    b.instance_id = nextId++;
  }
  for (const p of dedupedPolygons) {
    if (normalizeInstanceId(p.instance_id)) continue;
    p.instance_id = nextId++;
  }

  return { boxes: dedupedBoxes, polygons: dedupedPolygons };
}

/** Convert client annotations → backend AnnotationData */
function toBackend(effectiveBoxes: BoxAnnotation[], polygons: PolygonAnnotation[]): AnnotationData {
  let nextId = maxInstanceId(effectiveBoxes, polygons) + 1;
  const boxInstanceIds = effectiveBoxes.map((b) => {
    const id = normalizeInstanceId(b.instance_id);
    if (id) return id;
    return nextId++;
  });
  const polyInstanceIds = polygons.map((p) => {
    const id = normalizeInstanceId(p.instance_id);
    if (id) return id;
    return nextId++;
  });
  return {
    boxes: effectiveBoxes.map((b) => [b.x1, b.y1, b.x2, b.y2]),
    box_labels: effectiveBoxes.map((b) => b.label),
    box_instance_ids: boxInstanceIds,
    box_severity: effectiveBoxes.map((b) => normalizeAttrValue(b.severity, DEFAULT_SEVERITY)),
    box_visibility: effectiveBoxes.map((b) => normalizeAttrValue(b.visibility, DEFAULT_VISIBILITY)),
    box_confidence: effectiveBoxes.map((b) => normalizeAttrValue(b.confidence, DEFAULT_CONFIDENCE)),
    box_repair_condition: effectiveBoxes.map((b) => normalizeAttrValue(b.repair_condition, DEFAULT_REPAIR_CONDITION)),
    box_crack_type: effectiveBoxes.map((b) => normalizeAttrValue(b.crack_type, DEFAULT_CRACK_TYPE)),
    box_needs_review: effectiveBoxes.map((b) => Boolean(b.needs_review)),
    box_candidate_classes: effectiveBoxes.map((b) => normalizeCandidateClasses(b.candidate_classes)),
    box_review_status: effectiveBoxes.map((b) => normalizeReviewStatus(b.review_status)),
    box_provenance: effectiveBoxes.map((b) => b.provenance ?? null),
    polygons: polygons.map((p) => p.points),
    polygon_labels: polygons.map((p) => p.label),
    polygon_instance_ids: polyInstanceIds,
    polygon_severity: polygons.map((p) => normalizeAttrValue(p.severity, DEFAULT_SEVERITY)),
    polygon_visibility: polygons.map((p) => normalizeAttrValue(p.visibility, DEFAULT_VISIBILITY)),
    polygon_confidence: polygons.map((p) => normalizeAttrValue(p.confidence, DEFAULT_CONFIDENCE)),
    polygon_repair_condition: polygons.map((p) => normalizeAttrValue(p.repair_condition, DEFAULT_REPAIR_CONDITION)),
    polygon_crack_type: polygons.map((p) => normalizeAttrValue(p.crack_type, DEFAULT_CRACK_TYPE)),
    polygon_needs_review: polygons.map((p) => Boolean(p.needs_review)),
    polygon_candidate_classes: polygons.map((p) => normalizeCandidateClasses(p.candidate_classes)),
    polygon_review_status: polygons.map((p) => normalizeReviewStatus(p.review_status)),
    polygon_provenance: polygons.map((p) => p.provenance ?? null),
  };
}

export function captureCanvas(boxes: BoxAnnotation[], polygons: PolygonAnnotation[]): Record<string, FeedbackShape> {
  return Object.fromEntries([
    ...boxes.map((box): [string, FeedbackShape] => [box.id, {
      kind: 'box', label: box.label, geometry: [box.x1, box.y1, box.x2, box.y2],
    }]),
    ...polygons.map((polygon): [string, FeedbackShape] => [polygon.id, {
      kind: 'polygon', label: polygon.label, geometry: polygon.points,
    }]),
  ]);
}

function snapshot(boxes: BoxAnnotation[], polygons: PolygonAnnotation[], detectCapture?: DetectCapture): HistorySnapshot {
  return {
    detectCapture,
    boxes: boxes.map((b) => ({ ...b })),
    polygons: polygons.map((p) => ({ ...p, points: [...p.points] as [number, number][] })),
  };
}

function annotationFingerprint(
  boxes: Array<Partial<BoxAnnotation>>,
  polygons: Array<Partial<PolygonAnnotation>>,
): string {
  const normBoxes = boxes.map((b) => ({
    x1: Number(b.x1 ?? 0),
    y1: Number(b.y1 ?? 0),
    x2: Number(b.x2 ?? 0),
    y2: Number(b.y2 ?? 0),
    label: String(b.label ?? ''),
    instance_id: normalizeInstanceId(b.instance_id) ?? 0,
    severity: normalizeAttrValue(b.severity, DEFAULT_SEVERITY),
    visibility: normalizeAttrValue(b.visibility, DEFAULT_VISIBILITY),
    confidence: normalizeAttrValue(b.confidence, DEFAULT_CONFIDENCE),
    repair_condition: normalizeAttrValue(b.repair_condition, DEFAULT_REPAIR_CONDITION),
    crack_type: normalizeAttrValue(b.crack_type, DEFAULT_CRACK_TYPE),
    needs_review: Boolean(b.needs_review),
    candidate_classes: normalizeCandidateClasses(b.candidate_classes),
    review_status: normalizeReviewStatus(b.review_status),
  }));
  const normPolys = polygons.map((p) => ({
    points: (p.points ?? []).map((pt) => [Number(pt?.[0] ?? 0), Number(pt?.[1] ?? 0)] as [number, number]),
    label: String(p.label ?? ''),
    instance_id: normalizeInstanceId(p.instance_id) ?? 0,
    severity: normalizeAttrValue(p.severity, DEFAULT_SEVERITY),
    visibility: normalizeAttrValue(p.visibility, DEFAULT_VISIBILITY),
    confidence: normalizeAttrValue(p.confidence, DEFAULT_CONFIDENCE),
    repair_condition: normalizeAttrValue(p.repair_condition, DEFAULT_REPAIR_CONDITION),
    crack_type: normalizeAttrValue(p.crack_type, DEFAULT_CRACK_TYPE),
    needs_review: Boolean(p.needs_review),
    candidate_classes: normalizeCandidateClasses(p.candidate_classes),
    review_status: normalizeReviewStatus(p.review_status),
  }));
  return JSON.stringify({ boxes: normBoxes, polygons: normPolys });
}

function hasUnsavedChangesFromState(s: Pick<AppStore, 'boxes' | 'polygons' | 'history' | 'detectCapture' | 'emptyConfirmation'>): boolean {
  if (s.emptyConfirmation || s.detectCapture?.displayedIds.length) return true;
  if (!s.history.length) return false;
  const base = s.history[0];
  return annotationFingerprint(s.boxes, s.polygons) !== annotationFingerprint(base.boxes, base.polygons);
}

function markUnresolved(capture: DetectCapture | undefined, ...ids: string[]): DetectCapture | undefined {
  if (!capture) return undefined;
  const affected = ids.filter(id => capture.displayedIds.includes(id));
  if (!affected.length) return capture;
  return { ...capture, unresolvedIds: [...new Set([...(capture.unresolvedIds ?? []), ...affected])] };
}

function splitClosedPolygon(
  points: [number, number][],
  firstVertex: number,
  secondVertex: number,
): { first: [number, number][]; second: [number, number][] } | null {
  const n = points.length;
  if (n < 4) return null;
  if (firstVertex < 0 || firstVertex >= n || secondVertex < 0 || secondVertex >= n) return null;
  if (firstVertex === secondVertex) return null;

  const a = Math.min(firstVertex, secondVertex);
  const b = Math.max(firstVertex, secondVertex);
  if ((b - a) <= 1 || (a === 0 && b === n - 1)) return null;

  const first = points.slice(a, b + 1) as [number, number][];
  const second = [...points.slice(b), ...points.slice(0, a + 1)] as [number, number][];
  if (first.length < 3 || second.length < 3) return null;
  return { first, second };
}

function cutPolygonChainDirection(
  points: [number, number][],
  anchorIdx: number,
  direction: 1 | -1,
): [number, number][] {
  const n = points.length;
  if (!n) return [];
  const anchor = ((anchorIdx % n) + n) % n;
  const step = direction === 1 ? 1 : -1;
  const start = (anchor + step + n) % n;
  const chain: [number, number][] = [];
  let i = start;
  while (true) {
    chain.push(points[i]);
    i = (i + step + n) % n;
    if (i === start) break;
  }
  return chain;
}

function polygonPerimeter(points: [number, number][]): number {
  if (points.length < 2) return 0;
  let total = 0;
  for (let i = 0; i < points.length; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    total += Math.hypot(x2 - x1, y2 - y1);
  }
  return total;
}

function orientation(
  a: [number, number],
  b: [number, number],
  c: [number, number],
): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function onSegment(
  a: [number, number],
  b: [number, number],
  p: [number, number],
): boolean {
  return (
    Math.min(a[0], b[0]) <= p[0]
    && p[0] <= Math.max(a[0], b[0])
    && Math.min(a[1], b[1]) <= p[1]
    && p[1] <= Math.max(a[1], b[1])
  );
}

function segmentsIntersect(
  a: [number, number],
  b: [number, number],
  c: [number, number],
  d: [number, number],
): boolean {
  const eps = 1e-9;
  const sign = (v: number): -1 | 0 | 1 => {
    if (v > eps) return 1;
    if (v < -eps) return -1;
    return 0;
  };

  const o1 = sign(orientation(a, b, c));
  const o2 = sign(orientation(a, b, d));
  const o3 = sign(orientation(c, d, a));
  const o4 = sign(orientation(c, d, b));

  if (o1 === 0 && onSegment(a, b, c)) return true;
  if (o2 === 0 && onSegment(a, b, d)) return true;
  if (o3 === 0 && onSegment(c, d, a)) return true;
  if (o4 === 0 && onSegment(c, d, b)) return true;
  return o1 * o2 < 0 && o3 * o4 < 0;
}

function countSelfIntersections(points: [number, number][]): number {
  const n = points.length;
  if (n < 4) return 0;
  let count = 0;
  for (let i = 0; i < n; i++) {
    const a = points[i];
    const b = points[(i + 1) % n];
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(i - j) <= 1 || (i === 0 && j === n - 1)) continue;
      const c = points[j];
      const d = points[(j + 1) % n];
      if (segmentsIntersect(a, b, c, d)) count += 1;
    }
  }
  return count;
}

function stitchClosedPolygonCandidate(
  source: [number, number][],
  target: [number, number][],
  sourceAnchor: number,
  targetAnchor: number,
  dirSource: 1 | -1,
  dirTarget: 1 | -1,
): [number, number][] {
  const chainA = cutPolygonChainDirection(source, sourceAnchor, dirSource);
  const chainB = cutPolygonChainDirection(target, targetAnchor, dirTarget);
  if (!chainA.length || !chainB.length) return [];
  const merged = [...chainA, ...(chainB.length > 1 ? chainB.slice(0, -1) : [])] as [number, number][];
  return dedupeVertices(merged, true);
}

function dedupeVertices(points: [number, number][], closed: boolean): [number, number][] {
  if (!points.length) return [];
  const cleaned: [number, number][] = [points[0]];
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i];
    const [lx, ly] = cleaned[cleaned.length - 1];
    if (x !== lx || y !== ly) cleaned.push(points[i]);
  }
  if (closed && cleaned.length > 2) {
    const [fx, fy] = cleaned[0];
    const [lx, ly] = cleaned[cleaned.length - 1];
    if (fx === lx && fy === ly) cleaned.pop();
  }
  return cleaned;
}

function weldSinglePolygonVertices(
  points: [number, number][],
  sourceAnchor: number,
  targetAnchor: number,
): [number, number][] | null {
  const n = points.length;
  if (n < 4) return null;
  if (sourceAnchor < 0 || sourceAnchor >= n || targetAnchor < 0 || targetAnchor >= n) return null;
  if (sourceAnchor === targetAnchor) return null;

  const next = points.map((p) => [p[0], p[1]] as [number, number]);
  next[sourceAnchor] = [next[targetAnchor][0], next[targetAnchor][1]];

  const adjacent =
    Math.abs(sourceAnchor - targetAnchor) === 1
    || Math.abs(sourceAnchor - targetAnchor) === n - 1;
  if (adjacent && next.length > 3) {
    // Adjacent anchors become a duplicate edge endpoint, so one point can be
    // dropped. Non-adjacent anchors must both remain to form a pinched junction.
    next.splice(sourceAnchor, 1);
  }

  const cleaned = dedupeVertices(next, true);
  return cleaned.length >= 3 ? cleaned : null;
}

function stitchClosedPolygons(
  source: [number, number][],
  target: [number, number][],
  sourceAnchor: number,
  targetAnchor: number,
): [number, number][] | null {
  const candidates: Array<{ crossings: number; perimeter: number; points: [number, number][] }> = []
  for (const dirSource of [1, -1] as const) {
    for (const dirTarget of [1, -1] as const) {
      const merged = stitchClosedPolygonCandidate(
        source,
        target,
        sourceAnchor,
        targetAnchor,
        dirSource,
        dirTarget,
      )
      if (merged.length < 3) continue
      candidates.push({
        crossings: countSelfIntersections(merged),
        perimeter: polygonPerimeter(merged),
        points: merged,
      })
    }
  }

  if (!candidates.length) return null
  candidates.sort((a, b) => a.crossings - b.crossings || a.perimeter - b.perimeter)
  return candidates[0].points
}

// ─── Default settings ─────────────────────────────────────────────────────────

const DEFAULT_SETTINGS: Settings = {
  mask: {
    polygon_detail: 0.1,
    polygon_min_area: 10,
    use_connected_components: false,
    connectivity: 8,
    min_area_px: 50,
    gap_closing: 0,
  },
  ai: {
    min_area: 100,
    confidence: 0.5,
    iou_threshold: 0.45,
    model_params: {},
  },
};

// ─── Store shape ──────────────────────────────────────────────────────────────

// Single SAM prompt click (order preserved for Backspace pop).
export interface SamPromptEntry {
  x: number;
  y: number;
  // 1 = positive (foreground), 0 = negative
  sign: 1 | 0;
}

// Live SAM preview while clicking prompt points (not yet committed).
export interface SamPreviewState {
  // Image-space polygon vertices.
  points: [number, number][];
  // Optional alternative polygons (e.g. extra predictions).
  extras?: [number, number][][];
  // Image this preview corresponds to.
  imageId: number;
  // Request/response sequence id.
  seq: number;
  // Number of prompt clicks used to produce this preview.
  promptCount: number;
  // Optional confidence score, 0..1.
  score?: number;
  runtime?: AIRuntimeIdentity | null;
  // Explicit polygon edit target captured when this preview request started.
  // Ambient canvas selection never authorizes replacement.
  editTargetPolygonId?: string;
}

export type InstanceDrawMode = 'auto' | 'selected' | 'new';

export interface AppStore {
  // Dataset
  datasetPath: string | null;
  images: ImageInfo[];
  labels: string[];
  sourceLabels: string[];
  // Label used for new boxes/polygons (toolbar / right panel).
  defaultDrawLabel: string;
  defaultDrawSeverity: string;
  defaultDrawVisibility: string;
  defaultDrawConfidence: string;
  defaultDrawNeedsReview: boolean;
  defaultDrawReviewStatus: 'reviewed' | 'not_reviewed';
  defaultDrawCandidateClasses: string[];
  stats: DatasetStats | null;
  datasetVersion: number;
  rescanInProgress: boolean;
  reviewGeneration?: string;
  reviewStatus: 'idle' | 'loading' | 'refreshing' | 'ready' | 'error';
  comparison: typeof comparisonDefaults;
  polygonDraft: boolean;
  invalidateReviewSession: () => void;
  reviewFilters: AnnotationFilterState;
  reviewIndexByImageId: Record<number, ReviewImageSummary>;

  // Navigation
  currentImageId: number | null;
  currentImageDetail: ImageDetail | null;

  // Annotations (client-side)
  boxes: BoxAnnotation[];
  polygons: PolygonAnnotation[];
  // Vertex handle focus for Delete / Backspace (min 3 verts).
  polygonVertexFocus: { id: string; vi: number } | null;
  pendingPolygonMerge: PolygonMergeCandidate | null;
  dirtyAnnotations: boolean;
  instanceDrawMode: InstanceDrawMode;
  forcedInstanceId: number | null;

  // History
  history: HistorySnapshot[];
  historyIndex: number;      // points at the current state in history

  // UI
  activeTool: Tool;
  // When non-null, temporary-select mode is active and activeTool is forced to 'select'.
  persistentTool: Tool | null;
  showMaskOverlay: boolean;
  showBoxOverlay: boolean;
  showShortcutsHelp: boolean;

  // Loading / saving
  loadingImage: boolean;
  loadingAnnotations: boolean;
  savingAnnotations: boolean;
  runningPrediction: boolean;

  // Viewport
  zoom: number;
  panX: number;
  panY: number;

  // AI
  aiStatus: AIStatus | null;
  aiConfig: AIConfig | null;

  // SAM clicks in image coordinates (cleared on image change).
  samPromptStack: SamPromptEntry[];

  // Live preview polygon produced by the Smart tool predict loop.
  samPreview: SamPreviewState | null;

  /** True while a Smart Auto predict request is in flight. */
  samPreviewPending: boolean;

  /**
   * Monotonically increasing id for Smart Auto predict requests. Used by the
   * request/response plumbing to drop stale responses.
   */
  samPreviewSeq: number;

  // Explicit Smart geometry-edit intent, scoped to one polygon on one image.
  samEditTargetPolygonId: string | null;
  samEditTargetImageId: number | null;

  // ── Settings ──
  settings: Settings;
  selectedExportFormats: string[];
  saveSeverityAnnotations: boolean;

  // ── Toast notifications ──
  toasts: Toast[];

  // ── Actions: dataset ──
  setDataset: (
    path: string,
    images: ImageInfo[],
    labels: string[],
    sourceLabels: string[],
    stats: DatasetStats | null,
    generation?: string,
  ) => void;
  /** Refresh image list/stats after external dataset changes (collector). */
  rescanDataset: () => Promise<boolean>;
  setLabels: (labels: string[]) => void;
  /** Apply ordered renames to all box/polygon labels (after LabelDialog renames). */
  propagateLabelRenames: (log: { from: string; to: string }[]) => void;
  /** Replace label in current image annotations (CTk remove/rename parity). */
  replaceLabelInAnnotations: (from: string, to: string) => void;
  setDefaultDrawLabel: (label: string) => void;
  setDefaultDrawSeverity: (value: string) => void;
  setDefaultDrawVisibility: (value: string) => void;
  setDefaultDrawConfidence: (value: string) => void;
  setDefaultDrawNeedsReview: (value: boolean) => void;
  setDefaultDrawReviewStatus: (value: 'reviewed' | 'not_reviewed') => void;
  setDefaultDrawCandidateClasses: (values: string[]) => void;
  loadReviewIndex: (refresh?: boolean) => Promise<void>;
  setReviewFilters: (patch: Partial<AnnotationFilterState>) => void;
  resetReviewFilters: () => void;

  // ── Actions: navigation ──
  navigateTo: (id: number, reviewSignal?: AbortSignal) => Promise<boolean>;
  navigatePrev: () => Promise<void>;
  navigateNext: () => Promise<void>;

  // ── Actions: annotations ──
  setAnnotations: (data: AnnotationData) => void;
  markDirty: () => void;
  detectCapture?: DetectCapture;
  emptyConfirmation?: { imageId: number; datasetVersion: number; requestId: string; revision?: string };
  saveCurrentAnnotations: (reviewToken?: string) => Promise<boolean>;
  loadBoxesFromFiles: () => Promise<void>;
  loadPolygonsFromFiles: () => Promise<void>;
  generateBoxesFromMask: () => Promise<void>;
  generateBoxesFromInstances: () => number;

  addBox: (box: Omit<BoxAnnotation, 'id' | 'selected'>, proposalId?: string) => void;
  updateBox: (id: string, patch: Partial<Omit<BoxAnnotation, 'id'>>) => void;
  deleteBox: (id: string) => void;
  removeBoxesByIds: (ids: string[]) => void;
  clearBoxes: () => void;

  addPolygon: (polygon: Omit<PolygonAnnotation, 'id' | 'selected'>, proposalId?: string) => void;
  updatePolygon: (id: string, patch: Partial<Omit<PolygonAnnotation, 'id'>>) => void;
  deletePolygon: (id: string) => void;
  deletePolygonVertex: (id: string, vi: number) => void;
  clearPolygons: () => void;

  setPolygonVertexFocus: (focus: { id: string; vi: number } | null) => void;

  deleteSelected: () => void;
  assignLabelToSelected: (label: string) => void;
  assignSeverityToSelected: (value: string) => void;
  assignVisibilityToSelected: (value: string) => void;
  assignConfidenceToSelected: (value: string) => void;
  assignRepairConditionToSelected: (value: string) => void;
  assignCrackTypeToSelected: (value: string) => void;
  assignNeedsReviewToSelected: (value: boolean) => void;
  assignReviewStatusToSelected: (value: 'reviewed' | 'not_reviewed') => void;
  assignCandidateClassesToSelected: (values: string[]) => void;
  assignInstanceIdToSelected: (instanceId: number) => boolean;
  renameInstanceId: (sourceId: number, targetId: number) => boolean;
  setInstanceDrawAuto: () => void;
  useSelectedInstanceForDraw: () => boolean;
  startNewInstanceForDraw: () => number;

  // ── Actions: selection ──
  selectInstance: (instanceId: number) => boolean;
  selectBox: (id: string, additive?: boolean) => void;
  selectPolygon: (id: string, additive?: boolean) => void;
  selectAllBoxes: () => void;
  selectAllPolygons: () => void;
  selectAllAnnotations: () => void;
  splitPolygonAtVertices: (id: string, firstVertex: number, secondVertex: number) => boolean;
  setPendingPolygonMerge: (candidate: PolygonMergeCandidate | null) => void;
  confirmPendingPolygonMerge: () => boolean;
  clearSelection: () => void;

  // ── Actions: history ──
  pushHistory: () => void;
  undo: () => void;
  redo: () => void;

  // ── Actions: UI ──
  setActiveTool: (tool: Tool) => void;
  /** Temporarily force activeTool='select' while remembering the current tool. */
  enterTemporarySelect: () => void;
  /** Restore activeTool to the remembered persistentTool (no-op if not active). */
  exitTemporarySelect: () => void;
  toggleMaskOverlay: () => void;
  toggleBoxOverlay: () => void;
  setShowShortcutsHelp: (show: boolean) => void;

  // ── Actions: viewport ──
  setZoom: (zoom: number, cx?: number, cy?: number) => void;
  setPan: (x: number, y: number) => void;
  fitToWindow: (canvasW: number, canvasH: number) => void;

  // ── Actions: AI ──
  loadAIStatus: () => Promise<void>;
  setAIConfig: (cfg: AIConfig) => void;
  addSamPromptPoint: (sign: 1 | 0, x: number, y: number) => void;
  popLastSamPromptPoint: () => void;
  clearSamPromptPoints: () => void;

  // ── Actions: Smart tool (magic-wand style AI-assisted segmentation) ──
  clearSamPreview: () => void;
  beginSamPolygonEdit: (polygonId: string) => boolean;
  /**
   * Fire a SAM predict request using the current prompt stack and install the
   * returned polygon as the `samPreview`. Stale responses are dropped. Safe to
   * call rapidly; callers should debounce if they want lighter server load.
   */
  runSamPreview: () => Promise<void>;
  /**
   * Turn the current `samPreview` into a committed polygon annotation with the
   * given label, then clear the preview and prompt stack. Returns true on
   * success.
   */
  commitSamPreview: (label?: string) => boolean;

  // ── Actions: settings ──
  setSettings: (s: Settings) => Promise<void>;
  setSelectedExportFormats: (formats: string[]) => void;
  setSaveSeverityAnnotations: (value: boolean) => void;
  rebaselineCurrentHistory: () => void;

  // ── Actions: toasts ──
  addToast: (message: string, severity?: ToastSeverity, duration?: number) => void;
  removeToast: (id: string) => void;
}

// ─── Store implementation ─────────────────────────────────────────────────────

export const useStore = create<AppStore>()(
  subscribeWithSelector((set, get) => ({
    // ── Initial state ──────────────────────────────────────────────────────

    datasetPath: null,
    images: [],
    labels: [],
    sourceLabels: [],
    defaultDrawLabel: '',
    defaultDrawSeverity: DEFAULT_SEVERITY,
    defaultDrawVisibility: DEFAULT_VISIBILITY,
    defaultDrawConfidence: DEFAULT_CONFIDENCE,
    defaultDrawNeedsReview: false,
    defaultDrawReviewStatus: DEFAULT_REVIEW_STATUS,
    defaultDrawCandidateClasses: [],
    stats: null,
    datasetVersion: 0,
    rescanInProgress: false,
    reviewStatus: 'idle',
    comparison: comparisonDefaults,
    polygonDraft: false,
    invalidateReviewSession: () => {
      navigateRequestSeq++;
      invalidateIndex();
      set((s) => ({
        datasetVersion: s.datasetVersion + 1, rescanInProgress: false, reviewGeneration: undefined, reviewStatus: 'error',
        reviewIndexByImageId: {}, comparison: comparisonDefaults,
        loadingImage: false, loadingAnnotations: false, savingAnnotations: false,
      }));
    },
    reviewFilters: { ...DEFAULT_FILTERS },
    reviewIndexByImageId: {},

    currentImageId: null,
    currentImageDetail: null,

    boxes: [],
    polygons: [],
    polygonVertexFocus: null,
    pendingPolygonMerge: null,
    dirtyAnnotations: false,
    instanceDrawMode: 'auto',
    forcedInstanceId: null,

    history: [],
    historyIndex: -1,

    activeTool: 'select',
    persistentTool: null,
    showMaskOverlay: false,
    showBoxOverlay: false,
    showShortcutsHelp: false,

    loadingImage: false,
    loadingAnnotations: false,
    savingAnnotations: false,
    runningPrediction: false,

    zoom: 1,
    panX: 0,
    panY: 0,

    aiStatus: null,
    aiConfig: null,

    samPromptStack: [],
    samPreview: null,
    samPreviewPending: false,
    samPreviewSeq: 0,
    samEditTargetPolygonId: null,
    samEditTargetImageId: null,

    settings: DEFAULT_SETTINGS,
    selectedExportFormats: [],
    saveSeverityAnnotations: false,

    toasts: [],

    // ── Dataset ────────────────────────────────────────────────────────────

    setDataset: (path, images, labels, sourceLabels, stats, generation) => {
      const nextVersion = get().datasetVersion + 1;
      navigateRequestSeq += 1; // invalidate in-flight navigateTo responses from previous dataset
      persistDatasetLoaded(path, labels);
      set({
        datasetPath: path,
        images,
        labels,
        sourceLabels,
        stats,
        datasetVersion: nextVersion,
        rescanInProgress: false,
        ...invalidateIndex(),
        reviewGeneration: generation,
        comparison: comparisonDefaults,
        polygonDraft: false,
        defaultDrawLabel: '',
        defaultDrawSeverity: DEFAULT_SEVERITY,
        defaultDrawVisibility: DEFAULT_VISIBILITY,
        defaultDrawConfidence: DEFAULT_CONFIDENCE,
        defaultDrawNeedsReview: false,
        defaultDrawReviewStatus: DEFAULT_REVIEW_STATUS,
        defaultDrawCandidateClasses: [],
        reviewFilters: { ...DEFAULT_FILTERS },
        reviewIndexByImageId: {},
        currentImageId: null,
        currentImageDetail: null,
        boxes: [],
        polygons: [],
        polygonVertexFocus: null,
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
        pendingPolygonMerge: null,
        dirtyAnnotations: false,
        instanceDrawMode: 'auto',
        forcedInstanceId: null,
        history: [],
        historyIndex: -1,
        loadingImage: false,
        loadingAnnotations: false,
        savingAnnotations: false,
        runningPrediction: false,
        activeTool: 'select',
        persistentTool: null,
        showMaskOverlay: false,
        showBoxOverlay: false,
        zoom: 1,
        panX: 0,
        panY: 0,
        saveSeverityAnnotations: false,
      });
      // Warm review index early so filtering is responsive when dialog opens.
      void get().loadReviewIndex();
    },

    rescanDataset: async () => {
      const before = get()
      if (!before.datasetPath) {
        before.addToast('No dataset loaded.', 'warning')
        return false
      }
      if (comparisonBlocker(before) || hasUnsavedChangesFromState(before)) {
        before.addToast('Finish editing and save before refreshing the dataset.', 'warning')
        return false
      }
      set({ rescanInProgress: true })
      try {
        const res = await api.rescanDataset()
        if (get().datasetVersion !== before.datasetVersion) return false
        if (!res.success) {
          get().addToast(res.message || 'Dataset rescan failed', 'error')
          return false
        }
        navigateRequestSeq++
        invalidateIndex()
        const nextImages = res.images || []
        const target = nextImages.find(im => im.rel_path === before.currentImageDetail?.rel_path) ?? nextImages[0]
        const stillValid = target && target.id === before.currentImageId &&
          target.rel_path === before.currentImageDetail?.rel_path
        set((s) => {
          const nextLabels = res.labels ?? s.labels
          const stillDrawLabel = !!s.defaultDrawLabel && nextLabels.includes(s.defaultDrawLabel)
          if (s.datasetPath) persistDatasetLoaded(s.datasetPath, nextLabels)
          return {
            images: nextImages,
            reviewGeneration: res.review_generation,
            reviewStatus: 'idle' as const,
            comparison: comparisonDefaults,
            stats: res.stats ?? null,
            datasetVersion: s.datasetVersion + 1,
            rescanInProgress: false,
            labels: nextLabels,
            sourceLabels: res.source_labels ?? s.sourceLabels,
            defaultDrawLabel: stillDrawLabel ? s.defaultDrawLabel : '',
            reviewIndexByImageId: {},
            // Never pair stale geometry with a newly assigned numeric image ID.
            ...(!stillValid ? {
              currentImageId: null, currentImageDetail: null, boxes: [], polygons: [],
              polygonVertexFocus: null, dirtyAnnotations: false,
              instanceDrawMode: 'auto' as const, forcedInstanceId: null,
              history: [], historyIndex: -1,
            } : {}),
          }
        })
        void get().loadReviewIndex()
        if (!stillValid && target && !await get().navigateTo(target.id)) return false
        if (get().datasetVersion !== before.datasetVersion + 1) return false
        get().addToast(res.message || 'Dataset refreshed.', 'success')
        return true
      } catch (err: unknown) {
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Dataset rescan failed'
        get().addToast(msg, 'error')
        return false
      } finally {
        if (get().datasetVersion === before.datasetVersion) set({ rescanInProgress: false })
      }
    },

    setLabels: (labels) =>
      set((s) => {
        const stillValid =
          !!s.defaultDrawLabel && labels.includes(s.defaultDrawLabel)
        if (s.datasetPath) {
          persistDatasetLoaded(s.datasetPath, labels)
        }
        return { ...invalidateIndex(), labels, defaultDrawLabel: stillValid ? s.defaultDrawLabel : '' }
      }),

    propagateLabelRenames: (log) => {
      if (!log.length) return
      const relabel = (lbl: string) => {
        let y = lbl
        for (const { from, to } of log) {
          if (y === from) y = to
        }
        return y
      }
      const { boxes, polygons, sourceLabels, reviewIndexByImageId, history, historyIndex } = get()
      let changed = false
      const nextBoxes = boxes.map((b) => {
        const nl = relabel(b.label)
        if (nl !== b.label) changed = true
        return nl === b.label ? b : { ...b, label: nl }
      })
      const nextPolys = polygons.map((p) => {
        const nl = relabel(p.label)
        if (nl !== p.label) changed = true
        return nl === p.label ? p : { ...p, label: nl }
      })
      const nextSourceLabels: string[] = []
      const seenSource = new Set<string>()
      for (const raw of sourceLabels || []) {
        const mapped = relabel(String(raw ?? '').trim())
        if (!mapped || seenSource.has(mapped)) continue
        seenSource.add(mapped)
        nextSourceLabels.push(mapped)
      }
      const sourceChanged =
        nextSourceLabels.length !== (sourceLabels || []).length
        || nextSourceLabels.some((v, i) => v !== (sourceLabels || [])[i])
      const nextReviewIndexByImageId: Record<number, ReviewImageSummary> = {}
      let reviewChanged = false
      for (const [rawId, summary] of Object.entries(reviewIndexByImageId || {})) {
        const id = Number(rawId)
        if (!Number.isFinite(id)) continue
        const labels = Array.isArray(summary?.labels) ? summary.labels : []
        const relabeled: string[] = []
        const seen = new Set<string>()
        for (const raw of labels) {
          const mapped = relabel(String(raw ?? '').trim())
          if (!mapped || seen.has(mapped)) continue
          seen.add(mapped)
          relabeled.push(mapped)
        }
        const sorted = relabeled.sort((a, b) => a.localeCompare(b))
        const prev = labels.map((v) => String(v ?? '').trim()).filter(Boolean).sort((a, b) => a.localeCompare(b))
        const same =
          sorted.length === prev.length
          && sorted.every((v, i) => v === prev[i])
        if (!same) reviewChanged = true
        nextReviewIndexByImageId[id] = same ? summary : { ...summary, labels: sorted }
      }
      let historyChanged = false
      const nextHistory = (history || []).map((snap) => {
        let snapChanged = false
        const snapBoxes = (snap.boxes || []).map((b) => {
          const nl = relabel(String(b.label ?? ''))
          if (nl !== b.label) snapChanged = true
          return nl === b.label ? b : { ...b, label: nl }
        })
        const snapPolys = (snap.polygons || []).map((p) => {
          const nl = relabel(String(p.label ?? ''))
          if (nl !== p.label) snapChanged = true
          return nl === p.label ? p : { ...p, label: nl }
        })
        if (snapChanged) {
          historyChanged = true
          return { ...snap, boxes: snapBoxes, polygons: snapPolys }
        }
        return snap
      })
      const filters = get().reviewFilters
      const classLabel = relabel(filters.classLabel)
      if (!changed && !sourceChanged && !reviewChanged && !historyChanged && classLabel === filters.classLabel) {
        set(invalidateIndex())
        return
      }
      set({
        boxes: nextBoxes,
        polygons: nextPolys,
        ...invalidateIndex(),
        reviewFilters: { ...filters, classLabel },
        sourceLabels: sourceChanged ? nextSourceLabels : sourceLabels,
        history: historyChanged ? nextHistory : history,
        historyIndex,
        reviewIndexByImageId: reviewChanged ? nextReviewIndexByImageId : reviewIndexByImageId,
      })
    },

    replaceLabelInAnnotations: (from, to) => {
      const f = (from ?? '').trim()
      if (!f) return
      const { boxes, polygons } = get()
      let changed = false
      const nextBoxes = boxes.map((b) => {
        if (b.label !== f) return b
        changed = true
        return { ...b, label: to }
      })
      const nextPolys = polygons.map((p) => {
        if (p.label !== f) return p
        changed = true
        return { ...p, label: to }
      })
      if (!changed) return
      get().pushHistory()
      set({ boxes: nextBoxes, polygons: nextPolys, dirtyAnnotations: true })
    },

    setDefaultDrawLabel: (label) => set({ defaultDrawLabel: label }),
    setDefaultDrawSeverity: (value) => set({ defaultDrawSeverity: normalizeAttrValue(value, DEFAULT_SEVERITY) }),
    setDefaultDrawVisibility: (value) => set({ defaultDrawVisibility: normalizeAttrValue(value, DEFAULT_VISIBILITY) }),
    setDefaultDrawConfidence: (value) => set({ defaultDrawConfidence: normalizeAttrValue(value, DEFAULT_CONFIDENCE) }),
    setDefaultDrawNeedsReview: (value) => set({ defaultDrawNeedsReview: Boolean(value) }),
    setDefaultDrawReviewStatus: (value) => set({ defaultDrawReviewStatus: normalizeReviewStatus(value) }),
    setDefaultDrawCandidateClasses: (values) => set({ defaultDrawCandidateClasses: normalizeCandidateClasses(values) }),

    loadReviewIndex: async (refresh = false) => {
      if (indexRequest) return;
      const { datasetVersion, images, reviewGeneration } = get();
      const request = indexRequest = new AbortController();
      set({ reviewStatus: !refresh && get().reviewStatus === 'ready' ? 'refreshing' : 'loading' });
      try {
        const data = await api.getReviewIndex(request.signal, refresh);
        if (request !== indexRequest || get().datasetVersion !== datasetVersion) return;
        const map: Record<number, ReviewImageSummary> = {};
        for (const item of data.images) map[item.image_id] = item;
        if (!reviewGeneration || data.review_generation !== reviewGeneration ||
            data.total_images !== images.length || data.images.length !== images.length ||
            images.some(img => !map[img.id]?.review_token ||
              map[img.id].rel_path !== img.rel_path.replace(/\\/g, '/'))) {
          throw new Error('Incomplete or mismatched review index');
        }
        set({ reviewIndexByImageId: map, reviewStatus: 'ready' });
      } catch {
        if (request === indexRequest) set({ reviewStatus: 'error' });
      } finally {
        if (request === indexRequest) indexRequest = undefined;
      }
    },
    setReviewFilters: (patch) => {
      set((s) => ({
        comparison: { ...s.comparison, page: 0, scroll: 0, crop: patch.classLabel === '__all__' ? false : s.comparison.crop },
        reviewFilters: {
          ...s.reviewFilters,
          ...patch,
        },
      }));
    },
    resetReviewFilters: () => get().setReviewFilters(DEFAULT_FILTERS),

    // ── Navigation ────────────────────────────────────────────────────────

    navigateTo: async (id, reviewSignal) => {
      const state = get();
      if (state.rescanInProgress) return false;

      const target = state.images.find(img => img.id === id);
      const token = state.reviewIndexByImageId[id]?.review_token;
      if (!target) return false;
      if (reviewSignal && (reviewSignal.aborted || !token || state.reviewStatus !== 'ready'
          || comparisonBlocker(state) || hasUnsavedChangesFromState(state)
          || !selectFilteredImages(state).includes(target))) return false;

      // Auto-commit Smart preview before leaving the image.
      if (
        state.samPreview
        && state.samPreview.points.length >= 3
        && state.samPreview.imageId === state.currentImageId
      ) {
        get().commitSamPreview();
      }

      // Auto-save if there are unsaved changes
      if (get().currentImageId !== null && hasUnsavedChangesFromState(get())) {
        if ((get().selectedExportFormats || []).length === 0) {
          get().addToast('Select at least one export format before saving annotations.', 'warning');
          return false;
        }
        const saved = await get().saveCurrentAnnotations();
        if (!saved) return false;
      }

      if (get().datasetVersion !== state.datasetVersion) return false;
      const requestSeq = ++navigateRequestSeq;
      const datasetVersion = state.datasetVersion;

      if (!reviewSignal) set({
        loadingImage: true,
        loadingAnnotations: true,
        currentImageId: id,
        currentImageDetail: null,
        instanceDrawMode: 'auto',
        forcedInstanceId: null,
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
      });

      try {
        // Comparison leaves the editor untouched until both reads are verified.
        const [detail, annotationData] = reviewSignal && token
          ? await api.getReviewPreview(target, token, reviewSignal).then(r => [r.detail, r.annotations] as const)
          : await Promise.all([
              api.getImageInfo(id, datasetVersion),
              api.getAnnotations(id, datasetVersion),
            ]);

        // Ignore stale responses (newer navigation or dataset switch started).
        if (requestSeq !== navigateRequestSeq || get().datasetVersion !== datasetVersion) {
          return false;
        }

        const { boxes, polygons } = fromBackend(annotationData, get().labels);
        if (reviewSignal) {
          const current = get();
          if (reviewSignal.aborted || current.reviewStatus !== 'ready' || comparisonBlocker(current)
              || current.reviewIndexByImageId[id]?.review_token !== token
              || !selectFilteredImages(current).includes(target) || hasUnsavedChangesFromState(current)) return false;
          if (current.currentImageId === id && current.currentImageDetail?.rel_path === detail.rel_path
              && annotationFingerprint(boxes, polygons) === annotationFingerprint(current.boxes, current.polygons)) return true;
        }
        const initial = snapshot(boxes, polygons);

        set({
          currentImageId: id,
          currentImageDetail: detail,
          boxes,
          polygons,
          polygonVertexFocus: null,
          pendingPolygonMerge: null,
          detectCapture: undefined,
          emptyConfirmation: undefined,
          instanceDrawMode: 'auto',
          forcedInstanceId: null,
          dirtyAnnotations: false,
          history: [initial],
          historyIndex: 0,
          loadingImage: false,
          loadingAnnotations: false,
          samPromptStack: [],
          samPreview: null,
          samPreviewPending: false,
          samEditTargetPolygonId: null,
          samEditTargetImageId: null,
        });
        persistCurrentImage(get().datasetPath, id);
        return true;
      } catch (err: unknown) {
        if (requestSeq !== navigateRequestSeq || get().datasetVersion !== datasetVersion) {
          return false;
        }
        if (reviewSignal) return false;
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load image';
        get().addToast(msg, 'error');
        set({ loadingImage: false, loadingAnnotations: false });
        return false;
      }
    },

    navigatePrev: async () => {
      const { images, currentImageId } = get();
      if (!images.length || currentImageId === null) return;
      const sequence = selectFilteredImages(get());
      if (sequence.length === 0) return;
      const direct =
        currentImageId >= 0 &&
        currentImageId < sequence.length &&
        sequence[currentImageId]?.id === currentImageId
          ? currentImageId
          : -1;
      const idx = direct >= 0 ? direct : sequence.findIndex((img) => img.id === currentImageId);
      if (idx > 0) {
        await get().navigateTo(sequence[idx - 1].id);
      }
    },

    navigateNext: async () => {
      const { images, currentImageId } = get();
      if (!images.length || currentImageId === null) return;
      const sequence = selectFilteredImages(get());
      if (sequence.length === 0) return;
      const direct =
        currentImageId >= 0 &&
        currentImageId < sequence.length &&
        sequence[currentImageId]?.id === currentImageId
          ? currentImageId
          : -1;
      const idx = direct >= 0 ? direct : sequence.findIndex((img) => img.id === currentImageId);
      if (idx < sequence.length - 1) {
        await get().navigateTo(sequence[idx + 1].id);
      }
    },

    // ── Annotations ───────────────────────────────────────────────────────

    setAnnotations: (data: AnnotationData) => {
      const { boxes, polygons } = fromBackend(data, get().labels);
      const initial = snapshot(boxes, polygons);
      set({
        boxes,
        polygons,
        polygonVertexFocus: null,
        pendingPolygonMerge: null,
        detectCapture: undefined,
        emptyConfirmation: undefined,
        instanceDrawMode: 'auto',
        forcedInstanceId: null,
        dirtyAnnotations: false,
        history: [initial],
        historyIndex: 0,
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
      });
    },

    markDirty: () => set({ dirtyAnnotations: true }),

    setInstanceDrawAuto: () => set({ instanceDrawMode: 'auto', forcedInstanceId: null }),

    useSelectedInstanceForDraw: () => {
      const s = get();
      const selected = selectedInstanceId(s.boxes, s.polygons);
      if (!selected) return false;
      set({ instanceDrawMode: 'selected', forcedInstanceId: selected });
      return true;
    },

    startNewInstanceForDraw: () => {
      const s = get();
      const next = maxInstanceId(s.boxes, s.polygons) + 1;
      set({ instanceDrawMode: 'new', forcedInstanceId: next });
      return next;
    },

    generateBoxesFromInstances: () => {
      const s = get();
      const next = synthesizeInstanceBoxes(s.boxes, s.polygons);
      const generated = Math.max(0, next.length - s.boxes.length);
      const changed =
        generated > 0
        || next.some((b, i) => normalizeInstanceId(b.instance_id) !== normalizeInstanceId(s.boxes[i]?.instance_id));
      if (!changed) return 0;
      get().pushHistory();
      set({ boxes: next, dirtyAnnotations: true });
      return generated;
    },

    saveCurrentAnnotations: async (reviewToken) => {
      const {
        currentImageId, boxes, polygons, selectedExportFormats, saveSeverityAnnotations,
        images, labels, datasetVersion, savingAnnotations, rescanInProgress, detectCapture, emptyConfirmation,
      } = get();
      if (savingAnnotations || rescanInProgress) return false;
      if (currentImageId === null) return false;
      if ((selectedExportFormats || []).length === 0) {
        get().addToast('Select at least one export format before saving annotations.', 'warning');
        return false;
      }
      const needsClass = (shape: BoxAnnotation | PolygonAnnotation) =>
        !shape.label?.trim() || (labels.length > 0 && !labels.includes(shape.label));
      const boxIndex = boxes.findIndex(needsClass);
      const polygonIndex = polygons.findIndex(needsClass);
      if (boxIndex !== -1 || polygonIndex !== -1) {
        const [name, index, shape] = boxIndex !== -1
          ? ['Box', boxIndex, boxes[boxIndex]] as const
          : ['Polygon', polygonIndex, polygons[polygonIndex]] as const;
        const reason = shape.label?.trim() ? ` uses the unavailable class “${shape.label}”` : ' has no class';
        get().addToast(`${name} ${index + 1}${reason}. Assign a project label to every box and polygon before saving.`, 'warning');
        return false;
      }
      const capture = detectCapture?.imageId === currentImageId && detectCapture.datasetVersion === datasetVersion
        ? detectCapture : undefined;
      const reviewedEmpty = !boxes.length && !polygons.length && emptyConfirmation?.imageId === currentImageId
        && emptyConfirmation.datasetVersion === datasetVersion;
      if (reviewedEmpty && !emptyConfirmation.revision) {
        get().addToast('Wait for the empty-image confirmation to be verified, then save.', 'warning');
        return false;
      }
      if (emptyConfirmation && !reviewedEmpty) {
        get().addToast('The empty-image confirmation no longer applies to these annotations.', 'warning');
      }
      set({ savingAnnotations: true });
      try {
        let feedback: FeedbackSave | undefined;
        if (reviewedEmpty && !capture) {
          feedback = { request_id: emptyConfirmation.requestId, expected_revision: emptyConfirmation.revision!, reviewed_empty: true };
        }
        const effectiveBoxes = synthesizeInstanceBoxes(boxes, polygons);
        const classAssignments = Object.fromEntries([...boxes, ...polygons]
          .filter(shape => shape.feedbackClass && shape.feedbackClass !== 'unassigned'
            && capture?.displayedIds.includes(shape.id))
          .map(shape => [shape.id, shape.feedbackClass as 'default' | 'human']));
        const result = await api.saveAnnotations(
          currentImageId,
          toBackend(effectiveBoxes, polygons),
          selectedExportFormats,
          saveSeverityAnnotations,
          reviewToken,
          feedback,
          capture ? {
            batch_id: capture.batchId, displayed_ids: capture.displayedIds,
            canvas_ids: [...effectiveBoxes.map((shape, index) => index < boxes.length ? shape.id : null),
                         ...polygons.map(shape => shape.id)],
            drawn_ids: [...boxes, ...polygons].filter(shape => shape.feedbackDrawn).map(shape => shape.id),
            reviewed_empty: reviewedEmpty,
            ...(reviewedEmpty ? { empty_revision: emptyConfirmation.revision } : {}),
            ...(Object.keys(classAssignments).length ? { class_assignments: classAssignments } : {}),
            ...(capture.unresolvedIds?.length ? { unresolved_ids: capture.unresolvedIds } : {}),
            ...(capture.saveWithoutFeedback ? { skip_capture: true } : {}),
            ...(capture.retryAfterNetworkFailure ? { retry_after_network_failure: true } : {}),
          } : undefined,
        );
        const current = get();
        if (current.datasetVersion !== datasetVersion) return false;
        if (!result.success) throw new Error('Save was declined');
        if (result.feedback_warning) get().addToast(result.feedback_warning, 'warning');
        if (current.detectCapture === capture || current.emptyConfirmation === emptyConfirmation) {
          set(state => ({
            detectCapture: state.detectCapture === capture ? undefined : state.detectCapture,
            emptyConfirmation: state.emptyConfirmation === emptyConfirmation ? undefined : state.emptyConfirmation,
          }));
        }
        if (current.currentImageId !== currentImageId || current.boxes !== boxes || current.polygons !== polygons
            || current.selectedExportFormats !== selectedExportFormats || current.saveSeverityAnnotations !== saveSeverityAnnotations) {
          set({ ...invalidateIndex(), savingAnnotations: false });
          return false;
        }
        const relPath = images.find((img) => img.id === currentImageId)?.rel_path ?? '';
        const summary = summarizeImageFromShapes(currentImageId, relPath, boxes, polygons);
        const confirmed = new Set(result.confirmed_ids ?? []);
        const confirm = <T extends BoxAnnotation | PolygonAnnotation>(shape: T): T =>
          confirmed.has(shape.id) && shape.provenance
            ? { ...shape, provenance: { ...shape.provenance, human_confirmed: true } } : shape;
        const savedBoxes = confirmed.size ? boxes.map(confirm) : boxes;
        const savedPolygons = confirmed.size ? polygons.map(confirm) : polygons;
        const saved = snapshot(savedBoxes, savedPolygons);
        const invalidated = invalidateIndex();
        set((s) => ({
          dirtyAnnotations: false,
          savingAnnotations: false,
          boxes: savedBoxes,
          polygons: savedPolygons,
          ...invalidated,
          history: [saved],
          historyIndex: 0,
          reviewIndexByImageId: {
            ...s.reviewIndexByImageId,
            [currentImageId]: summary,
          },
        }));
        return true;
      } catch (err: unknown) {
        if (get().datasetVersion !== datasetVersion) return false;
        const failure = err as { friendlyMessage?: string; response?: { status?: number; data?: { detail?: { code?: string; message?: string } } } };
        const msg = failure.response?.data?.detail?.message ?? failure.friendlyMessage ?? 'Failed to save annotations';
        if (reviewedEmpty && ['EMPTY_CONFIRMATION_STALE', 'FEEDBACK_SAVE_RETRY'].includes(failure.response?.data?.detail?.code ?? '')) {
          set((state) => ({
            detectCapture: state.detectCapture === capture ? undefined : state.detectCapture,
            emptyConfirmation: state.emptyConfirmation === emptyConfirmation ? undefined : state.emptyConfirmation,
            savingAnnotations: false,
          }));
          get().addToast('The empty-image confirmation expired. Check the image and confirm again before recording an empty review.', 'warning');
          return false;
        }
        if (reviewToken && failure.response?.status === 409) {
          set({ ...invalidateIndex(), savingAnnotations: false });
          get().addToast('Review data changed. Check the image before saving again.', 'warning');
          return false;
        }
        if (capture && failure.response?.data?.detail?.code === 'FEEDBACK_SAVE_RETRY') {
          set((state) => ({
            detectCapture: state.detectCapture === capture ? { ...capture, saveWithoutFeedback: true } : state.detectCapture,
            savingAnnotations: false,
          }));
          get().addToast(msg, 'warning');
          return false;
        }
        if (capture && !failure.response) {
          set((state) => ({
            detectCapture: state.detectCapture === capture ? { ...capture, retryAfterNetworkFailure: true } : state.detectCapture,
          }));
        }
        get().addToast(msg, 'error');
        set({ savingAnnotations: false });
        return false;
      }
    },

    loadBoxesFromFiles: async () => {
      const { currentImageId } = get();
      if (currentImageId === null) return;
      set({ loadingAnnotations: true });
      try {
        const prev = get();
        const base = prev.history[0] ?? snapshot(prev.boxes, prev.polygons);
        const data = await api.loadBoxesFromFiles(currentImageId);
        if (get().datasetVersion !== prev.datasetVersion || get().currentImageId !== currentImageId) return;
        set(invalidateIndex());
        const { boxes } = fromBackend(data, get().labels);
        const loaded = snapshot(boxes, prev.polygons);
        set({
          boxes,
          polygons: prev.polygons,
          instanceDrawMode: 'auto',
          forcedInstanceId: null,
          dirtyAnnotations:
            annotationFingerprint(loaded.boxes, loaded.polygons) !==
            annotationFingerprint(base.boxes, base.polygons),
          detectCapture: undefined,
          history: [base, loaded],
          historyIndex: 1,
          loadingAnnotations: false,
          samPromptStack: [],
          samPreview: null,
          samPreviewPending: false,
          samEditTargetPolygonId: null,
          samEditTargetImageId: null,
        });
        get().addToast('Loaded boxes from annotation files.', 'success');
      } catch (err: unknown) {
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load boxes from files';
        get().addToast(msg, 'error');
        set({ loadingAnnotations: false });
      }
    },

    loadPolygonsFromFiles: async () => {
      const { currentImageId } = get();
      if (currentImageId === null) return;
      set({ loadingAnnotations: true });
      try {
        const prev = get();
        const base = prev.history[0] ?? snapshot(prev.boxes, prev.polygons);
        const data = await api.loadPolygonsFromFiles(currentImageId);
        if (get().datasetVersion !== prev.datasetVersion || get().currentImageId !== currentImageId) return;
        set(invalidateIndex());
        const { polygons } = fromBackend(data, get().labels);
        const loaded = snapshot(prev.boxes, polygons);
        set({
          boxes: prev.boxes,
          polygons,
          polygonVertexFocus: null,
          pendingPolygonMerge: null,
          emptyConfirmation: undefined,
          instanceDrawMode: 'auto',
          forcedInstanceId: null,
          dirtyAnnotations:
            annotationFingerprint(loaded.boxes, loaded.polygons) !==
            annotationFingerprint(base.boxes, base.polygons),
          detectCapture: undefined,
          history: [base, loaded],
          historyIndex: 1,
          loadingAnnotations: false,
          samPromptStack: [],
          samPreview: null,
          samPreviewPending: false,
          samEditTargetPolygonId: null,
          samEditTargetImageId: null,
        });
        get().addToast('Loaded polygons from annotation files.', 'success');
      } catch (err: unknown) {
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to load polygons from files';
        get().addToast(msg, 'error');
        set({ loadingAnnotations: false });
      }
    },

    generateBoxesFromMask: async () => {
      const { currentImageId } = get();
      if (currentImageId === null) return;
      set({ loadingAnnotations: true });
      try {
        const prev = get();
        const base = prev.history[0] ?? snapshot(prev.boxes, prev.polygons);
        const data = await api.generateBoxesFromMask(currentImageId);
        if (get().datasetVersion !== prev.datasetVersion || get().currentImageId !== currentImageId) return;
        set(invalidateIndex());
        const { boxes } = fromBackend(data, get().labels);
        for (const box of boxes) {
          if (!box.provenance || box.provenance.origin === 'unknown') {
            box.provenance = { origin: 'derived', ai_assisted: false, human_confirmed: true, human_modified: false };
          }
        }
        const generated = snapshot(boxes, prev.polygons);
        set({
          boxes,
          polygons: prev.polygons,
          instanceDrawMode: 'auto',
          forcedInstanceId: null,
          dirtyAnnotations:
            annotationFingerprint(generated.boxes, generated.polygons) !==
            annotationFingerprint(base.boxes, base.polygons),
          detectCapture: undefined,
          history: [base, generated],
          historyIndex: 1,
          loadingAnnotations: false,
          samPromptStack: [],
          samPreview: null,
          samPreviewPending: false,
        });
        get().addToast('Generated boxes from mask.', 'success');
      } catch (err: unknown) {
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to generate boxes from mask';
        get().addToast(msg, 'error');
        set({ loadingAnnotations: false });
      }
    },

    addBox: (boxData, proposalId) => {
      set((s) => {
        const inheritedId = selectedInstanceId(s.boxes, s.polygons);
        const forcedId = normalizeInstanceId(s.forcedInstanceId);
        const explicitId = normalizeInstanceId((boxData as { instance_id?: number }).instance_id);
        const nextId = maxInstanceId(s.boxes, s.polygons) + 1;
        let instance_id = explicitId;
        if (!instance_id) {
          if (s.instanceDrawMode === 'new') instance_id = forcedId;
          else if (s.instanceDrawMode === 'selected') instance_id = inheritedId ?? forcedId;
          else instance_id = nextId;
        }
        if (!instance_id) instance_id = nextId;
        const newBox: BoxAnnotation = {
          ...boxData,
          instance_id,
          severity: normalizeAttrValue((boxData as { severity?: string }).severity, s.defaultDrawSeverity),
          visibility: normalizeAttrValue((boxData as { visibility?: string }).visibility, s.defaultDrawVisibility),
          confidence: normalizeAttrValue((boxData as { confidence?: string }).confidence, s.defaultDrawConfidence),
          repair_condition: normalizeAttrValue((boxData as { repair_condition?: string }).repair_condition, DEFAULT_REPAIR_CONDITION),
          crack_type: normalizeAttrValue((boxData as { crack_type?: string }).crack_type, DEFAULT_CRACK_TYPE),
          needs_review: Boolean((boxData as { needs_review?: boolean }).needs_review ?? s.defaultDrawNeedsReview),
          candidate_classes: normalizeCandidateClasses((boxData as { candidate_classes?: string[] }).candidate_classes ?? s.defaultDrawCandidateClasses),
          review_status: normalizeReviewStatus((boxData as { review_status?: string }).review_status ?? s.defaultDrawReviewStatus),
          provenance: (boxData as BoxAnnotation).provenance ?? { origin: 'manual', ai_assisted: false, human_modified: false, human_confirmed: true },
          id: proposalId ?? uuid(),
          selected: false,
        };
        return {
          boxes: [...s.boxes, newBox],
          forcedInstanceId:
            s.instanceDrawMode === 'new'
              ? (forcedId ?? instance_id)
              : s.forcedInstanceId,
          dirtyAnnotations: true,
        };
      });
    },

    updateBox: (id, patch) => {
      set((s) => ({
        boxes: s.boxes.map((b) => (b.id === id ? markHumanModified({ ...b, ...patch }) : b)),
        dirtyAnnotations: true,
      }));
    },

    deleteBox: (id) => {
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.filter((b) => b.id !== id),
        dirtyAnnotations: true,
      }));
    },

    removeBoxesByIds: (ids) => {
      const idSet = new Set((ids || []).filter(Boolean));
      if (!idSet.size) return;
      const boxes = get().boxes;
      if (!boxes.some((b) => idSet.has(b.id))) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.filter((b) => !idSet.has(b.id)),
        dirtyAnnotations: true,
      }));
    },

    clearBoxes: () => {
      if (get().boxes.length === 0) return;
      get().pushHistory();
      set({
        boxes: [],
        dirtyAnnotations: true,
      });
    },

    addPolygon: (polyData, proposalId) => {
      set((s) => {
        const inheritedId = selectedInstanceId(s.boxes, s.polygons);
        const forcedId = normalizeInstanceId(s.forcedInstanceId);
        const explicitId = normalizeInstanceId((polyData as { instance_id?: number }).instance_id);
        const nextId = maxInstanceId(s.boxes, s.polygons) + 1;
        let instance_id = explicitId;
        if (!instance_id) {
          if (s.instanceDrawMode === 'new') instance_id = forcedId;
          else if (s.instanceDrawMode === 'selected') instance_id = inheritedId ?? forcedId;
          else instance_id = nextId;
        }
        if (!instance_id) instance_id = nextId;
        const newPoly: PolygonAnnotation = {
          ...polyData,
          instance_id,
          severity: normalizeAttrValue((polyData as { severity?: string }).severity, s.defaultDrawSeverity),
          visibility: normalizeAttrValue((polyData as { visibility?: string }).visibility, s.defaultDrawVisibility),
          confidence: normalizeAttrValue((polyData as { confidence?: string }).confidence, s.defaultDrawConfidence),
          repair_condition: normalizeAttrValue((polyData as { repair_condition?: string }).repair_condition, DEFAULT_REPAIR_CONDITION),
          crack_type: normalizeAttrValue((polyData as { crack_type?: string }).crack_type, DEFAULT_CRACK_TYPE),
          needs_review: Boolean((polyData as { needs_review?: boolean }).needs_review ?? s.defaultDrawNeedsReview),
          candidate_classes: normalizeCandidateClasses((polyData as { candidate_classes?: string[] }).candidate_classes ?? s.defaultDrawCandidateClasses),
          review_status: normalizeReviewStatus((polyData as { review_status?: string }).review_status ?? s.defaultDrawReviewStatus),
          provenance: (polyData as PolygonAnnotation).provenance ?? { origin: 'manual', ai_assisted: false, human_modified: false, human_confirmed: true },
          id: proposalId ?? uuid(),
          selected: false,
        };
        return {
          polygons: [...s.polygons, newPoly],
          forcedInstanceId:
            s.instanceDrawMode === 'new'
              ? (forcedId ?? instance_id)
              : s.forcedInstanceId,
          dirtyAnnotations: true,
        };
      });
    },

    updatePolygon: (id, patch) => {
      set((s) => ({
        polygons: s.polygons.map((p) => (p.id === id ? markHumanModified({ ...p, ...patch }) : p)),
        dirtyAnnotations: true,
      }));
    },

    deletePolygon: (id) => {
      get().pushHistory();
      set((s) => ({
        polygons: s.polygons.filter((p) => p.id !== id),
        dirtyAnnotations: true,
        pendingPolygonMerge:
          s.pendingPolygonMerge && (s.pendingPolygonMerge.sourceId === id || s.pendingPolygonMerge.targetId === id)
            ? null
            : s.pendingPolygonMerge,
        polygonVertexFocus:
          s.polygonVertexFocus?.id === id ? null : s.polygonVertexFocus,
        samEditTargetPolygonId:
          s.samEditTargetPolygonId === id ? null : s.samEditTargetPolygonId,
        samEditTargetImageId:
          s.samEditTargetPolygonId === id ? null : s.samEditTargetImageId,
      }));
    },

    deletePolygonVertex: (id, vi) => {
      const poly = get().polygons.find((p) => p.id === id);
      if (!poly || vi < 0 || vi >= poly.points.length) return;
      if (poly.points.length <= 3) return;
      const prevFocus = get().polygonVertexFocus;
      get().pushHistory();
      const pts = poly.points.filter((_, i) => i !== vi) as [number, number][];
      let nextFocus = prevFocus;
      if (prevFocus && prevFocus.id === id) {
        if (prevFocus.vi === vi) nextFocus = null;
        else if (prevFocus.vi > vi) nextFocus = { id, vi: prevFocus.vi - 1 };
      }
      set((s) => ({
        polygons: s.polygons.map((p) => (p.id === id ? { ...p, points: pts } : p)),
        dirtyAnnotations: true,
        polygonVertexFocus: nextFocus,
      }));
    },

    clearPolygons: () => {
      if (get().polygons.length === 0) return;
      get().pushHistory();
      set({
        polygons: [],
        pendingPolygonMerge: null,
        polygonVertexFocus: null,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
        dirtyAnnotations: true,
      });
    },

    setPolygonVertexFocus: (focus) => set({ polygonVertexFocus: focus }),

    deleteSelected: () => {
      const { boxes, polygons, polygonVertexFocus } = get();
      const hasSelected = boxes.some((b) => b.selected) || polygons.some((p) => p.selected);
      if (!hasSelected) return;
      get().pushHistory();
      const removedPolyIds = new Set(polygons.filter((p) => p.selected).map((p) => p.id));
      const editTargetRemoved = Boolean(
        get().samEditTargetPolygonId
        && removedPolyIds.has(get().samEditTargetPolygonId!),
      );
      set({
        boxes: boxes.filter((b) => !b.selected),
        polygons: polygons.filter((p) => !p.selected),
        dirtyAnnotations: true,
        pendingPolygonMerge: null,
        polygonVertexFocus:
          polygonVertexFocus && removedPolyIds.has(polygonVertexFocus.id)
            ? null
            : polygonVertexFocus,
        samEditTargetPolygonId:
          editTargetRemoved ? null : get().samEditTargetPolygonId,
        samEditTargetImageId:
          editTargetRemoved ? null : get().samEditTargetImageId,
      });
    },

    assignLabelToSelected: (label: string) => {
      const { boxes, polygons } = get();
      const touched =
        boxes.some((b) => b.selected && b.label !== label) ||
        polygons.some((p) => p.selected && p.label !== label);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (b.selected ? { ...b, label, feedbackClass: b.feedbackClass ? 'human' : undefined } : b)),
        polygons: s.polygons.map((p) => (p.selected ? { ...p, label, feedbackClass: p.feedbackClass ? 'human' : undefined } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignSeverityToSelected: (value: string) => {
      const next = normalizeAttrValue(value, DEFAULT_SEVERITY);
      const { boxes, polygons } = get();
      const inScope = instanceScope(boxes, polygons);
      const touched =
        boxes.some((b) => inScope(b) && normalizeAttrValue(b.severity, DEFAULT_SEVERITY) !== next) ||
        polygons.some((p) => inScope(p) && normalizeAttrValue(p.severity, DEFAULT_SEVERITY) !== next);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (inScope(b) ? { ...b, severity: next } : b)),
        polygons: s.polygons.map((p) => (inScope(p) ? { ...p, severity: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignVisibilityToSelected: (value: string) => {
      const next = normalizeAttrValue(value, DEFAULT_VISIBILITY);
      const { boxes, polygons } = get();
      const inScope = instanceScope(boxes, polygons);
      const touched =
        boxes.some((b) => inScope(b) && normalizeAttrValue(b.visibility, DEFAULT_VISIBILITY) !== next) ||
        polygons.some((p) => inScope(p) && normalizeAttrValue(p.visibility, DEFAULT_VISIBILITY) !== next);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (inScope(b) ? { ...b, visibility: next } : b)),
        polygons: s.polygons.map((p) => (inScope(p) ? { ...p, visibility: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignConfidenceToSelected: (value: string) => {
      const next = normalizeAttrValue(value, DEFAULT_CONFIDENCE);
      const { boxes, polygons } = get();
      const inScope = instanceScope(boxes, polygons);
      const touched =
        boxes.some((b) => inScope(b) && normalizeAttrValue(b.confidence, DEFAULT_CONFIDENCE) !== next) ||
        polygons.some((p) => inScope(p) && normalizeAttrValue(p.confidence, DEFAULT_CONFIDENCE) !== next);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (inScope(b) ? { ...b, confidence: next } : b)),
        polygons: s.polygons.map((p) => (inScope(p) ? { ...p, confidence: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignRepairConditionToSelected: (value: string) => {
      const next = normalizeAttrValue(value, DEFAULT_REPAIR_CONDITION);
      const { boxes, polygons } = get();
      const inScope = instanceScope(boxes, polygons);
      const touched =
        boxes.some((b) =>
          inScope(b) && isRepairClass(b.label) && normalizeAttrValue(b.repair_condition, DEFAULT_REPAIR_CONDITION) !== next,
        ) ||
        polygons.some((p) =>
          inScope(p) && isRepairClass(p.label) && normalizeAttrValue(p.repair_condition, DEFAULT_REPAIR_CONDITION) !== next,
        );
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (inScope(b) && isRepairClass(b.label) ? { ...b, repair_condition: next } : b)),
        polygons: s.polygons.map((p) => (inScope(p) && isRepairClass(p.label) ? { ...p, repair_condition: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignCrackTypeToSelected: (value: string) => {
      const next = normalizeAttrValue(value, DEFAULT_CRACK_TYPE);
      const { boxes, polygons } = get();
      const inScope = instanceScope(boxes, polygons);
      const touched =
        boxes.some((b) =>
          inScope(b) && isSealRepairClass(b.label) && normalizeAttrValue(b.crack_type, DEFAULT_CRACK_TYPE) !== next,
        ) ||
        polygons.some((p) =>
          inScope(p) && isSealRepairClass(p.label) && normalizeAttrValue(p.crack_type, DEFAULT_CRACK_TYPE) !== next,
        );
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (inScope(b) && isSealRepairClass(b.label) ? { ...b, crack_type: next } : b)),
        polygons: s.polygons.map((p) => (inScope(p) && isSealRepairClass(p.label) ? { ...p, crack_type: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignNeedsReviewToSelected: (value: boolean) => {
      const next = Boolean(value);
      const { boxes, polygons } = get();
      const touched =
        boxes.some((b) => b.selected && Boolean(b.needs_review) !== next) ||
        polygons.some((p) => p.selected && Boolean(p.needs_review) !== next);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (b.selected ? { ...b, needs_review: next } : b)),
        polygons: s.polygons.map((p) => (p.selected ? { ...p, needs_review: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignReviewStatusToSelected: (value: 'reviewed' | 'not_reviewed') => {
      const next = normalizeReviewStatus(value);
      const { boxes, polygons } = get();
      const touched =
        boxes.some((b) =>
          b.selected && (
            normalizeReviewStatus(b.review_status) !== next
            || (next === 'reviewed' && Boolean(b.needs_review))
          ),
        ) ||
        polygons.some((p) =>
          p.selected && (
            normalizeReviewStatus(p.review_status) !== next
            || (next === 'reviewed' && Boolean(p.needs_review))
          ),
        );
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) =>
          b.selected
            ? { ...b, review_status: next, needs_review: next === 'reviewed' ? false : b.needs_review }
            : b,
        ),
        polygons: s.polygons.map((p) =>
          p.selected
            ? { ...p, review_status: next, needs_review: next === 'reviewed' ? false : p.needs_review }
            : p,
        ),
        dirtyAnnotations: true,
      }));
    },

    assignCandidateClassesToSelected: (values: string[]) => {
      const next = normalizeCandidateClasses(values);
      const nextKey = next.join('|');
      const { boxes, polygons } = get();
      const touched =
        boxes.some((b) => b.selected && normalizeCandidateClasses(b.candidate_classes).join('|') !== nextKey) ||
        polygons.some((p) => p.selected && normalizeCandidateClasses(p.candidate_classes).join('|') !== nextKey);
      if (!touched) return;
      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (b.selected ? { ...b, candidate_classes: next } : b)),
        polygons: s.polygons.map((p) => (p.selected ? { ...p, candidate_classes: next } : p)),
        dirtyAnnotations: true,
      }));
    },

    assignInstanceIdToSelected: (instanceId: number) => {
      const targetId = normalizeInstanceId(instanceId);
      if (!targetId) return false;
      const { boxes, polygons } = get();
      const selectedId = selectedInstanceId(boxes, polygons);
      const touched =
        boxes.some((b) => b.selected && normalizeInstanceId(b.instance_id) !== targetId) ||
        polygons.some((p) => p.selected && normalizeInstanceId(p.instance_id) !== targetId);
      if (!touched) return false;

      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) => (b.selected ? { ...b, instance_id: targetId } : b)),
        polygons: s.polygons.map((p) => (p.selected ? { ...p, instance_id: targetId } : p)),
        forcedInstanceId:
          s.instanceDrawMode === 'selected' && selectedId ? targetId : s.forcedInstanceId,
        dirtyAnnotations: true,
      }));
      return true;
    },

    renameInstanceId: (sourceId: number, targetId: number) => {
      const source = normalizeInstanceId(sourceId);
      const target = normalizeInstanceId(targetId);
      if (!source || !target || source === target) return false;
      const { boxes, polygons } = get();
      const touched =
        boxes.some((b) => normalizeInstanceId(b.instance_id) === source) ||
        polygons.some((p) => normalizeInstanceId(p.instance_id) === source);
      if (!touched) return false;

      get().pushHistory();
      set((s) => ({
        boxes: s.boxes.map((b) =>
          normalizeInstanceId(b.instance_id) === source ? { ...b, instance_id: target } : b,
        ),
        polygons: s.polygons.map((p) =>
          normalizeInstanceId(p.instance_id) === source ? { ...p, instance_id: target } : p,
        ),
        forcedInstanceId:
          normalizeInstanceId(s.forcedInstanceId) === source ? target : s.forcedInstanceId,
        dirtyAnnotations: true,
      }));
      return true;
    },

    // ── Selection ─────────────────────────────────────────────────────────

    selectInstance: (instanceId: number) => {
      const targetId = normalizeInstanceId(instanceId);
      if (!targetId) return false;
      const { boxes, polygons } = get();
      const found =
        boxes.some((b) => normalizeInstanceId(b.instance_id) === targetId) ||
        polygons.some((p) => normalizeInstanceId(p.instance_id) === targetId);
      if (!found) return false;

      set((s) => ({
        boxes: s.boxes.map((b) => ({
          ...b,
          selected: normalizeInstanceId(b.instance_id) === targetId,
        })),
        polygons: s.polygons.map((p) => ({
          ...p,
          selected: normalizeInstanceId(p.instance_id) === targetId,
        })),
        polygonVertexFocus: null,
      }));
      return true;
    },

    selectBox: (id, additive = false) => {
      set((s) => ({
        boxes: s.boxes.map((b) =>
          additive
            ? b.id === id ? { ...b, selected: !b.selected } : b
            : { ...b, selected: b.id === id },
        ),
        polygons: additive ? s.polygons : s.polygons.map((p) => ({ ...p, selected: false })),
        polygonVertexFocus: null,
      }));
    },

    selectPolygon: (id, additive = false) => {
      set((s) => ({
        polygons: s.polygons.map((p) =>
          additive
            ? p.id === id ? { ...p, selected: !p.selected } : p
            : { ...p, selected: p.id === id },
        ),
        boxes: additive ? s.boxes : s.boxes.map((b) => ({ ...b, selected: false })),
        polygonVertexFocus: null,
      }));
    },

    selectAllBoxes: () => {
      set((s) => ({
        boxes: s.boxes.map((b) => ({ ...b, selected: true })),
        polygons: s.polygons.map((p) => ({ ...p, selected: false })),
        polygonVertexFocus: null,
      }));
    },

    selectAllPolygons: () => {
      set((s) => ({
        polygons: s.polygons.map((p) => ({ ...p, selected: true })),
        boxes: s.boxes.map((b) => ({ ...b, selected: false })),
        polygonVertexFocus: null,
      }));
    },

    selectAllAnnotations: () => {
      set((s) => ({
        boxes: s.boxes.map((b) => ({ ...b, selected: true })),
        polygons: s.polygons.map((p) => ({ ...p, selected: true })),
        polygonVertexFocus: null,
      }));
    },

    splitPolygonAtVertices: (id, firstVertex, secondVertex) => {
      const idx = get().polygons.findIndex((p) => p.id === id);
      if (idx < 0) return false;
      const poly = get().polygons[idx];
      const split = splitClosedPolygon(poly.points, firstVertex, secondVertex);
      if (!split) return false;

      get().pushHistory();
      set((s) => {
        const next = s.polygons.map((p) => ({ ...p, points: [...p.points] as [number, number][] }));
        const newInstanceId = maxInstanceId(s.boxes, s.polygons) + 1;
        next[idx] = {
          ...next[idx],
          points: split.first,
          selected: true,
        };
        next.splice(idx + 1, 0, {
          id: uuid(),
          points: split.second,
          label: poly.label,
          instance_id: newInstanceId,
          severity: poly.severity,
          visibility: poly.visibility,
          confidence: poly.confidence,
          repair_condition: poly.repair_condition,
          crack_type: poly.crack_type,
          needs_review: poly.needs_review,
          candidate_classes: normalizeCandidateClasses(poly.candidate_classes),
          review_status: normalizeReviewStatus(poly.review_status),
          selected: false,
        });

        return {
          polygons: next.map((p, i) => ({ ...p, selected: i === idx })),
          detectCapture: markUnresolved(s.detectCapture, poly.id),
          dirtyAnnotations: true,
          polygonVertexFocus: null,
          pendingPolygonMerge: null,
        };
      });
      return true;
    },

    setPendingPolygonMerge: (candidate) => set({ pendingPolygonMerge: candidate }),

    confirmPendingPolygonMerge: () => {
      const pending = get().pendingPolygonMerge;
      if (!pending) return false;

      const sourceIndex = get().polygons.findIndex((p) => p.id === pending.sourceId);
      const targetIndex = get().polygons.findIndex((p) => p.id === pending.targetId);
      if (sourceIndex < 0 || targetIndex < 0) {
        set({ pendingPolygonMerge: null });
        return false;
      }

      const sourcePoly = get().polygons[sourceIndex];
      const targetPoly = get().polygons[targetIndex];
      if (sourceIndex === targetIndex) {
        const mergedPoints = weldSinglePolygonVertices(
          sourcePoly.points,
          pending.sourceVertexIndex,
          pending.targetVertexIndex,
        );
        if (!mergedPoints) {
          set({ pendingPolygonMerge: null });
          return false;
        }

        get().pushHistory();
        set((s) => ({
          polygons: s.polygons.map((p) =>
            p.id === pending.sourceId
              ? { ...p, points: mergedPoints, selected: true }
              : { ...p, selected: false },
          ),
          dirtyAnnotations: true,
          polygonVertexFocus: null,
          pendingPolygonMerge: null,
        }));
        return true;
      }

      const mergedPoints = stitchClosedPolygons(
        sourcePoly.points,
        targetPoly.points,
        pending.sourceVertexIndex,
        pending.targetVertexIndex,
      );
      if (!mergedPoints) {
        set({ pendingPolygonMerge: null });
        return false;
      }

      get().pushHistory();
      set((s) => {
        const next = s.polygons.map((p) => ({ ...p, points: [...p.points] as [number, number][] }));
        const src = next.findIndex((p) => p.id === pending.sourceId);
        const dst = next.findIndex((p) => p.id === pending.targetId);
        if (src < 0 || dst < 0 || src === dst) {
          return { pendingPolygonMerge: null };
        }

        const srcPoly = next[src];
        const dstPoly = next[dst];
        const keep = Math.min(src, dst);
        const drop = Math.max(src, dst);
        const keepBase = keep === dst ? dstPoly : srcPoly;

        next[keep] = {
          ...keepBase,
          points: mergedPoints,
          label: dstPoly.label || srcPoly.label,
          instance_id: keepBase.instance_id ?? dstPoly.instance_id ?? srcPoly.instance_id,
          selected: true,
        };
        next.splice(drop, 1);

        return {
          polygons: next.map((p, i) => ({ ...p, selected: i === keep })),
          detectCapture: markUnresolved(s.detectCapture, pending.sourceId, pending.targetId),
          dirtyAnnotations: true,
          polygonVertexFocus: null,
          pendingPolygonMerge: null,
        };
      });
      return true;
    },

    clearSelection: () => {
      set((s) => ({
        boxes: s.boxes.map((b) => ({ ...b, selected: false })),
        polygons: s.polygons.map((p) => ({ ...p, selected: false })),
        polygonVertexFocus: null,
      }));
    },

    // ── History ───────────────────────────────────────────────────────────

    pushHistory: () => {
      const { history, historyIndex, boxes, polygons, detectCapture } = get();
      // Discard any redo states beyond current index
      const truncated = history.slice(0, historyIndex + 1);
      const snap = snapshot(boxes, polygons, detectCapture);
      const newHistory = [...truncated, snap].slice(-MAX_HISTORY);
      set({ history: newHistory, historyIndex: newHistory.length - 1 });
    },

    undo: () => {
      const { history, historyIndex } = get();
      if (historyIndex <= 0) return;
      const newIndex = historyIndex - 1;
      const snap = history[newIndex];
      const base = history[0];
      const emptyConfirmation = get().emptyConfirmation;
      if (emptyConfirmation && (snap.boxes.length || snap.polygons.length)) {
        get().addToast('The empty-image confirmation no longer applies to these annotations.', 'warning');
      }
      set({
        boxes: snap.boxes.map((b) => ({ ...b })),
        polygons: snap.polygons.map((p) => ({ ...p, points: [...p.points] as [number, number][] })),
        historyIndex: newIndex,
        detectCapture: snap.detectCapture,
        emptyConfirmation: !snap.boxes.length && !snap.polygons.length ? emptyConfirmation : undefined,
        dirtyAnnotations:
          annotationFingerprint(snap.boxes, snap.polygons) !==
          annotationFingerprint(base.boxes, base.polygons),
        polygonVertexFocus: null,
      });
    },

    redo: () => {
      const { history, historyIndex } = get();
      if (historyIndex >= history.length - 1) return;
      const newIndex = historyIndex + 1;
      const snap = history[newIndex];
      const base = history[0];
      const emptyConfirmation = get().emptyConfirmation;
      if (emptyConfirmation && (snap.boxes.length || snap.polygons.length)) {
        get().addToast('The empty-image confirmation no longer applies to these annotations.', 'warning');
      }
      set({
        boxes: snap.boxes.map((b) => ({ ...b })),
        polygons: snap.polygons.map((p) => ({ ...p, points: [...p.points] as [number, number][] })),
        historyIndex: newIndex,
        detectCapture: snap.detectCapture,
        emptyConfirmation: !snap.boxes.length && !snap.polygons.length ? emptyConfirmation : undefined,
        dirtyAnnotations:
          annotationFingerprint(snap.boxes, snap.polygons) !==
          annotationFingerprint(base.boxes, base.polygons),
        polygonVertexFocus: null,
      });
    },

    // ── UI ────────────────────────────────────────────────────────────────

    setActiveTool: (tool) =>
      set({
        activeTool: tool,
        persistentTool: null,
        polygonVertexFocus: null,
        ...(tool === 'smart'
          ? {}
          : {
              samEditTargetPolygonId: null,
              samEditTargetImageId: null,
            }),
      }),

    enterTemporarySelect: () =>
      set((s) => {
        if (s.persistentTool !== null) return {};
        if (s.activeTool === 'select') return {};
        return {
          activeTool: 'select',
          persistentTool: s.activeTool,
          polygonVertexFocus: null,
        };
      }),

    exitTemporarySelect: () =>
      set((s) => {
        if (s.persistentTool === null) return {};
        return { activeTool: s.persistentTool, persistentTool: null };
      }),

    toggleMaskOverlay: () => set((s) => ({ showMaskOverlay: !s.showMaskOverlay })),

    toggleBoxOverlay: () => set((s) => ({ showBoxOverlay: !s.showBoxOverlay })),

    setShowShortcutsHelp: (show) => set({ showShortcutsHelp: show }),


    // ── Viewport ──────────────────────────────────────────────────────────

    setZoom: (zoom, cx, cy) => {
      const clamped = Math.min(20, Math.max(0.1, zoom));
      if (cx !== undefined && cy !== undefined) {
        // Zoom towards (cx, cy) in stage coordinates
        const prev = get().zoom;
        const { panX, panY } = get();
        const scale = clamped / prev;
        const newPanX = cx - scale * (cx - panX);
        const newPanY = cy - scale * (cy - panY);
        set({ zoom: clamped, panX: newPanX, panY: newPanY });
      } else {
        set({ zoom: clamped });
      }
    },

    setPan: (x, y) => set({ panX: x, panY: y }),

    fitToWindow: (canvasW, canvasH) => {
      const { currentImageDetail } = get();
      if (!currentImageDetail) return;
      const { width, height } = currentImageDetail;
      if (!width || !height) return;

      const scaleX = canvasW / width;
      const scaleY = canvasH / height;
      const zoom = Math.min(scaleX, scaleY) * 0.95; // slight padding

      const panX = (canvasW - width * zoom) / 2;
      const panY = (canvasH - height * zoom) / 2;

      set({ zoom, panX, panY });
    },

    // ── AI ────────────────────────────────────────────────────────────────

    loadAIStatus: async () => {
      try {
        const status = await api.getAIStatus();
        set((state) => {
          const runnerChanged =
            state.aiStatus?.model !== status.model
            || state.aiStatus?.loaded_model?.generation !== status.loaded_model?.generation
            || (Boolean(state.aiStatus?.loaded) && !status.loaded);
          return {
            aiStatus: status,
            ...(runnerChanged
              ? {
                  samEditTargetPolygonId: null,
                  samEditTargetImageId: null,
                  samPromptStack: [],
                  samPreview: null,
                  samPreviewPending: false,
                }
              : {}),
          };
        });
      } catch {
        set({ aiStatus: null })
      }
    },

    setAIConfig: (cfg) =>
      set({
        aiConfig: cfg,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
      }),

    addSamPromptPoint: (sign, x, y) =>
      set((s) => ({
        samPromptStack: [...s.samPromptStack, { x, y, sign }],
      })),

    popLastSamPromptPoint: () =>
      set((s) => {
        const nextStack = s.samPromptStack.slice(0, -1);
        return {
          samPromptStack: nextStack,
          samPreview: nextStack.length === 0 ? null : s.samPreview,
        };
      }),

    clearSamPromptPoints: () =>
      set({
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
      }),

    // ── Smart tool (magic-wand) ───────────────────────────────────────────

    clearSamPreview: () =>
      set({
        samPreview: null,
        samPreviewPending: false,
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
      }),

    beginSamPolygonEdit: (polygonId) => {
      const state = get();
      if (
        state.currentImageId === null
        || !state.polygons.some((polygon) => polygon.id === polygonId)
      ) {
        return false;
      }
      set({
        activeTool: 'smart',
        persistentTool: null,
        samEditTargetPolygonId: polygonId,
        samEditTargetImageId: state.currentImageId,
        samPromptStack: [],
        samPreview: null,
        samPreviewPending: false,
        samPreviewSeq: state.samPreviewSeq + 1,
      });
      return true;
    },

    runSamPreview: async () => {
      const datasetVersion = get().datasetVersion;
      const {
        currentImageId,
        currentImageDetail,
        samPromptStack,
        samPreview,
        aiStatus,
        activeTool,
        samEditTargetPolygonId,
        samEditTargetImageId,
      } = get();
      if (activeTool !== 'smart') return;
      if (currentImageId === null) return;
      const supportsInteractive =
        aiStatus?.supports_interactive_prompt ?? aiStatus?.supports_prompt ?? false;
      const supportsPoint =
        aiStatus?.supports_point_prompt ?? aiStatus?.supports_prompt ?? false;
      const supportsBox =
        aiStatus?.supports_box_prompt ?? aiStatus?.supports_prompt ?? false;
      const modelName = (aiStatus?.model ?? '').toLowerCase();
      const isSam3 = modelName.includes('sam 3') || modelName.includes('sam3');
      const supportsNativeInteractive = supportsInteractive && !isSam3;
      if (!aiStatus?.loaded || !supportsPoint) return;
      if (samPromptStack.length === 0) {
        set({
          samPreview: null,
          samPreviewPending: false,
          samEditTargetPolygonId: null,
          samEditTargetImageId: null,
        });
        return;
      }
      const editTargetPolygonId =
        samEditTargetImageId === currentImageId
        && samEditTargetPolygonId
        && get().polygons.some((polygon) => polygon.id === samEditTargetPolygonId)
          ? samEditTargetPolygonId
          : undefined;
      if (samEditTargetPolygonId && !editTargetPolygonId) {
        set({ samEditTargetPolygonId: null, samEditTargetImageId: null });
      }

      const seq = get().samPreviewSeq + 1;
      set({ samPreviewSeq: seq, samPreviewPending: true });

      const positivePromptPoints = samPromptStack
        .filter((p) => p.sign === 1)
        .map((p) => [Math.round(p.x), Math.round(p.y)] as [number, number]);
      const negativePromptPoints = samPromptStack
        .filter((p) => p.sign === 0)
        .map((p) => [Math.round(p.x), Math.round(p.y)] as [number, number]);

      const previousPreviewBox = (() => {
        if (supportsNativeInteractive || !supportsBox) return undefined;
        if (!samPreview || samPreview.imageId !== currentImageId || samPreview.points.length < 3) {
          return undefined;
        }
        if (samPreview.promptCount === undefined || samPreview.promptCount >= samPromptStack.length) {
          return undefined;
        }
        let minX = Number.POSITIVE_INFINITY;
        let minY = Number.POSITIVE_INFINITY;
        let maxX = Number.NEGATIVE_INFINITY;
        let maxY = Number.NEGATIVE_INFINITY;
        for (const [x, y] of samPreview.points) {
          minX = Math.min(minX, x);
          minY = Math.min(minY, y);
          maxX = Math.max(maxX, x);
          maxY = Math.max(maxY, y);
        }
        for (const [x, y] of positivePromptPoints) {
          minX = Math.min(minX, x);
          minY = Math.min(minY, y);
          maxX = Math.max(maxX, x);
          maxY = Math.max(maxY, y);
        }
        if (!Number.isFinite(minX) || !Number.isFinite(minY) || maxX <= minX || maxY <= minY) {
          return undefined;
        }
        const imgW = currentImageDetail?.width ?? 0;
        const imgH = currentImageDetail?.height ?? 0;
        const span = Math.max(maxX - minX, maxY - minY);
        const imageScale = Math.max(imgW, imgH);
        const pad = Math.max(12, Math.min(96, Math.max(span * 0.12, imageScale * 0.025)));
        const left = Math.floor(imgW > 0 ? Math.max(0, minX - pad) : minX - pad);
        const top = Math.floor(imgH > 0 ? Math.max(0, minY - pad) : minY - pad);
        const right = Math.ceil(imgW > 0 ? Math.min(imgW - 1, maxX + pad) : maxX + pad);
        const bottom = Math.ceil(imgH > 0 ? Math.min(imgH - 1, maxY + pad) : maxY + pad);
        if (right <= left || bottom <= top) return undefined;
        return [
          left,
          top,
          right,
          bottom,
        ] as [number, number, number, number];
      })();

      const prompt = {
        boxes: previousPreviewBox ? [previousPreviewBox] : undefined,
        box_prompt_labels: previousPreviewBox ? [1 as const] : undefined,
        positive_points: positivePromptPoints,
        negative_points: negativePromptPoints,
      };

      try {
        // SAM1/2 use true mask-logit refinement. SAM3 does not expose mask
        // refinement, so the previous preview box above acts as the anchor.
        const result = await api.predict(currentImageId, prompt, { interactive: supportsNativeInteractive });
        const latest = get();
        // Drop stale responses (newer request, image change, or tool switch).
        if (
          seq !== latest.samPreviewSeq
          || datasetVersion !== latest.datasetVersion
          || latest.currentImageId !== currentImageId
          || latest.activeTool !== 'smart'
        ) {
          if (
            seq === latest.samPreviewSeq
            && latest.samEditTargetPolygonId === editTargetPolygonId
          ) {
            set({ samEditTargetPolygonId: null, samEditTargetImageId: null });
          }
          return;
        }

        const rawPolygons = (result.polygons || []) as [number, number][][];
        if (!rawPolygons.length) {
          set({
            samPreview: null,
            samPreviewPending: false,
            samEditTargetPolygonId: null,
            samEditTargetImageId: null,
          });
          return;
        }

        // A prediction mask can rasterize into disconnected polygons. Prefer
        // the component containing the user's positive prompt rather than an
        // unrelated larger component.
        const sorted = orderSamPreviewPolygons(rawPolygons, positivePromptPoints);
        const primary = sorted[0];
        const extras = sorted.slice(1);
        const scores = result.scores || [];
        const primaryScore =
          typeof scores[0] === 'number' && Number.isFinite(scores[0]) ? scores[0] : undefined;

        set({
          samPreview: {
            points: primary,
            extras: extras.length ? extras : undefined,
            imageId: currentImageId,
            seq,
            promptCount: samPromptStack.length,
            score: primaryScore,
            runtime: result.provenance,
            editTargetPolygonId,
          },
          samPreviewPending: false,
        });
      } catch (err: unknown) {
        // Drop stale errors; surface fresh ones as a toast.
        if (seq !== get().samPreviewSeq) return;
        set({
          samPreviewPending: false,
          samEditTargetPolygonId: null,
          samEditTargetImageId: null,
        });
        if (isStaleAIPredictionError(err)) return;
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Smart prediction failed';
        get().addToast(msg, 'error', 3000);
      }
    },

    commitSamPreview: (label) => {
      const {
        samPreview,
        defaultDrawLabel,
        polygons,
        currentImageId,
        samEditTargetPolygonId,
        samEditTargetImageId,
      } = get();
      if (!samPreview || samPreview.points.length < 3) return false;
      const editTarget =
        samPreview.editTargetPolygonId
        && samPreview.editTargetPolygonId === samEditTargetPolygonId
        && samEditTargetImageId === currentImageId
        && samPreview.imageId === currentImageId
          ? polygons.find((polygon) => polygon.id === samEditTargetPolygonId)
          : undefined;
      get().pushHistory();
      const finalLabel = (label ?? defaultDrawLabel ?? '').toString();
      const origin = editTarget?.provenance?.origin ?? 'ai';
      const provenance: AnnotationProvenance = {
        origin, ai_assisted: true,
        model_id: safeModelId(samPreview.runtime?.model),
        model_version: samPreview.runtime?.version_id ?? null,
        initial_score: samPreview.score ?? null,
        human_modified: Boolean(editTarget),
        human_confirmed: true,
      };
      if (editTarget) {
        set((s) => ({ polygons: s.polygons.map((p) => p.id === editTarget.id ? { ...p, points: samPreview.points, label: finalLabel || p.label, provenance } : p), dirtyAnnotations: true }));
      } else {
        const instance_id = maxInstanceId(get().boxes, get().polygons) + 1;
        get().addPolygon({ points: samPreview.points, label: finalLabel, provenance, instance_id });
      }
      set({
        samPreview: null,
        samPreviewPending: false,
        samPromptStack: [],
        samEditTargetPolygonId: null,
        samEditTargetImageId: null,
      });
      return true;
    },

    // ── Settings ──────────────────────────────────────────────────────────

    setSettings: async (s: Settings) => {
      try {
        const saved = await api.saveSettings(s);
        const maskChanged = JSON.stringify(get().settings.mask) !== JSON.stringify(saved.mask);
        set({ settings: saved, ...(maskChanged && get().datasetPath ? invalidateIndex() : {}) });
      } catch (err: unknown) {
        const msg = (err as { friendlyMessage?: string })?.friendlyMessage ?? 'Failed to save settings';
        get().addToast(msg, 'error');
      }
    },

    setSelectedExportFormats: (formats: string[]) => {
      const normalized = (formats || [])
        .map((f) => (f ?? '').toString().trim())
        .filter(Boolean)
      const hasVoc = normalized.includes('voc') || normalized.includes('voc_bbox') || normalized.includes('voc_seg')
      const cleaned = Array.from(new Set(normalized.filter((f) => f !== 'voc_bbox' && f !== 'voc_seg')))
      if (hasVoc && !cleaned.includes('voc')) {
        cleaned.push('voc')
      }
      set({ selectedExportFormats: cleaned })
    },
    setSaveSeverityAnnotations: (value: boolean) => set({ saveSeverityAnnotations: Boolean(value) }),
    rebaselineCurrentHistory: () => {
      const { boxes, polygons } = get();
      const base = snapshot(boxes, polygons);
      set({ history: [base], historyIndex: 0, dirtyAnnotations: false });
    },

    // ── Toasts ────────────────────────────────────────────────────────────

    addToast: (message, severity = 'info', duration = 3500) => {
      const id = uuid();
      set((s) => ({ toasts: [...s.toasts, { id, message, severity, duration }] }));
      if (duration > 0) {
        setTimeout(() => get().removeToast(id), duration);
      }
    },

    removeToast: (id) =>
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
  })),
);

declare global {
  interface Window {
    __crackToLabelStore?: typeof useStore;
  }
}

function normalizeProvenance(value: unknown): AnnotationProvenance {
  const raw = (value && typeof value === 'object') ? value as Partial<AnnotationProvenance> : {};
  const origins = new Set(['manual', 'ai', 'imported', 'derived', 'unknown']);
  const origin = origins.has(String(raw.origin ?? 'unknown')) ? String(raw.origin) as AnnotationProvenance['origin'] : 'unknown';
  const score = typeof raw.initial_score === 'number' && Number.isFinite(raw.initial_score) ? raw.initial_score : null;
  return { origin, ai_assisted: Boolean(raw.ai_assisted), model_id: raw.model_id ?? null, model_version: raw.model_version ?? null, initial_score: score, human_modified: Boolean(raw.human_modified), human_confirmed: raw.human_confirmed ?? null };
}

const isDevRuntime = Boolean((import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV);

if (isDevRuntime && typeof window !== 'undefined') {
  window.__crackToLabelStore = useStore;
}

// ─── Convenience selectors ─────────────────────────────────────────────────────

export const selectCurrentIndex = (s: AppStore): number =>
  s.currentImageId === null
    ? -1
    : selectFilteredImages(s).findIndex((img) => img.id === s.currentImageId);

let _filteredImagesCacheImagesRef: ImageInfo[] | null = null;
let _filteredImagesCacheIndexRef: Record<number, ReviewImageSummary> | null = null;
let _filteredImagesCacheFilterKey = '';
let _filteredImagesCacheResult: ImageInfo[] = [];

function _filterKey(filters: AnnotationFilterState): string {
  return JSON.stringify(filters);
}

export const selectFilteredImages = (s: AppStore): ImageInfo[] => {
  const key = _filterKey(s.reviewFilters);
  if (
    _filteredImagesCacheImagesRef === s.images
    && _filteredImagesCacheIndexRef === s.reviewIndexByImageId
    && _filteredImagesCacheFilterKey === key
  ) {
    return _filteredImagesCacheResult;
  }
  const filtered = s.images.filter((img) => imageMatchesFilters(img, s.reviewIndexByImageId[img.id], s.reviewFilters));
  _filteredImagesCacheImagesRef = s.images;
  _filteredImagesCacheIndexRef = s.reviewIndexByImageId;
  _filteredImagesCacheFilterKey = key;
  _filteredImagesCacheResult = filtered;
  return filtered;
};

export const selectCanUndo = (s: AppStore): boolean => s.historyIndex > 0;
export const selectCanRedo = (s: AppStore): boolean => s.historyIndex < s.history.length - 1;
export const selectHasUnsavedChanges = (s: AppStore): boolean => hasUnsavedChangesFromState(s);

export const selectSelectedBoxes = (s: AppStore): BoxAnnotation[] =>
  s.boxes.filter((b) => b.selected);

export const selectSelectedPolygons = (s: AppStore): PolygonAnnotation[] =>
  s.polygons.filter((p) => p.selected);

export const selectHasSelection = (s: AppStore): boolean =>
  s.boxes.some((b) => b.selected) || s.polygons.some((p) => p.selected);


export function comparisonBlocker(s: AppStore): string | null {
  if (s.polygonDraft || s.pendingPolygonMerge) return 'Finish or cancel the polygon in Annotator first.';
  if (s.samPromptStack.length || s.samPreview || s.samPreviewPending || s.samEditTargetPolygonId)
    return 'Finish or clear Smart prompts and previews in Annotator first.';
  if (s.rescanInProgress || s.savingAnnotations || s.loadingImage || s.loadingAnnotations || s.runningPrediction)
    return 'Wait for the current operation to finish.';
  return null;
}
