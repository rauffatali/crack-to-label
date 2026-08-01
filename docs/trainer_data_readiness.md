# Trainer Data Readiness

## Annotation domains

Trainer Phase 1B exposes two strict, non-merging annotation sources:

- `app_output` — annotations saved or confirmed inside Crack to Label under the
  canonical app output domain;
- `source_dataset` — annotations distributed with the dataset and discovered
  only through the established source resolver.

The active source is a mounted-page choice. The frontend keeps separate local
selection sets for both sources and considers only the active set. No combined
mode exists because no cross-domain conflict policy has been approved.

## App candidates

The app inventory includes meaningful canonical content records, explicit
confirmed-empty records, and stale or invalid review metadata tied to prior app
work. Images never saved in the app are excluded, as are images represented
only by source annotations.

App selection eligibility continues to require current digest-bound approval.
Approved annotations and confirmed-empty records are selectable. Draft,
review-incomplete, unresolved-label, stale-approval, and conflicting records
remain visible when tied to prior work but are not selectable. Source
annotations cannot satisfy app approval.

## Source candidates

The source inventory uses `find_source_annotation_files()` and never the output
or editable resolver. It covers already-supported singular/plural masks, YOLO
boxes and polygons, COCO boxes and polygons, and Pascal VOC boxes/masks across
supported split-aware layouts.

Read-only validation checks image/annotation readability, stable image
association, duplicate-basename ambiguity, class resolution, geometry bounds,
and representation availability. A candidate state is:

- `selectable` — at least one valid supported representation;
- `selectable_with_warning` — valid, with a safe warning such as multiple
  source formats whose future model-specific choice is deferred;
- `ineligible` — unreadable, ambiguous, unsupported, unresolved, or invalid.

Representations are summarized as boxes, polygons, masks, or confirmed empty.
Full geometry, image bytes, and mask arrays are not returned by the readiness
API. Phase 1C model-specific compatibility resolves stable IDs on the backend
against the current inventory.

## Detection planning compatibility

YOLO11 Detection applies a second, model-specific classification without
replacing generic readiness:

- `compatible`: explicit class-resolved boxes or confirmed-empty negative;
- `compatible_with_warning`: boxes will be derived from valid instance
  polygons, or duplicate alternate representations are deliberately ignored;
- `incompatible`: generic readiness failed, labels/geometry are unresolved,
  the candidate is stale/unknown, or its representation lacks safe detection
  instance semantics.

Each result carries stable reason codes and one provenance:
`EXPLICIT_BOX`, `DERIVED_FROM_POLYGON`, `DERIVED_FROM_INSTANCE_MASK`, or
`CONFIRMED_EMPTY`. Derived-mask provenance is reserved but unused in this
phase. A readable source binary mask is still semantically ambiguous: the
source resolver establishes neither target class nor whether connected regions
are distinct objects. The conservative policy rejects it with
`AMBIGUOUS_SEMANTIC_MASK`; it does not invent a class or split components.

Compatibility uses stable candidate IDs rather than frontend annotation
payloads, builds one request-local complete inventory, deduplicates IDs and
alternate exports, and paginates returned per-image results. Select All and
First N continue to work across off-screen readiness pages. No persistent
compatibility cache exists.

## Ordering, pages, and selection

Candidate ordering is normalized relative-path ascending, ordering version 1.
The stable ID is a SHA-256 digest of that normalized relative identity, keeping
split-aware duplicate basenames distinct.

Readiness pages contain at most the requested bounded page size. `Select all`
and `Select first N` call a read-only selection calculation over the complete
ordered inventory, not the visible page. Ineligible records are skipped.
`Select first N` accepts positive integers only. When N exceeds availability,
the implementation selects every available candidate and explicitly reports
the smaller available count. Clear selection affects only the active source.

Selection is temporary intent for a future draft. It never grants/revokes
approval, imports source annotations, writes metadata, creates a split,
snapshot, run, or registry entry, invokes an adapter/executor, loads a model or
checkpoint, or acquires compute. `can_start_training` remains false.

## Viewport and freshness

Only the candidate body scrolls. The source choices show their independent
candidate totals using bounded source-specific readiness requests. Empty
sources omit metrics, selection controls, and the candidate viewport; a source
with candidates but no selectable items keeps its diagnostic rows while
omitting controls that cannot act.

Candidates render as a responsive image-card grid using auto-filled columns
with a 13.75rem minimum. Wide layouts show four or five cards per row, medium
layouts reduce naturally, and narrow layouts show one or two without
horizontal overflow. The grid grows only to a responsive bounded maximum and
then owns vertical scrolling. Pagination keeps the DOM and lazy thumbnail
requests bounded while complete-set selection remains independent of the
visible page. `Select first N` initializes to the smaller of 100 and the active
source's selectable total and keeps source-specific input values.

Each source/page request supersedes older in-flight requests. A refreshed
visible item that is no longer selectable is removed from the corresponding
local selected-ID set. All readiness will be revalidated again before a future
snapshot.

Candidate identity is image-first in the UI: the existing safe image-ID
thumbnail API supplies a lazy, aspect-preserving card preview, while filename
and parent-folder/split context distinguish duplicate basenames. Checkbox and
readiness badge positions remain consistent on every card. Only the bounded
readiness page is rendered, and a preview failure shows a placeholder without
making a candidate ineligible. The Training data header has no combined count;
the Training candidates heading places available and non-zero selected totals
at the right. A single compact toolbar aligns bulk actions left and the
validated Select-first group right, stacking both groups on narrow screens.

The New Training panel stays mounted across Trainer sub-tab changes, preserving
the active annotation source plus each source's local selected IDs, page, and
Select-first value without a rescan. A Trainer unmount/full reload resets that
local preference, so loading another dataset through Setup cannot inherit stale
source or selection state. This presentation lifecycle does not change
approval, eligibility, ordering, full-inventory selection, or freshness rules.

## Phase 1D-A integrity use

Snapshot planning resolves every selected stable ID against a new complete
current readiness inventory. Only `compatible` and
`compatible_with_warning` model-specific candidates may enter the split;
selected incompatible candidates block planning and remain available to the
existing Remove incompatible workflow. Test-split and duplicate-content
exclusions are explicit specification records rather than silent count
changes.

For app candidates, the current content record now also carries deterministic
per-class instance counts. Existing annotation and class-map digests remain
authoritative, and the selected approval record receives its own semantic
digest. For source candidates, planning reads only the chosen existing source
annotation and hashes it without mutation. Image content is SHA-256 hashed
without decoding. Shared annotation files and repeated paths are hashed only
once per request.

The finalized specification records candidate image, annotation, readiness,
and approval digests. Any later annotation/source file/image/approval/readiness
change alters the recomputed semantic value and makes the mounted finalized
specification stale. It is never repaired silently. Candidate readiness and
snapshot planning still do not import source annotations or write app output.

## Phase 1D-B materialization revalidation

Materialization never treats the mounted finalized value as fresh by
assumption. Before creating staging it rebuilds the authoritative readiness
inventory and model-specific compatibility for the selected source, then
compares the complete semantic specification. It repeats that comparison after
copying and before promotion. Changed image bytes, annotations, approval
records, class map, parameters, split membership, checkpoint reference, or
conversion policy therefore fail safely.

Only stable IDs already frozen into a valid Phase 1D-A specification can be
resolved. App and source domains remain separate. App approval and
confirmed-empty semantics are unchanged, and source annotations remain
read-only. Canonical annotations are written only into the disposable staging
snapshot; no source annotation or app output is modified.

The materializer physically copies each selected image, verifies its source
digest during copy, verifies the destination digest, and retains conversion
provenance in the snapshot annotation and provenance manifest. See
`docs/trainer_snapshot_materialization.md` for lifecycle and integrity details.
