"""Project-owned immutable partition manifests over sealed snapshots.

No source files or training registry are edited. A plan is published only
after both derived snapshots have been verified. Existing snapshot and
training evidence remain unchanged. Reservations are permanent in v1.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
import math
import os
import re
import stat
import tempfile

from core.storage import ownership, paths
from . import partition_planning as planning
from . import materialized_snapshot as materialized
from . import materialization as engine
from . import snapshot_spec as specs
from .paths import resolve_training_root, snapshot_base, snapshot_publication_lock
from .training_run_paths import _read_file as read_bounded

MAX_PLANS = 32
MAX_MANIFEST_BYTES = 16 << 20
MAX_SCREEN_PAIRS = 1_000_000
MAX_REVIEW_PAIRS = 200
ID = re.compile(r"[0-9a-f]{64}\Z")


def _sha(value):
    return type(value) is str and ID.fullmatch(value) is not None


def _member_files(snapshot, member):
    descriptors={d.relative_path:d for d in snapshot.manifest.files}
    return descriptors[member.image_path], descriptors[member.annotation_path]


def _read_asset(snapshot, descriptor):
    value=materialized._read_file(snapshot.path / descriptor.relative_path)
    materialized._verify_file_bytes(value,descriptor)
    return value


def _capture_tags(image, settings):
    date=gps=None
    try:
        exif=image.getexif()
        raw=exif.get(36867) or exif.get(306)
        if not raw:
            raw=exif.get_ifd(34665).get(36867)
        if isinstance(raw,str):
            date=datetime.strptime(raw[:19],"%Y:%m:%d %H:%M:%S")
        data=exif.get_ifd(34853)
        def coord(items, direction):
            value=sum(float(v)/60**i for i,v in enumerate(items))
            return -value if direction in ("S","W") else value
        if data.get(1) in ("N","S") and data.get(3) in ("E","W"):
            lat,lon=coord(data[2],data[1]),coord(data[4],data[3])
            if math.isfinite(lat) and math.isfinite(lon) and abs(lat)<=90 and abs(lon)<=180:
                places=settings["gps_decimals"]
                gps=(round(lat,places),round(lon,places))
    except (ValueError,TypeError,KeyError,AttributeError,ZeroDivisionError,OverflowError,OSError):
        pass
    return date,gps


def extract_records(snapshot, settings, *, with_screen=False, with_features=False):
    """Derive features from exact sealed bytes, not advisory scan signatures."""
    planning.validate_settings(settings)
    import numpy as np
    from PIL import Image,ImageOps,ImageDraw
    from scipy.ndimage import label as components
    if not 3<=len(snapshot.manifest.members)<=planning.MAX_MEMBERS:
        planning.fail("Select 3 to 10000 approved images for partition analysis.")
    descriptors={d.relative_path:d for d in snapshot.manifest.files}
    rows,features={},{}
    numeric,dated=defaultdict(list),defaultdict(list)
    for member in snapshot.manifest.members:
        key=member.stable_image_id
        img=descriptors[member.image_path]
        ann=materialized.decode_json(_read_asset(snapshot,descriptors[member.annotation_path]))
        size=(ann["image"]["width"],ann["image"]["height"])
        w,h=size
        labels=defaultdict(list)
        counts=Counter({"images":1,"empty":int(member.approval_state=="confirmed_empty"),
                        f"geometry_pixels:2^{(w*h).bit_length()}":1,
                        "geometry_aspect:"+("landscape" if w>h else "portrait" if w<h else "square"):1})
        semantics=ann["semantics"]
        # Count boxes and polygon records separately. A paired box/polygon
        # must not be reported as two objects; use named instance IDs when
        # available. Otherwise disclose geometry-record counts.
        seen=set()
        for kind in ("boxes","polygons"):
            for item in semantics[kind]:
                cls=item["label"]
                counts["class_images:"+cls]=1
                instance=item.get("instance_id")
                if type(instance) is int and instance>0:
                    token=(cls,instance)
                    if token not in seen:
                        counts["instances:"+cls]+=1
                        seen.add(token)
                else:
                    # Zero means no stable instance identity. Do not collapse
                    # every unlinked box or ring into a single fake instance.
                    counts["unlinked_"+kind+":"+cls]+=1
                if kind=="polygons":
                    labels[cls].append(item["geometry"])
        for group in semantics.get("coco_instance_groups",[]):
            counts["coco_instances:"+group["label"]]+=1
        if settings["morphology"] and labels:
            if w*h>32_000_000:
                planning.fail("Native mask analysis exceeds 32 megapixels; disable morphology or choose a smaller population.", "partition_geometry_limit")
            for cls,polygons in labels.items():
                raster=Image.new("1",size)
                draw=ImageDraw.Draw(raster)
                for polygon in polygons:
                    draw.polygon([tuple(math.floor(float(v)) for v in point) for point in polygon],fill=1)
                mask=np.asarray(raster,dtype=bool)
                n=int(mask.sum())
                counts["foreground_pixels:"+cls]=n
                counts["components:"+cls]=int(components(mask,structure=np.ones((3,3),dtype=bool))[1])
                counts["foreground_ppm:"+cls]=round(1_000_000*n/(w*h))
        path=member.normalized_source_path
        hints=[]
        parent,stem=str(Path(path).parent).replace(os.sep,"/"),Path(path).stem
        # Split folder names are a role, not acquisition evidence. Avoid
        # inadvertently treating all flat images/ as one acquisition.
        if settings["parent_folder"]:
            folder_parts=[part for part in parent.split("/") if part.casefold() not in
                          ("images","image",".","train","training","val","valid","validation","test","testing")]
            if folder_parts:
                hints.append("folder:"+"/".join(folder_parts))
        if settings["filename_prefix"]:
            parts=stem.split(settings["separator"])
            if len(parts)>settings["prefix_tokens"]:
                hints.append("filename:"+parent+"/"+settings["separator"].join(parts[:settings["prefix_tokens"]]))
        rows[key]={"id":key,"path":path,"image_sha256":img.sha256,
                   "annotation_sha256":member.annotation_semantic_digest,
                   "raw_identity":member.expected_raw_identity,"features":dict(counts),"group_keys":hints}
        if settings["capture_metadata"] or settings["continuity"] or settings["visual_similarity"]:
            with Image.open(BytesIO(_read_asset(snapshot,img))) as source:
                if settings["capture_metadata"]:
                    date,gps=_capture_tags(source,settings)
                    if date and gps:
                        hints.append("gps:"+planning.digest([date.date().isoformat(),*gps])[:24])
                    elif date:
                        dated[parent].append((date,key))
                if settings["continuity"] or settings["visual_similarity"]:
                    gray=ImageOps.exif_transpose(source).convert("L")
                    vector=np.asarray(gray.resize((64,36),Image.Resampling.BILINEAR),dtype=np.uint8)
                    small=np.asarray(gray.resize((9,8),Image.Resampling.BILINEAR))
                    ah=np.asarray(gray.resize((8,8),Image.Resampling.BILINEAR))
                    dhash=int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes(),"big")
                    ahash=int.from_bytes(np.packbits(ah>=ah.mean()).tobytes(),"big")
                    features[key]=(vector,dhash,ahash)
        if settings["continuity"]:
            match=re.fullmatch(r"(.*?)([0-9]+)([^0-9]*)",stem)
            if match:
                numeric[(parent,match[1],match[3])].append((int(match[2]),key))
    for sequence,items in sorted(numeric.items()):
        run=0
        prior=None
        for number,key in sorted(items):
            if prior is not None:
                last,previous=prior
                a,b=(features[x][0].astype(np.float32).reshape(-1)/255 for x in (previous,key))
                mae=float(np.abs(a-b).mean())
                centered_a,centered_b=a-a.mean(),b-b.mean()
                denominator=float(np.linalg.norm(centered_a)*np.linalg.norm(centered_b))
                corr=float(np.dot(centered_a,centered_b)/denominator) if denominator else (1.0 if mae==0 else 0.0)
                if number-last>settings["numeric_gap"] or mae*1e6>=settings["boundary_mae_ppm"] or corr*1e6<=settings["boundary_correlation_ppm"]:
                    run+=1
            rows[key]["group_keys"].append("continuity:"+planning.digest([*sequence,run])[:24])
            prior=number,key
    for parent,items in sorted(dated.items()):
        run=0
        prior=None
        for date,key in sorted(items):
            if prior is not None and (date-prior).total_seconds()>settings["capture_gap_seconds"]:
                run+=1
            rows[key]["group_keys"].append("capture:"+planning.digest([parent,run])[:24])
            prior=date
    result=[rows[k] for k in sorted(rows)]
    if with_features:return result,features
    if not with_screen:return result
    screen=screen_similarity(result,features,settings) if settings["visual_similarity"] else {
        "pairs":[],"high_count":0,"review_count":0,"complete":False,"enabled":False,"comparisons":0}
    return result,screen


def screen_similarity(records,features,settings,assignments=None):
    """Bounded dHash bucket screen, complete <=7 only if uncapped.

    Supporting aHash and pixel-MAE signals rank candidates for human review;
    neither similarity nor missing candidates prove scene independence.
    """
    import numpy as np
    buckets=defaultdict(list)
    rows={r["id"]:r for r in records}
    pairs=[]
    high=total=checks=0
    complete=True
    for key in sorted(features):
        vec,dh,ah=features[key]
        candidates=set()
        for i in range(8):
            candidates.update(buckets[i,(dh>>(i*8))&255])
        for other in sorted(candidates):
            checks+=1
            if checks>MAX_SCREEN_PAIRS:
                complete=False
                break
            if assignments is not None and (assignments[key]==assignments[other] or
                    "excluded" in (assignments[key],assignments[other])):continue
            if rows[key]["image_sha256"]==rows[other]["image_sha256"]:continue
            v2,d2,a2=features[other]
            hd=(dh^d2).bit_count()
            if hd>settings["dhash_distance"]:continue
            ad=(ah^a2).bit_count()
            mae=float(np.abs(vec.astype(np.int16)-v2.astype(np.int16)).mean()/255)
            tier="high" if hd<=4 and ad<=settings["ahash_distance"] and mae*1e6<=settings["similarity_mae_ppm"] else "review"
            total+=1
            high+=tier=="high"
            item={"members":[other,key],"dhash_distance":hd,"ahash_distance":ad,
                  "mae_ppm":round(mae*1_000_000),"tier":tier}
            rank=(tier!="high",hd,item["mae_ppm"],other,key)
            pairs.append((rank,item))
            if len(pairs)>2*MAX_REVIEW_PAIRS:
                pairs=sorted(pairs,key=lambda x:x[0])[:MAX_REVIEW_PAIRS]
        if not complete:break
        for i in range(8):
            buckets[i,(dh>>(8*i))&255].append(key)
    return {"pairs":[item for _,item in sorted(pairs,key=lambda x:x[0])[:MAX_REVIEW_PAIRS]],
            "high_count":high,"review_count":total,"complete":complete,
            "enabled":True,"comparisons":min(checks,MAX_SCREEN_PAIRS),
            "threshold":settings["dhash_distance"],"complete_within_threshold":complete and settings["dhash_distance"]<=7,
            "cross_split_only":assignments is not None}


def _base(project):
    return resolve_training_root(project=project)/"partitions"/"v1"


def _check_manifest(value,scope,expected):
    if (type(value) is not dict or set(value)!={"schema_version","project_scope","partition_id","population_snapshot_id",
        "training_snapshot_id","test_snapshot_id","settings","members","proposal","screen","review"} or
        value["schema_version"]!=1 or value["project_scope"]!=scope or value["partition_id"]!=expected or
        not all(_sha(value[k]) for k in ("partition_id","population_snapshot_id","training_snapshot_id","test_snapshot_id")) or
        planning.digest({k:v for k,v in value.items() if k!="partition_id"})!=expected):
        planning.fail("Frozen partition manifest failed identity validation.","partition_corrupt")
    planning.validate_settings(value["settings"])
    members=value["members"]
    assignments=value["proposal"]["assignments"]
    if (type(members) is not list or not 3<=len(members)<=planning.MAX_MEMBERS or
        any(not isinstance(m,dict) or not all(_sha(m.get(k)) for k in ("id","image_sha256","annotation_sha256","raw_identity")) for m in members) or
        len({m["id"] for m in members})!=len(members) or set(assignments)!={m["id"] for m in members} or
        any(role not in (*planning.ROLES,"excluded") for role in assignments.values())):
        planning.fail("Invalid frozen membership.","partition_corrupt")
    if Counter(assignments.values())!={k:v for k,v in value["proposal"]["counts"].items() if v}:
        planning.fail("Invalid frozen counts.","partition_corrupt")
    # Verify atomicity, including identical content, on every retained read.
    hashes={}
    for member in members:
        role=assignments[member["id"]]
        old=hashes.setdefault(member["image_sha256"],role)
        if old!=role:planning.fail("Exact duplicate crosses a frozen role.","partition_corrupt")
    group_ids=[]
    for group in value["proposal"]["groups"]:
        group_ids.extend(group["members"])
        if any(assignments[k]!=group["role"] for k in group["members"]):
            planning.fail("Frozen atomicity failed.","partition_corrupt")
    if sorted(group_ids)!=sorted(assignments):
        planning.fail("Invalid frozen groups.","partition_corrupt")
    return value


def list_plans(project):
    base=_base(project)
    info=paths.inspect_path(base)
    if info is None:return []
    paths.directory_identity(base)
    files=sorted(base.iterdir())
    if len(files)>MAX_PLANS:
        planning.fail("Partition manifest capacity exceeded.","partition_corrupt")
    result=[]
    for path in files:
        if path.suffix!=".json" or not _sha(path.stem):
            planning.fail("Unexpected partition storage entry; inspect it before proceeding.","partition_corrupt")
        try:
            encoded=read_bounded(path,MAX_MANIFEST_BYTES)
            value=materialized.decode_json(encoded)
            if materialized.canonical_json(value)!=encoded:
                planning.fail("Noncanonical partition manifest.","partition_corrupt")
            result.append(_check_manifest(value,project.scope_id,path.stem))
        except planning.PartitionError:raise
        except (ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
            raise planning.PartitionError("partition_corrupt","Partition manifest could not be verified.") from exc
    return result


def reservations(plans):
    ids,hashes={},{}
    for plan in plans:
        for member in plan["members"]:
            role=plan["proposal"]["assignments"][member["id"]]
            for index,key in ((ids,member["id"]),(hashes,member["image_sha256"])):
                if index.setdefault(key,role)!=role:
                    planning.fail("Conflicting frozen partition roles.","partition_corrupt")
    return ids,hashes


def reserved_ids(project):
    ids,_=reservations(list_plans(project))
    return {key for key,role in ids.items() if role in ("test","excluded")}


def assert_training_allowed(project,snapshot,roles, *, admission=None, dataset_guard=None):
    if any(item.relative_path == "composition.json" for item in snapshot.manifest.files):
        from .adaptation import (
            CompositionEligibilityError, assert_composition_current, assert_current_roles, composition_eligibility,
        )
        from . import preparation_diagnostics
        from .composition_snapshot import read_receipt
        from .dataset_composition import CompositionError

        try:
            receipt = read_receipt(snapshot)
            assert_current_roles(project, receipt)
            if admission is None:
                assert_composition_current(project, receipt)
            else:
                admission.enter_context(composition_eligibility(project, receipt, dataset_guard=dataset_guard))
        except CompositionEligibilityError as exc:
            error = planning.PartitionError("composition_eligibility_changed", str(exc))
            raise preparation_diagnostics.composition_input_failure(error, exc) from exc
        except CompositionError as exc:
            planning.fail(str(exc), "partition_membership_conflict")
    plans=list_plans(project)
    if not plans:return
    by_id,by_hash=reservations(plans)
    descriptors={d.relative_path:d for d in snapshot.manifest.files}
    for member in snapshot.manifest.members:
        role=roles.get(member.stable_image_id)
        for expected in (by_id.get(member.stable_image_id),by_hash.get(descriptors[member.image_path].sha256)):
            if expected is not None and (expected not in ("train","validation") or role!=expected):
                planning.fail("Selected image conflicts with a frozen partition role. Reuse its training split.",
                              "partition_membership_conflict")


def assert_plan_allowed(project,plan, *, admission=None, dataset_guard=None):
    # Fast no-plan path: do not add another deep snapshot read to the normal
    # Trainer admission or alter historical evidence.
    wire=plan.to_dict()
    from .training_continuation import continuation_of
    from .training_initialization import parent_of
    if not (parent_of(wire) or continuation_of(wire)) and not list_plans(project):return
    snapshot=materialized.load_materialized_snapshot(resolve_training_root(project=project),wire["snapshot_id"])
    split=wire["split_plan"]
    roles={key:role for role,field in (("train","train_member_ids"),("validation","validation_member_ids")) for key in split[field]}
    assert_training_allowed(project,snapshot,roles, admission=admission, dataset_guard=dataset_guard)


def _subset(root,parent,ids):
    """Derive an independent seal from verified immutable parent bytes."""
    wanted=set(ids)
    selected=tuple(m for m in parent.spec.members if m.stable_image_id in wanted)
    if not selected or len(selected)!=len(wanted):planning.fail("Invalid snapshot subset.")
    original=parent.spec
    summary=specs._summary_for(selected,original.class_map)
    digest=specs._semantic_digest(schema_version=original.schema_version,
        raw_identity_schema_version=original.raw_identity_schema_version,
        class_map_digest_value=original.class_map_digest,class_map=original.class_map,members=selected,summary=summary)
    spec=replace(original,members=selected,summary=summary,spec_id=digest,spec_digest=digest)
    specs.validate_snapshot_spec(spec)
    members=[m for m in parent.manifest.members if m.stable_image_id in wanted]
    descriptors={d.relative_path:d for d in parent.manifest.files}
    base=snapshot_base(root)
    paths.ensure_directory(base/".staging")
    stage=Path(tempfile.mkdtemp(prefix="partition-",dir=base/".staging"))
    info=paths.inspect_path(stage)
    owner=(info.st_dev,info.st_ino)
    try:
        files=[]
        for member in members:
            for name in (member.image_path,member.annotation_path):
                descriptor=descriptors[name]
                engine._write_file(stage/name,_read_asset(parent,descriptor))
                files.append(descriptor)
        engine._write_file(stage/"spec.json",materialized.canonical_json(spec.to_dict()))
        files.append(engine._descriptor(stage,"spec.json"))
        manifest=materialized.build_manifest(spec,members,files)
        engine._write_file(stage/"manifest.json",materialized.canonical_json(manifest.to_dict()))
        engine._verify_produced(stage,manifest.snapshot_id)
        final=base/manifest.snapshot_id
        if paths.inspect_path(final) is not None:
            existing=materialized.verify_snapshot_directory(final,manifest.snapshot_id)
            if existing.manifest!=manifest or existing.spec!=spec:
                planning.fail("Existing subset conflicts with derived snapshot.","partition_corrupt")
            return existing
        os.rename(stage,final)
        stage=None
        ownership.sync_directory(base)
        return engine._verify_produced(final,manifest.snapshot_id)
    finally:
        if stage is not None and not engine._cleanup_stage(stage,owner):
            planning.fail("Partition staging could not be removed safely.","partition_corrupt")


def freeze(project,snapshot_id,records,proposal,settings,*,review_confirmed=False,screen=None,review=None):
    if review_confirmed is not True:
        planning.fail("Explicitly confirm reviewed groups, exclusions and limitations.")
    review=review or {"merges":[],"manual_roles":{},"manual_groups":{},"dismissed":[]}
    expected=planning.assign(records,settings,merges=review["merges"],
        manual_roles=review["manual_roles"],manual_groups=review["manual_groups"])
    if expected!=proposal:planning.fail("Partition proposal changed. Analyze again.")
    root=resolve_training_root(project=project)
    with engine._root_lock(root),snapshot_publication_lock(root):
        parent=materialized.load_materialized_snapshot(root,snapshot_id)
        if any(item.relative_path == "composition.json" for item in parent.manifest.files):
            planning.fail("A composed snapshot already has frozen roles.")
        descriptors={d.relative_path:d for d in parent.manifest.files}
        expected_members={m.stable_image_id:(descriptors[m.image_path].sha256,m.annotation_semantic_digest,
                         m.expected_raw_identity,m.normalized_source_path) for m in parent.manifest.members}
        if expected_members!={r["id"]:(r["image_sha256"],r["annotation_sha256"],r["raw_identity"],r["path"]) for r in records}:
            planning.fail("Analyzed population differs from the verified snapshot.","partition_stale")
        existing=list_plans(project)
        by_id,by_hash=reservations(existing)
        for record in records:
            role=proposal["assignments"][record["id"]]
            for old in (by_id.get(record["id"]),by_hash.get(record["image_sha256"])):
                if old is not None and old!=role:
                    planning.fail("A previously frozen partition already assigns this image to another role.","partition_membership_conflict")
        for plan in existing:
            if (plan["population_snapshot_id"]==snapshot_id and plan["settings"]==settings
                    and plan["proposal"]==proposal and plan["members"]==records
                    and plan["screen"]==(screen or {}) and plan["review"]==review):
                materialized.load_materialized_snapshot(root,plan["training_snapshot_id"])
                materialized.load_materialized_snapshot(root,plan["test_snapshot_id"])
                return plan
        if len(existing)>=MAX_PLANS:
            planning.fail("Maximum 32 immutable partition plans reached.","partition_capacity")
        train=_subset(root,parent,[k for k,v in proposal["assignments"].items() if v in ("train","validation")])
        test=_subset(root,parent,[k for k,v in proposal["assignments"].items() if v=="test"])
        value={"schema_version":1,"project_scope":project.scope_id,"population_snapshot_id":snapshot_id,
               "training_snapshot_id":train.manifest.snapshot_id,"test_snapshot_id":test.manifest.snapshot_id,
               "settings":settings,"members":records,"proposal":proposal,"screen":screen or {},"review":review}
        partition_id=planning.digest(value)
        value["partition_id"]=partition_id
        for plan in existing:
            if plan["partition_id"]==partition_id:return plan
        if len(existing)>=MAX_PLANS:
            planning.fail("Maximum 32 immutable partition plans reached.","partition_capacity")
        encoded=materialized.canonical_json(value)
        if len(encoded)>MAX_MANIFEST_BYTES:planning.fail("Partition metadata exceeds 16 MiB.","partition_capacity")
        _check_manifest(value,project.scope_id,partition_id)
        base=_base(project)
        paths.ensure_directory(base)
        owner=paths.directory_identity(base)
        # Write pending outside manifest namespace; the atomic rename is the
        # sole publication point. Failure can leave only orphan sealed subsets.
        fd,name=tempfile.mkstemp(prefix=".partition-",suffix=".pending",dir=base.parent)
        pending=Path(name)
        file_info=os.fstat(fd)
        pending_identity=(file_info.st_dev,file_info.st_ino)
        try:
            with os.fdopen(fd,"wb") as stream:
                stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            target=base/(partition_id+".json")
            if paths.directory_identity(base)!=owner or paths.inspect_path(target) is not None:
                planning.fail("Partition storage changed during publication.","partition_corrupt")
            os.rename(pending,target)
            ownership.sync_directory(base)
        finally:
            remaining=paths.inspect_path(pending)
            if remaining is not None and stat.S_ISREG(remaining.st_mode) and (remaining.st_dev,remaining.st_ino)==pending_identity:
                pending.unlink()
        return value
