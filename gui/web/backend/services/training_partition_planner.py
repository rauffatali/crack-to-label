"""Explicit bounded partition analysis, review and publication.

Analysis is advisory and cached only by a sealed population and settings.
Freeze reopens the authoritative snapshot and checks the exact proposal.
"""
from collections import OrderedDict
from io import BytesIO
from threading import RLock, Lock

from core.trainer import partition_planning as planning, partition_store as store
from core.trainer.materialized_snapshot import load_materialized_snapshot
from core.trainer.paths import resolve_training_root

_LOCK=RLock()
_WORK=Lock()
_FEATURE_CACHE=OrderedDict()
_PROPOSALS=OrderedDict()
MAX_FEATURES=2
MAX_PROPOSALS=4


def _retain(cache,key,value,limit):
    with _LOCK:
        cache[key]=value
        cache.move_to_end(key)
        while len(cache)>limit:cache.popitem(last=False)


def _cached(cache,key):
    with _LOCK:
        value=cache.get(key)
        if value is not None:cache.move_to_end(key)
        return value


def _review(value,records):
    keys={row["id"] for row in records}
    if set(value)!= {"merges","manual_roles","manual_groups","dismissed"}:
        planning.fail("Invalid review contract.")
    for name in ("merges","dismissed"):
        pairs=value[name]
        if len(pairs)>2000:planning.fail("Too many reviewed pairs.")
        if any(len(pair)!=2 or pair[0]==pair[1] or not set(pair)<=keys for pair in pairs):
            planning.fail("Unknown reviewed member.")
        value[name]=[list(pair) for pair in sorted({tuple(sorted(pair)) for pair in pairs})]
    if set(map(tuple,value["merges"])) & set(map(tuple,value["dismissed"])):
        planning.fail("A pair cannot be both merged and dismissed.")
    if len(value["manual_roles"])>planning.MAX_MEMBERS or len(value["manual_groups"])>planning.MAX_MEMBERS:
        planning.fail("Too many manual assignments.")
    return value


def _summary(plan):
    assignments=plan["proposal"]["assignments"]
    return {key:plan[key] for key in ("partition_id","population_snapshot_id","training_snapshot_id","test_snapshot_id","settings")} | {
        "counts":plan["proposal"]["counts"],"target_counts":plan["proposal"]["target_counts"],
        "train_member_ids":[key for key,role in assignments.items() if role=="train"],
        "validation_member_ids":[key for key,role in assignments.items() if role=="validation"],
        "test_member_ids":[key for key,role in assignments.items() if role=="test"],
        "excluded_member_ids":[key for key,role in assignments.items() if role=="excluded"]}


def listing(project,scope):
    plans=[] if project is None else store.list_plans(project)
    roles,_=store.reservations(plans)
    return {"project_scope":scope,"items":[_summary(plan) for plan in plans],"roles":roles}


def get_plan(project,partition_id):
    for plan in store.list_plans(project):
        if plan["partition_id"]==partition_id:return plan
    planning.fail("Frozen partition not found.","partition_not_found")


def analyze(project,snapshot_id,settings,review):
    planning.validate_settings(settings)
    if not _WORK.acquire(blocking=False):
        planning.fail("Another partition analysis is active.","partition_busy")
    try:
        # Seed/ratios/assignment method do not affect image features.
        feature_settings={key:value for key,value in settings.items() if key not in
                          ("policy","method","seed","validation_percent","test_percent","dhash_distance",
                           "ahash_distance","similarity_mae_ppm")}
        feature_key=planning.digest([project.scope_id,snapshot_id,feature_settings])
        cached=_cached(_FEATURE_CACHE,feature_key)
        reused=cached is not None
        if cached is None:
            snapshot=load_materialized_snapshot(resolve_training_root(project=project),snapshot_id)
            records,features=store.extract_records(snapshot,settings,with_features=True)
            _retain(_FEATURE_CACHE,feature_key,(snapshot,records,features),MAX_FEATURES)
        else:
            snapshot,records,features=cached
        review=_review(review,records)
        proposal=planning.assign(records,settings,merges=review["merges"],manual_roles=review["manual_roles"],manual_groups=review["manual_groups"])
        # Enforce existing frozen reservations even in previews; no silent
        # migration from an old plan to a new one.
        old_ids,old_hashes=store.reservations(store.list_plans(project))
        for row in records:
            role=proposal["assignments"][row["id"]]
            if any(previous is not None and previous!=role for previous in
                   (old_ids.get(row["id"]),old_hashes.get(row["image_sha256"]))):
                planning.fail("Proposal conflicts with existing frozen roles. Reuse the saved plan or select unassigned data.",
                              "partition_membership_conflict")
        screen=store.screen_similarity(records,features,settings,proposal["assignments"]) if settings["visual_similarity"] else {
            "enabled":False,"pairs":[],"high_count":0,"review_count":0,"complete":False,"comparisons":0,
            "complete_within_threshold":False,"cross_split_only":True}
        pair_index={tuple(pair) for pair in review["dismissed"]}
        for pair in screen["pairs"]:
            pair["reviewed_false_positive"]=tuple(sorted(pair["members"])) in pair_index
        result={"project_scope":project.scope_id,"snapshot_id":snapshot_id,"settings":settings,
                "proposal":proposal,"members":records,"screen":screen,"review":review}
        analysis_id=planning.digest(result)
        _retain(_PROPOSALS,analysis_id,(snapshot,result),MAX_PROPOSALS)
        return {**result,"analysis_id":analysis_id,"reused_features":reused}
    finally:_WORK.release()


def freeze(project,analysis_id,confirmed):
    value=_cached(_PROPOSALS,analysis_id)
    if value is None or value[1]["project_scope"]!=project.scope_id:
        planning.fail("Analysis expired. Reopen the frozen population and analyze again.","partition_stale")
    _,result=value
    plan=store.freeze(project,result["snapshot_id"],result["members"],result["proposal"],
                      result["settings"],review_confirmed=confirmed,screen=result["screen"],review=result["review"])
    return _summary(plan)


def thumbnail(project,analysis_id,member_id):
    value=_cached(_PROPOSALS,analysis_id)
    if value is None or value[1]["project_scope"]!=project.scope_id:
        planning.fail("Analysis expired.","partition_stale")
    snapshot,_=value
    member=next((m for m in snapshot.manifest.members if m.stable_image_id==member_id),None)
    if member is None:planning.fail("Unknown image.","partition_not_found")
    from PIL import Image,ImageOps
    descriptor,_=store._member_files(snapshot,member)
    with Image.open(BytesIO(store._read_asset(snapshot,descriptor))) as original:
        image=ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((360,240),Image.Resampling.LANCZOS)
        buffer=BytesIO()
        image.save(buffer,format="JPEG",quality=80)
    return buffer.getvalue()
