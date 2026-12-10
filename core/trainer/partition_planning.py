"""Versioned, deterministic three-way partition planning.

Inspired by Benchmarking semantic_split_governance_v2 and OD-R1.
Grouping is established before assignment. Group integrity is never relaxed
to attain requested ratios; heuristics are evidence, not acquisition truth.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import re
from .dataset_split_plan import canonical_json

ROLES = ("train", "validation", "test")
MAX_MEMBERS = 10000
DEFAULT_SETTINGS = {
    "schema_version": 1, "policy": "generate", "method": "balanced",
    "seed": 42, "validation_percent": 10, "test_percent": 10,
    "filename_prefix": False, "separator": "_", "prefix_tokens": 1,
    "continuity": False, "numeric_gap": 1, "boundary_mae_ppm": 250000,
    "boundary_correlation_ppm": -100000, "capture_metadata": True,
    "capture_gap_seconds": 30, "gps_decimals": 3, "parent_folder": False,
    "visual_similarity": True, "morphology": True,
    "dhash_distance":4, "ahash_distance":6, "similarity_mae_ppm":80000,
}


class PartitionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def fail(message, code="invalid_partition"):
    raise PartitionError(code, message)


def digest(value):
    return sha256(canonical_json(value)).hexdigest()


def validate_settings(value):
    if type(value) is not dict or set(value) != set(DEFAULT_SETTINGS):
        fail("Unsupported partition settings.")
    if value["policy"] not in ("generate", "existing") or value["method"] not in ("random", "stratified", "balanced"):
        fail("Unknown partition policy or method.")
    bounds = {"schema_version":(1,1),"seed":(0,2147483647),"validation_percent":(1,49),
              "test_percent":(1,49),"prefix_tokens":(1,8),"numeric_gap":(1,10000),
              "boundary_mae_ppm":(1,1000000),"boundary_correlation_ppm":(-1000000,1000000),
              "capture_gap_seconds":(1,86400),"gps_decimals":(0,6),
              "dhash_distance":(0,8),"ahash_distance":(0,64),"similarity_mae_ppm":(1,1000000)}
    for key,(low,high) in bounds.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            fail("Invalid partition setting: "+key)
    for key, default in DEFAULT_SETTINGS.items():
        if type(default) is bool and type(value[key]) is not bool:
            fail("Invalid partition setting: "+key)
    if type(value["separator"]) is not str or not 1 <= len(value["separator"]) <= 8 or any(ord(c)<32 for c in value["separator"]):
        fail("Filename separator must be nonempty and printable.")
    if value["validation_percent"]+value["test_percent"]>=100:
        fail("Training must have a positive target percentage.")
    return value


class UnionFind:
    def __init__(self, ids):
        self.parents = {key:key for key in ids}
    def find(self, key):
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key
    def union(self, a, b):
        a,b=self.find(a),self.find(b)
        if a!=b:
            self.parents[max(a,b)]=min(a,b)


def folder_role(path):
    parts = {p.casefold() for p in path.split("/")[:-1]}
    roles = [role for role, aliases in (("train",("train","training")),
        ("validation",("val","valid","validation")),("test",("test","testing"))) if parts.intersection(aliases)]
    if len(roles)>1:
        fail("Ambiguous existing split folder: "+path)
    return roles[0] if roles else None


def target_counts(n, settings):
    ratios={"train":100-settings["validation_percent"]-settings["test_percent"],
            "validation":settings["validation_percent"],"test":settings["test_percent"]}
    counts={role:max(1,n*ratio//100) for role,ratio in ratios.items()}
    while sum(counts.values())>n:
        role=max((r for r in ROLES if counts[r]>1),key=lambda r:(counts[r]-n*ratios[r]/100,r))
        counts[role]-=1
    while sum(counts.values())<n:
        role=max(ROLES,key=lambda r:(n*ratios[r]/100-counts[r],r))
        counts[role]+=1
    return counts


def _totals(values):
    result=Counter()
    for value in values:
        result.update(value)
    return result


def assign(records, settings, *, merges=(), manual_roles=None, manual_groups=None):
    validate_settings(settings)
    manual_roles = manual_roles or {}
    manual_groups = manual_groups or {}
    rows=sorted(records,key=lambda row:row["id"])
    by_id={row["id"]:row for row in rows}
    if not 3<=len(rows)<=MAX_MEMBERS or len(by_id)!=len(rows):
        fail("Select 3 to 10000 distinct approved images.")
    if not set(manual_roles)<=set(by_id) or any(v not in (*ROLES,"excluded") for v in manual_roles.values()):
        fail("Unknown manual membership.")
    if not set(manual_groups)<=set(by_id) or any(type(v) is not str or not 1<=len(v)<=128 for v in manual_groups.values()):
        fail("Unknown or invalid manual group.")
    uf=UnionFind(by_id)
    exact=defaultdict(list)
    keyed=defaultdict(list)
    for row in rows:
        key=row["id"]
        exact[row["image_sha256"]].append(key)
        for group in row["group_keys"]:
            keyed[group].append(key)
        if key in manual_groups:
            keyed["manual:"+manual_groups[key]].append(key)
    for members in (*exact.values(),*keyed.values()):
        for member in members[1:]:
            uf.union(members[0],member)
    for pair in merges:
        if type(pair) not in (tuple,list) or len(pair)!=2 or pair[0] not in by_id or pair[1] not in by_id or pair[0]==pair[1]:
            fail("Invalid reviewed similarity merge.")
        uf.union(*pair)
    conflicting=set()
    conflicts=[]
    for image_hash,members in sorted(exact.items()):
        if len({by_id[key]["annotation_sha256"] for key in members})>1:
            conflicting.update(members)
            conflicts.append({"image_sha256":image_hash,"members":members})
    atomic=defaultdict(list)
    for key in by_id:
        if key not in conflicting:
            atomic[uf.find(key)].append(key)
    excluded=sorted(conflicting)
    assignments={key:"excluded" for key in excluded}
    groups=[]
    for members in atomic.values():
        members.sort()
        group={"id":digest(["partition-group-v1",members]),"members":members,
               "evidence":sorted({hint for key in members for hint in by_id[key]["group_keys"]} |
                   {"manual:"+manual_groups[key] for key in members if key in manual_groups} |
                   ({"exact-content-family"} if any(len(exact[by_id[key]["image_sha256"]])>1 for key in members) else set()) |
                   ({"reviewed-similarity-family"} if any(a in members or b in members for a,b in merges) else set())),
               "features":dict(_totals(by_id[key]["features"] for key in members))}
        groups.append(group)
    folders={key:folder_role(by_id[key]["path"]) for key in by_id if key not in conflicting}
    present=set(folders.values())
    # Existing explicit validation and test memberships are preserved. When
    # either is absent, allocate that role from the training/unclassified pool.
    full_existing=settings["policy"]=="existing" and set(ROLES)<=present
    locked_roles=set(ROLES) if full_existing else ({"validation","test"} if settings["policy"]=="existing" else {"test"})
    fixed={}
    for group in groups:
        if settings["policy"]=="existing" and len({folders[key] for key in group["members"] if folders[key] is not None})>1:
            fail("An atomic group crosses existing split folders.", "partition_group_conflict")
        roles={folders[key] for key in group["members"] if folders[key] in locked_roles}
        roles.update(manual_roles[key] for key in group["members"] if key in manual_roles)
        if len(roles)>1:
            fail("An atomic group crosses fixed or manual split roles. Review grouping and existing folders.", "partition_group_conflict")
        if roles:
            fixed[group["id"]]=next(iter(roles))
    for group in groups:
        if fixed.get(group["id"])=="excluded":
            for key in group["members"]:
                assignments[key]="excluded"
            group["role"]="excluded"
    active=[group for group in groups if group.get("role")!="excluded"]
    if len(active)<3:
        fail("Fewer than three eligible atomic groups. Review the grouping or select more images.", "partition_insufficient_groups")
    n=sum(len(g["members"]) for g in active)
    targets=target_counts(n,settings)
    totals=_totals(g["features"] for g in active)
    totals["images"]=n
    vectors={r:Counter() for r in ROLES}
    counts={r:0 for r in ROLES}
    if settings["method"]=="random":
        keys=["images"]
    elif settings["method"]=="stratified":
        keys=sorted(k for k in totals if k=="images" or k=="empty" or k.startswith(("class_images:","instances:","coco_instances:","unlinked_")))
    else:
        keys=sorted(totals)
    def weight(key):
        if key=="images": return 8
        if key.startswith("class_images:"): return 3
        if key.startswith(("instances:","coco_instances:","unlinked_")): return 2
        return 1
    feasible_classes={key for key in keys if key.startswith("class_images:") and sum(g["features"].get(key,0)>0 for g in active)>=3}
    def put(group,role):
        group["role"]=role
        vectors[role].update(group["features"])
        counts[role]+=len(group["members"])
        for key in group["members"]:assignments[key]=role
    for group in active:
        if group["id"] in fixed:
            put(group,fixed[group["id"]])
    # Never append to an explicitly existing validation/test partition unless
    # that role was missing. Preserve supplied folder membership.
    available=[role for role in ROLES if not (
        settings["policy"]=="existing" and role in ("validation","test") and role in present)]
    if full_existing:
        available=["train"]
    pending=[g for g in active if "role" not in g]
    pending.sort(key=lambda g:(-len(g["members"]),digest([settings["seed"],g["id"]])))
    for index,group in enumerate(pending):
        empty=[r for r in available if counts[r]==0]
        options=empty if len(pending)-index<=len(empty) else available
        def cost(role):
            size=len(group["members"])
            overflow=max(0,counts[role]+size-targets[role])
            # Incremental squared normalized deviation. Compare change in
            # global cost, not just the destination's absolute error.
            balance=0.0
            for key in keys:
                if not totals[key]:continue
                target=totals[key]*targets[role]/n
                before=vectors[role][key]-target
                after=before+group["features"].get(key,0)
                balance+=weight(key)*(after*after-before*before)/(max(target,1)**2)
            coverage=sum(vectors[role][key]==0 and group["features"].get(key,0)>0 for key in feasible_classes)
            return (-coverage,int(overflow>0),balance,overflow,digest([settings["seed"],group["id"],role]))
        put(group,min(options,key=cost))
    if not all(counts.values()):
        fail("The selected constraints cannot populate all three splits.", "partition_insufficient_groups")
    for conflict in conflicts:
        groups.append({"id":digest(["excluded-conflict",conflict["members"]]),
            "members":conflict["members"],"role":"excluded","evidence":["conflicting-exact-annotation-evidence"],
            "features":dict(_totals(by_id[key]["features"] for key in conflict["members"]))})
    warnings=[]
    if conflicts:warnings.append("Identical image bytes have differing annotation evidence; those members are excluded from this plan only.")
    if not any(len(g["members"])>1 and g["role"]!="excluded" for g in groups):
        warnings.append("Image-level fallback: acquisition-level leakage cannot be ruled out.")
    if any(h for g in groups for h in g["evidence"] if h.startswith(("filename:","continuity:","capture:","gps:","folder:"))):
        warnings.append("Inferred acquisition groups are heuristic, not verified source sessions.")
    if any(counts[r]!=targets[r] for r in ROLES):
        warnings.append("Achieved counts differ from target counts; whole-group integrity takes priority.")
    for key in sorted(k for k in totals if k.startswith("class_images:")):
        missing=[r for r in ROLES if vectors[r][key]==0]
        if missing:warnings.append(key.removeprefix("class_images:")+" absent from "+", ".join(missing)+".")
    return {"assignments":dict(sorted(assignments.items())),
            "groups":sorted(groups,key=lambda g:g["id"]),
            "counts":{**counts,"excluded":sum(role=="excluded" for role in assignments.values())},
            "target_counts":targets,"distribution":{r:dict(sorted(vectors[r].items())) for r in ROLES},
            "conflicts":conflicts,"warnings":warnings}
