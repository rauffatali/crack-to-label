"""Disposable, reproducible candidate-index qualification (no external datasets).

Run with the project's Python, e.g.:
    python -B scripts/benchmark_trainer_candidates.py --sizes 100 500 2000 10000
All generated datasets live in TemporaryDirectory; no app storage is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import psutil

from core.trainer.candidate_index import CandidateIndex
from core.trainer.candidate_parallel import ParallelCandidateIndex
from core.trainer.readiness import AppOutputLifecycle, APPROVED_FOR_TRAINING, CONFIRMED_EMPTY


def build_fixture(root, count, *, resolution=(256, 256), large_every=0):
    """Mixed valid formats and lifecycle states; deterministic image IDs."""
    root = Path(root)
    images = root / "images"
    output = root / "output"
    images.mkdir(parents=True)
    for name in ("bbox/yolo", "mask/yolo", "bbox/voc", "mask/voc/SegmentationClass", "bbox/coco"):
        (output / name).mkdir(parents=True)
    paths, coco_images, coco_annotations, metadata = [], [], [], []
    rng = np.random.default_rng(42)
    ring = " ".join(f"{.5+.25*math.cos(j*math.tau/96):.6f} {.5+.2*math.sin(j*math.tau/96):.6f}" for j in range(96))
    polygon = ("0 " + ring + "\n") * 3
    formats = Counter()
    for i in range(count):
        name = f"{i:05d}"
        path = f"images/{name}.jpg"
        width, height = (1024, 768) if large_every and i % large_every == 0 else resolution
        Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8)).save(root / path, quality=82)
        paths.append(path)
        # Ensure explicit approved, empty, awaiting and stale states in
        # addition to valid unadopted rows and malformed labels.
        choice = 0 if i < 6 else i % 20
        if choice < 12:
            fmt = "yolo_bbox"
            label = "" if i == 0 else "malformed label\n" if i == 4 else "0 0.5 0.5 0.25 0.25\n"
            (output / "bbox/yolo" / (name + ".txt")).write_text(label, encoding="utf-8")
            if i >= 6 and i % 20 == 6:
                metadata.append({"image_id":path, "annotation_format":"bbox", "canonical_label":"crack",
                                 "instance_id":1, "geometry":{"bbox_xyxy":[width*3//8,height*3//8,width*5//8,height*5//8]},
                                 "needs_review":False,"review_status":"reviewed"})
        elif choice < 15:
            fmt = "yolo_polygon"
            (output / "mask/yolo" / (name + ".txt")).write_text(polygon, encoding="utf-8")
        elif choice < 17:
            fmt = "coco_bbox"
            coco_images.append({"id":i+1, "file_name":path, "width":width, "height":height})
            coco_annotations.append({"id":i+1, "image_id":i+1, "category_id":1,
                                     "bbox":[width*3//8,height*3//8,width//4,height//4],
                                     "area":width*height//16,"iscrowd":0})
        else:
            fmt = "voc_raster" if choice == 19 else "voc_bbox"
            x1,y1,x2,y2 = width*3//8,height*3//8,width*5//8,height*5//8
            xml = (f"<annotation><object><name>crack</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
                   f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
                   f"<segmented>{1 if choice==19 else 0}</segmented></annotation>")
            (output / "bbox/voc" / (name + ".xml")).write_text(xml, encoding="utf-8")
            if choice == 19:
                mask = np.zeros((height,width), dtype=np.uint8)
                mask[y1:y2,x1:x2] = 1
                Image.fromarray(mask).save(output / "mask/voc/SegmentationClass" / (name + ".png"))
        formats[fmt] += 1
    (output / "bbox/coco/annotations.json").write_text(json.dumps({
        "images":coco_images,"annotations":coco_annotations,"categories":[{"id":1,"name":"crack"}]
    }), encoding="utf-8")
    (output / "METADATA.json").write_text(json.dumps({"annotations":metadata}),encoding="utf-8")
    service = AppOutputLifecycle(root, ["crack"])
    if count >= 6:
        for i in (0,1,2,3):
            raw = service.current_identity(paths[i]).raw_identity_digest
            service.adopt(paths[i], expected_raw_identity=raw)
            if i in (0,1,3):
                service.approve(paths[i],expected_raw_identity=raw,
                                state=CONFIRMED_EMPTY if i==0 else APPROVED_FOR_TRAINING)
        (output / "bbox/yolo/00003.txt").write_text("0 0.5 0.5 0.35 0.25\n",encoding="utf-8")
    # Reverse input order to detect accidental re-numbering by worker shards.
    session = SimpleNamespace(dataset_path=root, images=paths[::-1],labels=["crack"],
                              app_state=object(),_lock=threading.RLock())
    return session, dict(formats)


def measure(index, session, mode, *, force=False):
    gc.collect()
    proc=psutil.Process()
    initial=proc.memory_info().rss
    peak=[initial,0]
    done=threading.Event()
    start=time.perf_counter()
    first=[None,None]
    candidates=0

    def progress(processed,total,row,reused):
        nonlocal candidates
        if row is not None:
            candidates+=1
            if candidates==1:
                first[0]=time.perf_counter()-start
            if candidates==min(25,total):
                first[1]=time.perf_counter()-start

    def sample():
        while not done.wait(.025):
            try:
                peak[0]=max(peak[0],proc.memory_info().rss)
                children=proc.children(recursive=True)
                rss=sum(child.memory_info().rss for child in children if child.is_running())
                peak[1]=max(peak[1],rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass

    sampler=threading.Thread(target=sample,daemon=True)
    sampler.start()
    try:
        result=index.scan(session,force=force,progress=progress)
    finally:
        done.set()
        sampler.join()
    seconds=time.perf_counter()-start
    stats={"mode":mode,"n":result.total,"workers":result.workers,"seconds":round(seconds,3),
           "first_candidate_s":round(first[0],3) if first[0] is not None else None,
           "first25_s":round(first[1],3) if first[1] is not None else None,
           "rows":len(result.items),"reused":result.reused,
           "parent_peak_delta_mib":round((peak[0]-initial)/2**20,2),
           "worker_peak_rss_mib":round(peak[1]/2**20,2),
           "states":dict(Counter(row["state"] for row in result.items))}
    print("MEASURE",json.dumps(stats),flush=True)
    return result,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",type=int,nargs="+",default=[100,500,2000,10000])
    parser.add_argument("--serial-max",type=int,default=2000,
                        help="Largest fixture also compared with optimized single-worker scan")
    parser.add_argument("--workers",type=int,default=None)
    args=parser.parse_args()
    if any(n<6 or n>10000 for n in args.sizes):
        parser.error("Disposable fixture sizes must be between 6 and 10000.")
    for count in args.sizes:
        resolution=(1024,768) if count<=500 else (256,256) if count<=2000 else (64,64)
        with tempfile.TemporaryDirectory(prefix="ctl-def-qualification-") as directory:
            session,formats=build_fixture(Path(directory),count,resolution=resolution,
                                          large_every=20 if count>500 else 0)
            print("FIXTURE",json.dumps({"n":count,"resolution":resolution,
                  "formats":formats,"image_mib":round(sum(p.stat().st_size for p in (Path(directory)/"images").iterdir())/2**20,2)}),flush=True)
            serial=None
            if count<=args.serial_max:
                serial,_=measure(CandidateIndex(),session,"optimized_serial")
            index=ParallelCandidateIndex(max_workers=args.workers)
            try:
                cold,_=measure(index,session,"parallel_cold")
                if serial is not None:
                    assert cold.items==serial.items, "Serial/parallel candidate difference"
                assert len(cold.items)==count
                assert {"approved","awaiting_approval","stale","requires_adoption","invalid"}.issubset({r["state"] for r in cold.items})
                warm,_=measure(index,session,"parallel_incremental")
                assert warm.items==cold.items
                assert warm.reused>=count-1
                path=Path(directory)/"output/bbox/yolo/00001.txt"
                path.write_text("0 0.5 0.5 0.45 0.25\n",encoding="utf-8")
                edited,_=measure(index,session,"one_annotation_edit")
                changed=[r["normalized_rel_path"] for a,r in zip(cold.items,edited.items) if a!=r]
                assert changed==["images/00001.jpg"], changed
                assert edited.reused>=count-2
                print("QUALIFIED",count,"ordered rows, states, warm reuse, one changed annotation",flush=True)
            finally:
                index.close()
    print("DONE all requested fixtures qualified",flush=True)


if __name__ == "__main__":
    main()
