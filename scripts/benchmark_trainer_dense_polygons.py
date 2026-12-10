"""Real localhost Uvicorn qualification for dense Full HD synthetic polygons.

Run from the repository with its Python. Creates about 1 GiB of disposable
synthetic images and 51 MiB of split metadata; never reads an external dataset.
The backend uses a separate temporary application root and ephemeral port.
"""
import os, sys, tempfile, subprocess, time, threading, json, math, socket, contextlib, urllib.request, urllib.parse
from pathlib import Path
from io import BytesIO
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
from PIL import Image,ImageDraw
import numpy as np
import psutil
from core.storage import paths as sp

def fixture(root):
    root.mkdir()
    n=160
    w,h=1920,1080
    rng=np.random.default_rng(42)
    buffers=[]
    for i in range(8):
        a=rng.integers(0,256,(h,w),dtype=np.uint8)
        rgb=np.stack([a,np.roll(a,1,axis=1),a//2],axis=-1)
        b=BytesIO(); Image.fromarray(rgb).save(b,format="PNG",compress_level=2); buffers.append(b.getvalue())
    # Long thin, densely sampled crack-like ring, not a research image.
    top=[(.12+.76*j/599,.45+.007*math.sin(j*.13)) for j in range(600)]
    bottom=[(x,y+.012) for x,y in reversed(top)]
    norm=top+bottom
    pix=[[round(x*w,5),round(y*h,5)] for x,y in norm]
    bbox=[min(x for x,y in pix),min(y for x,y in pix),max(x for x,y in pix),max(y for x,y in pix)]
    yolo_box=f"0 {(bbox[0]+bbox[2])/2/w:.8f} {(bbox[1]+bbox[3])/2/h:.8f} {(bbox[2]-bbox[0])/w:.8f} {(bbox[3]-bbox[1])/h:.8f}\n"
    yolo_poly="0 "+" ".join(f"{v:.8f}" for pt in norm for v in pt)+"\n"
    mask=Image.new("L",(w,h),0);ImageDraw.Draw(mask).polygon([tuple(x) for x in pix],fill=1)
    b=BytesIO();mask.save(b,format="PNG"); mask_bytes=b.getvalue()
    for split,count,doc_count in (("test",32,60),("train",128,540)):
        output=root/split/"output"
        images=root/split/"images"
        images.mkdir(parents=True)
        for folder in ("bbox/yolo","mask/yolo","bbox/voc","mask/voc/SegmentationClass"):
            (output/folder).mkdir(parents=True)
        records=[]
        for i in range(doc_count):
            stem=f"{i:05d}"
            rel=f"{split}/images/{stem}.png"
            if i<count:
                (images/(stem+".png")).write_bytes(buffers[i%len(buffers)])
                (output/"bbox/yolo"/(stem+".txt")).write_text(yolo_box,encoding="utf-8")
                (output/"mask/yolo"/(stem+".txt")).write_text(yolo_poly,encoding="utf-8")
                (output/"bbox/voc"/(stem+".xml")).write_text("<annotation><object><name>crack</name><bndbox>"+"".join(f"<{tag}>{v:.5f}</{tag}>" for tag,v in zip(("xmin","ymin","xmax","ymax"),bbox))+"</bndbox></object><segmented>1</segmented></annotation>",encoding="utf-8")
                (output/"mask/voc/SegmentationClass"/(stem+".png")).write_bytes(mask_bytes)
            records.extend([{"image_id":rel,"annotation_format":"bbox","canonical_label":"crack","instance_id":1,"geometry":{"bbox_xyxy":bbox},"needs_review":False,"review_status":"reviewed"},
                            {"image_id":rel,"annotation_format":"polygon","canonical_label":"crack","instance_id":1,"geometry":{"polygon":pix,"bbox_xyxy":bbox},"needs_review":False,"review_status":"reviewed"}])
        meta=output/"METADATA.json"
        with meta.open("w",encoding="utf-8") as f: json.dump({"annotations":records},f,indent=2)
        print("FIXTURE",split,count,"metadataMiB",round(meta.stat().st_size/2**20,2),"imageMiB",round(sum(p.stat().st_size for p in images.iterdir())/2**20,2),flush=True)

def request(base,method,path,body=None,params=None):
    if params: path+="?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json"},method=method)
    with urllib.request.urlopen(req,timeout=60) as r: return json.load(r) if r.status!=204 else None

def main():
    with tempfile.TemporaryDirectory(prefix="ctl-heavy-scan-fixture-") as tmp:
        root=Path(tmp)/"dataset"
        fixture(root)
        with socket.socket() as sock: sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        base=f"http://127.0.0.1:{port}"
        env={**os.environ,"CRACK_TO_LABEL_APP_ROOT":str(Path(tmp)/"isolated-app"),"PYTHONDONTWRITEBYTECODE":"1"}
        env.pop("CRACK_TO_LABEL_TRAINING_ROOT",None)
        log=Path(tmp)/"uvicorn.log"
        with log.open("wb") as stream:
            p=subprocess.Popen([sys.executable,"-B","-m","uvicorn","gui.web.backend.main:app","--host","127.0.0.1","--port",str(port),"--no-access-log"],cwd=PROJECT_ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            try:
                for i in range(160):
                    try: request(base,"GET","/api/health");break
                    except Exception:
                        if p.poll() is not None: raise RuntimeError("Backend exited")
                        time.sleep(.25)
                print("SERVER",p.pid,port,flush=True)
                loaded=request(base,"POST","/api/dataset/load",{"path":str(root),"skip_validation":True,"labels":["crack"]})
                assert loaded["success"] and len(loaded["images"])==160, "Fixture dataset was not loaded"
                print("LOADED",loaded["success"],len(loaded["images"]),flush=True)
                scope=sp.project_scope_id(sp.canonical_path_text(str(sp.canonical_directory(root)),sp.platform_name()),sp.platform_name())
                for repeat in range(2):
                    start=time.perf_counter()
                    started=request(base,"POST","/api/trainer/training-candidates/scans",params={"project_scope":scope,"force":str(repeat==0).lower()})
                    cursor=0; last=None; plateau_start=start;max_plateau=0; peak=0; first25=None
                    while time.perf_counter()-start<180:
                        data=request(base,"GET","/api/trainer/training-candidates/scans/"+started["scan_id"],params={"project_scope":scope,"after":cursor})
                        cursor=data["next_after"]; t=time.perf_counter()
                        state=(data["state"],data["processed"],data["candidate_count"],data["workers"],data.get("phase"),data.get("checked"))
                        if state!=last:
                            if last is not None:max_plateau=max(max_plateau,t-plateau_start)
                            plateau_start=t;last=state
                            print("POLL",repeat+1,round(t-start,2),state,"reused",data["reused"],"error",data["error"],flush=True)
                        if data["candidate_count"]>=25 and first25 is None:first25=t-start
                        try:
                            rss=sum(q.memory_info().rss for q in psutil.Process(p.pid).children(recursive=True) if q.name().lower()=="python.exe")
                            peak=max(peak,rss)
                        except psutil.Error:pass
                        if data["state"]!="running":break
                        time.sleep(.3)
                    print("RESULT",repeat+1,round(time.perf_counter()-start,3),"first25",round(first25 or 0,3),"max_plateau",round(max(max_plateau,time.perf_counter()-plateau_start),3),"peak_descendant_rss_MiB",round(peak/2**20,1),flush=True)
                    if data["state"]!="complete" or cursor!=160:
                        raise RuntimeError("Scan incomplete: "+str((data["state"],data["error"],cursor)))
            finally:
                # Only this disposable backend process tree.
                try:
                    children=psutil.Process(p.pid).children(recursive=True)
                    for child in reversed(children):
                        try:child.terminate()
                        except psutil.Error:pass
                    p.terminate();p.wait(timeout=10)
                    _,alive=psutil.wait_procs(children,timeout=5)
                    for child in alive:
                        try:child.kill()
                        except psutil.Error:pass
                    psutil.wait_procs(alive,timeout=5)
                except (psutil.Error,subprocess.TimeoutExpired):pass
                print("SERVER_LOG_TAIL",flush=True)
                print(ascii(log.read_text(encoding="utf-8",errors="replace")[-5000:]),flush=True)
if __name__=="__main__":main()
