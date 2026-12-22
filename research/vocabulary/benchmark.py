"""Local FoldRAM vocabulary benchmark. Use a clean Windows CPython 3.14 environment."""
import argparse
import csv
from compression import zstd
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as wall, process_time_ns as cpu
from unittest.mock import patch

SCRIPT=Path(__file__).resolve()
BASE=SCRIPT.parent
sys.path.insert(0,str(BASE))
from fixtures import cases

SEEDS=(502607,883217,246991)
MODES=("learn","matched","shortcut","vocab","vocab-exact","cap256")
REPEATS=3
PAGE=4096
H="model.json"

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(file):
    return sha256(file.read_bytes()).hexdigest()

def save(path, obj):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=1)

def signature(folder):
    return {p.name:[p.stat().st_size,sha(p)] for p in sorted(folder.glob("model*"))}

def source_manifest():
    return {p.relative_to(BASE).as_posix():sha(p) for folder in ("FoldRAM","baseline","previous")
            for p in sorted((BASE/folder).glob("fold*.py"))} | {
             p.name:sha(p) for p in [SCRIPT,BASE/"fixtures.py"]}

def prepare(folder,seed):
    manifest={}
    def add(k,raw,kind):
        path=folder/(k+".bin")
        path.write_bytes(raw)
        manifest[k]=dict(split=kind,size=len(raw),sha=sha(path))
    for k,data,kind in cases(seed):
        add(k,data,kind)
        if k=="seed_1":
            # A different logical file, but duplicate references and a partial
            # tail do not alter the ordered sequence of full training pages.
            order=list(range(len(data)//PAGE))
            Random(seed+87).shuffle(order)
            aliases=b"".join(data[i*PAGE:(i+1)*PAGE] for i in order[:128])
            add("appended_refs",data+aliases,"same_training")
            add("short_tail",data+Random(seed+31).randbytes(973),"same_training")
    digests=[v["sha"] for v in manifest.values() if v["split"]!="replay"]
    check(len(set(digests))==len(digests),"unintended replay")
    check(manifest["replay"]["sha"]==manifest["seed_1"]["sha"],"positive control")
    save(folder/"inputs.json",manifest)
    return manifest

def no_offer(*args):
    args[3]["reuse_status"]="baseline"
    return None

def worker(a):
    inputs=json.loads((a.base/"inputs.json").read_text())
    source={"learn":"baseline","matched":"baseline","shortcut":"baseline","cap256":"baseline",
            "vocab":"FoldRAM","vocab-exact":"FoldRAM","read":"previous"}[a.mode]
    sys.path.insert(0,str(BASE/source))
    import foldfast as fr
    check(Path(fr.__file__).resolve()==BASE/source/"foldfast.py" and not fr.parallel_codec and not fr.native,source)
    if a.mode=="read":
        pages=files=ranges=0
        for output in sorted(a.job.glob("*.frx")):
            meta=inputs[output.stem]
            buf=(a.base/(output.stem+".bin")).read_bytes()
            with fr.Image(output,cache_bytes=0,low_memory=True) as image:
                ids=list(range((len(buf)+PAGE-1)//PAGE))
                Random(3109).shuffle(ids)
                for i in ids:
                    k=i*PAGE
                    check(image.read_at(k,min(len(buf)-k,PAGE))==buf[k:k+PAGE],"random page")
                    pages+=1
                for i in range(PAGE,len(buf),PAGE):
                    n=min(43,len(buf)-i+11)
                    check(image.read_at(i-11,n)==buf[i-11:i-11+n],"range")
                    ranges+=1
                check(image.read_at(0,len(buf))==buf and image.verify()==meta["sha"],"full")
            files+=1
        print(json.dumps(dict(files=files,pages=pages,ranges=ranges,reader=sha(BASE/source/"foldfast.py"))))
        return
    from test_adaptive_frx import wire
    import foldreuse
    from bench_split import sampler
    measure=sampler()
    for key in inputs:
        check(sha(a.base/(key+".bin"))==inputs[key]["sha"],"input")
    options=dict(adaptive="abcd-learn",workers=1)
    if a.mode not in ("learn","cap256"):
        options.update(series="private-synthetic-series",reuse="candidate" if a.mode=="matched" else a.mode)
    if a.mode=="cap256":
        options.update(sample_limit=256)
    freeze=a.base/a.init
    warm=a.index<0
    if warm:
        freeze.mkdir()
    wanted=signature(freeze)
    keys=[k for k,v in inputs.items() if (v["split"]=="seed")==warm]
    if not warm:
        Random(4301+a.index).shuffle(keys)
    rows={}
    with patch.object(foldreuse,"propose",no_offer) if a.mode=="matched" else nullcontext():
        for k in keys:
            meta=inputs[k]
            src=a.base/(k+".bin")
            dst=a.job/(k+".frx")
            state=freeze if warm else a.job/k
            if not warm:
                shutil.copytree(freeze,state)
                check(signature(state)==wanted,"state changed")
            t,c=wall(),cpu()
            out=fr.build(src,dst,history=state/H,**options)
            duration,used=wall()-t,cpu()-c
            peak=measure()["peak"]
            d=out["adaptive"]
            g,=d["groups"]
            check(out["source_sha256"]==meta["sha"] and out["workers"]==1,k)
            check(d["history"]["status"] in ("unchanged","saved"),"history")
            check(d["vault_update"] in ("unchanged","saved"),"vault")
            check(d.get("profile_update","unchanged") in ("unchanged","saved"),"profile")
            check(not any(t["status"]=="training_failed" for t in g["train_trials"]),"training failed")
            rec,books,_=wire(src.read_bytes(),dst)
            size=dst.stat().st_size
            overhead=fr.INDEX_START+g["index_bytes"]
            check(size==d["estimated_bytes"]==overhead+sum(rec.values())+sum(books.values()),"price")
            check(size<=fr.INDEX_START+g["abcd_bytes"],"ABCD")
            stateinfo=signature(state)
            if not warm and a.mode in ("vocab","vocab-exact"):
                check("vocab" in g and "cold"!=g["vocab"]["decision"],"anchor missing")
            rows[k]=dict(wall_ns=duration,cpu_ns=used,peak_B=peak,size=size,sha=sha(dst),
                header_index=overhead,dict_B=sum(books.values()),records_B=sum(rec.values()),
                padding_B=0,plan=g["plan"],calls=d["train_calls"],train_us=d["train_us"],
                abcd=fr.INDEX_START+g["abcd_bytes"],vocab=g.get("vocab"),gate=g.get("gate"),
                reuse=g.get("reuse_status"),history=stateinfo[H][0],vault=d["vault_bytes"],
                profile=d.get("profile_bytes",0),state=sum(v[0] for v in stateinfo.values()))
            del g,d,out,rec,books,_
    if not warm:
        check(signature(freeze)==wanted,"history drift")
    print(json.dumps(dict(rows=rows,seed_state=signature(freeze))))

def main(out):
    check(not out.exists(),"Use a new directory")
    out.mkdir()
    manifest=source_manifest()
    for seed in SEEDS:
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            inputs=prepare(folder,seed)
            runs=[]
            def run(mode,index,init):
                with TemporaryDirectory(dir=folder) as td:
                    cmd=[sys.executable,"-I","-B","-X","utf8",str(SCRIPT),"--base",str(folder),
                         "--job",td,"--index",str(index),"--init",init,"--mode"]
                    result=json.loads(subprocess.check_output(cmd+[mode]))
                    rows=result["rows"]
                    if index<=0:
                        result["verify"]=json.loads(subprocess.check_output(cmd+["read"]))
                        check(result["verify"]["files"]==len(rows),"read count")
                    else:
                        first=next(s["rows"] for s in runs if s["index"]==0 and s["mode"]==mode)
                        check(all(rows[k]["sha"]==first[k]["sha"] for k in rows),"nonrepeatable")
                    result.update(mode=mode,index=index)
                    runs.append(result)
                    print(seed,index,mode,round(sum(v["wall_ns"] for v in rows.values())/1e9,3),
                          sum(v["size"] for v in rows.values()),sum(v["calls"] for v in rows.values()),flush=True)
                    return result
            for mode in ("learn","cap256","vocab"):
                warm=run(mode,-1,mode)
                if mode=="vocab":
                    check(warm["rows"]["seed_1"]["plan"]=="trained","training anchor")
            # All matched comparisons use the same model and dictionary bytes.
            # Omit only the new .vocab profile for the previous encoder.
            matched=folder/"seed_old"
            matched.mkdir()
            for suffix in ("",".dicts"):
                shutil.copyfile(folder/"vocab"/(H+suffix),matched/(H+suffix))
            for i in range(REPEATS):
                order=list(MODES)
                Random(seed+271*i).shuffle(order)
                for mode in order:
                    init=mode if mode in ("learn","cap256") else (
                        "seed_old" if mode in ("shortcut","matched") else "vocab")
                    run(mode,i,init)
            check(manifest==source_manifest(),"source change")
            save(out/f"{seed}.json",dict(seed=seed,inputs=inputs,runs=runs,sources=manifest,
                 python=sys.version,zstd=zstd.zstd_version_info,cpus=os.cpu_count(),workers=1))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("base","job","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--mode")
    p.add_argument("--init")
    p.add_argument("--index",type=int)
    args=p.parse_args()
    if args.mode:
        worker(args)
    else:
        main(args.out)
