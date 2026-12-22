"""Interleave four public APIs in one CPython process on fresh seeds.

Do not compare peak process memory across these arms. Use benchmark.py
for isolated processes. The measured branch is always foldfast.build.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"FoldRAM"), str(ROOT)]
from benchmark import prepare, sha, signature, check, save
import foldfast as fr
from compression import zstd

SEEDS = (700061, 417227, 965513)
CASES = ("replace_0","replace_4","snapshot_2","snapshot_32","appended_refs","short_tail")
ARMS = ("learn", "candidate", "vocab", "vocab-exact")
ORDER = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
REPS = len(ORDER)


def build(base, mode, key, state, dst):
    kwargs = dict(history=state/"model.json", adaptive="abcd-learn", workers=1)
    if mode != "learn":
        kwargs.update(series="test-series", reuse=mode)
    a, c = perf_counter_ns(), process_time_ns()
    result = fr.build(base/(key+".bin"), dst, **kwargs)
    elapsed, cpu = perf_counter_ns()-a, process_time_ns()-c
    d = result["adaptive"]
    g, = d["groups"]
    check(not any(t["status"]=="training_failed" for t in g["train_trials"]), "trainer")
    check(d["estimated_bytes"] == dst.stat().st_size <= fr.INDEX_START+g["abcd_bytes"], "pricing")
    check(d["history"]["status"] in ("saved","unchanged") and
          all(d.get(k,"unchanged") in ("saved","unchanged") for k in ("vault_update","profile_update")), "state")
    return dict(wall_ns=elapsed, cpu_ns=cpu, mode=mode, key=key, calls=d["train_calls"],
                frx_B=dst.stat().st_size, sha=sha(dst), input_sha=result["source_sha256"],
                state_B=sum(x[0] for x in signature(state).values()),
                decision=g.get("vocab",{}).get("decision",g.get("reuse_status")))


def experiment(base, seed):
    inputs = prepare(base,seed)
    frozen = {}
    for m in ("learn","vocab"):
        folder=base/("start-"+m)
        folder.mkdir()
        for k in ("seed_0","seed_1"):
            row=build(base,m,k,folder,base/(m+k+".frx"))
        if m=="vocab":
            check(row["calls"]==1 and (folder/"model.json.dicts.vocab").exists(),"anchor")
        frozen[m]=folder
    frozen["vocab-exact"]=frozen["vocab"]
    old=base/"start-old"
    old.mkdir()
    for k in ("model.json","model.json.dicts"):
        shutil.copyfile(frozen["vocab"]/k, old/k)
    frozen["candidate"]=old
    results=[]
    destinations={m:base/("results-"+m) for m in ARMS}
    for d in destinations.values():
        d.mkdir()
    rng=Random(seed+31)
    schedule=[(k,order) for k in CASES for order in ORDER]
    rng.shuffle(schedule)
    for key, order in schedule:
        for index in order:
            mode=ARMS[index]
            with TemporaryDirectory(dir=base) as scratch:
                state=Path(scratch)/"state"
                shutil.copytree(frozen[mode],state)
                dst=destinations[mode]/(key+".frx")
                if dst.exists():
                    dst=Path(scratch)/(key+".frx")
                r=build(base,mode,key,state,dst)
                check(r["input_sha"]==inputs[key]["sha"],key)
                results.append(r)
    verify={}
    for m,d in destinations.items():
        cmd=[sys.executable,"-I","-B","-X","utf8",str(ROOT/"benchmark.py"),"--base",str(base),
             "--job",str(d),"--mode","read"]
        verify[m]=json.loads(subprocess.check_output(cmd))
        check(verify[m]["files"]==len(CASES),"reader")
    return dict(seed=seed,rows=results,verify=verify,initial={k:signature(v) for k,v in frozen.items()})


def summary(runs):
    out={}
    for k in CASES:
        for m in ARMS:
            for run in runs:
                rows=[r for r in run["rows"] if r["key"]==k and r["mode"]==m]
                check(len(rows)==REPS and len({(r["sha"],r["calls"]) for r in rows})==1,"repeat")
                if m=="vocab-exact":
                    ref=next(x for x in run["rows"] if x["key"]==k and x["mode"]=="learn")
                    check(rows[0]["sha"]==ref["sha"],"exact")
    for name,keys in (("all",CASES),("redraw",CASES[:2]),("snapshot",CASES[2:4]),("same_training",CASES[4:])):
        table=out[name]={}
        for m in ARMS:
            times=[]
            for run in runs:
                for k in keys:
                    data=[r for r in run["rows"] if r["key"]==k and r["mode"]==m]
                    times.append([median(x["wall_ns"] for x in data),median(x["cpu_ns"] for x in data),
                                  data[0]["frx_B"],data[0]["calls"]])
            wall,cpu,size,calls=map(sum,zip(*times))
            table[m]=dict(n=len(times),wall_ms=wall/1e6,cpu_ms=cpu/1e6,FRX_B=size,calls=calls,
                          vs_learn=table["learn"]["wall_ms"]/(wall/1e6) if m!="learn" else 1.0)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    out=p.parse_args().out
    check(not out.exists() and not fr.native and not fr.parallel_codec,"new output and CPU only")
    paths=[Path(__file__).resolve(),ROOT/"benchmark.py",ROOT/"fixtures.py",*sorted((ROOT/"FoldRAM").glob("fold*.py"))]
    def manifest():
        return {x.relative_to(ROOT).as_posix():sha(x) for x in paths}
    sources=manifest()
    runs=[]
    for seed in SEEDS:
        with TemporaryDirectory() as tmp:
            runs.append(experiment(Path(tmp),seed))
            print("complete",seed,flush=True)
    check(sources==manifest(),"sources")
    report=summary(runs)
    save(out,dict(python=sys.version,zstd=zstd.zstd_version_info,sources=sources,runs=runs,summary=report))
    print(json.dumps(report,indent=1))
