"""Offline summary. Uses only the JSON observations and the standard library."""
import csv
import json
from pathlib import Path
from hashlib import sha256
from statistics import median
import sys

MODES=("learn","matched","shortcut","vocab","vocab-exact","cap256")
SEGMENTS=("unseen","redraw","snapshots","same_training","replay","all_changed")
def check(ok,why):
    if not ok:
        raise ValueError(why)

def segment(k,split):
    if split=="eval":
        return ("unseen","snapshots" if k.startswith("snapshot_") else "redraw","all_changed")
    if split=="same_training":
        return (split,"all_changed")
    return (split,)

def writecsv(dest,data):
    with dest.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

def summarize(inputs,dest):
    loaded=[json.loads(p.read_text("utf8")) for p in sorted(inputs.glob("*.json"))]
    check(len(loaded)==3 and len(set(r["seed"] for r in loaded))==3,"Expected three distinct seeds")
    out,details=[],[]
    bymode={m:{s:[[] for _ in range(3)] for s in SEGMENTS}for m in MODES}
    peaks={m:[] for m in MODES}
    verifies={k:0 for k in ("files","pages","ranges")}
    start={m:[] for m in ("learn","cap256","vocab")}
    seen=set()
    for exp in loaded:
        check(exp["sources"]==loaded[0]["sources"],"code")
        check(exp["workers"]==1,"workers")
        for k,item in exp["inputs"].items():
            if item["split"]!="replay":
                check(item["sha"] not in seen,k)
                seen.add(item["sha"])
        R={(r["index"],r["mode"]):r for r in exp["runs"]}
        check(len(R)==21 and len(exp["runs"])==21,"conditions")
        for (i,m),r in R.items():
            if i<=0:
                check(r["verify"]["files"]==len(r["rows"]),"coverage")
                for n in verifies:
                    verifies[n]+=r["verify"][n]
            if i==-1:
                start[m].append(sum(v["wall_ns"] for v in r["rows"].values())/1e6)
            else:
                peaks[m].append(max(x["peak_B"] for x in r["rows"].values())/2**20)
            if i>=0 and m in ("matched","shortcut","vocab","vocab-exact"):
                check(all(r["seed_state"][k]==R[-1,"vocab"]["seed_state"][k]
                          for k in ("model.json","model.json.dicts")),"same model and dictionary")
        for k,v in exp["inputs"].items():
            if v["split"]=="seed":
                continue
            current=R[0,"learn"]["rows"][k]
            base=R[0,"matched"]["rows"][k]
            check(base["sha"]==current["sha"],"matched vs default")
            for m in MODES:
                times=[R[i,m]["rows"][k] for i in range(3)]
                a=times[0]
                check(all(x["sha"]==a["sha"] and x["size"]==a["size"] and
                      x["size"]==sum(x[b] for b in ("header_index","dict_B","records_B","padding_B"))
                      and x["size"]<=x["abcd"] and x["calls"]==a["calls"] for x in times),k)
                if m=="vocab-exact":
                    check(a["sha"]==base["sha"],"exact drift")
                for s in segment(k,v["split"]):
                    for i,t in enumerate(times):
                        bymode[m][s][i].append((v,t,base))
                g=a["vocab"] or {}
                details.append(dict(seed=exp["seed"],file=k,split=v["split"],mode=m,input_B=v["size"],
                    FRX_B=a["size"],delta_B=a["size"]-base["size"],identical=a["sha"]==base["sha"],
                    header_index_B=a["header_index"],dictionary_B=a["dict_B"],records_B=a["records_B"],
                    history_B=a["history"],vault_B=a["vault"],profile_B=a["profile"],state_B=a["state"],
                    decision=g.get("decision",a["reuse"]),added=g.get("added"),lost=g.get("lost"),
                    old_vs_anchor_B=g.get("delta"),calls=a["calls"],time_ms=median(x["wall_ns"] for x in times)/1e6,
                    cpu_ms=median(x["cpu_ns"] for x in times)/1e6))
    for s in SEGMENTS:
        for m in MODES:
            runs=bymode[m][s]
            def sums(key):
                return [sum(t[key] for _,t,_ in r)for r in runs]
            trials=[x/1e6 for x in sums("wall_ns")]
            base=median(sum(t["wall_ns"] for _,t,_ in r) for r in bymode["matched"][s])/1e6
            regular=median(sum(t["wall_ns"] for _,t,_ in r) for r in bymode["learn"][s])/1e6
            raw=sum(v["size"]for v,_,_ in runs[0])
            size=sums("size")[0]
            deltas=[t["size"]-d["size"] for _,t,d in runs[0]]
            original=size-sum(deltas)
            out.append(dict(segment=s,mode=m,n=len(deltas),FRX_B=size,raw_B=raw,stored_pct=size/raw*100,
                delta_B=sum(deltas),delta_pct=100*sum(deltas)/original,larger=sum(d>0 for d in deltas),
                smaller=sum(d<0 for d in deltas),worst_increase=max(0,max(deltas)),
                identical=sum(t["sha"]==d["sha"] for _,t,d in runs[0]),calls=sums("calls")[0],
                wall_ms=median(trials),time_min=min(trials),time_max=max(trials),
                vs_matched=base/median(trials),vs_default=regular/median(trials),
                cpu_ms=median(sums("cpu_ns"))/1e6,
                core_pct=median(x/y*100 for x,y in zip(sums("cpu_ns"),sums("wall_ns"))),
                peak_process_MiB=median(peaks[m]),max_state_B=max(t["state"]for r in runs for _,t,_ in r),
                train_ms=median(sums("train_us"))/1e3,
                vocab_ms=median(sum((t["vocab"]or{}).get("us",0) for _,t,_ in r) for r in runs)/1e3))
    data=dict(reader=verifies,preparation_ms=start,peak_process_MiB=peaks,results=out)
    dest.mkdir(parents=True,exist_ok=True)
    writecsv(dest/"Results.csv",out)
    writecsv(dest/"Cases.csv",details)
    (dest/"Summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    return data

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else root/"proof"/"runs",
              Path(sys.argv[2]) if len(sys.argv)>2 else root/"proof")
