"""Research-only gate and whole-group alternatives. Synthetic/trusted series only."""
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev
from time import perf_counter_ns

import foldfast as frx
from foldlearn import RECHECK

BUDGET = 16 << 10


def _sample(ids, digest):
    n = len(ids)
    k = min(32, max(4, n//8), n)
    out = []
    for j in range(k):
        a, b = j*n//k, (j+1)*n//k
        r = int.from_bytes(sha256(digest + bytes([j])).digest()[:8], "little")
        out.append(ids[a + r % (b-a)])
    return out


def gate(group, ids, vault, price, digest):
    from foldadaptive import _encode
    sample = _sample(ids, digest)
    part = _encode(group, sample, (frx.SHARED, vault.raw, "gate"))
    sizes = [b-a for a,b in zip(part.offsets,part.offsets[1:])]
    avg, sd = mean(sizes), stdev(sizes) if len(sample)>1 else 0
    estimated = vault.cost + len(ids)*avg
    high = estimated + 2*sd*len(ids)/sqrt(len(sizes))
    return dict(samples=len(sample), mean=avg, sd=sd, estimate=estimated,
                est_hi=high, price=price, passed=high<price)


class PrefixBudget:
    """Check each existing 1 MiB work unit. Never publish a partial candidate."""
    def __init__(self, best, vault, stats):
        self.before = sum(len(p.dictionary) for p in best)
        self.cost = vault.cost
        self.chunks = [0]*4
        for p in best:
            for i,a,b in zip(p.ids,p.offsets,p.offsets[1:]):
                self.chunks[i//256] += b-a
        self.trace = stats["sequential"] = dict(budget=BUDGET, chunks=0,
            dictionary_bytes=vault.cost, stop=False, spent=0, peak_excess=0,
            file_switch_bytes=0, bound=BUDGET+frx.MIB+256*frx.RECORD.size+vault.cost)

    def check(self, chunk, size):
        self.before += self.chunks[chunk]
        excess = self.cost+size-self.before
        self.trace.update(chunks=self.trace["chunks"]+1, spent=size+self.cost,
                          peak_excess=max(self.trace["peak_excess"],excess))
        if excess > BUDGET:
            self.trace["stop"] = True
            return True
        return False


def propose(group, ids, best, stats, context):
    from foldadaptive import _encode
    history, signature, ordinal = context
    vault=history.vault
    stats["reuse_status"] = vault.status if vault else "no_vault"
    if not vault or vault.raw is None:
        return None
    start = perf_counter_ns()
    budget = None
    if history.reuse == "sequential":
        budget = PrefixBudget(best,vault,stats)
    else:
        test = gate(group, ids, vault, stats["estimated_bytes"]-stats["index_bytes"], signature)
        stats["gate"] = test
        test["audit"] = not test["passed"] and (ordinal+1)%RECHECK==0
        if not test["passed"] and not test["audit"]:
            stats.update(reuse_status="gated_out", reuse_us=(perf_counter_ns()-start)//1000)
            return None
    part = _encode(group, ids, (frx.SHARED,vault.raw,"reused"), budget=budget)
    stats["reuse_us"] = (perf_counter_ns()-start)//1000
    if part is None:
        stats.update(reuse_status="aborted")
        return None
    stats["reuse_status"]="priced"
    cost=stats["index_bytes"]+part.size
    stats["candidates"]["reused"]=cost
    if budget is None:
        test["actual"]=part.size
        test["error"]=test["estimate"]-part.size
        test["actual_win"]=bool(part.shared and cost < stats["estimated_bytes"])
    # If the codec fell back to RAW on every page there is no reused dictionary.
    return part if part.shared and cost < stats["estimated_bytes"] else None


def choose(group, ids, best, stats, context, coarse):
    from foldadaptive import _price_training
    history = context[0]
    if history.profile is not None:
        return _price_training(group,ids,best,stats,predict=True,feedback=context,coarse=coarse)
    offer = propose(group,ids,best,stats,context)
    if offer is None or history.reuse == "candidate" or stats.get("gate",{}).get("audit"):
        # Observe the normal winner before considering reuse. A shortcut must
        # never teach the predictor that ordinary training lost.
        best = _price_training(group,ids,best,stats,predict=True,feedback=context,coarse=coarse)
    else:
        stats.update(abcd_bytes=stats["estimated_bytes"],abcd_plan=stats["plan"],
                     train_trials=[],train_status="bypassed",train_saved_bytes=0)
    if offer is not None and stats["candidates"]["reused"] < stats["estimated_bytes"]:
        size = stats["candidates"]["reused"]
        stats.update(plan="reused",reuse_status="selected",estimated_bytes=size,
                     train_saved_bytes=stats["abcd_bytes"]-size)
        if stats["abcd_plan"] == "phrase":
            stats["phrase_status"]="superseded"
        return (offer,)
    return best


def report_costs(report):
    groups = report["groups"]
    trials = [t for g in groups for t in g["train_trials"]]
    gates = [g["gate"] for g in groups if "gate" in g]
    report.update(train_us=sum(t.get("train_us",0) for t in trials),
                  train_calls=sum("train_us" in t for t in trials),
                  gate_count=len(gates), gate_passed=sum(g["passed"] for g in gates),
                  gate_audited=sum(g["audit"] for g in gates),
                  reused=sum(g.get("reuse_status") in ("selected","exact") for g in groups),
                  reuse_us=sum(g.get("reuse_us",0) for g in groups))
