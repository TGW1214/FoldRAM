"""CPU-only experimental vocabulary gate. One bounded profile per history.
Only trusted, local series. Hashes here are integrity and equality hints, not
access control. A successful shortcut never counts as a new training label.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
from time import perf_counter_ns

from foldfast import PAGE, GROUP, SHARED
from foldlearn import _alias

MODES = ("vocab", "vocab-exact")
WINDOWS = struct.Struct("<" + "16s48x" * (PAGE//64))
LIMIT = 1024
AUDIT = 4
VERSION = b"FVOC0001"
HEAD = struct.Struct("<8s32s32s32sIHH")
MAX_BYTES = 32 + HEAD.size + 8*LIMIT


def training_signature(group, ids, limit):
    # Match _train_part: only full first-owner pages in their original order.
    # Repeated references and final short pages do not feed the trainer.
    n = len(ids) - int((ids[-1]+1)*PAGE > len(group))
    full = ids[:n]
    if limit is not None and limit < n:
        full = [full[(2*j+1)*n//(2*limit)] for j in range(limit)]
    h = sha256()
    view = memoryview(group)
    for i in full:
        h.update(view[i*PAGE:(i+1)*PAGE])
    return full, h.digest()


def words(group, ids):
    # Aligned, format-independent probes. Unknown or heterogeneous => train.
    counts = Counter()
    for i in ids:
        counts.update(WINDOWS.unpack_from(group, i*PAGE))
    hot = [word for word, n in counts.items() if n >= 3]
    if len(hot) > LIMIT or sum(counts[w] for w in hot) < len(ids)*(PAGE//64)//8:
        return ()
    return tuple(sorted({sha256(w).digest()[:8] for w in hot}))


class Profile:
    """An immutable snapshot plus one coordinator-owned pending replacement."""
    def __init__(self, history, source, target):
        v = history.vault
        self.path = v.path.with_name(v.path.name + ".vocab")
        self.lock = self.path.with_name(self.path.name + ".lock")
        for x in (self.path, self.lock):
            for y in (Path(source), Path(target), history.path, history.lock, v.path, v.lock):
                if _alias(x, y):
                    raise ValueError("Keep vocabulary metadata separate from data, vault and locks")
        # One profile stores the last winning global training context. Do
        # not let several workers consume the same skip budget in one build.
        self.single_group = os.stat(source).st_size <= GROUP
        self.scope = sha256(json.dumps(history.namespace, separators=(",",":")).encode()).digest()
        self.anchor, self.pending, self.invalid, self.size = None, None, False, 0
        self.digest = sha256(v.raw).digest() if v.raw else None
        try:
            meta = self.path.lstat()
            self.size = meta.st_size
            if not stat.S_ISREG(meta.st_mode) or not 32+HEAD.size <= self.size <= MAX_BYTES:
                raise ValueError("profile size")
            with self.path.open("rb") as f:
                blob = f.read(MAX_BYTES+1)
            data = blob[32:]
            if len(blob) != self.size or sha256(data).digest()!=blob[:32] or (len(data)-HEAD.size)%8:
                raise ValueError("profile checksum")
            tag, scope, digest, key, cost, n, skips = HEAD.unpack_from(data)
            if tag != VERSION or n<64 or n>1024 or not 0 < cost < 8<<20 or skips>=AUDIT:
                raise ValueError("profile fields")
            if scope==self.scope and digest==self.digest:
                tokens = tuple(t[0] for t in struct.iter_unpack("8s",data[HEAD.size:]))
                self.anchor = (key, cost, n, skips, tokens)
        except FileNotFoundError:
            pass
        except (ValueError, OSError, struct.error):
            self.invalid = True

    def remember(self, stats):
        candidate = stats.pop("_vocab", None)
        if candidate is not None:
            self.pending = candidate

    def save(self, vault):
        if self.invalid:
            return "invalid"
        if self.pending is None or not vault.raw:
            return "unchanged"
        key, cost, n, skips, tokens, digest = self.pending
        if sha256(vault.raw).digest()!=digest:
            return "stale"
        raw = HEAD.pack(VERSION,self.scope,digest,key,cost,n,skips)+b"".join(tokens)
        temp = None
        try:
            with self.lock.open("xb"):
                pass
        except FileExistsError:
            return "busy"
        try:
            if self.path.is_symlink():
                return "invalid"
            with tempfile.NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
                temp=Path(f.name)
                f.write(sha256(raw).digest()+raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp,self.path)
            temp=None
            self.size=32+len(raw)
            return "saved"
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
            self.lock.unlink(missing_ok=True)


def trial(group, ids, trial, history, stats, limit):
    """Return (part, heuristic_skip). Only substitutes a single global trial."""
    from foldadaptive import _encode, _train_part
    from compression import zstd
    from foldfast import DICT_HEADER
    start=perf_counter_ns()
    full, key=training_signature(group,ids,limit)
    profile=history.profile
    v=history.vault
    info=stats["vocab"]={"decision":"cold", "samples":len(full)}
    stats["reuse_status"]="not_used"
    exact_only=history.reuse=="vocab-exact"
    tokens=None
    offer=None
    anchor=profile.anchor
    if anchor:
        old_key, old_size, n, skips, prior=anchor
        exact=key==old_key
        # The exact branch substitutes the identical training result, not
        # the entire old output. Re-price current records and index as usual.
        if exact:
            info["decision"]="exact"
            trial.update(samples=len(full),status="cached")
            part=_encode(group,ids,(SHARED,v.raw,"trained"))
            stats["reuse_status"]="exact"
            info["us"]=(perf_counter_ns()-start)//1000
            if not part.shared:
                trial.update(status="unused")
                return None,False
            trial.update(bytes=part.size,dictionary_bytes=len(part.dictionary))
            return part,False
        info["decision"]="changed"
        if (not exact_only and profile.single_group and n==len(ids)==len(full) and prior):
            tokens=words(group,full)
            added=len(set(tokens)-set(prior))
            lost=len(set(prior)-set(tokens))
            info.update(added=added,lost=lost,terms=len(tokens),skips=skips)
            if tokens==prior:
                # Inspect EVERY record, not just the sample. The 1/512 bound
                # is against the anchor only, never a proof against fresh fit.
                offer=_encode(group,ids,(SHARED,v.raw,"reused"))
                stats["candidates"]["reused"]=stats["index_bytes"]+offer.size
                info.update(decision="cost",delta=offer.size-old_size,anchor_B=old_size)
                if (offer.shared and offer.size*512<=old_size*513 and
                     stats["candidates"]["reused"]<stats["estimated_bytes"]):
                    if skips+1<AUDIT:
                        stats["_vocab"]=(old_key,old_size,n,skips+1,prior,profile.digest)
                        info.update(decision="stable",us=(perf_counter_ns()-start)//1000)
                        stats["reuse_status"]="selected"
                        trial.update(status="bypassed",samples=len(full))
                        return offer,True
                    info["decision"]="audit"
            else:
                info["decision"]="drift" if tokens else "sparse"
    if v.raw is None:
        stats["reuse_status"]=v.status
    info["us"]=(perf_counter_ns()-start)//1000
    part=_train_part(group,ids,trial,None,limit)
    if offer is not None and trial.get("status") != "training_failed":
        fresh=stats["estimated_bytes"]-stats["index_bytes"]
        if part is not None:
            fresh=min(fresh,part.size)
        info["miss_if_skipped_B"]=offer.size-fresh
    if part is not None and part.size+stats["index_bytes"]<stats["estimated_bytes"]:
        t=perf_counter_ns()
        if tokens is None:
            tokens=words(group,full) if not exact_only and len(full)==len(ids) else ()
        raw=zstd.decompress(part.dictionary[DICT_HEADER.size:])
        stats["_vocab"]=(key,part.size,len(full),0,tokens,sha256(raw).digest())
        info["us"]+=(perf_counter_ns()-t)//1000
    return part,False
