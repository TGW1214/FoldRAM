"""Small, local, opt-in feedback model for FRX writer trials.

Every worker reads the same snapshot. Only the coordinator merges observations,
after the FRX is durable. The reader never imports this module.
"""
from array import array
from compression import zstd
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter_ns

FORMAT = "FoldRAM-learning-2"
LIMIT = 1024
MIN_SUPPORT = 4
RECHECK = 4
MIN_COST_US = 2000
DEFAULT = "FoldRAM-learning.json"


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(rows):
    return json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _load(path):
    try:
        with path.open("rb") as f:
            data = f.read(256*1024 + 1)
    except FileNotFoundError:
        return {}
    try:
        if len(data) > 256*1024:
            raise ValueError
        marker, checksum, rows = json.loads(data)
        if (marker != FORMAT or not isinstance(rows, dict) or len(rows) > LIMIT
                or checksum != _digest(_encode(rows))):
            raise ValueError
        for key, values in rows.items():
            bucket, mask, saving, cost, misses = values
            if (not re.fullmatch("[0-9a-f]{64}", key)
                    or not re.fullmatch("[0-9a-f]{32}", bucket)
                    or not all(type(v) is int for v in (mask,saving,cost,misses))
                    or not 0 <= mask <= 7 or not 0 <= saving <= 8 << 20
                    or not 0 <= cost < 1 << 63 or not 0 <= misses < RECHECK):
                raise ValueError
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid or unrelated FoldRAM learning history") from exc
    return rows


def _alias(a, b):
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


class History:
    """Bounded observations, one entry per distinct group and ownership layout."""
    def __init__(self, source, target, history, engine, *, series=None,
                 sample_limit=None, reuse="candidate"):
        p = Path(history) if history is not None else Path(target).with_name(DEFAULT)
        self.path = p.absolute()
        self.lock = self.path.with_name(self.path.name + ".lock")
        if any(_alias(x, Path(y)) for x in (self.path,self.lock) for y in (source,target)):
            raise ValueError("Keep history, input and output separate")
        if self.path.is_symlink() or not self.path.parent.is_dir():
            raise ValueError("Use a local history file with an existing parent")
        self.namespace = [FORMAT, sys.version_info[:3], zstd.zstd_version_info, engine]
        self.sample_limit, self.reuse = sample_limit, reuse
        self.vault = self.pending_dictionary = None
        if series is not None:
            from foldvault import Vault
            self.vault = Vault(self.path, series, source, target)
            self.namespace += ["series", _digest(series.encode("utf8"))]
        if sample_limit is not None:
            self.namespace += ["limit", sample_limit]
        self.profile = None
        if reuse in ("vocab", "vocab-exact"):
            from foldvocab import Profile
            self.profile = Profile(self, source, target)
        self.rows = _load(self.path)
        self.buckets = {}
        for bucket, mask, saved, cost, misses in self.rows.values():
            agg = self.buckets.setdefault(bucket, [0,0,0,0])
            agg[0] += 1
            agg[1] += saved
            agg[2] += cost
            # Rows are chronological. Only the newest observation owns this
            # bucket's skip counter; older counters are intentionally ignored.
            agg[3] = misses

    def remember(self, selected, stats):
        # Coordinator only. Workers see an immutable snapshot for the build.
        # Retain at most one compressed record, never a group in the report.
        if self.profile is not None:
            self.profile.remember(stats)
        for part in selected:
            if part.mode in ("trained","reused") and part.dictionary:
                self.pending_dictionary = part.dictionary, stats["train_saved_bytes"]

    def publish_dictionary(self):
        if self.vault is None or self.pending_dictionary is None:
            return "unchanged"
        from foldfast import DICT_HEADER
        record, saving = self.pending_dictionary
        raw = zstd.decompress(record[DICT_HEADER.size:])
        if raw == self.vault.raw:
            return "unchanged"
        return self.vault.save(raw, saving)

    def context(self, keys, number):
        return self, hashlib.sha256(keys).digest(), number

    def finish(self, groups):
        pending = [g.pop("_feedback") for g in groups if "_feedback" in g]
        result = dict(status="unchanged", entries=len(self.rows), observations=0)
        if not pending:
            return result
        try:
            # An existing lock never belongs to this operation. Do not wait,
            # delete it or replace it. A missed history update cannot harm FRX.
            with self.lock.open("xb"):
                pass
        except FileExistsError:
            return dict(result, status="busy")
        try:
            if self.path.is_symlink():
                raise ValueError("Unexpected history link")
            rows = _load(self.path)
            latest = {v[0]:k for k,v in rows.items()}
            for key, bucket, outcome in pending:
                if outcome is None:
                    if bucket in latest:
                        v = rows[latest[bucket]]
                        v[4] = min(RECHECK-1, v[4]+1)
                    continue
                rows.pop(key, None)
                rows[key] = [bucket, *outcome, 0]
                latest[bucket] = key
                result["observations"] += 1
            rows = dict(list(rows.items())[-LIMIT:])
            data = _encode([FORMAT, _digest(_encode(rows)), rows])
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                    temporary = Path(f.name)
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            return dict(result, status="saved", entries=len(rows))
        finally:
            self.lock.unlink(missing_ok=True)


def _signature(history, group_hash, group, best, stats, coarse, fixed_skip):
    # Equal groups with different first owners must not share labels. Include
    # partition membership and the real cost of each current ABCD candidate.
    h = hashlib.sha256(group_hash)
    h.update(_encode([history.namespace, len(group), stats["abcd_plan"]]))
    for part in best:
        h.update(_encode([part.mode, len(part.ids), part.size, len(part.dictionary)]))
        h.update(array("H", part.ids))
    key = h.hexdigest()
    if key in history.rows:
        return key, history.rows[key][0]
    # The generalizer deliberately does not use hashes of the input bytes.
    # Quantize record size, dictionary size and the broad byte distribution.
    first = best[0]
    n = len(first.ids)
    profile = 0
    if coarse and len(best) == 1:
        hist = list(map(sum, zip(*(coarse[i] for i in first.ids))))
        total = sum(hist)
        profile = sum(1 << i for i,v in enumerate(hist) if 10*v >= total)
    band = None
    if len(best)==1 and not fixed_skip and "probe_bytes" not in stats:
        # Measure cross-page transfer before generalizing: marginal byte
        # counts alone cannot distinguish a new vocabulary from random IDs.
        from foldadaptive import _probe_bytes, PAGE
        raw = n*PAGE - max(0,(first.ids[-1]+1)*PAGE-len(group))
        joined = _probe_bytes(group, first.ids)
        band = (len(first.records)-joined)*32//raw
        stats["transfer_band"] = band
    features = [history.namespace, band, len(best), stats["abcd_plan"], first.mode,
                n.bit_length(), len(first.records)//(n*256),
                len(first.dictionary)//8192, profile, bool(first.shared)]
    return key, _digest(_encode(features))[:32]


class Decision:
    """Predict which global and local trials to run before dictionary training."""
    def __init__(self, context, group, best, stats, coarse, fixed_skip):
        history, group_hash, number = context
        key, bucket = _signature(history, group_hash, group, best, stats, coarse, fixed_skip)
        self.key, self.bucket = key, bucket
        seen, saved, cost, misses = history.buckets.get(bucket, (0,0,0,0))
        self.action = "observe"
        self.mask = 7
        if key in history.rows:
            self.action = "replay"
            self.mask = history.rows[key][1]
        elif (not fixed_skip and len(best) == 1 and seen >= MIN_SUPPORT and not saved
              and "probe_bytes" not in stats and cost >= MIN_COST_US*seen):
            if misses >= RECHECK-1 or (number+1) % RECHECK == 0:
                self.action = "audit"
            else:
                self.action, self.mask = "similar", 0
        stats["learning"] = dict(action=self.action, support=seen,
                                 mean_saved_bytes=saved//max(1,seen),
                                 mean_trial_us=cost//max(1,seen))
        self.start = perf_counter_ns()

    def skip(self, candidate):
        if not (self.mask & (1 << candidate)):
            return self.action
        return None

    def record(self, best, chosen, stats):
        elapsed = (perf_counter_ns()-self.start)//1000
        trials = stats["train_trials"]
        if self.action == "similar":
            stats["_feedback"] = (self.key, self.bucket, None)
            return
        if self.action == "replay" or any(t["status"]=="training_failed" for t in trials):
            return
        if all(t["status"] in ("small","skipped") for t in trials):
            return
        # A bit means the candidate actually contributed to the winning plan.
        # Count only observed outcomes. Never turn an omitted trial into a loss.
        mask = int(stats["plan"]=="trained")
        if stats["plan"]=="trained_parts":
            for i,(before,after) in enumerate(zip(best,chosen,strict=True),1):
                if before is not after:
                    mask |= 1 << i
        outcome = [mask, stats["train_saved_bytes"], elapsed]
        stats["_feedback"] = (self.key, self.bucket, outcome)
