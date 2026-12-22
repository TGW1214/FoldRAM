"""Opt-in FRX writer. Propose partitions on logical bytes, price only first owners.

No candidate sees the destination, the global ownership table or the final
index. A bounded worker returns one winning group. Only its coordinator can
patch absolute dictionary references and publish physical record addresses.
"""
from array import array
from collections import Counter
from dataclasses import dataclass
import math
import sys
from threading import get_ident
from time import perf_counter_ns
import zlib
from compression import zstd

import foldfast as frx

try:
    import _foldhist
except ImportError:
    _foldhist = None

PAGE = frx.PAGE
STEP = 256 * 1024
MIN_SIDE = frx.MIB
MIN_CLUSTER = STEP // PAGE
MIN_PHRASE_GAIN_PERCENT = 2
PER_STEP = STEP // PAGE
TRAIN_MODE = "abcd-train"
PREDICT_MODE = "abcd-predict"
LEARN_MODE = "abcd-learn"
MODES = ("a", "ab", "abc", "abcd", TRAIN_MODE, PREDICT_MODE, LEARN_MODE)


def _counts(raw):
    """Exact block histograms and 16-bin page histograms, including a short tail."""
    if _foldhist is not None:
        packed, bins = _foldhist.counts(raw)
        fine, coarse = array("I", packed), array("H", bins)
        if sys.byteorder != "little":
            fine.byteswap()
            coarse.byteswap()
        return ([fine[i:i+256] for i in range(0, len(fine), 256)],
                [coarse[i:i+16] for i in range(0, len(coarse), 16)])
    fine, coarse = [], []
    for start in range(0, len(raw), PAGE):
        if start % STEP == 0:
            block = [0] * 256
            fine.append(block)
        page = [0] * 16
        for byte, count in Counter(raw[start:start+PAGE]).items():
            block[byte] += count
            page[byte >> 4] += count
        coarse.append(page)
    return fine, coarse


def _bits(counts):
    n = sum(counts)
    return n * math.log2(n) - math.fsum(v * math.log2(v) for v in counts if v)


def _boundary(fine, length):
    """Score each allowed cut in O(256) from prefix and suffix counts."""
    right = list(map(sum, zip(*fine)))
    left = [0] * 256
    whole = best = _bits(right)
    cut = None
    for i, block in enumerate(fine, 1):
        pos = i * STEP
        if length - pos < MIN_SIDE:
            break
        for k, count in enumerate(block):
            left[k] += count
            right[k] -= count
        if pos >= MIN_SIDE:
            bits = _bits(left) + _bits(right)
            if bits < best:
                best, cut = bits, pos // PAGE
    gain = whole - best
    # A cheap proposal gate, never charged as a predicted on-disk saving.
    return (cut if gain >= length / 32 else None), gain


def _clusters(coarse, owners):
    """Deterministic farthest pair followed by nearest-prototype assignment.

    Compare normalized coarse frequencies. A partial last page may follow a
    center but cannot become one. Ties go to the first center.
    """
    full = [i for i in owners if sum(coarse[i]) == PAGE]
    if len(full) < 2 * MIN_CLUSTER:
        return None

    def distance(i, j):
        return sum(abs(x-y) for x, y in zip(coarse[i], coarse[j]))

    a = max(full, key=lambda i: distance(i, full[0]))
    # Triangle inequality bounds all pairwise distances. This saves a
    # second pass on uniform noise without discarding any eligible pair.
    if 2 * distance(a, full[0]) < PAGE // 3:
        return None
    b = max(full, key=lambda i: distance(i, a))
    if distance(a, b) < PAGE // 3:
        return None
    # Use signed weights so all 16-bin comparisons share a linear projection.
    weights = [x-y for x, y in zip(coarse[a], coarse[b])]
    middle = sum(w*(x+y) for w, x, y in zip(weights, coarse[a], coarse[b]))
    parts = ([], [])
    for i in owners:
        row = coarse[i]
        score = sum(w*x for w, x in zip(weights, row))
        parts[2 * score * PAGE < middle * sum(row)].append(i)
    if min(map(len, parts)) < MIN_CLUSTER:
        return None
    # Order the dictionary table by first appearance, not by centroid label.
    return parts if parts[0][0] < parts[1][0] else parts[::-1]


def _materialize(group, ids):
    if ids[-1] - ids[0] + 1 == len(ids):
        return group[ids[0]*PAGE:(ids[-1]+1)*PAGE]
    view = memoryview(group)
    return b"".join(view[i*PAGE:(i+1)*PAGE] for i in ids)


@dataclass
class _Part:
    ids: list
    mode: str
    dictionary: bytes
    records: bytearray
    offsets: list
    shared: list
    orphan: int

    @property
    def size(self):
        return len(self.dictionary) + len(self.records)


def _encode(group, ids, choice, *, budget=None):
    mode, content, reason = choice
    # Retain the old 1 MiB encoder reset points. Mask out non-owners, also
    # for discontiguous clusters. The last page always keeps its real length.
    mask = bytearray((len(group) + PAGE - 1) // PAGE)
    for i in ids:
        mask[i] = 1
    records = bytearray()
    for i in range(0, len(mask), frx.MIB // PAGE):
        section = bytes(mask[i:i + frx.MIB // PAGE])
        if any(section):
            records += frx._pack(group, i*PAGE, section, mode, content)[1]
            if budget is not None and budget.check(i//(frx.MIB//PAGE),len(records)):
                return None
    pos = 0
    offsets, shared = [], []
    for i in ids:
        offsets.append(pos)
        code = frx.RECORD.unpack_from(records, pos)[0]
        size = code & 8191
        if not 0 < size <= min(PAGE, len(group)-i*PAGE):
            raise ValueError("Invalid adaptive record length")
        if code >> 13 == frx.SHARED:
            if not content or size <= frx.REF.size:
                raise ValueError("Invalid adaptive dictionary reference")
            shared.append(pos + frx.RECORD.size)
        pos += frx.RECORD.size + size
    if pos != len(records):
        raise ValueError("Invalid adaptive encoder output")
    offsets.append(pos)
    dictionary = b""
    orphan = 0
    if content:
        payload = zstd.compress(content, level=6)
        dictionary = frx.DICT_HEADER.pack(len(payload), zlib.crc32(content)) + payload
        if not shared:
            orphan, dictionary = len(dictionary), b""
    return _Part(ids, reason, dictionary, records, offsets, shared, orphan)


def _choose_part(group, ids):
    data = _materialize(group, ids)
    return _encode(group, ids, frx._choose(data))


def _probe_bytes(group, ids):
    """Probe all owner pages in one Zstd stream. Bound Python-side copies."""
    param = zstd.CompressionParameter
    codec = zstd.ZstdCompressor(options={param.compression_level: 3, param.window_log: 22})
    cost = 0
    for start in range(0, len(ids), PER_STEP):
        cost += len(codec.compress(_materialize(group, ids[start:start+PER_STEP])))
    return cost + len(codec.flush())


def _partition_distance(coarse, parts):
    """Total variation in basis points over every owner, including a tail."""
    left, right = (list(map(sum, zip(*(coarse[i] for i in ids)))) for ids in parts)
    a, b = sum(left), sum(right)
    l1 = sum(abs(x*b - y*a) for x, y in zip(left, right))
    return 10000*l1//(2*a*b)


def _predict_training(group, ids, best, stats):
    """Predict only the global trial. Preserve both local trials on a split.

    This is a cost heuristic. A false negative can lose P2 savings but cannot
    discard the already priced ABCD plan. Never inspect names or past builds.
    """
    if len(ids) - int((ids[-1] + 1)*PAGE > len(group)) < MIN_CLUSTER:
        return None
    if len(best) == 1:
        part, = best
        raw = PAGE * len(ids) - max(0, (ids[-1]+1)*PAGE - len(group))
        payload = len(part.records) - len(ids)*frx.RECORD.size
        if not part.shared and 100*payload >= 99*raw:
            # Uncompressed individual pages can still share many substrings.
            # Do a plain joint probe before ruling out a useful dictionary.
            packed = _probe_bytes(group, ids)
            stats["probe_bytes"] = raw
            stats["probe_stored_bytes"] = packed
            if packed >= raw:
                return "no_transfer"
        elif (len(ids) >= 256 and len(part.shared) == len(ids)
              and len(part.dictionary) <= frx.DICTIONARY//16
              and len(part.records) <= len(ids)*PAGE//16
              and all(b-a <= PAGE//8 for a, b in zip(part.offsets, part.offsets[1:]))):
            # A tiny, universally used dictionary and already short records.
            return "compact"
        return None

    # Two highly effective but unrelated dictionaries rarely benefit from
    # pooling. Close alphabets and marginal partitions keep the whole trial.
    single = min(v for k, v in stats["candidates"].items()
                 if k in ("legacy", "unique", "plain"))
    if (4*stats["estimated_bytes"] > 3*single or
            any(len(p.ids) < 256 or 10*len(p.shared) < 9*len(p.ids)
                or 4*len(p.records) > len(p.ids)*PAGE for p in best)):
        return None
    if stats["plan"] in ("split", "cluster") and stats["partition_tv_bp"] >= 6000:
        return "separated"
    return None


def _train_part(group, ids, trial, skip=None, sample_limit=None):
    """Price a raw dictionary using full first-owner pages in logical order."""
    full = len(ids) - int((ids[-1]+1)*PAGE > len(group))
    if skip and full >= MIN_CLUSTER:
        trial.update(status="skipped", reason=skip, samples=full)
        return None
    view = memoryview(group)
    samples = [view[i*PAGE:(i+1)*PAGE] for i in ids if (i+1)*PAGE <= len(group)]
    trial["samples"] = len(samples)
    if len(samples) * PAGE < 4 * frx.DICTIONARY:
        trial["status"] = "small"
        return None
    if sample_limit is not None and sample_limit < len(samples):
        n = len(samples)
        samples = [samples[(2*i+1)*n//(2*sample_limit)] for i in range(sample_limit)]
        trial.update(available=n,samples=len(samples))
    try:
        start = perf_counter_ns()
        try:
            result = zstd.train_dict(samples, frx.DICTIONARY + 2048)
        finally:
            trial["train_us"] = (perf_counter_ns()-start)//1000
        blob = result.dict_content
    except (zstd.ZstdError, ValueError):
        trial["status"] = "training_failed"
        return None
    if len(blob) < frx.DICTIONARY:
        trial["status"] = "short_dictionary"
        return None
    raw = blob[-frx.DICTIONARY:]
    if raw.startswith(b"\x37\xa4\x30\xec"):
        # Native CDict/DDict can interpret this prefix as a formatted dict.
        trial["status"] = "reserved_prefix"
        return None
    part = _encode(group, ids, (frx.SHARED, raw, "trained"))
    if not part.shared:
        trial["status"] = "unused"
        return None
    trial.update(status="priced", bytes=part.size, dictionary_bytes=len(part.dictionary))
    return part


def _price_training(group, ids, best, stats, *, predict=False, feedback=None, coarse=None):
    """Compare one global dictionary and optional per-part replacements.

    Parts own disjoint records. References have fixed width, so a cheaper
    part can be substituted without changing any other part's cost.
    """
    trials = [{}]
    price = stats["estimated_bytes"]
    index = stats["index_bytes"]
    stats.update(abcd_plan=stats["plan"], abcd_bytes=price, train_trials=trials,
                 train_saved_bytes=0, train_status="no_saving")
    chosen = best
    skip = _predict_training(group, ids, best, stats) if predict else None
    decision = None
    if feedback and len(ids) - int((ids[-1]+1)*PAGE > len(group)) >= MIN_CLUSTER:
        from foldlearn import Decision
        decision = Decision(feedback, group, best, stats, coarse, skip)
        skip = skip or decision.skip(0)
    limit = feedback[0].sample_limit if feedback else None
    bypass = False
    if (feedback and feedback[0].profile is not None and not skip
            and len(best)==1 and len(ids)-int((ids[-1]+1)*PAGE>len(group)) >= MIN_CLUSTER):
        from foldvocab import trial as vocabulary_trial
        whole, bypass = vocabulary_trial(group, ids, trials[0], feedback[0], stats, limit)
    else:
        whole = _train_part(group, ids, trials[0], skip, limit)
    if whole is not None:
        size = index + whole.size
        label = "reused" if bypass else "trained"
        stats["candidates"][label] = size
        if size < price:
            chosen = (whole,)
            stats.update(plan=label, estimated_bytes=size)
    del whole
    if len(best) == 2:
        mixed = []
        for original in best:
            trial = {"original_bytes": original.size}
            trials.append(trial)
            skip = decision.skip(len(trials)-1) if decision else None
            trained = _train_part(group, original.ids, trial, skip, limit)
            mixed.append(trained if trained is not None and trained.size < original.size else original)
            del trained
        size = index + sum(part.size for part in mixed)
        stats["candidates"]["trained_parts"] = size
        if size < stats["estimated_bytes"]:
            chosen = tuple(mixed)
            stats.update(plan="trained_parts", estimated_bytes=size)
    if stats["estimated_bytes"] < price:
        stats.update(train_status="selected", train_saved_bytes=price-stats["estimated_bytes"])
        if stats["abcd_plan"] == "phrase" and stats["plan"] == "trained":
            stats["phrase_status"] = "superseded"
    elif all(t["status"] != "priced" for t in trials):
        stats["train_status"] = next((t["status"] for t in trials
                                      if t["status"] != "skipped"), "skipped")
    if decision and not bypass and trials[0].get("status") != "cached":
        decision.record(best, chosen, stats)
    return chosen


def select(group, ids, choice, level, feedback=None):
    """Return the cheapest eligible encoding. Earlier candidates win ties."""
    predict = level in (PREDICT_MODE, LEARN_MODE)
    train = predict or level == TRAIN_MODE
    if train:
        level = "abcd"
    n = (len(group) + PAGE - 1) // PAGE
    index = n * frx.REF.size
    stats = dict(plan="legacy", logical=n, unique=len(ids), index_bytes=index, candidates={})
    if not ids:
        stats.update(plan="duplicate", estimated_bytes=index, legacy_bytes=index, dictionaries=0,
                     modes=[], split_status="no_new_pages", cluster_status="no_new_pages")
        if train:
            stats.update(abcd_plan="duplicate", abcd_bytes=index, train_status="duplicate",
                         train_trials=[], train_saved_bytes=0)
        if feedback:
            stats["reuse_status"] = "duplicate"
        return get_ident(), (), stats

    original = _encode(group, ids, choice)
    best = (original,)
    stats["legacy_bytes"] = index + original.size + original.orphan
    stats["candidates"]["legacy"] = index + original.size
    stats["estimated_bytes"] = index + original.size
    del original

    def consider(name, parts):
        nonlocal best
        size = index + sum(part.size for part in parts)
        stats["candidates"][name] = size
        if name == "phrase":
            # D closes the ABCD search. Its baseline is the winning ABC plan including the
            # complete index. Keep small positive gains visible in diagnostics.
            baseline = stats["estimated_bytes"]
            if size >= baseline:
                stats["phrase_status"] = "no_saving"
                return
            if 100 * (baseline - size) < MIN_PHRASE_GAIN_PERCENT * baseline:
                stats["phrase_status"] = "below_minimum"
                return
            stats["phrase_status"] = "selected"
        if size < stats["estimated_bytes"]:
            best = parts
            stats.update(plan="unique" if name == "plain" else name, estimated_bytes=size)

    # Equal input implies an identical _choose result. Avoid a second encode
    # for this case, or for different samples selecting the very same codec.
    if len(ids) != n:
        unique = _materialize(group, ids)
        fresh = frx._choose(unique)
        if fresh[:2] != choice[:2]:
            consider("unique", (_encode(group, ids, fresh),))
        if fresh[0] == frx.SHARED:
            plain = frx._choose(unique, allow_dictionary=False)
            if plain[:2] != choice[:2]:
                consider("plain", (_encode(group, ids, plain),))
        del unique
    stats["split_status"] = stats["cluster_status"] = "disabled"
    coarse = None
    if level != "a":
        coarse = _partition(group, ids, "abc" if level == "abcd" else level, stats, consider)
        if predict and stats["plan"] in ("split", "cluster"):
            stats["partition_tv_bp"] = _partition_distance(coarse, (p.ids for p in best))
        if not feedback:
            coarse = None
    if level == "abcd":
        if len(best) == 2 and 10 * stats["estimated_bytes"] <= 9 * stats["legacy_bytes"]:
            # The earlier two-way plan already saved at least 10%. Avoid
            # repricing an obvious split in the more expensive second pass.
            stats["phrase_status"] = "prior_partition"
        else:
            from foldphrase import propose
            parts = propose(group, ids, PAGE, MIN_CLUSTER, stats)
            if parts is not None:
                if tuple(v.ids for v in best) == parts:
                    stats["phrase_status"] = "same_as_best"
                else:
                    consider("phrase", tuple(_choose_part(group, part) for part in parts))
    if feedback and feedback[0].vault is not None:
        from foldreuse import choose
        best = choose(group, ids, best, stats, feedback, coarse)
    elif train:
        if feedback:
            stats["reuse_status"] = "no_vault"
        best = _price_training(group, ids, best, stats, predict=predict,
                               feedback=feedback, coarse=coarse)
    stats["dictionaries"] = sum(bool(v.dictionary) for v in best)
    stats["modes"] = [v.mode for v in best]
    return get_ident(), best, stats


def _partition(group, ids, level, stats, consider):
    if len(ids) < 2 * MIN_CLUSTER or (level == "ab" and len(group) < 2 * MIN_SIDE):
        stats["split_status"] = "small"
        if level == "abc":
            stats["cluster_status"] = "small"
        return
    fine, coarse = _counts(group)
    sides = None
    if len(group) >= 2 * MIN_SIDE:
        cut, gain = _boundary(fine, len(group))
        stats.update(split_page=cut, split_gain_bits=round(gain, 3), split_status="weak_distribution")
        if cut is not None:
            sides = ([i for i in ids if i < cut], [i for i in ids if i >= cut])
            if all(sides):
                consider("split", tuple(_choose_part(group, side) for side in sides))
                stats["split_status"] = "priced"
            else:
                stats["split_status"] = "empty_side"
    else:
        stats["split_status"] = "short"
    if level != "abc":
        return
    clusters = _clusters(coarse, ids)
    if not clusters:
        stats["cluster_status"] = "weak_or_small"
    elif sides and all(sides) and clusters[0][-1] < clusters[1][0]:
        # A second contiguous cut is outside the one-cut search budget.
        # C is for non-contiguous reuse. Retain its proposed cut for audit.
        stats["cluster_status"] = "same_as_split" if clusters == sides else "contiguous"
        stats["cluster_cut"] = clusters[1][0]
    else:
        stats["cluster_status"] = "priced"
        stats["cluster_pages"] = list(map(len, clusters))
        consider("cluster", tuple(_choose_part(group, part) for part in clusters))
    return coarse


def commit(out, pointers, first, parts, stats):
    """Patch the selected parts once and emit records in logical first-use order."""
    start = out.tell()
    for part in parts:
        if part.dictionary:
            offset = out.tell()
            out.write(part.dictionary)
            for slot in part.shared:
                frx.REF.pack_into(part.records, slot, offset)
    # Index by group-local logical page. Each part is already in ascending
    # order. Emit whole runs directly instead of copying another 4 MiB.
    physical = [None] * len(first)
    for part in parts:
        data = memoryview(part.records)
        for i, a, b in zip(part.ids, part.offsets, part.offsets[1:]):
            if physical[i] is not None:
                raise ValueError("Repeated adaptive page")
            physical[i] = (data, a, b)
    pos = out.tell()
    pending = None
    lo = hi = 0
    for slot, owner in zip(physical, first, strict=True):
        if owner == len(pointers):
            if slot is None:
                raise ValueError("Missing adaptive page")
            data, a, b = slot
            if pending is not data:
                if pending is not None:
                    out.write(pending[lo:hi])
                pending, lo = data, a
            hi = b
            pointers.append(pos)
            pos += b-a
        else:
            pointers.append(pointers[owner])
    if pending is not None:
        out.write(pending[lo:hi])
    if out.tell() - start + len(first)*frx.REF.size != stats["estimated_bytes"]:
        raise ValueError("Adaptive group size mismatch")
