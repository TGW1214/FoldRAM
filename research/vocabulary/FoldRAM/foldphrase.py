"""Select two groups by overlap of order-sensitive, position-independent byte strings.

The sketch is only a proposal mechanism. It is never a deduplication key or
a decoder input. Only the exact encoded size can replace an existing plan.
"""
from random import Random
import re
from statistics import median
from zlib import crc32

try:
    import _foldphrasebits
except ImportError:
    _foldphrasebits = None

SAMPLE = 24
MIN_TRAIN = 4
MIN_MARGIN = 35  # per thousand
SEED = 20261221
PAGE = 4096
WIDTH = 512
TABLES = bytes(b & 31 for b in Random(0xF012).randbytes(1024))
_T = tuple(TABLES[i:i+256] for i in range(0, len(TABLES), 256))
_RUN = re.compile(rb"(.)\1{32,}", re.DOTALL)


def _one(page):
    """Compute all anchor predicates together using four byte translations."""
    if len(page) < 32:
        return 0
    n = len(page)-31
    anchors = 0
    for table, step in zip(_T, (0, 5, 13, 23)):
        anchors ^= int.from_bytes(page[step:step+n].translate(table), "little")
    marks = anchors.to_bytes(n, "little")
    bits = bytearray(WIDTH)
    i = marks.find(b"\0")
    while i >= 0:
        h = crc32(page[i:i+32]) & 4095
        bits[h >> 3] |= 1 << (h & 7)
        following = marks.find(b"\0", i+1)
        if following == i+1:
            # Only skip windows that repeat this exact 32-byte value.
            # [i, end) contains starts through end-32 inclusive. The
            # window starting at end-31 can already see a different byte.
            run = _RUN.match(page, i)
            if run:
                following = marks.find(b"\0", run.end()-31)
        i = following
    return int.from_bytes(bits, "little")


def _similarity(x, y):
    # Fixed-point Sørensen–Dice on occupied bins, with empty pages scoring 0.
    return 2000 * (x & y).bit_count() // max(1, x.bit_count() + y.bit_count())


def _seeds(pages, stats):
    """Score shared ordered snippets on a deterministic sample of pages."""
    n = len(pages)
    gains = [[0]*n for _ in pages]
    for i, p in enumerate(pages):
        for j in range(i):
            gains[i][j] = gains[j][i] = _similarity(p, pages[j])

    if max(map(max, gains)) < MIN_MARGIN:
        stats["phrase_status"] = "weak_overlap"
        return None

    # Exclude self matches when comparing profiles and assigning samples.
    best, pair = -1, None
    for a in range(n):
        for b in range(a):
            delta = sum((r[a]-r[b])**2 for k, r in enumerate(gains) if k != a and k != b)
            if delta > best:
                best, pair = delta, (a, b)
    if best < (n-2)*MIN_MARGIN**2:
        stats["phrase_status"] = "weak_transfer"
        return None
    a, b = pair
    labels = [int(i == b or (i != a and r[a] < r[b])) for i, r in enumerate(gains)]
    for _ in range(4):
        members = [[i for i, y in enumerate(labels) if y == g] for g in (0, 1)]
        if min(map(len, members)) < MIN_TRAIN:
            stats["phrase_status"] = "small_sample"
            return None
        margins = []
        for i, row in enumerate(gains):
            score = [sum(row[j] for j in ids) / (len(ids) - (labels[i] == g))
                     for g, ids in enumerate(members)]
            margins.append(score[0] - score[1])
        updated = [int(d < 0) for d in margins]
        if updated == labels:
            break
        labels = updated
    else:
        stats["phrase_status"] = "unstable"
        return None

    separation = min(median(abs(margins[i]) for i in ids) for ids in members)
    stats["phrase_margin"] = round(separation, 3)
    if separation < MIN_MARGIN:
        stats["phrase_status"] = "weak_separation"
        return None
    return members


def _panel(group, indices):
    """Sketch just the complete pages of one ordered test panel."""
    if _foldphrasebits is None:
        return [_one(group[i*PAGE:(i+1)*PAGE]) for i in indices]
    data = b"".join(group[i*PAGE:(i+1)*PAGE] for i in indices)
    packed = memoryview(_foldphrasebits.sketch(data, TABLES))
    return [int.from_bytes(packed[i:i+WIDTH], "little") for i in range(0, len(packed), WIDTH)]


def propose(group, ids, page_size, minimum, stats):
    """Return a disjoint cover in first-use order or abstain."""
    if page_size != PAGE:
        raise ValueError("Unexpected FRX page size")
    full = [i for i in ids if (i+1)*PAGE <= len(group)]
    if len(full) < max(SAMPLE+16, 2*minimum):
        stats["phrase_status"] = "small"
        return None
    rng = Random(SEED)
    sample = rng.sample(full, SAMPLE)
    sketches = _panel(group, sample)
    members = _seeds(sketches, stats)
    if not members:
        return None
    # Require separation on an independent panel as well. A split fitted
    # only to sampling noise should not trigger two full encoding trials.
    unused = set(sample)
    reserve = rng.sample([i for i in full if i not in unused], 16)
    gaps = []
    for v in _panel(group, reserve):
        scores = [sum(_similarity(v, sketches[j]) for j in part) / len(part) for part in members]
        gaps.append(abs(scores[0] - scores[1]))
    stats["phrase_check"] = round(median(gaps), 3)
    if median(gaps) < MIN_MARGIN:
        stats["phrase_status"] = "unconfirmed"
        return None
    # Pay for a bulk native pass only after both panels pass. Offsets
    # below are logical page IDs (including holes and a possible tail).
    if _foldphrasebits is not None:
        packed = memoryview(_foldphrasebits.sketch(group, TABLES))

        def signature(i):
            return int.from_bytes(packed[i*WIDTH:(i+1)*WIDTH], "little")
    else:
        def signature(i):
            return _one(group[i*PAGE:(i+1)*PAGE])

    width = min(map(len, members))
    centers = [0, 0]
    for k, indices in enumerate(members):
        for i in indices[:width]:
            centers[k] |= sketches[i]
    # Ignore common bins and give both sides the same prototype count.
    a, b = centers
    a, b = a & ~b, b & ~a
    known = {sample[j]: g for g, indices in enumerate(members) for j in indices}
    parts = ([], [])
    strong = 0
    for i in ids:
        label = known.get(i)
        if label is None:
            x = signature(i)
            delta = (x & a).bit_count() - (x & b).bit_count()
            label = int(delta < 0)
            strong += abs(delta) * 1000 >= MIN_MARGIN*max(1, x.bit_count())
        parts[label].append(i)
    stats["phrase_confident"] = strong
    if min(map(len, parts)) < minimum or 2*strong < len(ids)-SAMPLE:
        stats["phrase_status"] = "weak_assignment"
        return None
    result = parts if parts[0][0] < parts[1][0] else parts[::-1]
    stats.update(phrase_status="proposed", phrase_pages=list(map(len, result)))
    return result
