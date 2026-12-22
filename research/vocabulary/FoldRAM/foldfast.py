"""FoldRAM 2. Independent 4 KiB pages in an immutable memory-mapped file."""
import argparse
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time
import weakref
import zlib
from array import array
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from threading import RLock, get_ident

try:
    import _foldrows as native
except ImportError:
    native = None

try:
    import _foldpages as pages_codec
except ImportError:
    pages_codec = None

try:
    import _foldparallel as parallel_codec
except ImportError:
    parallel_codec = None

MIB = 1 << 20
PAGE = 4096
GROUP = 4 * MIB
DICTIONARY = 65536
MAGIC = b"FOLDRX02"
HEADER = struct.Struct("<8sQQ32s")
RECORD = struct.Struct("<HI")
REF = struct.Struct("<Q")
DICT_HEADER = struct.Struct("<II")
RAW, ZSTD, ROWS, SHARED = range(4)
LONG_MATCH = 4  # Encoder selection only. Records are still regular ZSTD.
INDEX_START = HEADER.size + 32


def _check(value):
    if not value:
        raise ValueError("Damaged or unsupported FoldRAM 2 file")


@contextmanager
def _new(path):
    out = Path(path).open("xb")
    try:
        with out:
            yield out
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


@lru_cache(maxsize=None)
def _ramp(step, rows):
    """step * row modulo 256 for rows 1 to rows - 1. At most 256 steps and 6 row counts."""
    return bytes(step * row & 255 for row in range(1, rows))


@lru_cache(maxsize=None)
def _shift(start):
    """Translation table that adds start modulo 256."""
    return bytes((value + start) & 255 for value in range(256))


def _unrows(payload):
    """Portable inverse of the affine column predictor in foldrows.c.

    Whole columns and whole runs of stored bytes are copied at once, never
    one byte per row.
    """
    _check(4 <= len(payload) <= PAGE)
    width, ns, nd, ne = payload[:4]
    width = width or 256
    _check(width >= 8 and not (width & (width - 1)))
    rows = PAGE // width
    i = 4 + width
    literal = i + 2 * ns + 2 * nd + 3 * ne
    _check(literal <= len(payload))
    base = payload[4:i]
    result = bytearray(base * rows)
    spans = []
    count = end = 0  # stored bytes per row, end of the previous span
    for _ in range(ns):
        a, b = payload[i:i+2]
        _check(a >= end and a + b < width)
        spans.append((a, b + 1, count))
        count += b + 1
        end = a + b + 1
        i += 2
    _check(literal + count * (rows - 1) == len(payload))
    # Rows 1.. are stored one after another, count bytes each. Copy a narrow
    # span column by column and a wide one row by row, whichever is fewer copies.
    for start, length, offset in spans:
        if length < rows:
            for k in range(length):
                result[width+start+k::width] = payload[literal+offset+k::count]
        else:
            source = literal + offset
            for row in range(width + start, PAGE, width):
                result[row:row+length] = payload[source:source+length]
                source += count
    for _ in range(nd):
        column, step = payload[i:i+2]
        _check(column < width)
        i += 2
        result[width+column::width] = _ramp(step, rows).translate(_shift(base[column]))
    patches = payload[i:literal]
    _check(not ne or max(patches[1::3]) < PAGE >> 8)
    for pos, value in struct.iter_unpack("<HB", patches):
        result[pos] = value
    return bytes(result)


_WINDOW = {zstd.DecompressionParameter.window_log_max: 20}  # Built once. This runs per page.


def _inflate(payload, length, dictionary=None):
    decoder = zstd.ZstdDecompressor(zstd_dict=dictionary, options=_WINDOW)
    result = decoder.decompress(payload, length + 1)
    _check(len(result) == length and decoder.eof and not decoder.unused_data)
    return result


def _encoder(mode, content):
    if mode == LONG_MATCH:
        param = zstd.CompressionParameter
        return zstd.ZstdCompressor(options={param.compression_level: 7, param.min_match: 6})
    if mode == SHARED:
        ref = zstd.ZstdDict(content, is_raw=True)
        return zstd.ZstdCompressor(level=7, zstd_dict=ref.as_digested_dict)
    return zstd.ZstdCompressor(level=3)


def _choose(group, *, allow_dictionary=True):
    """Select one common encoding plan for every task in a 4 MiB group."""
    pages = len(group) // PAGE
    if not pages:
        return ZSTD, b"", "tail"
    count = min(12, pages)
    base = (pages // 2 - DICTIONARY // PAGE // 2) * PAGE
    try_dict = allow_dictionary and len(group) >= 4 * DICTIONARY
    offsets = ((2*i+1) * pages // (2*count) * PAGE for i in range(count))
    samples = [group[j:j+PAGE] for j in offsets
               if not try_dict or not base <= j < base + DICTIONARY]

    def cost(mode, content=b"", extra=0):
        encoder = _encoder(mode, content)
        return sum(min(PAGE, extra + len(encoder.compress(x, encoder.FLUSH_FRAME)))
                   for x in samples)

    mode, best = ZSTD, cost(ZSTD)
    if native and sum(len(native.encode(x) or x) for x in samples) < best * .99:
        return ROWS, b"", "rows"
    incompressible = best == len(samples) * PAGE
    if not incompressible:
        size = cost(LONG_MATCH)
        if size < best * .97:
            best, mode = size, LONG_MATCH
    reason = "incompressible" if incompressible else ("long_match" if mode == LONG_MATCH else "zstd")
    if not try_dict:
        return mode, b"", reason
    content = group[base:base+DICTIONARY]
    # Arbitrary source bytes may look like a formatted dictionary.
    if content.startswith(b"\x37\xa4\x30\xec") or (
            incompressible and not any(x[:32] in content for x in samples)):
        return mode, b"", reason
    overhead = (len(zstd.compress(content, level=6)) + DICT_HEADER.size) * len(samples) / pages
    if cost(SHARED, content, REF.size) + overhead < .93 * best:
        return SHARED, content, "dictionary"
    return mode, b"", reason


def _prepare(group):
    if parallel_codec is not None:
        keys = parallel_codec.hashes(group)
    else:
        keys = b"".join(hashlib.sha256(group[i:i+PAGE]).digest()
                        for i in range(0, len(group), PAGE))
    return keys, _choose(group)


def _pack(group, start, mask, mode, content):
    """Return a contiguous block of records, independent of its final offset."""
    if parallel_codec is not None:
        return get_ident(), parallel_codec.pack(group, start, mask, mode, content)
    encoder = _encoder(mode, content)
    records = bytearray()
    for i, unique in enumerate(mask):
        if not unique:
            continue
        pos = start + i*PAGE
        page = group[pos:pos+PAGE]
        payload = native.encode(page) if mode == ROWS else None
        kind = ROWS
        if payload is None:
            payload = encoder.compress(page, encoder.FLUSH_FRAME)
            if mode == SHARED:
                payload = REF.pack(0) + payload
                kind = SHARED
            else:
                kind = ZSTD
        if len(payload) >= len(page):
            payload, kind = page, RAW
        records += RECORD.pack((kind << 13) | len(payload), zlib.crc32(page))
        records += payload
    return get_ident(), records


def _worker_count(size, requested):
    if type(requested) is not int or not 0 <= requested <= 64:
        raise ValueError("workers must be an integer from 0 (auto) to 64")
    if not requested:
        # Python fallback avoids paying per-page GIL contention by default.
        cpus = os.process_cpu_count() or 1
        requested = min(20, cpus, max(1, size // (3*MIB))) if parallel_codec else 1
    return min(requested, max(1, (size+MIB-1)//MIB))


def _pipeline(src, out, size, workers, pool, *, tune=False, progress=None, adaptive=None, learner=None):
    """Only the coordinator assigns first occurrences and writes in input order."""
    known, pointers, thread_ids = {}, array("Q"), set()
    digest = hashlib.sha256()
    hashing = None
    preparing, writing = deque(), deque()
    consumed = ordinal = 0
    completed = getattr(pool, "completed", None)
    if adaptive is not None:
        import foldadaptive

    def schedule(fn, *args):
        if pool is None:
            return fn(*args)
        return pool.submit(fn, *args)

    def wait(task):
        return task.result() if pool else task

    def enqueue():
        group = src.read(GROUP)
        if group:
            ordered = pool.hash_group(digest, group) if tune else None
            preparing.append((group, schedule(_prepare, group), ordered))
        return bool(group)

    def commit():
        content, parts, ordered = writing.popleft()
        if ordered is not None:
            ordered.result()
        if adaptive is not None:
            first, task = parts
            thread_id, selected, stats = wait(task)
            if selected:
                thread_ids.add(thread_id)
            foldadaptive.commit(out, pointers, first, selected, stats)
            if learner and learner.vault:
                learner.remember(selected,stats)
            adaptive["groups"].append(stats)
            adaptive["estimated_bytes"] += stats["estimated_bytes"]
            if completed:
                completed()
            return
        refpos = None
        for first, task in parts:
            if task is None:
                pointers.extend(pointers[page] for page in first)
                continue
            thread_id, records = wait(task)
            thread_ids.add(thread_id)
            if content and refpos is None:
                refpos = out.tell()
                packed = zstd.compress(content, level=6)
                out.write(DICT_HEADER.pack(len(packed), zlib.crc32(content)))
                out.write(packed)
            base, pos = out.tell(), 0
            for page in first:
                if page == len(pointers):
                    code = RECORD.unpack_from(records, pos)[0]
                    if code >> 13 == SHARED:
                        REF.pack_into(records, pos + RECORD.size, refpos)
                    pointers.append(base + pos)
                    pos += RECORD.size + (code & 8191)
                else:
                    pointers.append(pointers[page])
            if pos != len(records):
                raise ValueError("Invalid FRX worker output")
            out.write(records)
        if completed:
            completed()

    # Bound active input and completed results independently of source length.
    # Each 4 MiB selection group splits into four independently scheduled tasks.
    ahead = min(4, 1 + (pool.workers if tune else workers) // 6)
    limit = 1 if not pool else 2 + (workers+1)//2
    for _ in range(ahead):
        enqueue()
    while preparing:
        if progress is not None:
            progress(consumed, size)
        group, future, ordered = preparing.popleft()
        if len(group) != min(GROUP, size - consumed):
            raise ValueError("Source length changed during build")
        consumed += len(group)
        keys, (mode, content, reason) = wait(future)
        if tune:
            ahead, limit = pool.observe(reason, keys, known)
        else:
            # Fixed worker counts reuse the pool for ordered SHA-256 updates.
            if hashing is not None:
                hashing.result()
            hashing = schedule(digest.update, group)
        while len(preparing) < ahead:
            if not enqueue():
                break
        if adaptive is not None:
            # Reserve ordinals in source order, even for earlier groups whose
            # workers have not finished. No trial can touch these reservations.
            first, ids = [], []
            for i, (key,) in enumerate(struct.iter_unpack("32s", keys)):
                owner = known.setdefault(key, ordinal)
                first.append(owner)
                if owner == ordinal:
                    ids.append(i)
                ordinal += 1
            feedback = learner.context(keys, (consumed-1)//GROUP) if learner else None
            task = schedule(foldadaptive.select, group, ids, (mode, content, reason),
                            adaptive["mode"], feedback)
            writing.append((None, (first, task), ordered))
            # Each adaptive worker prices a whole group, not a single MiB.
            while len(writing) >= min(limit, 8):
                commit()
            continue
        parts = []
        for offset in range(0, len(group), MIB):
            first = []
            mask = bytearray()
            key_start = (offset//PAGE)*32
            for (key,) in struct.iter_unpack("32s", keys[key_start:key_start + (MIB//PAGE)*32]):
                owner = known.setdefault(key, ordinal)
                first.append(owner)
                mask.append(owner == ordinal)
                ordinal += 1
            task = schedule(_pack, group, offset, bytes(mask), mode, content) if any(mask) else None
            parts.append((first, task))
        writing.append((content, parts, ordered))
        while len(writing) >= limit:
            commit()
    if hashing is not None:
        hashing.result()
    while writing:
        commit()
    if consumed != size or len(pointers) != (size+PAGE-1)//PAGE:
        raise ValueError("Source length changed during build")
    if progress is not None:
        progress(consumed, size)
    return pointers, digest.digest(), len(known), len(thread_ids)


def build(source, target, *, workers=0, tuning="static", progress=None, adaptive=False, history=None,
          series=None, sample_limit=None, reuse="candidate"):
    """Stream a source into a fresh image. Duplicate pages share one record.

    Automatic mode uses data type by default. 'live' adds CPU and speed feedback.
    Positive worker counts always override either automatic policy.
    adaptive="a" prices unique pages, "ab" adds a contiguous cut and "abc"
    also tests discontiguous clusters. "abcd" additionally tests phrase
    order. "abcd-train" also prices trained dictionaries against the ABCD
    winner. "abcd-predict" skips unlikely global trials before training.
    "abcd-learn" also consults a bounded local history, defaulting to
    FoldRAM-learning.json beside the output. True selects "ab". False is legacy.

    progress(done, total) is called with source bytes before every 4 MiB group and
    once at the end. An exception raised there stops the build, removes the
    partial target and propagates, which is how a caller cancels.
    """
    if tuning not in ("live", "static"):
        raise ValueError("tuning must be live or static")
    report = None
    if adaptive is not False:
        from foldadaptive import MODES
        if adaptive is True:
            adaptive = "ab"
        if adaptive not in MODES:
            raise ValueError(f"adaptive must be False, True or one of {MODES!r}")
        report = dict(mode=adaptive, groups=[], estimated_bytes=INDEX_START)
    if sample_limit is not None and (type(sample_limit) is not int or sample_limit < 64):
        raise ValueError("sample_limit must be an integer >= 64")
    if reuse not in ("candidate", "shortcut", "sequential", "vocab", "vocab-exact"):
        raise ValueError("Unknown reuse policy")
    if reuse != "candidate" and series is None:
        raise ValueError("Experimental reuse needs a trusted series")
    if adaptive != "abcd-learn" and (series is not None or sample_limit is not None):
        raise ValueError("These options require abcd-learn")
    learner = None
    if adaptive == "abcd-learn":
        from foldlearn import History
        learner = History(source, target, history, [bool(native), bool(parallel_codec)],
                          series=series, sample_limit=sample_limit, reuse=reuse)
    elif history is not None:
        raise ValueError("history requires adaptive='abcd-learn'")
    with Path(source).open("rb") as src, _new(target) as out:
        size = os.fstat(src.fileno()).st_size
        count = (size + PAGE - 1) // PAGE
        n = _worker_count(size, workers)
        out.seek(INDEX_START + REF.size * count)
        tune = workers == 0 and n > 1
        if tune and tuning == "live":
            from foldlive import LivePool
            executor = LivePool(n, size)
        elif tune:
            from foldtune import AutoPool
            executor = AutoPool(n)
        else:
            executor = ThreadPoolExecutor(n, thread_name_prefix="FRX") if n > 1 else nullcontext()
        with executor as pool:
            pointers, digest, unique, used = _pipeline(src, out, size, n, pool, tune=tune,
                                                        progress=progress, adaptive=report, learner=learner)
        if sys.byteorder != "little":
            pointers.byteswap()
        header = HEADER.pack(MAGIC, size, unique, digest)
        checksum = hashlib.sha256(header)
        checksum.update(pointers)
        out.seek(0)
        out.write(header)
        out.write(checksum.digest())
        out.write(pointers)
        out.flush()
        os.fsync(out.fileno())
        stored = os.fstat(out.fileno()).st_size
        if report is not None and report["estimated_bytes"] != stored:
            raise ValueError("Adaptive file size mismatch")
    result = dict(workers=pool.peak if tune else n, threads_used=used,
                  tuning=pool.stats if tune else {}, engine="native" if parallel_codec else "python",
                  pages=count, unique_pages=unique, source_bytes=size, stored_bytes=stored,
                  source_sha256=digest.hex())
    if learner:
        try:
            report["history"] = learner.finish(report["groups"])
        except (OSError, ValueError) as error:
            # Output has already been published. History is optional.
            report["history"] = dict(status="not_saved", error=type(error).__name__)
        try:
            report["vault_update"] = learner.publish_dictionary()
        except (OSError, ValueError, zstd.ZstdError):
            report["vault_update"] = "not_saved"
        report["vault_bytes"] = learner.vault.size if learner.vault else 0
        if learner.profile is not None:
            try:
                report["profile_update"] = learner.profile.save(learner.vault)
            except (OSError, ValueError):
                report["profile_update"] = "not_saved"
            report["profile_bytes"] = learner.profile.size
            report["vocab_us"] = sum(g.get("vocab",{}).get("us",0) for g in report["groups"])
    if report is not None:
        if adaptive in ("abcd-train","abcd-learn","abcd-predict"):
            from foldreuse import report_costs
            report_costs(report)
        result["adaptive"] = report
    return result


class Image(io.RawIOBase):
    """Read-only snapshot. Cache random reads without admitting large scans.

    Threads can share read_at(). Each operation on the file cursor is
    synchronized, but a seek followed by a read is not an atomic pair.
    Finish all operations (including searches) before closing the image.
    """
    block_size = PAGE

    def __init__(self, path, cache_bytes=16*MIB, *, low_memory=False, cache_policy="lru",
                 prefetch=False, cache_split="fixed", carry_pages=True):
        super().__init__()
        # One lock protects the shared file position, decoder and both caches.
        # read() also holds it while it calls read_at() and advances the cursor.
        self._lock = RLock()
        self._fp = self._mapping = self._index = None
        self._refs = OrderedDict()
        self._evicted_dicts = OrderedDict()  # offsets only, bounded by the fixed-cache cap
        self._planner = None
        self._dict_limit = 0
        self._split = cache_split
        self._carry = cache_split == "auto" and carry_pages
        self._resizable = self._pending_release = False
        self._carried = self._dropped = self._stages = 0
        self._cached = self._ctx = None
        self._ahead = None
        self._ahead_reason = "off"
        self._requested = -1
        if type(prefetch) is not bool:
            raise ValueError("prefetch must be a boolean")
        if type(carry_pages) is not bool:
            raise ValueError("carry_pages must be a boolean")
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("Bad cache budget")
        if cache_policy not in ("lru", "adaptive"):
            raise ValueError("Unknown cache policy")
        if cache_split not in ("fixed", "auto"):
            raise ValueError("Unknown cache split")
        self._policy = cache_policy
        self._budget = cache_bytes
        self._low = low_memory
        self._pos = 0
        self._codec = pages_codec
        self._rows = native.decode if native else _unrows
        self._hits = self._misses = self._dict_reads = 0
        try:
            self._fp = Path(path).open("rb", buffering=0)
            self._stored = os.fstat(self._fp.fileno()).st_size
            _check(self._stored >= INDEX_START)
            header = self._fp.read(HEADER.size)
            _check(len(header) == HEADER.size)
            magic, self.size, self.unique, self.digest = HEADER.unpack(header)
            self.pages = (self.size + PAGE-1) // PAGE
            self._full_pages, self._tail = divmod(self.size, PAGE)
            self._start = INDEX_START + self.pages * 8
            _check(magic == MAGIC and self._start <= self._stored and 0 <= self.unique <= self.pages)
            buf = self._mapping = mmap.mmap(self._fp.fileno(), self._start if low_memory else 0,
                                            access=mmap.ACCESS_READ)
            check = hashlib.sha256(buf[:HEADER.size])
            check.update(memoryview(buf)[INDEX_START:self._start])
            _check(check.digest() == buf[HEADER.size:INDEX_START])
            if sys.byteorder == "little":
                self._index = memoryview(buf)[INDEX_START:self._start].cast("Q")
            else:
                self._index = array("Q", buf[INDEX_START:self._start])
                self._index.byteswap()
            if self._codec:
                self._ctx = self._codec.context()
            if prefetch:
                from foldahead import create
                self._ahead, self._ahead_reason = create(buf, self._full_pages, cache_bytes, low_memory)
            if cache_split == "auto":
                from foldsplit import SplitPlanner
                remaining = cache_bytes - (self._ahead.reserved if self._ahead else 0)
                groups = -(-self.size // GROUP)
                self._planner = SplitPlanner(remaining // PAGE, DICTIONARY // PAGE, groups, self.pages)
                self._resizable = self._carry and bool(self._planner.max_dicts) and not self._planner.all_fit
            self._set_cache(cache_bytes)
        except BaseException:
            self.close()
            raise

    def _set_cache(self, size):
        if self._cached is not None:
            self._clear_cache()
        # Avoid a bound-method reference cycle keeping a file open. Keying
        # on the physical pointer lets duplicate logical pages share an entry.
        owner = weakref.ref(self)

        if self._ahead:
            size -= self._ahead.reserved

            def cached(pointer):
                image = owner()
                # The image lock keeps the logical page and its cache key together.
                result = image._ahead.lookup(image._requested)
                if result is not None:
                    return result
                return image._decode(pointer, PAGE)
        else:
            def cached(pointer):
                return owner()._decode(pointer, PAGE)

        if self._resizable or (self._planner and self._planner.started):
            # Only misses enter this wrapper. The first shared record can
            # change the capacity while its page is being loaded.
            load = cached if self._ahead else None
            plan = self._planner

            def cached(pointer):
                image = owner()
                if not plan.started:
                    return load(pointer) if load else image._decode(pointer, PAGE)
                plan.loading = True
                plan.reference = None
                try:
                    raw = load(pointer) if load else image._decode(pointer, PAGE)
                finally:
                    plan.loading = False
                image._observe_miss(pointer)
                return raw

        capacity = min(size // PAGE, self.pages)
        if self._resizable:
            from foldcache import resizable
            self._cached = resizable(capacity, cached, self._policy)
        elif self._policy == "adaptive":
            from foldcache import adaptive
            self._cached = adaptive(capacity, cached)
        else:
            self._cached = lru_cache(maxsize=capacity)(cached)

    def _clear_cache(self):
        info = self._cached.cache_info()
        self._hits += info.hits
        self._misses += info.misses
        self._cached.cache_clear()

    def _observe_miss(self, pointer):
        plan = self._planner
        target = plan.observe(pointer, self._dict_limit)
        if self._pending_release:
            # Keep the last dictionary until the enlarged cache fills.
            # A full cache plus this verified miss needs one more slot.
            info = self._cached.cache_info()
            if info.currsize >= info.maxsize:
                self._resize_split(0, "pages")
                return
        if target is None:
            return
        if self._resizable and self._stage_release(target):
            self._resize_split(1, "fill_with_dictionary")
            self._pending_release = True
            self._stages += 1
        else:
            self._resize_split(target, "pages" if target < self._dict_limit else "dictionaries")

    def _stage_release(self, target):
        # Refill the first part of a recurring region with the dictionary we
        # already hold. If the workload settles there, no last step is needed.
        return (target == 0 and self._dict_limit > 1
                and self._planner.last_dicts == 1)

    def _resize_split(self, slots, reason):
        # Called under the Image lock. On growth, release dictionaries first.
        # On shrink, trim pages before the new dictionary is inserted.
        previous = self._cached.cache_info().currsize
        while len(self._refs) > slots:
            self._refs.popitem(last=False)
        if self._resizable:
            capacity = self._planner.pages - slots * self._planner.cost
            self._cached.resize(min(capacity, self.pages))
            kept = self._cached.cache_info().currsize
            self._carried += kept
            self._dropped += previous - kept
        self._dict_limit = slots
        self._pending_release = False
        self._planner.reset(reason)
        if not self._resizable:
            self._dropped += previous
            self._set_cache(self._budget - slots * DICTIONARY)

    def _dict(self, offset, full_page=True):
        plan = self._planner
        if plan is not None and plan.max_dicts:
            if not plan.started:
                if plan.all_fit:
                    # The page cache is already capped at file size. Keep all
                    # its entries and use the remaining space without sampling.
                    self._dict_limit = plan.max_dicts
                    plan.reset("all_fit")
                else:
                    self._resize_split(plan.initial, "first_dictionary")
            elif plan.loading:
                plan.reference = offset
            elif full_page and not self._dict_limit and not plan.single_read:
                # Sequential export/search bypasses the page cache. Reuse a
                # dictionary across that pass instead of decoding it per page.
                self._resize_split(1, "stream")
        d = self._refs.get(offset)
        if d is not None:
            self._refs.move_to_end(offset)
            return d
        buf = self._mapping
        _check(self._start <= offset <= self._stored-DICT_HEADER.size)
        start = offset
        if self._low:
            self._fp.seek(offset)
            buf = self._fp.read(DICT_HEADER.size + DICTIONARY + 1024)
            start = 0
        n, crc = DICT_HEADER.unpack_from(buf, start)
        a = start + DICT_HEADER.size
        _check(0 < n <= DICTIONARY + 1024 and a+n <= len(buf))
        decoded = _inflate(buf[a:a+n], DICTIONARY)
        _check(zlib.crc32(decoded) == crc)
        d = (self._codec.dictionary(decoded) if self._codec else
             zstd.ZstdDict(decoded, is_raw=True))
        self._dict_reads += 1
        # One dictionary is transient if the user-configured budget cannot hold it.
        if plan is None and self._budget >= DICTIONARY and not self._dict_limit:
            # Start with the legacy reservation. Grow it only on evidence of
            # more dictionaries, without taking slots away from old images.
            limit = max(1, min(self._budget // (4 * DICTIONARY), -(-self.size // GROUP)))
            self._dict_limit = limit
            self._set_cache(self._budget - limit * DICTIONARY)
        if self._dict_limit and len(self._refs) == self._dict_limit:
            self._extra_dictionary(offset)
        if self._dict_limit:
            self._refs[offset] = d
            if len(self._refs) > self._dict_limit:
                self._refs.popitem(last=False)
        return d

    def _extra_dictionary(self, offset):
        """Handle a validated miss with a full dictionary cache."""
        groups = -(-self.size // GROUP)
        slots = self._dict_limit
        plan = self._planner
        if plan is not None:
            if not groups <= slots < 2 * groups:
                return
            # Keep the original miss-driven planner when the file cannot fit.
            # It can now pursue the extra slot on its next observation.
            plan.max_dicts = min(2 * groups, plan.pages // plan.cost)
            if plan.all_fit and plan.pages >= self.pages + (slots + 1) * plan.cost:
                self._dict_limit += 1
            return
        cap = min(2 * groups, self._budget // (2 * DICTIONARY))
        if slots >= cap:
            return
        # Retain the eager second-dictionary rule within the first quarter.
        # Beyond it, scans should not drain the page cache. Grow one slot
        # only on reuse of a recently evicted offset, even on old ABC files.
        eager = groups <= slots < self._budget // (4 * DICTIONARY)
        history = self._evicted_dicts
        if not eager and offset not in history:
            # _dict will evict the oldest entry immediately after this call.
            history[next(iter(self._refs))] = None
            if len(history) > cap:
                history.popitem(last=False)
            return
        history.pop(offset, None)
        self._dict_limit += 1
        if self._dict_limit == cap:
            history.clear()
        available = self._budget - self._dict_limit * DICTIONARY
        remaining = available - (self._ahead.reserved if self._ahead else 0)
        if self._cached.cache_info().maxsize * PAGE > remaining:
            self._set_cache(available)

    def _decode(self, pointer, length):
        buf = self._mapping
        _check(self._start <= pointer <= self._stored-RECORD.size)
        if self._codec and not self._low and length == PAGE:
            raw = self._codec.mapped(self._ctx, buf, pointer, self._start, zlib.crc32, self._rows)
            if raw is not None:
                return raw
        if self._low:
            self._fp.seek(pointer)
            buf = self._fp.read(RECORD.size + PAGE)
            pointer = 0
        code, crc = RECORD.unpack_from(buf, pointer)
        kind, n = code >> 13, code & 8191
        pos = pointer + RECORD.size
        _check(0 < n <= PAGE and pos+n <= len(buf))
        if kind == RAW:
            raw = buf[pos:pos+n]
        elif kind == ZSTD:
            frame = buf[pos:pos+n]
            raw = (self._codec.inflate(self._ctx, frame, length) if self._codec else
                   _inflate(frame, length))
        elif kind == ROWS:
            raw = self._rows(buf[pos:pos+n])
        elif kind == SHARED:
            _check(n > REF.size)
            ref = self._dict(REF.unpack_from(buf, pos)[0], length == PAGE)
            frame = buf[pos+REF.size:pos+n]
            raw = (self._codec.inflate(self._ctx, frame, length, ref) if self._codec else
                   _inflate(frame, length, ref.as_digested_dict))
        else:
            raise ValueError("Unknown page type")
        _check(len(raw) == length and zlib.crc32(raw) == crc)
        return raw

    def _page(self, page, admit=True):
        pointer = self._index[page]
        if admit and page < self._full_pages:
            if self._ahead:
                self._requested = page
            return self._cached(pointer)
        self._misses += 1
        if self._ahead and page < self._full_pages:
            result = self._ahead.lookup(page)
            if result is not None:
                return result
        return self._decode(pointer, PAGE if page < self._full_pages else self._tail)

    def read_at(self, offset, length):
        with self._lock:
            if self.closed or offset < 0 or length < 0 or offset + length > self.size:
                raise ValueError("Closed image or invalid byte range")
            if not length:
                return b""
            if length == PAGE and not offset & (PAGE-1):
                if self._ahead:
                    self._requested = offset >> 12
                return self._cached(self._index[offset >> 12])
            first, skip = divmod(offset, PAGE)
            if skip + length <= PAGE:
                return self._page(first)[skip:skip+length]
            return self._read_span(offset, length, first, skip)

    def _read_span(self, offset, length, first, skip):
        last = (offset + length - 1) // PAGE
        # A sequential transfer should not evict the pages used for random I/O.
        admit = length < 16 * PAGE
        pieces = [self._page(first, admit)[skip:]]
        pieces.extend(self._page(i, admit) for i in range(first+1, last))
        pieces.append(self._page(last, admit)[:offset+length-last*PAGE])
        return b"".join(pieces)

    def stats(self):
        with self._lock:
            info = self._cached.cache_info()
            return dict(hot_hits=self._hits + info.hits, warm_hits=0, disk_reads=self._misses + info.misses,
                        hot_bytes=info.currsize*PAGE, warm_bytes=len(self._refs)*DICTIONARY,
                        cache_bytes=self._budget, block_size=PAGE, size=self.size,
                        unique_stored_blocks=self.unique, pages=self.pages,
                        cache_policy=self._policy,
                        cache_split=self._split,
                        allocation=dict(dictionary_slots=self._dict_limit, page_slots=info.maxsize,
                                        carry_pages=self._carry, carried_pages=self._carried,
                                        dropped_pages=self._dropped, stages=self._stages,
                                        pending_release=self._pending_release,
                                        native_resize=self._resizable and type(self._cached).__module__ == "_foldcache",
                                        **(self._planner.describe() if self._planner else
                                           dict(changes=int(bool(self._dict_limit)), reason="fixed"))),
                        prefetch=self._ahead.stats() if self._ahead else dict(
                            enabled=False, reason=self._ahead_reason, hits=0, submitted=0,
                            runs=0, breaks=0, fallbacks=0, reserved_bytes=0, stride=0),
                        adaptive=self._cached.metrics() if self._policy == "adaptive" else {},
                        dictionaries_loaded=self._dict_reads, native_rows=bool(native),
                        native_pages=bool(self._codec), low_memory=self._low)

    def _read_uncached(self, page):
        # Search and verification bypass admission, but use the same decoder.
        with self._lock:
            self._checkClosed()
            plan = self._planner
            if plan is not None and plan.started and not self._dict_limit:
                # An immediate match in a search need not evict hot pages.
                # A second consecutive page is evidence of a streaming pass.
                plan.single_read = page != plan.previous_bypass + 1
                plan.previous_bypass = page
                try:
                    return self._decode(self._index[page], PAGE if page < self._full_pages else self._tail)
                finally:
                    plan.single_read = False
            return self._decode(self._index[page], PAGE if page < self._full_pages else self._tail)

    def _stream(self, out=None, progress=None):
        if self.closed:
            raise ValueError("Closed image")
        digest = hashlib.sha256()
        for page in range(self.pages):
            if progress is not None and not page & 255:
                progress(page * PAGE, self.size)
            data = self._read_uncached(page)
            digest.update(data)
            if out is not None:
                out.write(data)
        _check(digest.digest() == self.digest)
        if progress is not None:
            progress(self.size, self.size)
        return digest.hexdigest()

    def verify(self, progress=None):
        """Decode every page and compare the SHA-256 of the whole file.

        progress(done, total) is called about once per MiB. Raise from it to stop.
        """
        return self._stream(None, progress)

    def export(self, target, progress=None):
        """Write the original bytes to a new file. A failure removes the partial file."""
        with _new(target) as out:
            return self._stream(out, progress)

    def layout(self):
        """Count the stored records of each kind and their payload bytes.

        Reads one six-byte header per stored page. Duplicate pages count once.
        """
        with self._lock:
            if self.closed:
                raise ValueError("Closed image")
            names = ("raw", "zstd", "rows", "shared")
            counts, sizes = [0] * 4, [0] * 4
            buf, dictionaries = self._mapping, set()
            for pointer in sorted(set(self._index)):
                _check(self._start <= pointer <= self._stored-RECORD.size)
                if self._low:
                    self._fp.seek(pointer)
                    buf, pointer = self._fp.read(RECORD.size + REF.size), 0
                code = RECORD.unpack_from(buf, pointer)[0]
                kind, n = code >> 13, code & 8191
                _check(kind < 4 and len(buf) >= pointer + RECORD.size + (REF.size if kind == SHARED else 0))
                if kind == SHARED:
                    dictionaries.add(REF.unpack_from(buf, pointer + RECORD.size)[0])
                    n -= REF.size
                counts[kind] += 1
                sizes[kind] += n
            return dict(pages=self.pages, stored_pages=sum(counts), dictionaries=len(dictionaries),
                        records=dict(zip(names, counts)), payload_bytes=dict(zip(names, sizes)),
                        index_bytes=self._start, stored_bytes=self._stored)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        with self._lock:
            self._checkClosed()
            return self._pos

    def seek(self, offset, whence=0):
        with self._lock:
            self._checkClosed()
            if whence not in (0, 1, 2):
                raise ValueError("Invalid whence")
            position = (0, self._pos, self.size)[whence] + offset
            if position < 0:
                raise ValueError("Invalid position")
            self._pos = position
            return position

    def read(self, size=-1):
        with self._lock:
            self._checkClosed()
            if self._pos >= self.size:
                return b""
            left = self.size - self._pos
            result = self.read_at(self._pos, left if size is None or size < 0 else min(left, size))
            self._pos += len(result)
            return result

    def readinto(self, buf):
        view = memoryview(buf).cast('B')
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def close(self):
        with self._lock:
            if self.closed:
                return
            if self._ahead is not None:
                self._ahead.close()
            if isinstance(self._index, memoryview):
                self._index.release()
            if self._mapping is not None:
                self._mapping.close()
            if self._fp is not None:
                self._fp.close()
            if self._cached is not None:
                self._clear_cache()
            self._refs.clear()
            self._evicted_dicts.clear()
            if self._planner is not None:
                self._planner.keys.clear()
                self._planner.refs.clear()
                self._planner.candidate = None
            self._ctx = None
            super().close()


def _meter(label):
    """Return a progress callback that redraws one line on an interactive terminal."""
    if not sys.stderr.isatty():
        return None
    started = shown = time.monotonic()

    def show(done, total):
        nonlocal shown
        now = time.monotonic()
        if done < total and now - shown < 0.2:
            return
        shown = now
        speed = done / MIB / max(now - started, 1e-9)
        print(f"\r{label}  {100 * done / total if total else 100:5.1f}%   "
              f"{done / MIB:,.0f} / {total / MIB:,.0f} MiB   {speed:,.0f} MiB/s  ",
              end="\n" if done >= total else "", file=sys.stderr, flush=True)

    return show


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "verify", "export", "info", "read"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        if name == "read":
            cmd.add_argument("offset", type=int)
            cmd.add_argument("length", type=int)
        if name in ("build", "export", "read"):
            cmd.add_argument("target", type=Path)
        if name == "build":
            cmd.add_argument("--workers", type=int, default=0, help="0 for automatic, 1 for serial")
            cmd.add_argument("--adaptive", nargs="?", const="ab", default=False,
                             choices=("a", "ab", "abc", "abcd", "abcd-train", "abcd-predict", "abcd-learn"),
                             help="Price unique pages (a), split (ab), cluster (abc), phrase order "
                                  "(abcd), train (abcd-train), predict (abcd-predict), or learn (abcd-learn)")
            cmd.add_argument("--history", type=Path, help="Local feedback file for abcd-learn")
            cmd.add_argument("--series",help="Trusted domain only: stores dictionary bytes containing source fragments")
            cmd.add_argument("--reuse",choices=("candidate","shortcut","sequential","vocab","vocab-exact"),default="candidate")
            cmd.add_argument("--sample-limit",type=int)
            cmd.add_argument("--tuning", choices=("live", "static"), default="static",
                             help="Auto only. Use data type (default) or add live CPU and speed feedback")
        else:
            cmd.add_argument("--low-memory", action="store_true")
            cmd.add_argument("--cache-policy", choices=("lru","adaptive"), default="lru")
            cmd.add_argument("--cache-split", choices=("fixed", "auto"), default="fixed",
                             help="Adapt the shared dictionary and decoded page budgets on misses")
            cmd.add_argument("--cache-bytes", type=int, default=16*MIB)
            cmd.add_argument("--discard-pages", action="store_true",
                             help="Reproduce the former auto split by clearing pages on resize")
        if name == "info":
            cmd.add_argument("--layout", action="store_true",
                             help="Also count the stored records of each kind")
    args = parser.parse_args()
    try:
        if args.action == "build":
            print(json.dumps(build(args.source, args.target, workers=args.workers, tuning=args.tuning,
                                   progress=_meter("build"), adaptive=args.adaptive, history=args.history,
                                   series=args.series, reuse=args.reuse, sample_limit=args.sample_limit)))
            return
        with Image(args.source, cache_bytes=args.cache_bytes, low_memory=args.low_memory,
                   cache_policy=args.cache_policy, cache_split=args.cache_split,
                   carry_pages=not args.discard_pages) as f:
            if args.action == "verify":
                print(f.verify(_meter("verify")))
            elif args.action == "export":
                print(f.export(args.target, _meter("export")))
            elif args.action == "read":
                if args.offset < 0 or args.length < 0 or args.offset + args.length > f.size:
                    raise ValueError("Invalid read range")
                with _new(args.target) as out:
                    for start in range(0, args.length, MIB):
                        out.write(f.read_at(args.offset + start, min(MIB, args.length - start)))
            else:
                stats = f.stats()
                if args.layout:
                    stats["layout"] = f.layout()
                print(json.dumps(stats, indent=2))
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. No partial output was kept.\n")
    except (ValueError, OSError, zstd.ZstdError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
