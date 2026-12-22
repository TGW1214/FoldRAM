"""Lossless, queryable grammar archive for repetitive files. Python 3.14+."""

import argparse
import hashlib
import json
import struct
import sys
import zlib
from array import array
from bisect import bisect_right
from compression import zstd
from contextlib import contextmanager
from functools import cached_property, lru_cache
from io import BytesIO
from itertools import accumulate
from pathlib import Path


MAGIC = b"FOLD002\0"
PAGE = 65536
LEAF = 8192
MAX_INDEX = 128 * 1024**2
DEFAULT_CACHE = 64 * 1024**2
HEADER = struct.Struct("<8sQII32s")  # logical size, index sizes, original SHA-256
COUNTS = struct.Struct("<III")  # pages, unique leaves, concatenation rules
PAGE_INFO = struct.Struct("<II")  # stored size, CRC32 of raw page
LENGTH = struct.Struct("<H")
RULE = {k: struct.Struct(f"<{k}I") for k in range(2, 10)}


@contextmanager
def _new_file(path):
    output = Path(path).open("xb")
    try:
        with output:
            yield output
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def _grammar(source):
    """Intern exact byte strings, then repeated sequences of node IDs."""
    digest = hashlib.sha256()
    dictionary = {}
    nodes = array("I")
    size = 0
    with Path(source).open("rb") as src:
        while block := src.readline(LEAF):
            size += len(block)
            digest.update(block)
            nodes.append(dictionary.setdefault(block, len(dictionary)))
    # Keep IDs in first-occurrence order until the rules have been formed.
    leaves = list(dictionary)
    del dictionary
    rules = []
    while len(nodes) > 1:
        next_level = array("I")
        seen = {}
        i = 0
        while i < len(nodes):
            # A content-dependent cut can resynchronize after an insertion.
            j = i + 2
            while j < len(nodes) and j - i < 8 and (nodes[j - 1] * 2654435761 & 0xC0000000):
                j += 1
            if j == len(nodes) - 1:  # absorb a final singleton
                j += 1
            group = tuple(nodes[i:j])
            if group not in seen:
                seen[group] = len(leaves) + len(rules)
                rules.append(group)
            next_level.append(seen[group])
            i = j
        nodes = next_level
    return size, digest.digest(), leaves, rules


def pack(source, target):
    size, digest, leaves, rules = _grammar(source)
    order = sorted(range(len(leaves)), key=leaves.__getitem__)
    remap = [0] * len(leaves)
    lengths = bytearray()
    pages = []
    pending = bytearray()

    def flush_page():
        pages.append((zstd.compress(pending, level=15), zlib.crc32(pending)))
        pending.clear()

    for new, old in enumerate(order):
        remap[old] = new
        block = leaves[old]
        lengths.extend(LENGTH.pack(len(block)))
        if len(pending) + len(block) > PAGE:
            flush_page()
        pending.extend(block)
    if pending:
        flush_page()
    index = bytearray(COUNTS.pack(len(pages), len(leaves), len(rules)))
    for payload, crc in pages:
        index.extend(PAGE_INFO.pack(len(payload), crc))
    index.extend(lengths)
    for group in rules:
        index.append(len(group))
        index.extend(RULE[len(group)].pack(*(remap[x] if x < len(leaves) else x for x in group)))
    if len(index) > MAX_INDEX:
        raise ValueError("Index too large for this prototype")
    encoded = zstd.compress(index, level=15)
    header = HEADER.pack(MAGIC, size, len(index), len(encoded), digest)
    with _new_file(target) as out:
        out.write(header)
        out.write(hashlib.sha256(header + encoded).digest())
        out.write(encoded)
        for payload, _ in pages:
            out.write(payload)


def _require(ok):
    if not ok:
        raise ValueError("Damaged or unsupported FOLD archive")


def _decode(frame, expected):
    decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 27})
    raw = decoder.decompress(frame, expected + 1)
    _require(decoder.eof and not decoder.unused_data and len(raw) == expected)
    return raw


class Archive:
    """Read-only. Only the rule index is required to locate any byte."""

    def __init__(self, path, cache_bytes=DEFAULT_CACHE):
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("Invalid cache budget")
        self.file = Path(path).open("rb")
        self._budget = cache_bytes
        self._batch_reads = 0
        try:
            self._load()
            # Leaves are stored in sorted order, so a front-to-back read visits
            # the dictionary pages at random. Reading line by line with fewer
            # slots than pages would decode a whole page for nearly every line,
            # which is why chunks() then works in batches. Never go below the original 8.
            slots = max(8, min(len(self.pages), cache_bytes // PAGE))
            self._page = lru_cache(maxsize=slots)(self._load_page)
        except BaseException:
            self.file.close()
            raise

    def _load(self):
        f = self.file
        total = f.seek(0, 2)
        f.seek(0)
        header = f.read(HEADER.size)
        _require(len(header) == HEADER.size)
        magic, self.size, n, stored, self.digest = HEADER.unpack(header)
        _require(magic == MAGIC and COUNTS.size <= n <= MAX_INDEX and stored <= n + n // 8 + 128)
        checksum = f.read(32)
        encoded = f.read(stored)
        _require(len(encoded) == stored and hashlib.sha256(header + encoded).digest() == checksum)
        index = _decode(encoded, n)
        npages, nleaves, nrules = COUNTS.unpack_from(index)
        pos = COUNTS.size
        _require(pos + npages * PAGE_INFO.size + nleaves * 2 + nrules * 9 <= n)
        offset = f.tell()
        self.pages = []
        for _ in range(npages):
            packed, crc = PAGE_INFO.unpack_from(index, pos)
            _require(0 < packed <= PAGE + 1024)
            self.pages.append((offset, packed, crc))
            offset += packed
            pos += PAGE_INFO.size
        _require(offset == total)
        sizes = array("H", index[pos:pos + LENGTH.size * nleaves])
        if sys.byteorder != "little":
            sizes.byteswap()
        pos += LENGTH.size * nleaves
        _require(not nleaves or 0 < min(sizes) <= max(sizes) <= LEAF)
        # Refill the pages as the writer did. A page takes leaves for as long as they fit.
        ends = list(accumulate(sizes))
        self.page_lengths = []
        numbers, offsets = [], []
        start = base = 0
        while start < nleaves:
            stop = bisect_right(ends, base + PAGE, start)
            numbers += [len(self.page_lengths)] * (stop - start)
            offsets.append(0)
            offsets += [end - base for end in ends[start:stop - 1]]
            self.page_lengths.append(ends[stop - 1] - base)
            base = ends[stop - 1]
            start = stop
        _require(len(self.page_lengths) == npages)
        self.leaves = list(zip(numbers, offsets))
        del ends, numbers, offsets
        self.rules = rules = []
        self.lengths = lengths = sizes.tolist()
        heights = bytearray(nleaves)
        length_of, height_of = lengths.__getitem__, heights.__getitem__
        try:
            # A child outside the nodes read so far, an unknown rule size or a
            # truncated record raises here instead of costing a test per rule.
            for _ in range(nrules):
                fields = RULE[index[pos]]
                group = fields.unpack_from(index, pos + 1)
                pos += 1 + fields.size
                height = 1 + max(map(height_of, group))
                if height > 64:
                    raise IndexError
                heights.append(height)
                rules.append(group)
                lengths.append(sum(map(length_of, group)))
        except (LookupError, struct.error):
            _require(False)
        _require(pos == n and (lengths[-1] if lengths else 0) == self.size)
        self.height = heights[-1] if heights else 0

    def _load_page(self, number):
        offset, length, crc = self.pages[number]
        self.file.seek(offset)
        raw = _decode(self.file.read(length), self.page_lengths[number])
        _require(zlib.crc32(raw) == crc)
        return raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._page.cache_clear()
        self.file.close()

    def stats(self):
        info = self._page.cache_info()
        return dict(original_bytes=self.size, sha256=self.digest.hex(), leaves=len(self.leaves),
                    rules=len(self.rules), height=self.height, pages=len(self.pages),
                    unique_leaf_bytes=sum(self.page_lengths), line_aligned=self.line_aligned,
                    cache_pages=info.maxsize, page_hits=info.hits, page_reads=info.misses,
                    batch_page_reads=self._batch_reads)

    @cached_property
    def line_aligned(self):
        # readline(limit) can only split a line at the size limit.
        return LEAF not in self.lengths[:len(self.leaves)]

    @cached_property
    def _weights(self):
        """Number of occurrences of every leaf, independent of any search term."""
        weights = [0] * len(self.lengths)
        weights[-1] = 1
        for node in range(len(weights) - 1, len(self.leaves) - 1, -1):
            for child in self.rules[node - len(self.leaves)]:
                weights[child] += weights[node]
        return weights[:len(self.leaves)]

    def _range(self, node, start, stop):
        if node < len(self.leaves):
            page, offset = self.leaves[node]
            yield self._page(page)[offset + start:offset + stop]
            return
        for child in self.rules[node - len(self.leaves)]:
            length = self.lengths[child]
            if start < length:
                yield from self._range(child, max(start, 0), min(stop, length))
            stop -= length
            if stop <= 0:
                return
            start -= length

    @cached_property
    def _spans(self):
        """Start offset of every leaf within its page and the first leaf of every page."""
        first = [0] * (len(self.pages) + 1)
        for page, _ in self.leaves:
            first[page + 1] += 1
        for page in range(len(self.pages)):
            first[page + 1] += first[page]
        return [offset for _, offset in self.leaves], first

    def _batches(self):
        """The whole file in order when the decoded pages do not all fit in the cache.

        Take as many lines in file order as the budget allows, decode the pages
        they need once each, in page order, and join the lines. A page is then
        decoded once per batch instead of once per line.
        """
        leaves, rules, lengths = self.leaves, self.rules, self.lengths
        count = len(leaves)
        # bytes.join builds a buffer descriptor per piece, even for repeated
        # one-byte leaves. Allow at most one entry per 32 bytes of batch
        # capacity so metadata also scales with the budget (16K at the floor).
        limit = max(self._budget // 4, 8 * PAGE)
        item_limit = limit // 32
        stack = [len(lengths) - 1]
        # Carry the final page across batches so splitting a long run of short
        # lines does not keep decoding the same page.
        number, raw = -1, b""
        while stack:
            order, pending = [], 0
            while stack and pending < limit:
                node = stack.pop()
                if node >= count:
                    stack.extend(rules[node - count][::-1])
                else:
                    order.append(node)
                    pending += lengths[node]
                    if len(order) >= item_limit:
                        break
            text = {}
            for node in sorted(set(order)):
                page, offset = leaves[node]
                if page != number:
                    number, raw = page, self._load_page(page)
                    self._batch_reads += 1
                text[node] = raw[offset:offset + lengths[node]]
            data = b"".join(map(text.__getitem__, order))
            del text, order
            for start in range(0, len(data), 1024**2):
                yield data[start:start + 1024**2]

    def chunks(self):
        """Yield the whole file in order, in pieces of about 1 MiB."""
        if not self.size:
            return
        if len(self.pages) > self._page.cache_info().maxsize:
            yield from self._batches()
            return
        # An explicit stack avoids one suspended generator per level for every line.
        leaves, rules, lengths, page = self.leaves, self.rules, self.lengths, self._page
        count = len(leaves)
        stack = [len(lengths) - 1]
        # Copy straight into the output block instead of retaining one object
        # (and one join descriptor) for every short line.
        block, pending = BytesIO(), 0
        write = block.write
        while stack:
            node = stack.pop()
            if node >= count:
                stack.extend(rules[node - count][::-1])
                continue
            number, offset = leaves[node]
            length = lengths[node]
            pending += write(page(number)[offset:offset + length])
            if pending >= 1024**2:
                yield block.getvalue()
                block, pending = BytesIO(), 0
                write = block.write
        if pending:
            yield block.getvalue()

    def read(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError("Requested byte range is outside the file")
        if not length:
            return b""
        return b"".join(self._range(len(self.lengths) - 1, offset, offset + length))

    def count(self, pattern):
        """Count all occurrences, including overlapping ones, without expanding the root."""
        if not pattern:
            raise ValueError("Empty search pattern")
        if len(pattern) > self.size:
            return 0
        k = len(pattern) - 1
        # An unbordered word cannot overlap another occurrence of itself.
        overlaps = k > 512 or any(pattern.startswith(pattern[i:]) for i in range(1, len(pattern)))

        def hits(data):
            if not overlaps:
                return data.count(pattern)
            pos = total = 0
            while (pos := data.find(pattern, pos)) != -1:
                total += 1
                pos += 1
            return total

        if not k or (b"\n" not in pattern and self.line_aligned):
            # A query with no possible boundary matches is an exact weighted sum.
            total = 0
            weights, lengths = self._weights, self.lengths
            starts, first = self._spans
            for number in range(len(self.pages)):
                data = self._page(number)
                # No occurrence at all if even the non-overlapping count is zero.
                estimate = data.count(pattern)
                if not estimate:
                    continue
                low, high = first[number], first[number + 1]
                if 4 * estimate > high - low:
                    for i in range(low, high):
                        offset = starts[i]
                        end = offset + lengths[i]
                        found = hits(data[offset:end]) if overlaps else data.count(pattern, offset, end)
                        total += weights[i] * found
                    continue
                # Few hits in many lines. Locate each one and look up its line.
                # The last line of a file may lack a newline, so a hit that runs
                # past the end of its line joins two unrelated lines and is dropped.
                pos = data.find(pattern)
                while pos != -1:
                    i = bisect_right(starts, pos, low, high) - 1
                    if pos + k < starts[i] + lengths[i]:
                        total += weights[i]
                    pos = data.find(pattern, pos + 1)
            return total

        # Avoid retaining huge prefixes and suffixes for long multi-line queries.
        if k * len(self.lengths) > 8 * 1024**2:
            data = bytearray()
            total = 0
            for block in self.chunks():
                data.extend(block)
                if len(data) >= max(PAGE, 2 * k):
                    total += hits(data)
                    del data[:-k]
            return total + hits(data)

        counts, prefixes, suffixes = [], [], []
        for i, (page, offset) in enumerate(self.leaves):
            data = self._page(page)[offset:offset + self.lengths[i]]
            counts.append(hits(data))
            prefixes.append(data[:k])
            suffixes.append(data[-k:] if k else b"")
        for children in self.rules:
            total = 0
            left = right = b""
            for child in children:
                total += counts[child]
                # Both sides are shorter than the pattern. Every hit crosses the join.
                total += hits(right + prefixes[child])
                if len(left) < k:
                    left = (left + prefixes[child])[:k]
                tail = suffixes[child]
                right = tail if len(tail) == k else (right + tail)[-k:]
            counts.append(total)
            prefixes.append(left)
            suffixes.append(right)
        return counts[-1]


def unpack(source, target, cache_bytes=DEFAULT_CACHE):
    with Archive(source, cache_bytes) as archive, _new_file(target) as out:
        digest = hashlib.sha256()
        for block in archive.chunks():
            digest.update(block)
            out.write(block)
        _require(digest.digest() == archive.digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("pack", "unpack", "info", "count", "read"):
        cmd = commands.add_parser(name)
        cmd.add_argument("input", type=Path)
        if name == "count":
            cmd.add_argument("pattern", help="Literal UTF-8 string")
        if name == "read":
            cmd.add_argument("offset", type=int)
            cmd.add_argument("length", type=int)
        if name in ("pack", "unpack", "read"):
            cmd.add_argument("output", type=Path)
        if name != "pack":
            cmd.add_argument("--cache-mib", type=int, default=DEFAULT_CACHE >> 20,
                             help="RAM for decoded dictionary pages. Raise it if unpacking is slow")
    args = parser.parse_args()
    try:
        if args.action == "pack":
            pack(args.input, args.output)
        elif args.action == "unpack":
            unpack(args.input, args.output, args.cache_mib << 20)
        else:
            with Archive(args.input, args.cache_mib << 20) as archive:
                if args.action == "info":
                    print(json.dumps(archive.stats(), indent=2))
                elif args.action == "count":
                    print(archive.count(args.pattern.encode("utf-8")))
                else:
                    with _new_file(args.output) as out:
                        out.write(archive.read(args.offset, args.length))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, zstd.ZstdError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
