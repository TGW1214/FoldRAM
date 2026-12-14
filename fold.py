"""Lossless, queryable grammar archive for repetitive files. Python 3.14+."""

import argparse
import hashlib
import json
import struct
import zlib
from array import array
from compression import zstd
from contextlib import contextmanager
from functools import cached_property, lru_cache
from pathlib import Path


MAGIC = b"FOLD002\0"
PAGE = 65536
LEAF = 8192
MAX_INDEX = 128 * 1024**2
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

    def __init__(self, path):
        self.file = Path(path).open("rb")
        try:
            self._load()
            self._page = lru_cache(maxsize=8)(self._load_page)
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
        self.page_lengths = []
        self.leaves, self.rules, self.lengths = [], [], []
        used = 0
        for _ in range(nleaves):
            length, = LENGTH.unpack_from(index, pos)
            pos += LENGTH.size
            _require(0 < length <= LEAF)
            if used + length > PAGE:
                self.page_lengths.append(used)
                used = 0
            self.leaves.append((len(self.page_lengths), used))
            self.lengths.append(length)
            used += length
        if used:
            self.page_lengths.append(used)
        _require(len(self.page_lengths) == npages)
        heights = bytearray(nleaves)
        for _ in range(nrules):
            _require(pos < n and index[pos] in RULE)
            fields = RULE[index[pos]]
            pos += 1
            _require(pos + fields.size <= n)
            group = fields.unpack_from(index, pos)
            pos += fields.size
            _require(max(group) < len(self.lengths))
            height = 1 + max(heights[x] for x in group)
            _require(height <= 64)
            heights.append(height)
            self.rules.append(group)
            self.lengths.append(sum(self.lengths[x] for x in group))
        _require(pos == n and (self.lengths[-1] if self.lengths else 0) == self.size)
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
        return dict(original_bytes=self.size, sha256=self.digest.hex(), leaves=len(self.leaves),
                    rules=len(self.rules), height=self.height, pages=len(self.pages),
                    unique_leaf_bytes=sum(self.page_lengths), line_aligned=self.line_aligned)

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

    def chunks(self):
        if self.size:
            yield from self._range(len(self.lengths) - 1, 0, self.size)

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
            for i, ((page, offset), weight) in enumerate(zip(self.leaves, self._weights)):
                data = self._page(page)
                end = offset + self.lengths[i]
                found = hits(data[offset:end]) if overlaps else data.count(pattern, offset, end)
                total += weight * found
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


def unpack(source, target):
    with Archive(source) as archive, _new_file(target) as out:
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
    args = parser.parse_args()
    try:
        if args.action == "pack":
            pack(args.input, args.output)
        elif args.action == "unpack":
            unpack(args.input, args.output)
        else:
            with Archive(args.input) as archive:
                if args.action == "info":
                    print(json.dumps(archive.stats(), indent=2))
                elif args.action == "count":
                    print(archive.count(args.pattern.encode("utf-8")))
                else:
                    with _new_file(args.output) as out:
                        out.write(archive.read(args.offset, args.length))
    except (OSError, ValueError, zstd.ZstdError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
