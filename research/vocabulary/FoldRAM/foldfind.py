"""Find a byte pattern in the original content of a FoldRAM file without restoring it.

A page or block that is stored once is searched once, however often the file
repeats it. The search decodes pages itself and puts none of them in the reader's
cache. A page that uses a shared dictionary loads it as any read would.
"""
import argparse
import json
import sqlite3
import zlib
from array import array
from compression import zstd
from itertools import islice
from pathlib import Path

import foldram
from foldfast import PAGE, Image

CHUNK = 1 << 20
MEMORY = 64 << 20
ENTRY = 320     # Rough cost in bytes of remembering one page, without its edges and matches
NONE = ()


class _Pages:
    """What a search needs from a file of equal pages, some of which are stored only once.

    This reads the page index of foldfast.Image and the block table of
    foldram.Store directly, including blocks that are written but not yet flushed.
    """

    def __init__(self, reader):
        if isinstance(reader, Image):
            if reader.closed:
                raise ValueError("Closed file")
            self.page, self.size, self.full = PAGE, reader.size, reader._full_pages
            self.key = reader._index.__getitem__
            self.load = reader._read_uncached
        elif isinstance(reader, foldram.Store):
            reader._ready()
            ids, dirty = reader._ids, reader._dirty
            self.page, self.size = reader.block_size, reader.size
            self.full = self.size // self.page
            self.key = lambda number: None if number in dirty else ids[number]

            def load(number):
                if number in dirty:
                    return bytes(dirty[number])
                frame, length, crc, _ = reader._fetch(ids[number])
                raw = foldram._decode(frame, length)
                foldram._check(zlib.crc32(raw) == crc)
                return raw

            self.load = load
        else:
            raise TypeError("Expected a foldfast.Image or a foldram.Store")

    def read(self, offset, length):
        """Bytes of a range, decoded page by page without any cache."""
        number, skip = divmod(offset, self.page)
        parts, missing = [], skip + length
        while missing > 0:
            parts.append(self.load(number))
            missing -= len(parts[-1])
            number += 1
        return b"".join(parts)[skip:skip + length]

    def remember_split(self, start, end, memory):
        """Reuse pages touched by both halves of a wrapped search, within budget."""
        first = start // self.page
        cost = self.page + ENTRY
        last = min(-(-end // self.page), first + memory // cost)
        if last <= first:
            return memory
        load, saved = self.load, {}

        def load_once(number):
            if not first <= number < last:
                return load(number)
            if number not in saved:
                saved[number] = load(number)
            return saved[number]

        self.load = load_once
        return memory - (last - first) * cost


def _scan(data, pattern, mode, start=0):
    """Keep only the answer needed, even if every byte is a match."""
    at = data.find(pattern, start)
    if mode == "count":
        hits = 0
        while at >= 0:
            hits += 1
            at = data.find(pattern, at + 1)
        return hits
    if at < 0:
        return NONE
    if mode == "first":
        return (at,)
    found = []
    while at >= 0:
        found.append(at)
        at = data.find(pattern, at + 1)
    return tuple(found)


def _stored(pages, pattern, start, end, memory, mode, progress):
    """Yield (base, hits) in file order from `start` on, decoding a stored page once.

    A match lies inside one page or begins in the last len(pattern) - 1 bytes of a
    page and ends in the next. So the matches inside a page and its two edges say
    everything about it, and they are remembered per stored page until `memory`
    bytes are in use. hits is a number when counting, otherwise offsets from base.
    """
    edge = len(pattern) - 1
    size = pages.page
    counting = mode == "count"
    code = "H" if size <= 65536 else "I"
    # Without a border, occurrences cannot overlap and bytes.count() is exact.
    plain = counting and edge < 512 and not any(pattern.endswith(pattern[:i]) for i in range(1, edge + 1))
    known, held = {}, 0
    first = start // size
    step = max(1, CHUNK // size)
    before = b""
    for number in range(first, -(-end // size)):
        base = number * size
        if progress is not None and not number % step:
            progress(base, pages.size)
        key = pages.key(number)
        keep = key is not None and start <= base and base + size <= end
        entry = known.get(key) if keep else None
        if entry is None:
            data = pages.load(number)
            if base + size > end:
                data = data[:end - base]
            skip = max(start - base, 0)
            if plain:
                inside = data.count(pattern, skip)
            else:
                inside = _scan(data, pattern, mode, skip)
                if mode == "positions" and inside:
                    inside = array(code, inside)
            entry = inside, data[:edge], data[len(data) - edge:]
            cost = ENTRY + 2 * edge + (0 if counting else 4 * len(inside))
            if keep and held + cost <= memory:
                known[key] = entry
                held += cost
        inside, head, tail = entry
        if before:
            at = base - len(before)
            crossing = _scan(before + head, pattern, mode, max(start - at, 0))
            if crossing:
                yield at, crossing
        if inside:
            yield base, inside
        before = tail
    if progress is not None:
        progress(end, pages.size)


def _linear(pages, pattern, start, end, mode, progress):
    """Carry the last pattern-length minus one bytes, decoding each new page once."""
    keep = len(pattern) - 1
    window = bytearray()
    offset = start
    while offset < end:
        if progress is not None:
            progress(offset, pages.size)
        # Align to physical pages even if the search began partway into one.
        limit = min(end, (offset // CHUNK + 1) * CHUNK)
        window.extend(pages.read(offset, limit - offset))
        offset = limit
        if len(window) > keep:
            hits = _scan(window, pattern, mode)
            if hits:
                yield offset - len(window), hits
            del window[:-keep]
    if progress is not None:
        progress(end, pages.size)


def _prepare(reader, pattern, start, memory):
    pattern = bytes(memoryview(pattern))    # bytes(5) would quietly mean five zero bytes
    if not pattern:
        raise ValueError("Empty pattern")
    if type(start) is not int or start < 0 or type(memory) is not int or memory < 0:
        raise ValueError("Expected a nonnegative start and memory budget")
    return _Pages(reader), pattern


def _search(pages, pattern, start, end, memory, mode, progress):
    if start + len(pattern) > end:
        if progress is not None:
            progress(end, pages.size)
    elif len(pattern) <= pages.page:
        yield from _stored(pages, pattern, start, end, memory, mode, progress)
    else:
        yield from _linear(pages, pattern, start, end, mode, progress)


def positions(reader, pattern, start=0, *, memory=MEMORY, progress=None):
    """Iterate, in ascending order, over every offset from `start` on where the pattern begins.

    Occurrences may overlap. `memory` bounds what is remembered about stored pages.
    progress(done, total) is called about once per MiB of the file and once at
    its end. An exception raised there stops the search.
    """
    pages, pattern = _prepare(reader, pattern, start, memory)
    groups = _search(pages, pattern, start, pages.size, memory, "positions", progress)
    return (base + offset for base, offsets in groups for offset in offsets)


def find(reader, pattern, start=0, *, memory=MEMORY, progress=None, wrap=False):
    """First match at or after start, or -1. With wrap, then try earlier starts.

    A wrapped search reports progress over one logical pass from start. No
    match may straddle the end of the file and its beginning.
    """
    pages, pattern = _prepare(reader, pattern, start, memory)
    size = pages.size
    start = min(start, size)
    # For starts below the split, the last possible byte is start + len - 2.
    end = min(size, start + len(pattern) - 1)
    if wrap and start and start + len(pattern) <= size:
        memory = pages.remember_split(start, end, memory)
    report = progress
    if wrap and progress is not None:
        def report(done, total):
            progress(max(0, done - start), size)

    for base, hits in _search(pages, pattern, start, size, memory, "first", report):
        return base + hits[0]
    if wrap and start:
        if progress is not None:
            def report(done, total):
                # The prefix can include a long overlap beyond the split.
                # Scale it into the remaining interval, reaching 100% only at end.
                progress(size - start + done * start // end, size)

        for base, hits in _search(pages, pattern, 0, end, memory, "first", report):
            return base + hits[0]
    return -1


def count(reader, pattern, start=0, *, memory=MEMORY, progress=None):
    """Number of offsets from `start` on where the pattern begins, overlapping ones included."""
    pages, pattern = _prepare(reader, pattern, start, memory)
    return sum(hits for _, hits in _search(pages, pattern, start, pages.size, memory, "count", progress))


def open_file(path):
    """Open an .frx or .fram for searching."""
    path = Path(path)
    if path.suffix.lower() == ".frx":
        # The search keeps no decoded pages, but shared dictionaries are held within this budget.
        return Image(path)
    if path.suffix.lower() == ".fram":
        return foldram.Store(path)
    raise ValueError("Expected an .frx or .fram file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("pattern", help="Text to find, as UTF-8. With --hex, bytes such as 0d0a")
    parser.add_argument("--hex", action="store_true", help="Read the pattern as hexadecimal bytes")
    parser.add_argument("--start", type=int, default=0, help="Offset to search from")
    parser.add_argument("--limit", type=int, default=20, help="Print at most this many offsets")
    parser.add_argument("--count", action="store_true", help="Print only the number of occurrences")
    args = parser.parse_args()
    try:
        pattern = bytes.fromhex(args.pattern) if args.hex else args.pattern.encode("utf-8")
        if args.limit < 0:
            raise ValueError("Expected a nonnegative limit")
        with open_file(args.file) as reader:
            if args.count:
                result = dict(count=count(reader, pattern, args.start))
            else:
                found = positions(reader, pattern, args.start)
                offsets = list(islice(found, args.limit))
                result = dict(offsets=offsets, more=next(found, None) is not None)
        print(json.dumps(result))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError, EOFError, sqlite3.Error, zstd.ZstdError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
