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
            index, decode, last = reader._index, reader._decode, reader._tail
            self.page, self.size, self.full = PAGE, reader.size, reader._full_pages
            self.key = index.__getitem__
            self.load = lambda number: decode(index[number], PAGE if number < self.full else last)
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
        self.count = -(-self.size // self.page)

    def read(self, offset, length):
        """Bytes of a range, decoded page by page without any cache."""
        number, skip = divmod(offset, self.page)
        parts, missing = [], skip + length
        while missing > 0:
            parts.append(self.load(number))
            missing -= len(parts[-1])
            number += 1
        return b"".join(parts)[skip:skip + length]


def _scan(data, pattern):
    """Every offset where the pattern begins, overlapping occurrences included."""
    at = data.find(pattern)
    if at < 0:
        return NONE
    found = []
    while at >= 0:
        found.append(at)
        at = data.find(pattern, at + 1)
    return tuple(found)


def _stored(pages, pattern, start, memory, counting, progress):
    """Yield (base, hits) in file order from `start` on, decoding a stored page once.

    A match lies inside one page or begins in the last len(pattern) - 1 bytes of a
    page and ends in the next. So the matches inside a page and its two edges say
    everything about it, and they are remembered per stored page until `memory`
    bytes are in use. hits is a number when counting, otherwise offsets from base.
    """
    edge = len(pattern) - 1
    size = pages.page
    code = "H" if size <= 65536 else "I"
    # Without a border, occurrences cannot overlap and bytes.count() is exact.
    plain = counting and edge < 512 and not any(pattern.endswith(pattern[:i]) for i in range(1, edge + 1))
    known, held = {}, 0
    first = start // size
    step = max(1, CHUNK // size)
    before = b""
    for number in range(first, pages.count):
        base = number * size
        if progress is not None and not number % step:
            progress(base, pages.size)
        key = pages.key(number)
        keep = key is not None and number < pages.full and base >= start
        entry = known.get(key) if keep else None
        if entry is None:
            data = pages.load(number)
            if base < start:
                found = tuple(at for at in _scan(data, pattern) if base + at >= start)
                inside = len(found) if counting else found
            elif plain:
                inside = data.count(pattern)
            else:
                found = _scan(data, pattern)
                inside = len(found) if counting else array(code, found) if found else NONE
            entry = inside, data[:edge], data[len(data) - edge:]
            cost = ENTRY + 2 * edge + (0 if counting else 4 * len(inside))
            if keep and held + cost <= memory:
                known[key] = entry
                held += cost
        inside, head, tail = entry
        if before:
            at = base - len(before)
            crossing = _scan(before + head, pattern)
            if at < start:
                crossing = tuple(offset for offset in crossing if at + offset >= start)
            if crossing:
                yield at, len(crossing) if counting else crossing
        if inside:
            yield base, inside
        before = tail
    if progress is not None:
        progress(pages.size, pages.size)


def _linear(pages, pattern, start, counting, progress):
    """Yield (base, hits) from overlapping 1 MiB pieces, for patterns longer than a page."""
    size, keep = pages.size, len(pattern) - 1
    while start + keep < size:
        if progress is not None:
            progress(start, size)
        offsets = _scan(pages.read(start, min(CHUNK + keep, size - start)), pattern)
        if offsets:
            yield start, len(offsets) if counting else offsets
        start += CHUNK
    if progress is not None:
        progress(size, size)


def _search(reader, pattern, start, memory, counting, progress):
    pattern = bytes(memoryview(pattern))    # bytes(5) would quietly mean five zero bytes
    if not pattern:
        raise ValueError("Empty pattern")
    if type(start) is not int or start < 0 or type(memory) is not int or memory < 0:
        raise ValueError("Expected a nonnegative start and memory budget")
    pages = _Pages(reader)
    if len(pattern) <= pages.page:
        return _stored(pages, pattern, start, memory, counting, progress)
    return _linear(pages, pattern, start, counting, progress)


def positions(reader, pattern, start=0, *, memory=MEMORY, progress=None):
    """Iterate, in ascending order, over every offset from `start` on where the pattern begins.

    Occurrences may overlap. `memory` bounds what is remembered about stored pages.
    progress(done, total) is called about once per MiB of the file and once at
    its end. An exception raised there stops the search.
    """
    groups = _search(reader, pattern, start, memory, False, progress)
    return (base + offset for base, offsets in groups for offset in offsets)


def find(reader, pattern, start=0, *, memory=MEMORY, progress=None):
    """Offset of the first occurrence at or after `start`, or -1."""
    return next(positions(reader, pattern, start, memory=memory, progress=progress), -1)


def count(reader, pattern, start=0, *, memory=MEMORY, progress=None):
    """Number of offsets from `start` on where the pattern begins, overlapping ones included."""
    return sum(hits for _, hits in _search(reader, pattern, start, memory, True, progress))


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
