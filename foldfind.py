"""Find a byte pattern in the original content of a FoldRAM file without restoring it.

In an FRX, a page that is stored once is searched once, however often the file
repeats it. Other readers are scanned from the start position to the end.
"""
import argparse
import json
from itertools import islice
from pathlib import Path

from foldfast import PAGE, Image

CHUNK = 1 << 20
MEMORY = 64 << 20
NONE = ()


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


def _stored(image, pattern, page, memory):
    """Yield (base, offsets) in file order from `page` on, decoding a stored page once.

    A match lies inside one page or begins in the last len(pattern) - 1 bytes of a
    page and ends in the next. So the matches inside a page and its two edges say
    everything about it, and they are remembered per stored page. Reads the page
    index of foldfast.Image directly and leaves its page cache alone.
    """
    edge = len(pattern) - 1
    limit = max(1, memory // (256 + 2 * edge))
    known = {}
    index, full, last = image._index, image._full_pages, image._tail
    before = b""
    for number in range(page, image.pages):
        pointer = index[number]
        size = PAGE if number < full else last
        entry = known.get(pointer) if size == PAGE else None
        if entry is None:
            data = image._decode(pointer, size)
            entry = _scan(data, pattern), data[:edge], data[len(data) - edge:]
            if size == PAGE and len(known) < limit:
                known[pointer] = entry
        inside, head, tail = entry
        base = number * PAGE
        if before:
            crossing = _scan(before + head, pattern)
            if crossing:
                yield base - len(before), crossing
        if inside:
            yield base, inside
        before = tail


def _linear(reader, pattern, start):
    """Yield (base, offsets) from overlapping chunks of any reader with read_at()."""
    size, keep = reader.size, len(pattern) - 1
    while start + keep < size:
        data = reader.read_at(start, min(CHUNK + keep, size - start))
        offsets = _scan(data, pattern)
        if offsets:
            yield start, offsets
        start += CHUNK


def _groups(reader, pattern, start, memory):
    pattern = bytes(pattern)
    if not pattern:
        raise ValueError("Empty pattern")
    if type(start) is not int or start < 0 or type(memory) is not int or memory < 0:
        raise ValueError("Expected a nonnegative start and memory budget")
    if reader.closed:
        raise ValueError("Closed file")
    if isinstance(reader, Image) and len(pattern) <= PAGE:
        groups = _stored(reader, pattern, start // PAGE, memory)
    else:
        groups = _linear(reader, pattern, start)
    return ((base, offsets) if base >= start else
            (base, tuple(offset for offset in offsets if base + offset >= start))
            for base, offsets in groups)


def positions(reader, pattern, start=0, *, memory=MEMORY):
    """Iterate, in ascending order, over every offset from `start` on where the pattern begins.

    Occurrences may overlap. `memory` bounds what is remembered about stored pages.
    """
    groups = _groups(reader, pattern, start, memory)
    return (base + offset for base, offsets in groups for offset in offsets)


def find(reader, pattern, start=0, *, memory=MEMORY):
    """Offset of the first occurrence at or after `start`, or -1."""
    return next(positions(reader, pattern, start, memory=memory), -1)


def count(reader, pattern, start=0, *, memory=MEMORY):
    """Number of offsets from `start` on where the pattern begins, overlapping ones included."""
    return sum(len(offsets) for _, offsets in _groups(reader, pattern, start, memory))


def open_file(path):
    """Open an .frx or .fram for searching. The page cache is not used, so none is reserved."""
    path = Path(path)
    if path.suffix.lower() == ".frx":
        return Image(path, cache_bytes=0)
    if path.suffix.lower() == ".fram":
        from foldram import Store
        return Store(path)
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
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
