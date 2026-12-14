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
import zlib
from array import array
from collections import OrderedDict
from compression import zstd
from contextlib import contextmanager

try:
    import _foldrows as native
except ImportError:
    native = None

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


def _unrows(payload):
    """Portable inverse of the affine column predictor in foldrows.c."""
    _check(4 <= len(payload) <= PAGE)
    width, ns, nd, ne = payload[:4]
    width = width or 256
    _check(width >= 8 and not (width & (width - 1)))
    i = 4 + width
    literal = i + 2 * ns + 2 * nd + 3 * ne
    _check(literal <= len(payload))
    base = payload[4:i]
    result = bytearray(base * (PAGE // width))
    spans = []
    end = 0
    for _ in range(ns):
        a, b = payload[i:i+2]
        _check(a >= end and a + b < width)
        spans.append((a, b + 1))
        end = a + b + 1
        i += 2
    _check(literal + sum(n for _, n in spans) * (PAGE // width - 1) == len(payload))
    for row in range(width, PAGE, width):
        for start, length in spans:
            result[row+start:row+start+length] = payload[literal:literal+length]
            literal += length
    for _ in range(nd):
        column, step = payload[i:i+2]
        _check(column < width)
        i += 2
        for r in range(1, PAGE // width):
            result[r*width+column] = (base[column] + step*r) & 255
    for _ in range(ne):
        pos, value = struct.unpack_from("<HB", payload, i)
        _check(pos < PAGE)
        i += 3
        result[pos] = value
    return bytes(result)


def _inflate(payload, length, dictionary=None):
    decoder = zstd.ZstdDecompressor(zstd_dict=dictionary,
        options={zstd.DecompressionParameter.window_log_max: 20})
    result = decoder.decompress(payload, length + 1)
    _check(len(result) == length and decoder.eof and not decoder.unused_data)
    return result


def _choose(group):
    """Compare small samples before adding an optional shared dictionary."""
    pages = len(group) // PAGE
    if not pages:
        return False, None
    samples = [group[j*PAGE:(j+1)*PAGE] for j in range(0, pages, max(1, pages//12))][:12]
    plain = sum(len(zstd.compress(x, level=3)) for x in samples)
    if native:
        sizes = [len(native.encode(x) or x) for x in samples]
        if sum(sizes) < plain * .99:
            return True, None
    if len(group) < 4 * DICTIONARY or plain > len(samples) * PAGE:
        return False, None
    base = (pages // 2 - 8) * PAGE
    ref = zstd.ZstdDict(group[base:base+DICTIONARY], is_raw=True)
    shared = sum(len(zstd.compress(x, level=7, zstd_dict=ref.as_digested_dict)) for x in samples)
    overhead = len(zstd.compress(ref.dict_content, level=6)) * len(samples) / pages
    return False, ref if shared + overhead < .93 * plain else None


def build(source, target):
    """Stream a source into a fresh image. Duplicate pages share one record."""
    with Path(source).open("rb") as src, _new(target) as out:
        size = os.fstat(src.fileno()).st_size
        count = (size + PAGE - 1) // PAGE
        out.seek(INDEX_START + 8 * count)
        pointers = array("Q")
        known = {}
        digest = hashlib.sha256()
        consumed = 0
        while group := src.read(GROUP):
            digest.update(group)
            consumed += len(group)
            rows, dictionary = _choose(group)
            refpos = None
            for start in range(0, len(group), PAGE):
                page = group[start:start+PAGE]
                key = hashlib.sha256(page).digest()
                pointer = known.get(key)
                if pointer is None:
                    payload = native.encode(page) if rows else None
                    if payload is not None:
                        kind = ROWS
                    elif dictionary is not None:
                        if refpos is None:
                            refpos = out.tell()
                            raw_dict = dictionary.dict_content
                            compressed = zstd.compress(raw_dict, level=6)
                            out.write(DICT_HEADER.pack(len(compressed), zlib.crc32(raw_dict)))
                            out.write(compressed)
                        payload = REF.pack(refpos) + zstd.compress(page, level=7, zstd_dict=dictionary.as_digested_dict)
                        kind = SHARED
                    else:
                        payload = zstd.compress(page, level=3)
                        kind = ZSTD
                    if len(payload) >= len(page):
                        payload, kind = page, RAW
                    pointer = known[key] = out.tell()
                    out.write(RECORD.pack((kind << 13) | len(payload), zlib.crc32(page)))
                    out.write(payload)
                pointers.append(pointer)
        if consumed != size or len(pointers) != count:
            raise ValueError("Source length changed during build")
        if sys.byteorder != "little":
            pointers.byteswap()
        header = HEADER.pack(MAGIC, size, len(known), digest.digest())
        checksum = hashlib.sha256(header)
        checksum.update(pointers)
        out.seek(0)
        out.write(header)
        out.write(checksum.digest())
        out.write(pointers)
        out.flush()
        os.fsync(out.fileno())


class Image(io.RawIOBase):
    """Read-only snapshot. A small probation list admits pages on second access."""
    block_size = PAGE

    def __init__(self, path, cache_bytes=16*MIB, *, low_memory=False):
        super().__init__()
        self._fp = self._mapping = self._index = None
        if not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("Bad cache budget")
        self._budget = cache_bytes
        self._low = low_memory
        self._capacity = cache_bytes // PAGE
        self._pos = 0
        self._hot, self._probation, self._refs = OrderedDict(), OrderedDict(), OrderedDict()
        self._hits = self._misses = self._dict_reads = 0
        try:
            self._fp = Path(path).open("rb", buffering=0)
            self._stored = os.fstat(self._fp.fileno()).st_size
            _check(self._stored >= INDEX_START)
            header = self._fp.read(HEADER.size)
            _check(len(header) == HEADER.size)
            magic, self.size, self.unique, self.digest = HEADER.unpack(header)
            self.pages = (self.size + PAGE-1) // PAGE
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
        except BaseException:
            self.close()
            raise

    def _dict(self, offset):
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
        d = zstd.ZstdDict(decoded, is_raw=True)
        self._dict_reads += 1
        # One dictionary is transient if the user-configured budget cannot hold it.
        if self._budget >= DICTIONARY:
            self._refs[offset] = d
            if len(self._refs) > max(1, self._budget // (4 * DICTIONARY)):
                self._refs.popitem(last=False)
            self._capacity = (self._budget - DICTIONARY * len(self._refs)) // PAGE
            while len(self._hot) > self._capacity:
                self._hot.popitem(last=False)
        return d

    def _decode(self, pointer, length):
        buf = self._mapping
        _check(self._start <= pointer <= self._stored-RECORD.size)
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
            raw = _inflate(buf[pos:pos+n], length)
        elif kind == ROWS:
            decoder = native.decode if native else _unrows
            raw = decoder(buf[pos:pos+n])
        elif kind == SHARED:
            _check(n > REF.size)
            ref = self._dict(REF.unpack_from(buf, pos)[0])
            raw = _inflate(buf[pos+REF.size:pos+n], length, ref.as_digested_dict)
        else:
            raise ValueError("Unknown page type")
        _check(len(raw) == length and zlib.crc32(raw) == crc)
        return raw

    def _page(self, page):
        pointer = self._index[page]
        cached = self._hot.get(pointer)
        if cached is not None:
            self._hot.move_to_end(pointer)
            self._hits += 1
            return cached
        self._misses += 1
        raw = self._decode(pointer, min(PAGE, self.size-page*PAGE))
        if self._capacity:
            if pointer in self._probation:
                del self._probation[pointer]
                if len(self._hot) >= self._capacity:
                    self._hot.popitem(last=False)
                self._hot[pointer] = raw
            else:
                if len(self._probation) >= self._capacity * 2:
                    self._probation.popitem(last=False)
                self._probation[pointer] = True
        return raw

    def read_at(self, offset, length):
        if self.closed or offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError("Closed image or invalid byte range")
        if not length:
            return b""
        if length == PAGE and not offset & (PAGE-1):
            return self._page(offset >> 12)
        first, skip = divmod(offset, PAGE)
        if skip + length <= PAGE:
            return self._page(first)[skip:skip+length]
        last = (offset + length - 1) // PAGE
        pieces = [self._page(first)[skip:]]
        pieces.extend(self._page(i) for i in range(first+1, last))
        pieces.append(self._page(last)[:offset+length-last*PAGE])
        return b"".join(pieces)

    def stats(self):
        return dict(hot_hits=self._hits, warm_hits=0, disk_reads=self._misses,
                    hot_bytes=len(self._hot)*PAGE, warm_bytes=len(self._refs)*DICTIONARY,
                    cache_bytes=self._budget, block_size=PAGE, size=self.size,
                    unique_stored_blocks=self.unique, pages=self.pages,
                    dictionaries_loaded=self._dict_reads, native_rows=bool(native),
                    low_memory=self._low)

    def _stream(self, out=None):
        if self.closed:
            raise ValueError("Closed image")
        digest = hashlib.sha256()
        for page, pointer in enumerate(self._index):
            data = self._decode(pointer, min(PAGE, self.size-page*PAGE))
            digest.update(data)
            if out is not None:
                out.write(data)
        _check(digest.digest() == self.digest)
        return digest.hexdigest()

    def verify(self):
        return self._stream()

    def export(self, target):
        with _new(target) as out:
            return self._stream(out)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self._pos

    def seek(self, offset, whence=0):
        self._checkClosed()
        if whence not in (0, 1, 2):
            raise ValueError("Invalid whence")
        position = (0, self._pos, self.size)[whence] + offset
        if position < 0:
            raise ValueError("Invalid position")
        self._pos = position
        return position

    def read(self, size=-1):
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
        if self.closed:
            return
        if isinstance(self._index, memoryview):
            self._index.release()
        if self._mapping is not None:
            self._mapping.close()
        if self._fp is not None:
            self._fp.close()
        self._hot.clear()
        self._refs.clear()
        self._probation.clear()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "verify", "export", "info"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        if name in ("build", "export"):
            cmd.add_argument("target", type=Path)
        if name != "build":
            cmd.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.source, args.target)
        else:
            with Image(args.source, low_memory=args.low_memory) as f:
                if args.action == "verify":
                    print(f.verify())
                elif args.action == "export":
                    print(f.export(args.target))
                else:
                    print(json.dumps(f.stats(), indent=2))
    except (ValueError, OSError, zstd.ZstdError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
