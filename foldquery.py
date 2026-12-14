"""FoldRAM compressed integer tables. Filters and aggregates operate on bit planes."""
import argparse
import csv
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import re
import struct
import sys
from array import array
from contextlib import contextmanager
from functools import lru_cache
from itertools import islice
from typing import NamedTuple

from foldfast import Image, _new

try:
    import _foldbits as native
except ImportError:
    native = None

try:
    import _foldpack as packer
except ImportError:
    packer = None

MAGIC = b"FOLDRQ01"
BLOCK_ROWS = 65536
PREFIX = struct.Struct("<8sI")   # magic, length of UTF-8 JSON column names
FIELD = struct.Struct("<qB")     # signed base, number of unsigned bit planes
TOTAL = struct.Struct("<Q")      # total rows, then SHA-256 of all preceding bytes
MAX_SCHEMA = 65536
LOW, HIGH = -(1 << 63), (1 << 63) - 1
EQ, NE, LT, GE = range(4)
OPS = {"==": EQ, "!=": NE, "<": LT, ">=": GE, "<=": LT, ">": GE}
DECIMAL = re.compile(r"[+-]?[0-9]+")
LOG = re.compile(r"FoldRAM  DEMO  \|  row (\d+)  \|  stream (\d+)  \|  level (\d+)  \|  OK *")


class Field(NamedTuple):
    base: int
    bits: int
    offset: int


def _names(columns):
    if (not isinstance(columns, (tuple, list)) or not 1 <= len(columns) <= 256
            or any(not isinstance(s, str) or not s.strip() or "\x00" in s for s in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("Expected 1 to 256 distinct, nonempty column names")
    return tuple(columns)


@lru_cache(maxsize=2)
def _swaps(size):
    # The same 8x8 bit transpose converts rows to planes and planes to rows.
    return tuple((shift, int.from_bytes(mask.to_bytes(8, "little") * (size // 8), "little"))
                 for shift, mask in ((7, 0x00AA00AA00AA00AA), (14, 0x0000CCCC0000CCCC),
                                     (28, 0x00000000F0F0F0F0)))


def _transpose(data):
    x = int.from_bytes(data, "little")
    for shift, mask in _swaps(len(data)):
        t = (x ^ (x >> shift)) & mask
        x ^= t ^ (t << shift)
    return x.to_bytes(len(data), "little")


def _storage(bits):
    return "B" if bits <= 8 else "H" if bits <= 16 else "I" if bits <= 32 else "Q"


def _encode(values):
    base = min(values)
    bits = (max(values) - base).bit_length()
    yield FIELD.pack(base, bits)
    if not bits:
        return
    deltas = array(_storage(bits), (x - base for x in values))
    if sys.byteorder != "little":
        deltas.byteswap()
    data = deltas.tobytes()
    padded = (len(values) + 63) // 64 * 64
    for start in range(0, bits, 8):
        group = _transpose(data[start // 8::deltas.itemsize].ljust(padded, b"\0"))
        for i in range(min(bits - start, 8)):
            yield group[i::8]


def _blocks(rows, width, *, from_csv=False):
    if packer is not None:
        source = iter(rows)
        first = 1
        while True:
            n, data = packer.rows(source, width, first, from_csv)
            if not n:
                return
            yield n, (data,)
            if n < BLOCK_ROWS:
                return
            first += n
            del data
    if from_csv:
        rows = _integers(rows)
    # An input iterator may reuse a mutable list as its row buffer.
    source = (tuple(row) if isinstance(row, list) else row for row in rows)
    first = 1
    while batch := list(islice(source, BLOCK_ROWS)):
        for number, row in enumerate(batch, first):
            if (not isinstance(row, tuple) or len(row) != width
                    or any(type(v) is not int or not LOW <= v <= HIGH for v in row)):
                raise ValueError(f"Row {number} must contain {width} signed 64-bit integers")
        yield len(batch), (data for col in range(width) for data in _encode([row[col] for row in batch]))
        first += len(batch)
        del batch


def _write_table(target, columns, blocks):
    schema = json.dumps(columns, ensure_ascii=False, separators=(",", ":")).encode()
    if len(schema) > MAX_SCHEMA:
        raise ValueError("Column names exceed the schema limit")
    digest = hashlib.sha256()
    count = 0
    with _new(target) as out:
        def write(data):
            out.write(data)
            digest.update(data)

        write(PREFIX.pack(MAGIC, len(schema)))
        write(schema)
        for n, parts in blocks:
            for data in parts:
                write(data)
            count += n
            del data, parts
        write(TOTAL.pack(count))
        out.write(digest.digest())
        out.flush()
        os.fsync(out.fileno())


def build_rows(target, columns, rows):
    """Store integer rows once, with no source copy or precomputed aggregate table."""
    columns = _names(columns)
    _write_table(target, columns, _blocks(rows, len(columns)))


def build_int32(target, columns, data):
    """Store a contiguous buffer of little-endian, row-major signed int32 values."""
    columns = _names(columns)
    width = len(columns)
    row_size = 4 * width
    raw = memoryview(data).cast("B")
    if len(raw) % row_size:
        raise ValueError("Incomplete int32 row")
    if packer is None:
        return build_rows(target, columns, struct.iter_unpack(f"<{width}i", raw))

    def blocks():
        size = row_size * BLOCK_ROWS
        for pos in range(0, len(raw), size):
            view = raw[pos:pos+size]
            yield len(view) // row_size, (packer.int32(view, width),)

    _write_table(target, columns, blocks())


@contextmanager
def _text(path):
    if Path(path).suffix.lower() == ".frx":
        with Image(path, cache_bytes=0, low_memory=True) as image:
            with io.TextIOWrapper(io.BufferedReader(image, 256 * 1024),
                                  encoding="utf-8-sig", newline="") as f:
                yield f
    else:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
            yield f


def _integers(reader):
    for row in reader:
        values = [cell.strip() for cell in row]
        if any(not DECIMAL.fullmatch(v) for v in values):
            raise ValueError(f"Expected decimal integers at CSV line {reader.line_num}")
        yield tuple(map(int, values))


def _log_rows(f):
    for i, line in enumerate(f, 1):
        match = LOG.fullmatch(line.rstrip("\r\n"))
        if not match:
            raise ValueError(f"Unexpected demo log record at line {i}")
        yield tuple(map(int, match.groups()))


def build(source, target, *, demo_log=False):
    """Convert a UTF-8 integer CSV (optionally stored in an FRX) to a standalone FRQ."""
    with _text(source) as f:
        if demo_log:
            build_rows(target, ("row", "stream", "level"), _log_rows(f))
            return
        try:
            reader = csv.reader(f, strict=True)
            columns = _names(next(reader, []))
            _write_table(target, columns, _blocks(reader, len(columns), from_csv=True))
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV at line {reader.line_num}") from exc


def _filters(fields, conditions):
    """Reduce a predicate to an unsigned plane comparison or eliminate a block."""
    plan = []
    for index, op, value in conditions:
        base, bits, offset = fields[index]
        key = value - base
        if op in (EQ, NE):
            if not 0 <= key < (1 << bits):
                if op == EQ:
                    return None
                continue
        elif key <= 0 or key >= (1 << bits):
            if (key <= 0) == (op == LT):
                return None
            continue
        plan.append((offset, bits, op, key))
    return plan


def _compare(planes, key, op, full):
    if op in (EQ, NE):
        mask = full
        for bit, data in enumerate(planes):
            mask &= data if (key >> bit) & 1 else full ^ data
        return mask if op == EQ else mask ^ full
    # Append a more significant bit to the comparison of the low bits.
    less = 0
    for bit, data in enumerate(planes):
        if (key >> bit) & 1:
            less |= full ^ data
        else:
            less &= full ^ data
    return less if op == LT else full ^ less


def _aggregate(data, n, x, y, plan):
    """Return count, sum X, min X, max X, sum Y, sum XY in offset space."""
    stride = (n + 63) // 64 * 8
    full = (1 << n) - 1
    cache = {}

    def planes(offset, bits):
        if (offset, bits) not in cache:
            cache[offset, bits] = tuple(
                int.from_bytes(data[p:p+stride], "little") & full
                for p in range(offset, offset + bits * stride, stride))
        return cache[offset, bits]

    mask = full
    for offset, bits, op, key in plan:
        mask &= _compare(planes(offset, bits), key, op, full)
        if not mask:
            return (0,) * 6
    xs = planes(x.offset, x.bits)
    ys = planes(y.offset, y.bits) if y is not None else ()
    lo = hi = sx = sy = sxy = 0
    small = large = mask
    for i in reversed(range(len(xs))):
        a = xs[i]
        if zeros := small & (full ^ a):
            small = zeros
        else:
            lo |= 1 << i
        if ones := large & a:
            large = ones
            hi |= 1 << i
        active = mask & a
        sx += active.bit_count() << i
        if active and ys:
            sxy += sum((active & b).bit_count() << (i+j) for j, b in enumerate(ys))
    if ys:
        sy = sum((mask & b).bit_count() << j for j, b in enumerate(ys))
    return mask.bit_count(), sx, lo, hi, sy, sxy


def _expand(data, n, field):
    """Inverse bit transpose, used only for explicit row access and CSV export."""
    base, bits, offset = field
    if not bits:
        return [base] * n
    stride = (n + 63) // 64 * 8
    values = array(_storage(bits))
    raw = bytearray(stride * 8 * values.itemsize)
    for start in range(0, bits, 8):
        group = bytearray(stride * 8)
        for i in range(min(bits - start, 8)):
            pos = offset + (start + i) * stride
            group[i::8] = data[pos:pos+stride]
        raw[start // 8::values.itemsize] = _transpose(group)
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return [base + v for v in values[:n]]


class Table:
    """Immutable, read-only integer table. Opening verifies the compressed bytes."""

    def __init__(self, path):
        self._data = None
        with Path(path).open("rb") as f:
            if os.fstat(f.fileno()).st_size < PREFIX.size + TOTAL.size + 32:
                raise ValueError("Truncated FRQ")
            self._data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._read_index()
        except BaseException:
            self.close()
            raise

    def _read_index(self):
        data = self._data
        magic, length = PREFIX.unpack_from(data)
        end = len(data) - 32 - TOTAL.size
        pos = PREFIX.size + length
        if magic != MAGIC or length > MAX_SCHEMA or pos > end:
            raise ValueError("Invalid FRQ header")
        with memoryview(data)[:-32] as body:
            if hashlib.sha256(body).digest() != data[-32:]:
                raise ValueError("FRQ checksum mismatch")
        try:
            self.columns = _names(json.loads(data[PREFIX.size:pos].decode()))
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid FRQ column names") from exc
        self.row_count, = TOTAL.unpack_from(data, end)
        self._blocks = []
        for first in range(0, self.row_count, BLOCK_ROWS):
            n = min(BLOCK_ROWS, self.row_count - first)
            stride = (n + 63) // 64 * 8
            fields = []
            for _ in self.columns:
                if pos + FIELD.size > end:
                    raise ValueError("Truncated FRQ field")
                base, bits = FIELD.unpack_from(data, pos)
                pos += FIELD.size
                if bits > 64 or pos + bits * stride > end:
                    raise ValueError("Invalid FRQ plane size")
                fields.append(Field(base, bits, pos))
                pos += bits * stride
            self._blocks.append((n, fields))
        if pos != end:
            raise ValueError("Unexpected FRQ trailing data")

    def _column(self, name):
        if name not in self.columns:
            raise ValueError(f"Unknown column: {name!r}")
        return self.columns.index(name)

    def query(self, column, *, where=(), multiply=None):
        """Aggregate column under AND filters. Optional dot = sum(column * multiply)."""
        if self._data is None:
            raise ValueError("Closed FRQ")
        xi = self._column(column)
        yi = self._column(multiply) if multiply is not None else None
        conditions = []
        for name, op, value in where:
            if op not in OPS or type(value) is not int:
                raise ValueError("Expected ==, !=, <, <=, > or >= and an integer")
            conditions.append((self._column(name), OPS[op], value + (op in ("<=", ">"))))
        count = total = dot = 0
        minimum = maximum = None
        for n, fields in self._blocks:
            plan = _filters(fields, conditions)
            if plan is None:
                continue
            x = fields[xi]
            y = fields[yi] if yi is not None else None
            result = None
            if native is not None and len(plan) <= 64 and x.bits + (y.bits if y else 0) <= 48:
                result = native.aggregate(self._data, n, x.offset, x.bits,
                                          y.offset if y else 0, y.bits if y else 0, plan)
            if result is None:
                result = _aggregate(self._data, n, x, y, plan)
            hits, sx, lo, hi, sy, sxy = result
            if hits:
                count += hits
                subtotal = x.base * hits + sx
                total += subtotal
                if y is not None:
                    dot += y.base * subtotal + x.base * sy + sxy
                if minimum is None or x.base + lo < minimum:
                    minimum = x.base + lo
                if maximum is None or x.base + hi > maximum:
                    maximum = x.base + hi
        result = dict(count=count, sum=total, min=minimum, max=maximum)
        if yi is not None:
            result["dot"] = dot
        return result

    def rows(self):
        """Reconstruct integer tuples in original order, one block at a time."""
        if self._data is None:
            raise ValueError("Closed FRQ")
        for n, fields in self._blocks:
            yield from zip(*(_expand(self._data, n, col) for col in fields))

    def export(self, target):
        with _new(target) as out, io.TextIOWrapper(out, encoding="utf-8", newline="") as text:
            w = csv.writer(text)
            w.writerow(self.columns)
            w.writerows(self.rows())

    def close(self):
        if self._data is not None:
            self._data.close()
            self._data = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "query", "info", "export"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        if name in ("build", "export"):
            cmd.add_argument("target", type=Path)
        if name == "build":
            cmd.add_argument("--demo-log", action="store_true", help="Import the bundled example.frx log")
        if name == "query":
            cmd.add_argument("column")
            cmd.add_argument("--where", action="append", nargs=3, metavar=("COLUMN", "OP", "VALUE"), default=[])
            cmd.add_argument("--multiply", help="Also compute sum(column * MULTIPLY)")
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.source, args.target, demo_log=args.demo_log)
            return
        with Table(args.source) as table:
            if args.action == "export":
                table.export(args.target)
                return
            if args.action == "info":
                result = dict(columns=table.columns, rows=table.row_count,
                              bytes=args.source.stat().st_size, native=bool(native))
            else:
                where = [(col, op, int(v)) for col, op, v in args.where]
                result = table.query(args.column, where=where, multiply=args.multiply)
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
