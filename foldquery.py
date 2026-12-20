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
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from itertools import chain, islice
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
DEFAULT_CACHE = 16 << 20         # decoded bit planes kept between queries
GROUP_LIMIT = 4096               # distinct keys one grouped query may return
LOW, HIGH = -(1 << 63), (1 << 63) - 1
EQ, NE, LT, GE = range(4)
OPS = {"==": EQ, "!=": NE, "<": LT, ">=": GE, "<=": LT, ">": GE}
DECIMAL = re.compile(r"[+-]?[0-9]+")
BREAK = re.compile(r"\r\n|\r|\n")
LOG = re.compile(r"FoldRAM  DEMO  \|  row (\d+)  \|  stream (\d+)  \|  level (\d+)  \|  OK *")


class Field(NamedTuple):
    base: int
    bits: int
    offset: int


class TooManyGroups(ValueError):
    """A grouped query met more distinct keys than its limit allows."""

    def __init__(self, limit):
        super().__init__(f"More than {limit} groups. Filter the rows or raise the limit")
        self.limit = limit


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


def _encode(values, base, top):
    """Planes of one column block whose least and greatest values are known."""
    bits = (top - base).bit_length()
    yield FIELD.pack(base, bits)
    if not bits:
        return
    deltas = array(_storage(bits), [x - base for x in values] if base else values)
    if sys.byteorder != "little":
        deltas.byteswap()
    data = deltas.tobytes()
    padded = (len(values) + 63) // 64 * 64
    for start in range(0, bits, 8):
        group = _transpose(data[start // 8::deltas.itemsize].ljust(padded, b"\0"))
        for i in range(min(bits - start, 8)):
            yield group[i::8]


def _ranged(flat, width):
    """Split a row-major list of integers into columns with their least and greatest value."""
    columns = [flat[col::width] for col in range(width)]
    spans = [(min(values), max(values)) for values in columns]
    if all(LOW <= low and high <= HIGH for low, high in spans):
        return [(values, low, high) for values, (low, high) in zip(columns, spans)]


def _columns(batch, width, first):
    """Check one block of integer rows and return it column by column."""
    if set(map(type, batch)) == {tuple} and set(map(len, batch)) == {width}:
        # One pass per test over the whole block instead of a loop per value.
        flat = list(chain.from_iterable(batch))
        if set(map(type, flat)) == {int} and (columns := _ranged(flat, width)):
            return columns
    for number, row in enumerate(batch, first):
        if (not isinstance(row, tuple) or len(row) != width
                or any(type(v) is not int or not LOW <= v <= HIGH for v in row)):
            raise ValueError(f"Row {number} must contain {width} signed 64-bit integers")
    return _ranged([v for row in batch for v in row], width)


def _csv_columns(batch, width, first, line):
    """Convert one block of CSV records. `line` is the reader's count before the block."""
    if set(map(len, batch)) == {width}:
        flat = list(chain.from_iterable(batch))
        text = "".join(flat)
        # int() also takes digit separators and non-ASCII digits. Without those,
        # what it accepts is exactly optional space, a sign and ASCII digits.
        if text.isascii() and "_" not in text:
            try:
                columns = _ranged(list(map(int, flat)), width)
            except ValueError:
                columns = None
            if columns:
                return columns
    # Uncommon input or an error. Repeat the block one record at a time so the
    # first bad record is reported with the line number csv.reader had there.
    return _columns(_csv_rows(batch, line), width, first)


def _csv_rows(batch, line):
    """Convert CSV records one by one and name the line of the first bad cell.

    `line` is the reader's count before the first record. A quoted cell may
    span lines, so each record adds one plus the line breaks inside its cells.
    """
    rows = []
    for row in batch:
        line += 1 + sum(len(BREAK.findall(cell)) for cell in row)
        values = [cell.strip() for cell in row]
        if any(not DECIMAL.fullmatch(v) for v in values):
            raise ValueError(f"Expected decimal integers at CSV line {line}")
        rows.append(tuple(map(int, values)))
    return rows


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
    # csv.reader makes a new list per record. Any other iterator may reuse a
    # mutable list as its row buffer, so those rows are copied as they arrive.
    source = rows if from_csv else (tuple(row) if isinstance(row, list) else row for row in rows)
    first = 1
    while True:
        line = rows.line_num if from_csv else 0
        batch = []
        try:
            batch.extend(islice(source, BLOCK_ROWS))
        except Exception:
            # The source failed part-way through the block. The records before
            # that point are in the list. A bad cell among them comes first in
            # the file, so it is reported instead, as when reading row by row.
            if from_csv:
                _csv_rows(batch, line)
            raise
        if not batch:
            return
        columns = _csv_columns(batch, width, first, line) if from_csv else _columns(batch, width, first)
        yield len(batch), (data for column in columns for data in _encode(*column))
        first += len(batch)
        del batch, columns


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


def _select(planes, n, plan):
    """Rows of one block that pass every filter, as one bit per row."""
    mask = full = (1 << n) - 1
    for offset, bits, op, key in plan:
        mask &= _compare(planes(offset, bits), key, op, full)
        if not mask:
            break
    return mask


def _reduce(mask, xs, ys):
    """Return count, sum X, min X, max X, sum Y, sum XY in offset space."""
    if not mask:
        return (0,) * 6
    lo = hi = sx = sy = sxy = 0
    small = large = mask
    for i in reversed(range(len(xs))):
        a = xs[i]
        ones = small & a
        if ones != small:
            small ^= ones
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


def _split(mask, planes, limit):
    """Partition the selected rows by the value of a column, one mask per value."""
    parts = [(mask, 0)]
    for bit in reversed(range(len(planes))):
        plane = planes[bit]
        divided = []
        for rows, value in parts:
            ones = rows & plane
            if ones != rows:
                divided.append((rows ^ ones, value))
            if ones:
                divided.append((ones, value | 1 << bit))
        if len(divided) > limit:
            raise TooManyGroups(limit)
        parts = divided
    return parts


class _Total:
    """Combine per-block results. Signed bases and wide sums use Python integers."""
    __slots__ = ("count", "sum", "dot", "min", "max")

    def __init__(self):
        self.count = self.sum = self.dot = 0
        self.min = self.max = None

    def add(self, result, x, y):
        hits, sx, lo, hi, sy, sxy = result
        if not hits:
            return
        self.count += hits
        subtotal = x.base * hits + sx
        self.sum += subtotal
        if y is not None:
            self.dot += y.base * subtotal + x.base * sy + sxy
        if self.min is None or x.base + lo < self.min:
            self.min = x.base + lo
        if self.max is None or x.base + hi > self.max:
            self.max = x.base + hi

    def result(self, with_dot):
        result = dict(count=self.count, sum=self.sum, min=self.min, max=self.max)
        if with_dot:
            result["dot"] = self.dot
        return result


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
    """Immutable, read-only integer table. Opening verifies the compressed bytes.

    Queries that fall back to Python turn bit planes into integers. cache_bytes
    bounds how many of those stay in RAM for the next query, counted as file bytes.
    """

    def __init__(self, path, cache_bytes=DEFAULT_CACHE):
        self._data = None
        if not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("Invalid cache budget")
        self._budget = cache_bytes
        self._decoded = OrderedDict()
        self._held = self._hits = self._loads = 0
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

    def _planes(self, n):
        """Return a loader of one block's planes as integers, by offset and width."""
        data, decoded = self._data, self._decoded
        stride = (n + 63) // 64 * 8
        full = (1 << n) - 1

        def planes(offset, bits):
            # A column block is identified by where its planes start in the file.
            found = decoded.get(offset)
            if found is not None:
                decoded.move_to_end(offset)
                self._hits += 1
                return found[0]
            found = tuple(int.from_bytes(data[p:p+stride], "little") & full
                          for p in range(offset, offset + bits * stride, stride))
            self._loads += 1
            size = bits * stride
            if size <= self._budget:
                decoded[offset] = found, size
                self._held += size
                while self._held > self._budget:
                    self._held -= decoded.popitem(last=False)[1][1]
            return found

        return planes

    def _conditions(self, where):
        conditions = []
        for name, op, value in where:
            if op not in OPS or type(value) is not int:
                raise ValueError("Expected ==, !=, <, <=, > or >= and an integer")
            conditions.append((self._column(name), OPS[op], value + (op in ("<=", ">"))))
        return conditions

    def stats(self):
        if self._data is None:
            raise ValueError("Closed FRQ")
        return dict(columns=self.columns, rows=self.row_count, blocks=len(self._blocks),
                    bytes=len(self._data), native=bool(native), cache_bytes=self._budget,
                    plane_bytes=self._held, plane_hits=self._hits, plane_loads=self._loads)

    def query(self, column, *, where=(), multiply=None):
        """Aggregate column under AND filters. Optional dot = sum(column * multiply)."""
        if self._data is None:
            raise ValueError("Closed FRQ")
        xi = self._column(column)
        yi = self._column(multiply) if multiply is not None else None
        conditions = self._conditions(where)
        total = _Total()
        for n, fields in self._blocks:
            plan = _filters(fields, conditions)
            if plan is None:
                continue
            x = fields[xi]
            y = fields[yi] if yi is not None else None
            if native is not None and len(plan) <= 64 and x.bits + (y.bits if y else 0) <= 48:
                result = native.aggregate(self._data, n, x.offset, x.bits,
                                          y.offset if y else 0, y.bits if y else 0, plan)
            else:
                planes = self._planes(n)
                mask = _select(planes, n, plan)
                if not mask:
                    continue
                result = _reduce(mask, planes(x.offset, x.bits),
                                 planes(y.offset, y.bits) if y is not None else ())
            total.add(result, x, y)
        return total.result(yi is not None)

    def group(self, by, column, *, where=(), multiply=None, limit=GROUP_LIMIT):
        """Aggregate column once per distinct value of `by`, lowest key first.

        Rows are split on the bit planes of `by` and never rebuilt. The result
        maps each key to the same statistics as query(). A column with more than
        `limit` distinct values among the selected rows raises ValueError.
        """
        if self._data is None:
            raise ValueError("Closed FRQ")
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive group limit")
        gi, xi = self._column(by), self._column(column)
        yi = self._column(multiply) if multiply is not None else None
        conditions = self._conditions(where)
        totals = {}
        for n, fields in self._blocks:
            plan = _filters(fields, conditions)
            if plan is None:
                continue
            g, x = fields[gi], fields[xi]
            y = fields[yi] if yi is not None else None
            planes = self._planes(n)
            selected = _select(planes, n, plan)
            if not selected:
                continue
            parts = _split(selected, planes(g.offset, g.bits), limit)
            # The C kernel takes filters, not a row mask. One more equality
            # filter per key is still much cheaper than reducing in Python.
            fast = native is not None and len(plan) < 64 and x.bits + (y.bits if y else 0) <= 48
            xs = ys = ()
            if not fast:
                xs = planes(x.offset, x.bits)
                ys = planes(y.offset, y.bits) if y is not None else ()
            for mask, value in parts:
                if fast:
                    result = native.aggregate(self._data, n, x.offset, x.bits,
                                              y.offset if y else 0, y.bits if y else 0,
                                              plan + [(g.offset, g.bits, EQ, value)])
                else:
                    result = _reduce(mask, xs, ys)
                key = g.base + value
                if key not in totals:
                    if len(totals) >= limit:
                        raise TooManyGroups(limit)
                    totals[key] = _Total()
                totals[key].add(result, x, y)
        return {key: totals[key].result(yi is not None) for key in sorted(totals)}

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
            self._decoded.clear()
            self._held = 0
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
            cmd.add_argument("--group-by", metavar="COLUMN",
                             help="Print one result per distinct value of COLUMN")
            cmd.add_argument("--group-limit", type=int, default=GROUP_LIMIT, metavar="N",
                             help="Refuse to return more than N groups")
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
                if args.group_by is None:
                    result = table.query(args.column, where=where, multiply=args.multiply)
                else:
                    groups = table.group(args.group_by, args.column, where=where,
                                         multiply=args.multiply, limit=args.group_limit)
                    # A column may itself be called count or sum, so the value has a fixed name.
                    result = dict(by=args.group_by,
                                  groups=[dict(key=key, **stats) for key, stats in groups.items()])
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
