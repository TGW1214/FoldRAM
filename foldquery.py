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
from bisect import bisect_left
from collections import OrderedDict
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
from itertools import chain, compress, islice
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
EQ, NE, LT, GE, IN, OUT = range(6)   # IN and OUT take a list of values and run in Python only
OPS = {"==": EQ, "!=": NE, "<": LT, ">=": GE, "<=": LT, ">": GE}
PICK = bytes.maketrans(b"01", b"\0\1")
SHOW = bytes.maketrans(b"\0\1", b"01")
MANY = 1024                      # listed values beyond which a column is rebuilt to test them
WORK = 64 << 20                  # bit planes one quantile() call may hold while it runs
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
        if op in (IN, OUT):
            # The listed values are sorted, so those a row of this block can have are
            # found by bisection. A long list or a range is never walked per block.
            values, members = value
            first, last = bisect_left(values, base), bisect_left(values, base + (1 << bits))
            none, every = first == last, last - first == 1 << bits
            if none if op == IN else every:
                return None     # No row of the block can pass.
            if every if op == IN else none:
                continue        # Every row passes.
            if last - first == 1:
                plan.append((offset, bits, EQ if op == IN else NE, values[first] - base))
            elif last - first <= MANY:
                plan.append((offset, bits, op, [v - base for v in values[first:last]]))
            else:
                plan.append((offset, bits, op, (base, members)))
            continue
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


def _plain(plan):
    """True when the C kernel can run every step. It has no test for a list of values."""
    return all(step[2] < IN for step in plan)


def _members(planes, keys, full):
    """Rows whose value is one of the sorted keys. Bits that keys share are tested once."""
    def walk(rows, bit, low, high):
        # keys[low:high] agree above `bit`, and so do the rows.
        while bit >= 0 and rows:
            middle = bisect_left(keys, (keys[low] >> bit | 1) << bit, low, high)
            ones = rows & planes[bit]
            bit -= 1
            if middle == high:
                rows ^= ones
            elif middle == low:
                rows = ones
            else:
                return walk(rows ^ ones, bit, low, middle) | walk(ones, bit, middle, high)
        return rows

    return walk(full, len(planes) - 1, 0, len(keys))


def _compare(planes, key, op, full):
    if op in (IN, OUT):
        mask = _members(planes, key, full)
        return mask if op == IN else mask ^ full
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


def _listed(values, members):
    """Rows whose value is one of many: one lookup per row of the rebuilt column."""
    chosen = bytes(map(members.__contains__, values))
    return int(chosen[::-1].translate(SHOW), 2)


def _select(planes, n, plan):
    """Rows of one block that pass every filter, as one bit per row."""
    mask = full = (1 << n) - 1
    for offset, bits, op, key in plan:
        if op >= IN and type(key) is tuple:
            # Walking the planes costs time per listed value, rebuilding the column does not.
            found = _listed(planes.values(offset, bits, key[0]), key[1])
            mask &= found if op == IN else found ^ full
        else:
            mask &= _compare(planes(offset, bits), key, op, full)
        if not mask:
            break
    return mask


def _below(mask, planes, key):
    """Count the selected rows whose offset value is less than key, for 0 <= key < 2**bits."""
    count = 0
    for bit in reversed(range(len(planes))):
        ones = mask & planes[bit]       # mask holds the rows that equal key above this bit
        if (key >> bit) & 1:
            count += (mask ^ ones).bit_count()
            mask = ones
        else:
            mask ^= ones
        if not mask:
            break
    return count


def _share(value):
    """A position from 0 to 1 as an exact fraction. 0.1 means one tenth, not its float."""
    try:
        share = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        share = None
    if share is None or not 0 <= share <= 1:
        raise ValueError("Expected a share from 0 to 1")
    return share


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


def _deltas(data, n, field):
    """Inverse bit transpose of one column block: every value minus the base, padded to 64 rows."""
    _, bits, offset = field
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
    return values


def _expand(data, n, field, chosen=None):
    """One column block as integers, used only for explicit row access and CSV export.

    `chosen` has one byte per row, nonzero for the rows to return.
    """
    base, bits, _ = field
    if not bits:
        return [base] * (n if chosen is None else n - chosen.count(0))
    values = _deltas(data, n, field)
    return [base + v for v in (values[:n] if chosen is None else compress(values, chosen))]


def _texts(data, n, field, chosen=None):
    """One column block as decimal text for CSV.

    A column with few possible values per block looks each one up in a table of
    its texts, which is quicker than converting every row.
    """
    base, bits, _ = field
    if not bits or 4 << bits > n:
        return map(str, _expand(data, n, field, chosen))
    table = [str(value) for value in range(base, base + (1 << bits))]
    values = _deltas(data, n, field)
    return map(table.__getitem__, values[:n] if chosen is None else compress(values, chosen))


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

        # One column of the block as its values, for the tests that need rows.
        planes.values = lambda offset, bits, base: _expand(data, n, Field(base, bits, offset))
        return planes

    def _conditions(self, where):
        conditions = []
        for name, op, value in where:
            if op in ("in", "not in"):
                if isinstance(value, range):
                    # Kept as it is. A range answers "is it listed" without holding its values.
                    values = members = value if value.step > 0 else value[::-1]
                elif (isinstance(value, (list, tuple, set, frozenset))
                        and all(type(v) is int for v in value)):
                    members = frozenset(value)
                    values = sorted(members)
                else:
                    raise ValueError("Expected a list of integers after in or not in")
                conditions.append((self._column(name), IN if op == "in" else OUT, (values, members)))
            elif op not in OPS or type(value) is not int:
                raise ValueError("Expected ==, !=, <, <=, > or >= and an integer, "
                                 "or in or not in and a list of integers")
            else:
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
            if (native is not None and len(plan) <= 64 and x.bits + (y.bits if y else 0) <= 48
                    and _plain(plan)):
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
            fast = (native is not None and len(plan) < 64 and x.bits + (y.bits if y else 0) <= 48
                    and _plain(plan))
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

    def quantile(self, column, q, *, where=()):
        """Value at a position among the selected rows in sorted order, without rebuilding them.

        q runs from 0 to 1. The answer is the smallest value with at least that share
        of the selected rows at or below it, so 0.5 gives the lower median, 0 the
        minimum and 1 the maximum. A list of shares returns a list. With no selected
        row the answer is None.

        Every step counts rows in every block. So that the planes are not decoded
        again for each step, up to 64 MiB of them stay decoded during the call.
        A larger column is decoded step by step and takes several times longer.
        """
        if self._data is None:
            raise ValueError("Closed FRQ")
        single = not isinstance(q, (list, tuple))
        shares = [_share(value) for value in ((q,) if single else q)]
        xi = self._column(column)
        conditions = self._conditions(where)
        blocks, held = [], 0
        for n, fields in self._blocks:
            plan = _filters(fields, conditions)
            if plan is None:
                continue
            planes = self._planes(n)
            mask = _select(planes, n, plan)
            if mask:
                x = fields[xi]
                size = x.bits * ((n + 63) // 64 * 8)
                ready = None
                if held + size <= WORK:
                    ready, held = planes(x.offset, x.bits), held + size
                blocks.append((mask, mask.bit_count(), x, planes, ready))
        total = sum(block[1] for block in blocks)
        answers = []
        for share in shares:
            if not total:
                answers.append(None)
                continue
            rank = max(-(-share.numerator * total // share.denominator), 1) - 1
            # Halve the range of values. `low` always has at most `rank` selected
            # rows below it and `high` has more, so they close in on the answer.
            low = min(block[2].base for block in blocks)
            high = max(block[2].base + (1 << block[2].bits) for block in blocks)
            while high - low > 1:
                middle = (low + high) // 2
                below = 0
                for mask, hits, x, planes, ready in blocks:
                    key = middle - x.base
                    if key >= 1 << x.bits:
                        below += hits
                    elif key > 0:
                        below += _below(mask, planes(x.offset, x.bits) if ready is None else ready, key)
                    if below > rank:
                        break
                if below > rank:
                    high = middle
                else:
                    low = middle
            answers.append(low)
        return answers[0] if single else answers

    def rows(self, where=(), limit=None):
        """Reconstruct integer tuples in original order, one block at a time.

        With filters only the rows that pass are returned, and a block without
        such a row is not decoded. With a limit only that many rows are rebuilt.
        A bad filter is refused here, not at the first row.
        """
        if self._data is None:
            raise ValueError("Closed FRQ")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Expected a nonnegative limit")
        return self._rows(self._conditions(where), limit)

    def _chosen(self, conditions):
        """Yield (rows, fields, selector) for every block that has a row passing the filters."""
        for n, fields in self._blocks:
            if self._data is None:
                raise ValueError("Closed FRQ")
            chosen = None
            if conditions:
                plan = _filters(fields, conditions)
                if plan is None:
                    continue
                mask = _select(self._planes(n), n, plan)
                if not mask:
                    continue
                if mask != (1 << n) - 1:
                    chosen = f"{mask:0{n}b}"[::-1].encode().translate(PICK)
            yield n, fields, chosen

    def _rows(self, conditions, limit=None):
        for n, fields, chosen in self._chosen(conditions):
            if limit is not None:
                count = n if chosen is None else n - chosen.count(0)
                if count > limit:
                    # Keep the selector up to the last wanted row, so the rest is never rebuilt.
                    end = limit
                    if chosen is not None:
                        end = 0
                        for _ in range(limit):
                            end = chosen.index(1, end) + 1
                    chosen = (b"\1" * end if chosen is None else chosen[:end]) + bytes(n - end)
                    count = limit
                limit -= count
                if not count:
                    return
            yield from zip(*(_expand(self._data, n, col, chosen) for col in fields))

    def export(self, target, where=()):
        """Write the table, or the rows that pass the filters, as CSV with a header."""
        if self._data is None:
            raise ValueError("Closed FRQ")
        conditions = self._conditions(where)    # Read once, and refused before the file exists.
        with _new(target) as out, io.TextIOWrapper(out, encoding="utf-8", newline="") as text:
            csv.writer(text).writerow(self.columns)
            # Integers need no quoting, so the lines are joined directly. The bytes
            # are those csv.writer would produce.
            for n, fields, chosen in self._chosen(conditions):
                columns = [_texts(self._data, n, col, chosen) for col in fields]
                text.write("\r\n".join(map(",".join, zip(*columns))))
                text.write("\r\n")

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
        if name in ("query", "export"):
            cmd.add_argument("--where", action="append", nargs=3, metavar=("COLUMN", "OP", "VALUE"), default=[],
                             help='Keep the rows that pass. OP is ==, !=, <, <=, > or >=, '
                                  'or in or "not in" with a VALUE such as 3,5,8')
        if name == "query":
            cmd.add_argument("column")
            cmd.add_argument("--multiply", help="Also compute sum(column * MULTIPLY)")
            cmd.add_argument("--quantile", action="append", default=[], metavar="SHARE",
                             help="Also print the value at this position among the selected rows "
                                  "in sorted order, from 0 to 1. 0.5 is the lower median")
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
            if args.action == "info":
                result = dict(columns=table.columns, rows=table.row_count,
                              bytes=args.source.stat().st_size, native=bool(native))
            else:
                where = [(col, op, [int(v) for v in value.split(",")] if op in ("in", "not in") else int(value))
                         for col, op, value in args.where]
                if args.action == "export":
                    table.export(args.target, where)
                    return
                for share in args.quantile:
                    _share(share)   # Refused even when no group is left to rank.

                def ranked(result, where):
                    if args.quantile:
                        values = table.quantile(args.column, args.quantile, where=where)
                        result["quantiles"] = dict(zip(args.quantile, values))
                    return result

                if args.group_by is None:
                    result = ranked(table.query(args.column, where=where, multiply=args.multiply), where)
                else:
                    groups = table.group(args.group_by, args.column, where=where,
                                         multiply=args.multiply, limit=args.group_limit)
                    # A column may itself be called count or sum, so the value has a fixed name.
                    result = dict(by=args.group_by, groups=[
                        ranked(dict(key=key, **stats), where + [(args.group_by, "==", key)])
                        for key, stats in groups.items()])
            print(json.dumps(result, ensure_ascii=False))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
