"""Cross-check direct FRQ queries against an independent row-by-row oracle."""

import csv
import json
import operator
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import foldfast
import foldquery
from foldquery import BLOCK_ROWS, Table, build, build_rows


LOW, HIGH = -(1 << 63), (1 << 63) - 1
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
       "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def reference(columns, rows, column, where, multiply):
    tests = [(columns.index(k), OPS[op], v) for k, op, v in where]
    selected = [row for row in rows if all(op(row[i], v) for i, op, v in tests)]
    i = columns.index(column)
    values = [row[i] for row in selected]
    result = dict(count=len(values), sum=sum(values), min=min(values, default=None),
                  max=max(values, default=None))
    if multiply is not None:
        j = columns.index(multiply)
        result["dot"] = sum(row[i] * row[j] for row in selected)
    return result


def reference_groups(columns, rows, by, column, where, multiply):
    tests = [(columns.index(k), OPS[op], v) for k, op, v in where]
    g = columns.index(by)
    groups = {}
    for row in rows:
        if all(op(row[i], v) for i, op, v in tests):
            groups.setdefault(row[g], []).append(row)
    return {key: reference(columns, groups[key], column, (), multiply) for key in sorted(groups)}


class QueryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        self.csv = directory / "測定.csv"
        self.frx = directory / "測定.csv.frx"
        self.frq = directory / "測定.frq"
        self.out = directory / "出力.csv"

    def check(self, table, rows, column, where=(), multiply=None):
        expected = reference(table.columns, rows, column, where, multiply)
        self.assertEqual(table.query(column, where=where, multiply=multiply), expected)

    def check_groups(self, table, rows, by, column, where=(), multiply=None, **options):
        expected = reference_groups(table.columns, rows, by, column, where, multiply)
        actual = table.group(by, column, where=where, multiply=multiply, **options)
        self.assertEqual(actual, expected)
        self.assertEqual(list(actual), sorted(actual))

    def test_groups_match_row_oracle_in_both_engines(self):
        rng = random.Random(1219)
        cols = ("id", "store", "units", "price", "shift", "wide")
        rows = [(i, rng.randrange(-3, 9), rng.randrange(5), rng.randrange(-341, 700), -6,
                 rng.choice((LOW, -1, 0, HIGH))) for i in range(BLOCK_ROWS + 1027)]
        build_rows(self.frq, cols, iter(rows))
        cases = [("store", "price", [], None), ("store", "price", [("units", ">=", 2)], "units"),
                 ("units", "id", [("store", "!=", 0), ("price", "<", 0)], "price"),
                 ("shift", "price", [("id", ">=", BLOCK_ROWS - 3)], "shift"),
                 ("wide", "price", [("id", "<", 5000)], "wide"),
                 ("store", "wide", [("wide", "<=", 0)], "units"),
                 ("units", "price", [("store", ">", 100)], None),
                 ("store", "store", [("store", "==", 7), ("units", "==", 4)], "store")]
        expected = [reference_groups(cols, rows, *case) for case in cases]
        total = reference(cols, rows, "price", [("store", ">=", 1)], "units")
        for engine in (foldquery.native, None):
            for budget in (foldquery.DEFAULT_CACHE, 20000, 0):
                with patch.object(foldquery, "native", engine), Table(self.frq, budget) as t:
                    for (by, column, where, factor), groups in zip(cases, expected):
                        with self.subTest(native=bool(engine), cache=budget, by=by, column=column):
                            actual = t.group(by, column, where=where, multiply=factor)
                            self.assertEqual(actual, groups)
                            self.assertEqual(list(actual), sorted(actual))
                    self.assertEqual(t.query("price", where=[("store", ">=", 1)], multiply="units"), total)
                    self.assertLessEqual(t.stats()["plane_bytes"], budget)

    def test_group_limit_and_arguments(self):
        rows = [(i, i % 3) for i in range(1027)]
        build_rows(self.frq, ("id", "kind"), rows)
        with Table(self.frq) as t:
            self.check_groups(t, rows, "id", "kind", limit=1027)
            self.check_groups(t, rows, "id", "kind", [("id", "<", 100)], limit=100)
            self.check_groups(t, rows, "kind", "id", limit=3)
            for limit in (1, 2, 1026):
                with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "groups"):
                    t.group("id", "kind", limit=limit)
            with self.assertRaisesRegex(ValueError, "groups"):
                t.group("kind", "id", limit=2)
            for limit in (0, -1, 2.5, None):
                with self.assertRaises(ValueError):
                    t.group("kind", "id", limit=limit)
            for by, column, options in (("missing", "id", {}), ("kind", "missing", {}),
                                        ("kind", "id", dict(multiply="missing")),
                                        ("kind", "id", dict(where=[("id", "like", 1)]))):
                with self.assertRaises(ValueError):
                    t.group(by, column, **options)
        with self.assertRaises(ValueError):
            t.group("kind", "id")

    def test_group_cli(self):
        # Columns named like the statistics must not hide the value of the group.
        columns = ("count", "value", "dot")
        rows = [(i % 4 - 1, i, i % 7) for i in range(300)]
        build_rows(self.frq, columns, rows)
        cmd = [sys.executable, "-B", foldquery.__file__, "query", self.frq, "value",
               "--group-by", "count", "--multiply", "dot", "--where", "value", ">=", "10"]
        expected = reference_groups(columns, rows, "count", "value", [("value", ">=", 10)], "dot")
        actual = json.loads(subprocess.check_output(cmd))
        self.assertEqual(actual, dict(by="count", groups=[dict(key=key, **stats)
                                                          for key, stats in expected.items()]))
        self.assertEqual([group["key"] for group in actual["groups"]], [-1, 0, 1, 2])
        failed = subprocess.run([*cmd, "--group-limit", "2"], capture_output=True)
        self.assertNotEqual(failed.returncode, 0)

    def test_decoded_planes_are_reused_within_the_budget(self):
        rows = [(i % 97, i % 5 - 2, i) for i in range(BLOCK_ROWS + 77)]
        build_rows(self.frq, ("a", "b", "c"), rows)
        with patch.object(foldquery, "native", None):
            with Table(self.frq) as t:
                self.check(t, rows, "c", [("a", "<", 50)], "b")
                first = t.stats()
                self.assertEqual(first["plane_hits"], 0)
                self.assertGreater(first["plane_bytes"], 0)
                self.check(t, rows, "c", [("a", "<", 60)], "b")
                second = t.stats()
                self.assertEqual(second["plane_loads"], first["plane_loads"])
                self.assertGreater(second["plane_hits"], 0)
            with Table(self.frq, cache_bytes=0) as t:
                self.check(t, rows, "c", [("a", "<", 50)], "b")
                self.assertEqual((t.stats()["plane_bytes"], t.stats()["plane_hits"]), (0, 0))
        for budget in (-1, 1.5, None):
            with self.assertRaises(ValueError):
                Table(self.frq, cache_bytes=budget)
        with self.assertRaises(ValueError):
            t.stats()

    def test_bad_cell_before_a_record_that_breaks_the_reader_is_reported_first(self):
        # Reading a block at a time meets the broken record before any cell is
        # checked. The earlier cell is still the first problem in the file.
        broken = ('"1"2,3\n', '"never closed,3\n')
        for packer in (None, foldquery.packer):
            for tail in broken:
                with self.subTest(native=bool(packer), tail=tail), patch.object(foldquery, "packer", packer):
                    self.csv.write_text("a,b\n1,2\nx,1\n5,6\n" + tail, encoding="utf-8", newline="")
                    with self.assertRaisesRegex(ValueError, "^Expected decimal integers at CSV line 3$"):
                        build(self.csv, self.frq)
                    self.assertFalse(self.frq.exists())
                    self.csv.write_text("a,b\n1,2\n3,4\n5,6\n" + tail, encoding="utf-8", newline="")
                    with self.assertRaisesRegex(ValueError, "^Invalid CSV at line 5$"):
                        build(self.csv, self.frq)
                    self.assertFalse(self.frq.exists())
        # The same when the reader stops for another reason far into the block.
        text = b"a,b\n1,2\nx,1\n" + b"5,6\n" * 6000 + b"\xff,1\n"
        with patch.object(foldquery, "packer", None):
            self.csv.write_bytes(text)
            with self.assertRaisesRegex(ValueError, "^Expected decimal integers at CSV line 3$"):
                build(self.csv, self.frq)
            self.csv.write_bytes(text.replace(b"x,1", b"7,1"))
            with self.assertRaises(UnicodeDecodeError):
                build(self.csv, self.frq)
            self.assertFalse(self.frq.exists())

    def test_csv_error_reports_the_line_of_the_first_bad_record(self):
        # Quoted fields may span physical lines, in any newline convention.
        good = ['1,2\n', '"\n3\n",4\r\n', '" 5\r\n\r\n",6\n', '7,"\r8"\n', '9,10\n']
        for bad, message in (("x,1\n", "decimal"), ('"1\n_0",2\n', "decimal"), ("1\n", "Row"),
                             (f"{HIGH + 1},0\n", "Row"), ("1,2,3\n", "Row")):
            for position in range(len(good) + 1):
                body = "".join(good[:position]) + bad + "".join(good[position:])
                self.csv.write_text("a,b\n" + body, encoding="utf-8", newline="")
                with self.csv.open(encoding="utf-8", newline="") as f:
                    reader = csv.reader(f, strict=True)
                    for number, row in enumerate(reader):
                        if number == position + 1:
                            line = reader.line_num
                expected = f"line {line}$" if message == "decimal" else f"Row {position + 1} "
                for packer in (None, foldquery.packer):
                    with self.subTest(bad=bad, position=position, native=bool(packer)):
                        with patch.object(foldquery, "packer", packer):
                            with self.assertRaisesRegex(ValueError, expected):
                                build(self.csv, self.frq)
                        self.assertFalse(self.frq.exists())

    def test_header_only(self):
        self.csv.write_text("a,b\n", encoding="utf-8")
        build(self.csv, self.frq)
        with Table(self.frq) as t:
            self.assertEqual(t.columns, ("a", "b"))
            self.assertEqual(t.row_count, 0)
            self.assertEqual(list(t.rows()), [])
            self.check(t, [], "a", multiply="b")

    def test_csv_and_compressed_csv_round_trip(self):
        columns = ("数量", "price,JPY", "店")
        rows = [(i % 13, 500 - i, i % 3) for i in range(1003)]
        with self.csv.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(columns)
            writer.writerows(rows)
        foldfast.build(self.csv, self.frx)
        for src in (self.csv, self.frx):
            with self.subTest(source=src.name):
                build(src, self.frq)
                with Table(self.frq) as t:
                    self.assertEqual(t.columns, columns)
                    self.assertEqual(t.row_count, len(rows))
                    self.assertEqual(list(t.rows()), rows)
                    self.check(t, rows, columns[1], [("店", "==", 2)], "数量")
                    t.export(self.out)
                with self.out.open(newline="", encoding="utf-8-sig") as f:
                    reader = csv.reader(f)
                    self.assertEqual(tuple(next(reader)), columns)
                    self.assertEqual([tuple(map(int, r)) for r in reader], rows)
                self.frq.unlink()
                self.out.unlink()

    def test_demo_log_and_cli(self):
        rows = [(i, i % 13, i * 7 % 100) for i in range(123)]
        with self.csv.open("wb") as out:
            for i, s, v in rows:
                line = f"FoldRAM  DEMO  |  row {i:06d}  |  stream {s:02d}  |  level {v:02d}  |  OK"
                out.write(line.encode("ascii").ljust(63) + b"\n")
        foldfast.build(self.csv, self.frx)
        cmd = [sys.executable, "-B", foldquery.__file__]
        subprocess.check_call([*cmd, "build", self.frx, self.frq, "--demo-log"])
        result = subprocess.check_output([*cmd, "query", self.frq, "level", "--multiply", "row",
                                          "--where", "stream", "==", "7",
                                          "--where", "level", ">=", "50"])
        expected = reference(("row", "stream", "level"), rows, "level",
                             [("stream", "==", 7), ("level", ">=", 50)], "row")
        self.assertEqual(json.loads(result), expected)

    def test_direct_query_needs_no_source_or_row_decoder(self):
        rows = [(i - 53, i % 4) for i in range(107)]
        self.csv.write_text("x,y\n" + "".join(f"{a},{b}\n" for a, b in rows), encoding="utf-8")
        foldfast.build(self.csv, self.frx)
        build(self.frx, self.frq)
        self.csv.unlink()
        self.frx.unlink()
        with (patch.object(Table, "rows", side_effect=AssertionError("row expansion")),
              patch.object(foldquery, "_expand", side_effect=AssertionError("column expansion")),
              patch.object(foldfast.Image, "_decode", side_effect=AssertionError("FRX decode")),
              Table(self.frq) as t):
            for k in (0, 1, 3, 9):
                self.check(t, rows, "x", [("x", "<=", 45), ("y", "==", k)], "y")

    @unittest.skipUnless(foldquery.native, "Optional native aggregate module not installed")
    def test_native_and_portable_aggregates(self):
        rng = random.Random(530)
        rows = [(0, 0, LOW, -3), ((1 << 24) - 1, (1 << 24) - 1, HIGH, -3)]
        rows.extend((rng.getrandbits(24), rng.getrandbits(24), rng.randint(LOW, HIGH), -3)
                    for _ in range(1027))
        build_rows(self.frq, ("x", "y", "key", "constant"), rows)
        with Table(self.frq) as t:
            engine = foldquery.native
            cases = [("x", [], "y"), ("constant", [], "y"), ("x", [], "constant"),
                     ("constant", [("constant", "!=", -3)], "constant")]
            cases.extend(("y", [("key", op, 0), ("x", "<", 1 << 23)], "x") for op in OPS)
            with patch.object(engine, "aggregate", wraps=engine.aggregate) as accelerated:
                for column, where, factor in cases:
                    with self.subTest(column=column, where=where, multiply=factor):
                        self.check(t, rows, column, where, factor)
                        with patch.object(foldquery, "native", None):
                            self.check(t, rows, column, where, factor)
                accelerated.assert_called()

    def test_all_comparisons_and_integer_boundaries(self):
        values = [LOW, LOW + 1, -2, -1, 0, 1, 2, HIGH - 1, HIGH]
        rows = list(zip(values, reversed(values)))
        build_rows(self.frq, ("x", "y"), rows)
        with Table(self.frq) as t:
            self.assertEqual(list(t.rows()), rows)
            self.check(t, rows, "x", multiply="x")
            self.check(t, rows, "x", [("x", "<", 0)], "y")
            for op in OPS:
                for limit in [LOW - 1, *values, HIGH + 1]:
                    with self.subTest(op=op, limit=limit):
                        self.check(t, rows, "y", [("x", op, limit)])

    def test_full_block_unsigned_subtotals_and_wider_final_products(self):
        # A 48-bit delta repeated 65,535 times overflows signed 64-bit accumulators.
        high = (1 << 48) - 1
        factor = (1 << 24) - 1
        rows = [(0, 0)] + [(high, factor)] * (BLOCK_ROWS - 1)
        build_rows(self.frq, ("x", "y"), rows)
        with Table(self.frq) as t:
            self.check(t, rows, "x")
            self.check(t, rows, "y", multiply="y")
            self.check(t, rows, "x", multiply="y")

    def test_random_conjunctions_and_non_byte_aligned_tail(self):
        rng = random.Random(194)
        cols = ("id", "price", "units", "shift")
        rows = [(i, rng.randrange(-341, 700), rng.randrange(8), -6) for i in range(1027)]
        build_rows(self.frq, cols, iter(rows))
        with Table(self.frq) as t:
            self.assertEqual(list(t.rows()), rows)
            for i in range(100):
                where = []
                for _ in range(i % 5):
                    j = rng.randrange(len(cols))
                    where.append((cols[j], rng.choice(tuple(OPS)), rng.choice(rows)[j]))
                column = rng.choice(cols)
                factor = rng.choice((*cols, None))
                with self.subTest(column=column, where=where, multiply=factor):
                    self.check(t, rows, column, where, factor)

    def test_bit_widths_and_padding(self):
        rng = random.Random(71)
        for width, length in [(0, 1), (1, 7), (7, 8), (8, 9), (9, 31), (15, 32),
                              (16, 33), (17, 63), (31, 64), (32, 65), (33, 127),
                              (47, 128), (56, 129), (63, 255), (64, 257)]:
            span = (1 << width) - 1
            base = -(1 << (width - 1)) if width else 7
            data = [rng.getrandbits(width) for _ in range(length)]
            data[0], data[-1] = 0, span
            rows = [(base + v, v % 13 - 8) for v in data]
            with self.subTest(width=width, length=length):
                build_rows(self.frq, ("x", "y"), rows)
                with Table(self.frq) as t:
                    self.assertEqual(list(t.rows()), rows)
                    self.check(t, rows, "x", [("x", "!=", base)], "y")
                    self.check(t, rows, "x", [("y", "<", 0)], "x")
                self.frq.unlink()

    def test_block_boundaries_constant_and_changing_ranges(self):
        rows = [(-30, 11)] * BLOCK_ROWS
        rows.extend((i % 9 - 4, i % 17) for i in range(BLOCK_ROWS))
        rows.append((LOW, HIGH))
        build_rows(self.frq, ("x", "y"), iter(rows))
        self.assertLess(self.frq.stat().st_size, len(rows) * 16)
        with Table(self.frq) as t:
            self.assertEqual(t.row_count, len(rows))
            self.assertEqual(list(t.rows()), rows)
            for where in ([], [("y", "==", 11)], [("x", ">=", -4), ("x", "<", 3)],
                          [("x", "==", LOW)], [("y", ">", HIGH)]):
                with self.subTest(where=where):
                    self.check(t, rows, "x", where, "y")

    def test_malformed_csv_leaves_no_partial_output(self):
        for source in ("", "a,a\n1,2\n", "a,\n1,2\n", "a,b\n1\n", "a\n1,2\n",
                       "a,b\n1,\n", "a\n1.5\n", "a\nabc\n", f"a\n{HIGH + 1}\n"):
            with self.subTest(source=source):
                self.csv.write_text(source, encoding="utf-8")
                with self.assertRaises(ValueError):
                    build(self.csv, self.frq)
                self.assertFalse(self.frq.exists())

    def test_reused_row_buffer(self):
        def rows():
            buf = [0]
            for i in range(5):
                buf[0] = i
                yield buf

        build_rows(self.frq, ["v"], rows())
        with Table(self.frq) as t:
            self.assertEqual(list(t.rows()), [(i,) for i in range(5)])
            self.assertEqual(t.query("v")["sum"], 10)

    def test_invalid_row_objects(self):
        for row in [(LOW - 1,), (HIGH + 1,), (None,), (1.5,), (1, 2), ()]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                build_rows(self.frq, ("value",), [(0,), row])
            self.assertFalse(self.frq.exists())

    def test_bad_queries(self):
        build_rows(self.frq, ("x",), [(1,)])
        with Table(self.frq) as t:
            with self.assertRaises(ValueError):
                t.query("missing")
            with self.assertRaises(ValueError):
                t.query("x", multiply="missing")
            for expr in [("missing", "<", 1), ("x", "like", 1), ("x", ">=", 1.1)]:
                with self.subTest(expr=expr), self.assertRaises(ValueError):
                    t.query("x", where=[expr])
        with self.assertRaises(ValueError):
            t.query("x")
        with self.assertRaises(ValueError):
            list(t.rows())

    def test_existing_targets_preserved(self):
        self.csv.write_bytes(b"x\n42\n")
        build(self.csv, self.frq)
        before = self.frq.read_bytes()
        with self.assertRaises(FileExistsError):
            build_rows(self.frq, ("z",), [(-1,)])
        self.assertEqual(self.frq.read_bytes(), before)
        with Table(self.frq) as t, self.assertRaises(FileExistsError):
            t.export(self.csv)
        self.assertEqual(self.csv.read_bytes(), b"x\n42\n")

    def test_interrupted_build_leaves_no_partial_table(self):
        def interrupted():
            for i in range(BLOCK_ROWS + 1):
                yield (i,)
            raise RuntimeError("source interrupted")

        with self.assertRaisesRegex(RuntimeError, "source interrupted"):
            build_rows(self.frq, ("x",), interrupted())
        self.assertFalse(self.frq.exists())

    def test_damaged_data_must_not_return_results(self):
        build_rows(self.frq, ("x",), ((i,) for i in range(1024)))
        raw = self.frq.read_bytes()
        damaged = [b"", raw[:6], raw[:-1]]
        for offset in (0, len(raw) // 2, len(raw) - 1):
            copy = bytearray(raw)
            copy[offset] ^= 1
            damaged.append(copy)
        for index, content in enumerate(damaged):
            with self.subTest(case=index):
                self.frq.write_bytes(content)
                with self.assertRaises(ValueError), Table(self.frq) as t:
                    t.query("x")


if __name__ == "__main__":
    unittest.main()
