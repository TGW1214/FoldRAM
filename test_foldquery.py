"""Cross-check direct FRQ queries against an independent row-by-row oracle."""

import csv
import io
import json
import math
import operator
import random
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import foldfast
import foldquery
from foldquery import BLOCK_ROWS, Table, build, build_rows


LOW, HIGH = -(1 << 63), (1 << 63) - 1
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
       "<=": operator.le, ">": operator.gt, ">=": operator.ge}
TESTS = dict(OPS, **{"in": lambda cell, values: cell in values,
                     "not in": lambda cell, values: cell not in values})


def reference(columns, rows, column, where, multiply):
    tests = [(columns.index(k), TESTS[op], v) for k, op, v in where]
    selected = [row for row in rows if all(op(row[i], v) for i, op, v in tests)]
    i = columns.index(column)
    values = [row[i] for row in selected]
    result = dict(count=len(values), sum=sum(values), min=min(values, default=None),
                  max=max(values, default=None))
    if multiply is not None:
        j = columns.index(multiply)
        result["dot"] = sum(row[i] * row[j] for row in selected)
    return result


def reference_rows(columns, rows, where):
    tests = [(columns.index(k), TESTS[op], v) for k, op, v in where]
    return [row for row in rows if all(op(row[i], v) for i, op, v in tests)]


def reference_groups(columns, rows, by, column, where, multiply):
    tests = [(columns.index(k), TESTS[op], v) for k, op, v in where]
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

    def test_quantiles_match_sorted_rows(self):
        rng = random.Random(1220)
        cols = ("id", "price", "shift", "wide", "skew")
        rows = [(i, rng.randrange(-341, 700), -6, rng.choice((LOW, -1, 0, HIGH)),
                 (i // 9000) * 1000 + rng.randrange(40)) for i in range(BLOCK_ROWS + 1027)]
        build_rows(self.frq, cols, iter(rows))
        shares = [0, "0.001", 0.1, 0.25, Fraction(1, 3), 0.5, 0.75, "0.999", 1]
        cases = [("price", []), ("price", [("id", ">=", BLOCK_ROWS - 2)]), ("id", [("price", "<", 0)]),
                 ("shift", []), ("wide", [("price", ">=", 0)]), ("wide", []), ("skew", []),
                 ("skew", [("id", "in", [3, 70000, 66000])]), ("price", [("price", "==", 12)]),
                 ("id", [("id", "<", 1)]), ("price", [("id", "<", 0)])]
        # A column too large to stay decoded during the call is decoded at every step instead.
        for budget, work in ((foldquery.DEFAULT_CACHE, foldquery.WORK), (0, foldquery.WORK), (0, 0), (0, 9000)):
            with patch.object(foldquery, "WORK", work), Table(self.frq, budget) as t:
                for column, where in cases:
                    values = sorted(row[cols.index(column)] for row in reference_rows(cols, rows, where))
                    expected = [values[max(math.ceil(Fraction(str(share)) * len(values)), 1) - 1]
                                if values else None for share in shares]
                    with self.subTest(cache=budget, work=work, column=column, where=where):
                        self.assertEqual(t.quantile(column, shares, where=where), expected)
                        self.assertEqual(t.quantile(column, 0.5, where=where),
                                         statistics.median_low(values) if values else None)
                self.assertLessEqual(t.stats()["plane_bytes"], budget)
        with Table(self.frq) as t:
            self.assertEqual(t.quantile("price", []), [])
            prices = [row[1] for row in rows]
            self.assertEqual(t.quantile("price", [Decimal("0.5"), True, 0]),
                             [statistics.median_low(prices), max(prices), min(prices)])
            for share in (-0.1, 1.5, "x", None, float("nan"), [0.5, 2], Decimal("Infinity"), float("inf")):
                with self.subTest(share=share), self.assertRaises(ValueError):
                    t.quantile("price", share)
            for column, where in (("missing", ()), ("price", [("id", "like", 1)])):
                with self.assertRaises(ValueError):
                    t.quantile(column, 0.5, where=where)
        with self.assertRaises(ValueError):
            t.quantile("price", 0.5)

    def test_filtered_rows_and_export(self):
        rng = random.Random(7)
        cols = ("id", "store", "constant")
        rows = [(i, rng.randrange(-3, 9), 5) for i in range(2 * BLOCK_ROWS + 77)]
        build_rows(self.frq, cols, iter(rows))
        cases = [[], [("store", "==", 4)], [("id", ">=", BLOCK_ROWS), ("id", "<", BLOCK_ROWS + 9)],
                 [("id", "<", 0)], [("constant", "==", 5)], [("constant", "in", [1, 2])],
                 [("constant", "not in", [5])], [("constant", "in", (5, 6))],
                 [("store", "in", [8, -3, 40]), ("id", ">", 100)], [("store", "not in", [0, 1, 2, 3])],
                 [("id", "in", {0, BLOCK_ROWS - 1, BLOCK_ROWS, 2 * BLOCK_ROWS + 76, 10**12})],
                 [("store", "not in", list(range(-3, 9)))], [("store", "in", list(range(-3, 9)))],
                 [("store", "in", [])], [("store", "not in", [])]]
        with Table(self.frq) as t:
            for where in cases:
                with self.subTest(where=where):
                    self.assertEqual(list(t.rows(where)), reference_rows(cols, rows, where))
            # With a limit only that many rows are rebuilt, also across a block boundary.
            for where in ([], [("store", "==", 4)], [("id", ">=", BLOCK_ROWS - 3)], [("id", "<", 0)]):
                expected = reference_rows(cols, rows, where)
                for limit in (0, 1, 2, 5, 500, len(expected), len(expected) + 1):
                    with self.subTest(where=where, limit=limit):
                        self.assertEqual(list(t.rows(where, limit)), expected[:limit])
            for limit in (-1, 1.5, "3"):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    t.rows([], limit)
            # A block without a matching row is never decoded.
            with patch.object(foldquery, "_expand", wraps=foldquery._expand) as expand:
                self.assertEqual(len(list(t.rows(cases[2]))), 9)
            self.assertEqual(expand.call_count, len(cols))
            where = [("store", "in", [8, -3]), ("id", ">=", BLOCK_ROWS - 5)]
            # Filters given as a one-pass iterator must not be used up before the rows are read.
            self.assertEqual(list(t.rows(iter(where))), reference_rows(cols, rows, where))
            t.export(self.out, iter(where))
            with self.out.open(newline="", encoding="utf-8") as f:
                exported = list(csv.reader(f))
            self.assertEqual(exported[0], list(cols))
            self.assertEqual([tuple(map(int, row)) for row in exported[1:]],
                             reference_rows(cols, rows, where))
            self.out.unlink()
            for bad in ([("missing", "==", 1)], [("store", "in", 3)], [("store", "in", [1.5])],
                        [("store", "not in", "12")], [("store", "like", 1)]):
                with self.subTest(where=bad):
                    with self.assertRaises(ValueError):
                        t.export(self.out, bad)
                    self.assertFalse(self.out.exists())
                    with self.assertRaises(ValueError):
                        t.rows(bad)     # Refused before the first row is asked for.

    def test_export_writes_the_bytes_csv_writer_would(self):
        rng = random.Random(44)
        cols = ("narrow", "wide, with a comma", "constant", "signed", "id")
        rows = [(rng.randrange(7), rng.choice((LOW, HIGH, 0, -1)), 42, rng.randrange(-5000, 5000), i)
                for i in range(BLOCK_ROWS + 300)]
        build_rows(self.frq, cols, iter(rows))
        with Table(self.frq) as t:
            for where in ([], [("narrow", "in", [2, 5]), ("signed", "<", 0)], [("id", ">=", BLOCK_ROWS - 2)],
                          [("id", "<", 0)]):
                expected = io.StringIO(newline="")
                writer = csv.writer(expected)
                writer.writerow(cols)
                writer.writerows(reference_rows(cols, rows, where))
                self.out.unlink(missing_ok=True)
                t.export(self.out, where)
                with self.subTest(where=where):
                    self.assertEqual(self.out.read_bytes(), expected.getvalue().encode("utf-8"))
            # Rows asked for after the table is closed are refused, not a failure deep inside.
            pending = t.rows()
            next(pending)
        with self.assertRaisesRegex(ValueError, "Closed"):
            for _ in range(BLOCK_ROWS + 5):
                next(pending)
        build_rows(self.frq.with_name("one.frq"), ("only",), [(i % 3 - 1,) for i in range(1000)])
        with Table(self.frq.with_name("one.frq")) as t:
            self.out.unlink()
            t.export(self.out)
            self.assertEqual(self.out.read_bytes(), b"only\r\n" + b"".join(b"%d\r\n" % (i % 3 - 1) for i in range(1000)))
        with self.assertRaises(ValueError):
            t.export(self.out.with_name("closed.csv"))
        self.assertFalse(self.out.with_name("closed.csv").exists())

    def test_lists_of_values_filter_like_the_row_oracle_in_both_engines(self):
        rng = random.Random(31)
        cols = ("id", "store", "units", "price")
        rows = [(i, rng.randrange(-3, 9), rng.randrange(5), rng.randrange(-341, 700))
                for i in range(BLOCK_ROWS + 1027)]
        build_rows(self.frq, cols, iter(rows))
        cases = [[("store", "in", [1, 5, 8])], [("store", "not in", [1, 5, 8]), ("units", ">=", 2)],
                 [("store", "in", [4])], [("store", "not in", [4])], [("store", "in", [100, -100])],
                 [("price", "in", list(range(-341, 700, 7))), ("store", "in", [0, 2])],
                 [("id", "in", [BLOCK_ROWS + 5, 3]), ("units", "not in", [9])],
                 # Lists longer than MANY values per block are tested on the rebuilt column.
                 [("id", "not in", frozenset(range(0, BLOCK_ROWS + 1027, 2)))],
                 [("id", "in", frozenset(range(1, BLOCK_ROWS + 1027, 3))), ("units", "!=", 0)],
                 [("price", "in", set(range(-341, 700)) - {5, 6, 699}), ("id", "not in", range(40))],
                 [("price", "not in", list(range(-341, 690)) + [10**15, LOW])],
                 # A range is never walked: these would not finish otherwise.
                 [("id", "in", range(10**12))], [("id", "not in", range(5, 10**15, 3))],
                 [("price", "in", range(10**12, -10**12, -2)), ("units", "in", range(1, 3))],
                 [("store", "in", range(-10**18, 10**18))], [("id", "in", range(7, 7))]]
        self.assertGreater(1027, foldquery.MANY)
        started = time.perf_counter()
        for engine in (foldquery.native, None):
            with patch.object(foldquery, "native", engine), Table(self.frq) as t:
                for where in cases:
                    with self.subTest(native=bool(engine), where=where):
                        self.check(t, rows, "price", where, "units")
                        self.check_groups(t, rows, "store", "price", where, "units")
        self.assertLess(time.perf_counter() - started, 60)
        # A long list is sorted once and then looked up per block, not walked per block.
        many = frozenset(range(0, 3_000_000, 3))
        with Table(self.frq) as t:
            started = time.perf_counter()
            for _ in range(20):
                self.assertEqual(t.query("id", where=[("id", "in", many)])["count"], len(range(0, BLOCK_ROWS + 1027, 3)))
            self.assertLess(time.perf_counter() - started, 30)

    def test_quantile_and_filtered_export_cli(self):
        columns = ("store", "price")
        rows = [(i % 5, (i * 37) % 101) for i in range(500)]
        build_rows(self.frq, columns, rows)
        base = [sys.executable, "-B", foldquery.__file__]
        actual = json.loads(subprocess.check_output(
            [*base, "query", self.frq, "price", "--where", "store", "in", "1,3",
             "--quantile", "0.5", "--quantile", "0.9"]))
        values = sorted(price for store, price in rows if store in (1, 3))
        self.assertEqual(actual["count"], len(values))
        self.assertEqual(actual["quantiles"], {"0.5": statistics.median_low(values),
                                               "0.9": values[math.ceil(Fraction(9, 10) * len(values)) - 1]})
        grouped = json.loads(subprocess.check_output(
            [*base, "query", self.frq, "price", "--group-by", "store", "--quantile", "0.5"]))
        self.assertEqual(len(grouped["groups"]), 5)
        for group in grouped["groups"]:
            values = [price for store, price in rows if store == group["key"]]
            self.assertEqual(group["quantiles"], {"0.5": statistics.median_low(values)})
        subprocess.check_call([*base, "export", self.frq, self.out, "--where", "store", "not in", "0,1,2",
                               "--where", "price", "<", "50"])
        with self.out.open(newline="", encoding="utf-8") as f:
            exported = list(csv.reader(f))
        self.assertEqual([tuple(map(int, row)) for row in exported[1:]],
                         [row for row in rows if row[0] not in (0, 1, 2) and row[1] < 50])
        for extra in (["--quantile", "2"], ["--where", "store", "in", "1,x"],
                      ["--group-by", "store", "--where", "store", "<", "-5", "--quantile", "abc"]):
            failed = subprocess.run([*base, "query", self.frq, "price", *extra], capture_output=True)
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
