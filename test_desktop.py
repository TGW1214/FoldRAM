"""Drive the desktop windows without a person. Skipped where Tk has no display."""

import gc
import importlib.machinery
import importlib.util
import random
import statistics
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
MIB = 1 << 20

try:
    import tkinter as tk
    tk.Tk().destroy()
except Exception:  # No Tcl/Tk, or no desktop session to draw on.
    tk = None


def load(filename):
    """Import a .pyw file, which the import system does not find by name."""
    name = "window_" + Path(filename).stem.lower()
    loader = importlib.machinery.SourceFileLoader(name, str(HERE / filename))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


class WindowCase(unittest.TestCase):
    """One hidden root window per test. Dialogs are recorded instead of shown."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        # Tk objects must be freed by the thread that made them. A collection
        # that happens to run on a worker thread would free them there, so the
        # collector waits until finish() has joined every worker.
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.finish)
        self.close = None   # set by tests whose window destroys the root itself
        self.pools = []
        self.dialogs = []

    def record(self, module):
        for name in ("showerror", "showinfo"):
            patcher = patch.object(module.messagebox, name,
                                   lambda title, text=None, **options: self.dialogs.append(text))
            patcher.start()
            self.addCleanup(patcher.stop)

    def pump(self, busy, limit=60):
        """Process window events until the background worker has nothing left."""
        deadline = time.monotonic() + limit
        self.root.update()
        while busy():
            self.assertLess(time.monotonic(), deadline, "The worker did not finish")
            time.sleep(0.005)
            self.root.update()
        self.root.update()

    def finish(self):
        """Close the window, wait for its workers, then collect on this thread."""
        if self.root is None:
            return
        deadline = time.monotonic() + 30
        try:
            if self.close:
                self.close()
            while self.root.winfo_exists():
                if not self.close or time.monotonic() > deadline:
                    self.root.destroy()
                    break
                self.root.update()
                time.sleep(0.005)
        except tk.TclError:
            pass  # The application destroyed its own root.
        for pool in self.pools:
            pool.shutdown(wait=True)
        self.root = self.close = None
        gc.collect()

    def source(self, size):
        rng = random.Random(4)
        lines = b"".join(b"%07d,%05d,telemetry\n" % (i, rng.randrange(99999)) for i in range(4000))
        data = (lines * (size // len(lines) + 1))[:size]
        path = self.folder / "原本.csv"
        path.write_bytes(data)
        return path, data


@unittest.skipUnless(tk, "Tcl/Tk or a display is unavailable")
class ReaderWindowTests(WindowCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load("FoldRAM2.pyw")

    def setUp(self):
        super().setUp()
        self.record(self.module)
        self.app = app = self.module.Desktop(self.root)
        self.close = lambda: app.closing or app.close()
        self.pools.append(app.pool)

    def settle(self):
        self.pump(lambda: self.app.busy)

    def test_open_sample_preview_and_compare(self):
        app = self.app
        app.open(HERE / "example.frx")
        self.settle()
        self.assertEqual((app.path.name, app.size), ("example.frx", 16 * MIB))
        self.assertIn("FoldRAM  DEMO", app.text.get("1.0", "end"))
        self.assertNotEqual(app.metrics[1][0].cget("text"), "—")
        app.read(4096)
        self.settle()
        self.assertEqual((app.start, len(app.data)), (4096, 256))
        app.compare()
        self.settle()
        self.assertTrue(app.results.winfo_manager())
        self.assertIn("CRC32", app.status.get())
        app.show_preview()
        app.run("閉じています", app.reader.close, app.closed)
        self.settle()
        self.assertIsNone(app.path)
        self.assertEqual(self.dialogs, [])

    def test_search_jumps_to_matches_and_starts_over_at_the_end(self):
        app = self.app
        for name in ("example.frx", "example.fram"):
            with self.subTest(file=name):
                app.open(HERE / name)
                self.settle()
                app.needle.set("row 000100")
                app.find_next()
                self.settle()
                first = app.start
                self.assertEqual((first, app.data[:10]), (100 * 64 + 18, b"row 000100"))
                self.assertIn("見つかりました", app.status.get())
                self.assertEqual(app.address.get(), str(first))
                # It occurs once, so the next search comes back to the same place.
                app.find_next()
                self.settle()
                self.assertEqual(app.start, first)
                self.assertIn("唯一", app.status.get())
                # With the tick the box holds bytes. Every line of the sample ends 64 bytes after the last.
                app.needle.set("0A")
                app.hex.set(True)
                app.find_next()
                self.settle()
                self.assertEqual((app.start, app.data[:1]), (100 * 64 + 63, b"\n"))
                app.find_next()
                self.settle()
                self.assertEqual(app.start, 101 * 64 + 63)
                # From the last line the search starts over at the top.
                app.read(app.size - 1)
                self.settle()
                app.find_next()
                self.settle()
                self.assertEqual(app.start, 63)
                self.assertIn("先頭から", app.status.get())
                for text in ("", "zz", "0x", "0d 0"):
                    app.needle.set(text)
                    app.find_next()
                    self.assertFalse(app.busy)
                    self.assertIn("16進", app.status.get())
                app.needle.set("0x0d 0a")
                app.find_next()
                self.settle()
                self.assertIn("見つかりませんでした", app.status.get())
                # Without the tick the same characters are text, also when they begin with 0x.
                app.hex.set(False)
                app.needle.set("0x0A")
                app.find_next()
                self.settle()
                self.assertEqual(app.start, 63)
                self.assertIn("見つかりませんでした", app.status.get())
        # A search that finds nothing looks at the file once, not twice, and its progress only grows.
        steps = []
        report = self.module.Meter.__call__

        def spy(meter, done, total):
            steps.append((done, total))
            return report(meter, done, total)

        import foldfast
        app.open(HERE / "example.frx")
        self.settle()
        app.read(5 * MIB)
        self.settle()
        app.needle.set("no such text anywhere")
        with patch.object(self.module.Meter, "__call__", spy), \
                patch.object(foldfast.Image, "_decode", autospec=True, side_effect=foldfast.Image._decode) as decode:
            app.find_next()
            self.settle()
        self.assertIn("見つかりませんでした", app.status.get())
        self.assertEqual(app.start, 5 * MIB)
        self.assertLess(decode.call_count, 4096 + 2 * 256 + 16)
        self.assertEqual(steps, sorted(steps))
        self.assertEqual({total for _, total in steps}, {16 * MIB})
        self.assertLessEqual(steps[0][0], MIB)
        self.assertGreaterEqual(steps[-1][0], 15 * MIB)
        self.assertEqual(self.dialogs, [])

    def test_text_that_begins_with_0x_is_searched_as_text(self):
        import foldfast
        app = self.app
        source = self.folder / "log.txt"
        source.write_bytes(b"line one\r\nerror 0x80070005 here\r\n" + b"padding " * 2000 + b"0d0a end")
        foldfast.build(source, self.folder / "log.txt.frx")
        app.open(self.folder / "log.txt.frx")
        self.settle()
        app.needle.set("0x80070005")
        app.find_next()
        self.settle()
        self.assertEqual((app.start, app.data[:10]), (16, b"0x80070005"))
        app.needle.set("0d0a")
        app.find_next()
        self.settle()
        self.assertEqual(app.data[:8], b"0d0a end")
        app.hex.set(True)
        app.find_next()
        self.settle()
        self.assertEqual((app.start, app.data[:2]), (8, b"\r\n"))
        self.assertEqual(self.dialogs, [])

    def test_create_verify_and_export_report_progress(self):
        app = self.app
        source, data = self.source(9 * MIB)
        steps = []
        report = self.module.Meter.__call__

        def spy(meter, done, total):
            steps.append((done, total))
            return report(meter, done, total)

        with patch.object(self.module.Meter, "__call__", spy):
            for kib, name in ((0, "原本.csv.frx"), (16, "原本.csv.fram")):
                with self.subTest(format=name):
                    target = self.folder / name
                    app.profile.set(next(k for k, v in self.module.FORMATS.items() if v == kib))
                    steps.clear()
                    app.open(target, source)
                    self.settle()
                    self.assertEqual(app.path, target)
                    self.assertIn("作成", app.kind.cget("text"))
                    self.assertEqual((steps[0], steps[-1]), ((0, len(data)), (len(data), len(data))))
                    steps.clear()
                    app.run("検証中", app.reader.verify, app.report, track=True)
                    self.settle()
                    self.assertTrue(app.status.get().startswith("検証済み"))
                    self.assertEqual(steps[-1], (len(data), len(data)))
                    restored = self.folder / ("復元" + name)
                    app.run("復元中", app.reader.export, app.report, restored, track=True)
                    self.settle()
                    self.assertEqual(restored.read_bytes(), data)
        self.assertFalse(app.working.winfo_manager())
        self.assertEqual(self.dialogs, [])
        # A job without progress sweeps the bar again instead of keeping the 0 to 1 range.
        self.assertEqual(float(app.progress.cget("maximum")), 1)
        app.read(128)
        self.assertEqual((str(app.progress.cget("mode")), float(app.progress.cget("maximum"))),
                         ("indeterminate", 100))
        self.settle()
        self.assertEqual(app.start, 128)

    def test_cancel_keeps_the_open_file_and_no_partial_output(self):
        app = self.app
        app.open(HERE / "example.frx")
        self.settle()
        source, _ = self.source(9 * MIB)
        for kib, name in ((0, "中止.frx"), (64, "中止.fram")):
            with self.subTest(format=name):
                target = self.folder / name
                app.profile.set(next(k for k, v in self.module.FORMATS.items() if v == kib))
                app.open(target, source)
                self.assertEqual(app.stopper.cget("state").string, "normal")
                app.cancel()
                self.settle()
                self.assertFalse(target.exists())
                self.assertIn("中止", app.status.get())
                self.assertEqual(app.path.name, "example.frx")
        app.run("復元中", app.reader.export, app.report, self.folder / "中止.bin", track=True)
        app.cancel()
        self.settle()
        self.assertFalse((self.folder / "中止.bin").exists())
        # A cancelled job is not an error, and the reader still works afterwards.
        self.assertEqual(self.dialogs, [])
        app.read(64)
        self.settle()
        self.assertEqual(app.start, 64)

    def test_failure_is_shown_and_closing_stops_a_build(self):
        app = self.app
        broken = self.folder / "broken.frx"
        broken.write_bytes(b"not an archive")
        app.open(broken)
        self.settle()
        self.assertIsNone(app.path)
        self.assertEqual(len(self.dialogs), 1)
        source, _ = self.source(9 * MIB)
        target = self.folder / "終了.frx"
        app.open(target, source)
        app.close()
        self.finish()
        self.assertFalse(target.exists())


@unittest.skipUnless(tk, "Tcl/Tk or a display is unavailable")
class LegacyWindowTests(WindowCase):
    def test_open_sample_and_compare(self):
        module = load("FoldRAM_Desktop.pyw")
        self.record(module)
        app = module.Desktop(self.root)
        self.close = lambda: app.closing or app.close()
        self.pools.append(app.pool)
        app.open(HERE / "example.fram")
        self.pump(lambda: app.busy)
        self.assertEqual((app.path.name, app.size), ("example.fram", 16 * MIB))
        app.compare()
        self.pump(lambda: app.busy)
        self.assertEqual(len(self.dialogs), 1)
        self.assertIn("キャッシュなし", self.dialogs[0])


@unittest.skipUnless(tk, "Tcl/Tk or a display is unavailable")
class QueryWindowTests(WindowCase):
    def setUp(self):
        super().setUp()
        import foldquery_ui
        self.ui = foldquery_ui
        self.record(foldquery_ui)

    def open(self, path):
        window = self.ui.QueryWindow(self.root, path)
        window.withdraw()
        # Registered after finish(), so it runs first and the table is closed
        # by the time the workers are joined and the folder is removed.
        self.addCleanup(lambda: window.closing or window.close())
        self.pools.append(window.pool)
        self.pump(lambda: window.busy)
        return window

    def test_sales_sample_totals_and_groups(self):
        from foldquery import Table
        window = self.open(HERE / "sales.frq")
        self.assertEqual((window.result["count"], window.result["dot"]), (917861, 10842781989))
        self.assertTrue(window.single[0].winfo_manager())
        where = [("store", ">=", 8), ("units", ">=", -2)]
        with Table(HERE / "sales.frq") as table:
            median = table.quantile("price", 0.5, where=where)
        self.assertEqual(window.values["median"].get(), f"{median:,}")
        self.assertEqual(window.values["mean"].get(), f"{window.result['sum'] / 917861:,.2f}")
        window.grouped.set(True)
        window.by.set("store")
        window.changed()
        self.assertIsNone(window.result)
        window.calculate()
        self.pump(lambda: window.busy)
        with Table(HERE / "sales.frq") as table:
            expected = table.group("store", "price", where=[("store", ">=", 8), ("units", ">=", -2)],
                                   multiply="units")
        self.assertEqual(window.result, expected)
        rows = [window.table.item(item, "values") for item in window.table.get_children()]
        self.assertEqual(len(rows), 56)
        mean = expected[8]["sum"] / expected[8]["count"]
        self.assertEqual(rows[0][:4], ("8", f"{expected[8]['count']:,}", f"{expected[8]['sum']:,}", f"{mean:,.2f}"))
        self.assertTrue(window.groups.winfo_manager())
        self.assertFalse(window.single[0].winfo_manager())
        # Capture the text instead of replacing what the person has on the clipboard.
        with patch.object(window, "clipboard_clear"), patch.object(window, "clipboard_append") as paste:
            window.copy()
        copied = paste.call_args.args[0].splitlines()
        self.assertEqual(copied[0].split("\t")[0], "store")
        count, total, low, high, dot = expected[8].values()
        self.assertEqual(copied[0].split("\t")[1:], ["該当行数", "合計", "平均", "最小値", "最大値", "積和"])
        # The clipboard gets the mean to twelve decimals, rounded half up, not the two shown.
        scaled = (2 * total * 10**12 + count) // (2 * count)
        exact = f"{scaled // 10**12}.{scaled % 10**12:012d}".rstrip("0").rstrip(".")
        self.assertEqual(copied[1].split("\t"), ["8", str(count), str(total), exact, str(low), str(high), str(dot)])
        self.assertTrue(exact.startswith(f"{mean:.6f}"[:-1]))
        self.assertEqual(len(copied), 57)
        # A heading sorts by its column, largest first. A second click reverses the order.
        largest = max(expected, key=lambda key: expected[key]["sum"])
        smallest = min(expected, key=lambda key: expected[key]["sum"])
        for first in (largest, smallest):
            window.sort_by("sum")
            top = window.table.item(window.table.get_children()[0], "values")
            self.assertEqual(top[0], str(first))
        with patch.object(window, "clipboard_clear"), patch.object(window, "clipboard_append") as paste:
            window.copy()
        self.assertEqual(paste.call_args.args[0].splitlines()[1].split("\t")[0], str(smallest))
        self.assertIn("▲", window.table.heading("sum", "text"))
        window.sort_by("key")
        self.assertEqual(window.table.item(window.table.get_children()[0], "values")[0], "8")
        # Back to a single total, without the table.
        window.grouped.set(False)
        window.changed()
        window.calculate()
        self.pump(lambda: window.busy)
        self.assertEqual(window.result["count"], 917861)
        self.assertFalse(window.groups.winfo_manager())
        self.assertEqual(self.dialogs, [])

    def test_list_filter_median_and_export_of_selected_rows(self):
        from foldquery import build_rows
        path = self.folder / "店.frq"
        rows = [(i % 7, (i * 37) % 101, i) for i in range(3000)]
        build_rows(path, ("store", "price", "id"), rows)
        window = self.open(path)
        window.column.set("price")
        window.enabled[1].set(True)
        name, op, value, _ = window.filters[0]
        name.set("store")
        op.set("in")
        value.set("1, 3 5")
        window.calculate()
        self.pump(lambda: window.busy)
        chosen = [row for row in rows if row[0] in (1, 3, 5)]
        prices = [row[1] for row in chosen]
        self.assertEqual((window.result["count"], window.result["median"]),
                         (len(chosen), statistics.median_low(prices)))
        self.assertEqual(window.values["mean"].get(), f"{sum(prices) / len(prices):,.2f}")
        self.assertEqual(window.values["median"].get(), f"{statistics.median_low(prices):,}")
        target = self.folder / "選択.csv"
        with patch.object(self.ui.filedialog, "asksaveasfilename", return_value=str(target)):
            window.export_selected()
        self.pump(lambda: window.busy)
        lines = target.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "store,price,id")
        self.assertEqual(lines[1:], [",".join(map(str, row)) for row in chosen])
        # A look at the rows themselves: the first 500 that pass, in file order.
        window.preview()
        self.pump(lambda: window.busy)
        listing = window.rows_window
        listing.withdraw()
        items = listing.table.get_children()
        self.assertEqual(len(items), min(len(chosen), self.ui.PREVIEW))
        self.assertEqual(listing.table.item(items[0], "values"), tuple(f"{value:,}" for value in chosen[0]))
        self.assertEqual(listing.table.item(items[-1], "values"), tuple(f"{value:,}" for value in chosen[len(items) - 1]))
        self.assertEqual(listing.table.heading("1", "text"), "price")
        with patch.object(listing, "clipboard_clear"), patch.object(listing, "clipboard_append") as paste:
            listing.copy()
        copied = paste.call_args.args[0].splitlines()
        self.assertEqual((copied[0], copied[1], len(copied)), ("store\tprice\tid", "\t".join(map(str, chosen[0])), len(items) + 1))
        self.assertIn("500", window.status.get())
        # No row passes: a message instead of an empty window.
        value.set("999")
        window.preview()
        self.pump(lambda: window.busy)
        self.assertIn("ありません", window.status.get())
        value.set("1, 3 5")
        # The median can be left out. The totals stay and its field shows no value.
        window.with_median.set(False)
        window.changed()
        window.calculate()
        self.pump(lambda: window.busy)
        self.assertEqual(window.result["count"], len(chosen))
        self.assertNotIn("median", window.result)
        self.assertEqual(window.values["median"].get(), "—")
        self.assertNotIn("中央値", window.status.get())
        # A mean is exact where a float would lose the last digits.
        from fractions import Fraction
        self.assertEqual(self.ui.shown(self.ui.figure(dict(sum=9007199254740993, count=1), "mean")),
                         "9,007,199,254,740,993.00")
        self.assertEqual([self.ui.shown(Fraction(-7, 2)), self.ui.shown(Fraction(1, 3)),
                          self.ui.shown(Fraction(1234567), ""), self.ui.shown(None), self.ui.shown(-1234)],
                         ["-3.50", "0.33", "1234567.00", "—", "-1,234"])
        # Halves round away from zero, and a value that rounds to zero has no sign.
        self.assertEqual([self.ui.shown(Fraction(value, 200)) for value in (1, 5, -1, -5)] + [self.ui.shown(Fraction(-1, 1000))],
                         ["0.01", "0.03", "-0.01", "-0.03", "0.00"])
        self.assertEqual([self.ui.plain(Fraction(4, 3000)), self.ui.plain(Fraction(6, 2)), self.ui.plain(Fraction(-7, 2)),
                          self.ui.plain(100), self.ui.plain(-12000)],
                         ["0.001333333333", "3", "-3.5", "100", "-12000"])
        with patch.object(window, "clipboard_clear"), patch.object(window, "clipboard_append") as paste:
            window.copy()
        copied = dict(line.split("\t") for line in paste.call_args.args[0].splitlines())
        self.assertEqual(copied["平均"], self.ui.plain(Fraction(sum(prices), len(prices))))
        self.assertNotEqual(copied["平均"], window.values["mean"].get())
        # Text that is not a number stops before any work starts.
        value.set("1, x")
        window.calculate()
        self.assertFalse(window.busy)
        self.assertIn("整数", window.status.get())
        self.assertEqual(self.dialogs, [])

    def test_rows_of_a_wide_table_scroll_instead_of_widening_the_window(self):
        from foldquery import build_rows
        path = self.folder / "wide.frq"
        columns = tuple(f"#{i}" for i in range(40))
        rows = [tuple(i * 40 + j for j in range(40)) for i in range(700)]
        build_rows(path, columns, rows)
        window = self.open(path)
        window.preview()
        self.pump(lambda: window.busy)
        listing = window.rows_window
        listing.withdraw()
        listing.update_idletasks()
        self.assertLessEqual(int(listing.geometry().split("x")[0]), 1100)
        self.assertEqual(len(listing.table.get_children()), self.ui.PREVIEW)
        self.assertEqual(listing.table.heading("39", "text"), "#39")
        self.assertEqual(listing.table.item(listing.table.get_children()[499], "values")[39], f"{499 * 40 + 39:,}")
        self.assertFalse(listing.table.column("0", "stretch"))
        # A second look replaces the first window, and closing the query window closes it too.
        window.preview()
        self.pump(lambda: window.busy)
        self.assertFalse(listing.winfo_exists())
        self.assertTrue(window.rows_window.winfo_exists())
        window.rows_window.withdraw()
        self.assertEqual(self.dialogs, [])

    def test_too_many_groups_is_explained(self):
        from foldquery import build_rows
        path = self.folder / "many.frq"
        build_rows(path, ("id", "value"), ((i, i % 7) for i in range(5000)))
        window = self.open(path)
        window.grouped.set(True)
        window.by.set("id")
        window.changed()
        window.calculate()
        self.pump(lambda: window.busy)
        self.assertEqual(len(self.dialogs), 1)
        self.assertIn("4,096", self.dialogs[0])
        self.assertIsNone(window.result)

    def test_create_from_csv(self):
        source = self.folder / "表.csv"
        source.write_text("a,b\n" + "".join(f"{i},{i % 5}\n" for i in range(1000)), encoding="utf-8")
        window = self.open(None)
        window.load(self.folder / "表.frq", source)
        self.pump(lambda: window.busy)
        self.assertEqual((window.total, window.path.name), (1000, "表.frq"))
        window.calculate()
        self.pump(lambda: window.busy)
        self.assertEqual(window.result["sum"], sum(range(1000)))


@unittest.skipUnless(tk, "Tcl/Tk or a display is unavailable")
class MatrixWindowTests(WindowCase):
    def test_samples_batch_and_drawing(self):
        import foldmatrix
        import matrix_demo
        samples = matrix_demo.examples((HERE / "digit_examples.bin").read_bytes())
        with foldmatrix.Model(HERE / "digits.fmx", portable=True) as model:
            demo = matrix_demo.Demo(self.root, model, samples, 378232)
            self.root.update()
            self.assertEqual(demo.winner.cget("text"), "7")
            demo.sample(3)
            self.assertEqual(demo.winner.cget("text"), "3")
            demo.run_batch()
            correct = int(demo.summary.cget("text").split()[1])
            self.assertGreaterEqual(correct, 90)
            stroke = [(40 + i, 30 + 3 * i) for i in range(60)]
            image = matrix_demo.normalize([stroke])
            self.assertEqual(len(image), 784)
            demo.clear()
            demo.classify(image)
            self.assertIn(demo.winner.cget("text"), "0123456789")


if __name__ == "__main__":
    unittest.main()
