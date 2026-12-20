"""Non-modal FRQ query window for the FoldRAM desktop reader."""

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from tkinter import filedialog, messagebox, ttk

from foldquery import Table, TooManyGroups, build, native


SAMPLE = Path(__file__).with_name("example.frq")
SALES = SAMPLE.with_name("sales.frq")
TERRAIN = SAMPLE.with_name("terrain.frq")
DEMOS = (("模擬売上   ·   104万行", SALES), ("地形の実測値   ·   58万行", TERRAIN),
         ("サンプルログ   ·   26万行", SAMPLE))
FRQ_FILES = [("FoldRAM 集計用", "*.frq")]
UI = "Yu Gothic UI"
INK, MUTED, ACCENT, TINT = "#112e3f", "#4a6272", "#006e64", "#eff7f6"
FIELDS = (("count", "該当行数"), ("sum", "合計"), ("mean", "平均"), ("min", "最小値"),
          ("median", "中央値"), ("max", "最大値"), ("dot", "積和"))
COLUMNS = tuple(field for field in FIELDS if field[0] != "median")   # The table has no median per value.
OPERATORS = ("==", "!=", ">", ">=", "<", "<=", "in", "not in")
PREVIEW = 500   # rows shown by "行を見る…"


def figure(stats, key):
    """One number of a result. The mean follows exactly from the sum and the count."""
    if key == "mean":
        return Fraction(stats["sum"], stats["count"]) if stats.get("count") else None
    return stats.get(key)


def shown(number, grouping=",", places=2):
    """Text for a number. A mean is rounded half up, without passing through a float."""
    if number is None:
        return "—"
    if isinstance(number, Fraction):
        unit = 10 ** places
        scaled = (2 * abs(number.numerator) * unit + number.denominator) // (2 * number.denominator)
        sign = "-" if number < 0 and scaled else ""
        return f"{sign}{scaled // unit:{grouping}}.{scaled % unit:0{places}d}"
    return f"{number:{grouping}}"


def plain(number):
    """Text for the clipboard: every digit of an integer, a mean to twelve decimals."""
    text = shown(number, "", 12)
    return text.rstrip("0").rstrip(".") if isinstance(number, Fraction) else text


class Session:
    """A single worker owns the table, including replacement on successful open."""

    table = None

    def open(self, path, source):
        built_ms = None
        if source is not None:
            start = perf_counter_ns()
            build(source, path)
            built_ms = (perf_counter_ns() - start) / 1e6
        size = path.stat().st_size
        new = Table(path)
        self.close()
        self.table = new
        return path, new.columns, new.row_count, size, built_ms

    def query(self, column, where, multiply, by=None, median=True):
        start = perf_counter_ns()
        if by is not None:
            result = self.table.group(by, column, where=where, multiply=multiply)
            return result, (perf_counter_ns() - start) / 1e6, by, None
        result = self.table.query(column, where=where, multiply=multiply)
        ms = (perf_counter_ns() - start) / 1e6
        if not median:
            return result, ms, by, None
        # The median takes many passes over the bit planes, so it is timed on its own.
        start = perf_counter_ns()
        result["median"] = self.table.quantile(column, 0.5, where=where)
        return result, ms, by, (perf_counter_ns() - start) / 1e6

    def export(self, path, where=()):
        self.table.export(path, where)
        return path

    def preview(self, where, limit):
        """The first rows that pass, and whether there are more. Later blocks are not decoded."""
        rows = list(self.table.rows(where, limit + 1))
        return rows[:limit], len(rows) > limit

    def close(self):
        if self.table is not None:
            self.table.close()
            self.table = None


class RowsWindow(tk.Toplevel):
    """A look at the first rows that pass the filters, before exporting them."""

    def __init__(self, parent, title, columns, rows, more):
        super().__init__(parent)
        self.title(title)
        self.configure(bg="white")
        self.columns, self.rows = columns, rows
        note = f"条件に合う行を先頭から {len(rows):,} 行表示しています。" + (
            "続きは「条件に合う行を CSV に書き出す…」で取り出せます。" if more else "条件に合う行はこれで全部です。")
        tk.Label(self, text=note, anchor="w", bg="white", fg=MUTED, font=(UI, 10)).pack(
            fill="x", padx=16, pady=(12, 6))
        frame = tk.Frame(self, bg="white")
        frame.pack(fill="both", expand=True, padx=16)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        # Positions name the columns. A column may be called anything, also "#0".
        self.table = ttk.Treeview(frame, columns=[str(i) for i in range(len(columns))],
                                  show="headings", height=16, selectmode="browse")
        # A table of many columns keeps their width and scrolls sideways instead of
        # asking for a window wider than the screen.
        self.geometry(f"{max(640, min(110 * len(columns) + 60, 1100))}x520")
        for i, name in enumerate(columns):
            self.table.heading(str(i), text=name, anchor="e")
            self.table.column(str(i), anchor="e", width=110, stretch=len(columns) <= 8)
        for row in rows:
            self.table.insert("", "end", values=[f"{value:,}" for value in row])
        down = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        across = ttk.Scrollbar(frame, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=down.set, xscrollcommand=across.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        down.grid(row=0, column=1, sticky="ns")
        across.grid(row=1, column=0, sticky="ew")
        ttk.Button(self, text="表示中の行をコピー", command=self.copy).pack(fill="x", padx=16, pady=12)

    def copy(self):
        lines = ["\t".join(self.columns), *("\t".join(map(str, row)) for row in self.rows)]
        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))


class QueryWindow(tk.Toplevel):
    def __init__(self, parent, path=None):
        super().__init__(parent)
        self.title("圧縮集計   ·   FoldRAM")
        self.configure(bg="white")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.session = Session()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FRQ")
        self.path = self.result = self.result_by = self.rows_window = None
        self.busy = self.closing = False
        self.order = ("key", False)     # column the table is sorted by, and whether largest first
        self.status = tk.StringVar(self, "FRQ を開くか、見出し付きの整数 CSV から作成してください。")
        self.filename = tk.StringVar(self, "ファイル未選択")
        self.summary = tk.StringVar(self)
        self.enabled = [tk.BooleanVar(self) for _ in range(3)]
        self.grouped = tk.BooleanVar(self)
        self.with_median = tk.BooleanVar(self, True)
        self.filters, self.traces = [], []
        self.values = {}
        self.draw()
        self.enable()
        self.bind("<Return>", lambda _: self.calculate())
        self.update_idletasks()
        self.minsize(self.winfo_reqwidth(), self.winfo_reqheight())
        self.resizable(True, False)
        if path is not None or self.samples:
            self.load(path or self.samples[0][1])

    def draw(self):
        style = ttk.Style(self)
        style.configure("Query.TCheckbutton", background="white", foreground=INK, font=(UI, 10))
        style.map("Query.TCheckbutton", background=[("active", "white")])
        style.configure("Tint.TCheckbutton", background=TINT, foreground=MUTED, font=(UI, 10))
        style.map("Tint.TCheckbutton", background=[("active", TINT)])
        style.configure("Query.Horizontal.TProgressbar", background=ACCENT, troughcolor="#d4e6e4",
                        borderwidth=0, thickness=5)

        head = tk.Frame(self, bg=INK, padx=18, pady=12)
        head.pack(fill="x")
        tk.Label(head, text="圧縮集計", bg=INK, fg="white", font=(UI, 16, "bold")).pack(side="left")
        tk.Label(head, text="FRQ", bg=INK, fg="#87d9cf", font=("Segoe UI", 12, "bold")).pack(
            side="left", padx=10)
        self.open_btn = ttk.Button(head, text="開く…", command=self.choose)
        self.create_btn = ttk.Button(head, text="CSV から作成…", command=self.create)
        self.samples = [(label, path) for label, path in DEMOS if path.is_file()]
        self.sample_btn = ttk.Menubutton(head, text="サンプル")
        self.menu = tk.Menu(self.sample_btn, tearoff=False, font=(UI, 10))
        self.sample_btn.configure(menu=self.menu)
        for label, path in self.samples:
            self.menu.add_command(label=label, command=lambda p=path: self.load(p))
        for button in (self.open_btn, self.create_btn, self.sample_btn):
            button.pack(side="right", padx=(6, 0))

        info = tk.Frame(self, bg="white")
        info.pack(fill="x", padx=20, pady=(14, 4))
        self.export_btn = ttk.Button(info, text="CSV に書き出す…", command=self.export)
        self.export_btn.pack(side="right")
        ttk.Entry(info, textvariable=self.filename, state="readonly", font=(UI, 10)).pack(
            side="left", fill="x", expand=True, padx=(0, 10))
        tk.Label(self, textvariable=self.summary, anchor="w", bg="white", fg=MUTED,
                 font=(UI, 10)).pack(fill="x", padx=18)

        body = tk.Frame(self, bg="white")
        body.pack(fill="both", padx=20, pady=(12, 14))
        form = tk.Frame(body, bg="white")
        form.pack(side="left", padx=(0, 24))
        form.columnconfigure(1, weight=1)
        tk.Label(form, text="集計する列", bg="white", fg=INK, font=(UI, 11, "bold")).grid(
            row=0, column=0, sticky="w")
        self.column = self.combo(form, 20)
        self.column.grid(row=0, column=1, sticky="ew", padx=(12, 0))
        self.checks = [ttk.Checkbutton(form, text="積和も計算", variable=self.enabled[0],
                                      command=self.changed, style="Query.TCheckbutton")]
        self.checks[0].grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.factor = self.combo(form, 20)
        self.factor.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=(8, 0))
        self.group_check = ttk.Checkbutton(form, text="値ごとに分ける", variable=self.grouped,
                                           command=self.changed, style="Query.TCheckbutton")
        self.group_check.grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.by = self.combo(form, 20)
        self.by.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=(8, 0))
        tk.Label(form, text="積和は各行で 2 列を掛けた値の合計。分ける列は店番号など種類の少ない列向きです。",
                 fg=MUTED, bg="white", font=(UI, 9)).grid(row=3, column=0, columnspan=2, sticky="w",
                                                          pady=(4, 16))
        tk.Label(form, text="絞り込み", font=(UI, 11, "bold"), fg=INK, bg="white").grid(
            row=4, column=0, sticky="w")
        tk.Label(form, text="選んだ条件をすべて満たす行", font=(UI, 9), fg=MUTED, bg="white").grid(
            row=4, column=1, sticky="e")
        for i in range(2):
            group = tk.Frame(form, bg="white")
            group.grid(row=5+i, column=0, columnspan=2, sticky="ew", pady=(8, 0))
            check = ttk.Checkbutton(group, variable=self.enabled[i+1], command=self.changed,
                                    style="Query.TCheckbutton")
            check.pack(side="left")
            self.checks.append(check)
            name = self.combo(group, 14)
            name.pack(side="left", padx=4)
            operator = self.combo(group, 6, OPERATORS)
            operator.pack(side="left", padx=(0, 4))
            value = tk.StringVar(self)
            self.traces.append((value, value.trace_add("write", self.changed)))
            entry = ttk.Entry(group, textvariable=value, width=14, font=("Consolas", 11))
            entry.pack(side="left", expand=True, fill="x")
            self.filters.append((name, operator, value, entry))
        self.reset_btn = ttk.Button(form, text="条件を解除", command=self.reset)
        self.reset_btn.grid(row=7, column=0, sticky="w", pady=(18, 0))
        self.run_btn = ttk.Button(form, text="圧縮したまま集計", command=self.calculate, style="Go.TButton")
        self.run_btn.grid(row=7, column=1, sticky="ew", padx=(12, 0), pady=(18, 0))
        self.peek_btn = ttk.Button(form, text="行を見る…", command=self.preview)
        self.peek_btn.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        self.pick_btn = ttk.Button(form, text="条件に合う行を CSV に書き出す…", command=self.export_selected)
        self.pick_btn.grid(row=8, column=1, sticky="ew", padx=(12, 0), pady=(8, 0))

        result = tk.Frame(body, bg=TINT, padx=16, pady=12)
        result.pack(side="left", fill="both", expand=True)
        result.columnconfigure(1, weight=1)
        tk.Label(result, text="集計結果", fg=INK, bg=TINT, font=(UI, 11, "bold")).grid(
            row=0, column=0, sticky="w")
        self.elapsed = tk.Label(result, text="—", bg=TINT, fg=ACCENT, font=("Segoe UI", 12, "bold"))
        self.elapsed.grid(row=0, column=1, sticky="e")
        self.share = ttk.Progressbar(result, style="Query.Horizontal.TProgressbar", maximum=1)
        self.share.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 6))
        self.single = []
        for i, (key, label) in enumerate(FIELDS, 2):
            result.rowconfigure(i, weight=1)
            if key == "median":
                # On a table of many millions of rows the median takes far longer than the totals.
                name = self.median_check = ttk.Checkbutton(
                    result, text=label, variable=self.with_median, command=self.changed,
                    style="Tint.TCheckbutton")
            else:
                name = tk.Label(result, text=label, bg=TINT, fg=MUTED, font=(UI, 10))
            name.grid(row=i, column=0, sticky="w")
            value = self.values[key] = tk.StringVar(self, "—")
            entry = tk.Entry(result, textvariable=value, width=21, font=("Consolas", 13, "bold"),
                             state="readonly", readonlybackground=TINT, relief="flat",
                             justify="right", fg=ACCENT if key == "sum" else INK)
            entry.grid(row=i, column=1, sticky="ew")
            self.single += [name, entry]
        # One row per key. It takes the place of the totals while grouping.
        self.groups = tk.Frame(result, bg=TINT)
        self.groups.grid(row=2, column=0, columnspan=2, rowspan=len(FIELDS), sticky="nsew")
        self.groups.columnconfigure(0, weight=1)
        self.groups.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(self.groups, columns=("key", *(key for key, _ in COLUMNS)),
                                  show="headings", height=6, selectmode="browse")
        for key, label in (("key", "値"), *COLUMNS):
            self.table.heading(key, text=label, anchor="e", command=lambda key=key: self.sort_by(key))
            self.table.column(key, anchor="e", stretch=True,
                              width={"key": 70, "count": 80, "mean": 90, "min": 70, "max": 70}.get(key, 120))
        scroll = ttk.Scrollbar(self.groups, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.groups.grid_remove()
        self.copy_btn = ttk.Button(result, text="結果をコピー", command=self.copy)
        self.copy_btn.grid(row=2 + len(FIELDS), column=0, columnspan=2, sticky="ew", pady=(10, 0))

        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", padx=20)
        ttk.Entry(self, textvariable=self.status, state="readonly", font=(UI, 10)).pack(
            fill="x", padx=20, pady=(8, 14))

    def combo(self, parent, width, values=()):
        box = ttk.Combobox(parent, width=width, values=values, state="readonly", font=(UI, 10))
        box.bind("<<ComboboxSelected>>", self.changed)
        return box

    def enable(self):
        loaded = self.path is not None and not self.busy
        for button in (self.open_btn, self.create_btn, self.sample_btn):
            button.configure(state="disabled" if self.busy else "normal")
        if not self.samples:
            self.sample_btn.configure(state="disabled")
        for widget in (*self.checks, self.group_check, self.export_btn, self.run_btn, self.reset_btn,
                       self.pick_btn, self.peek_btn, self.median_check):
            widget.configure(state="normal" if loaded else "disabled")
        self.copy_btn.configure(state="normal" if loaded and self.result else "disabled")
        self.column.configure(state="readonly" if loaded else "disabled")
        self.factor.configure(state="readonly" if loaded and self.enabled[0].get() else "disabled")
        self.by.configure(state="readonly" if loaded and self.grouped.get() else "disabled")
        for flag, (name, op, _, entry) in zip(self.enabled[1:], self.filters):
            on = loaded and flag.get()
            name.configure(state="readonly" if on else "disabled")
            op.configure(state="readonly" if on else "disabled")
            entry.configure(state="normal" if on else "disabled")

    def changed(self, *_):
        self.result = self.result_by = None
        self.order = ("key", False)
        self.elapsed.configure(text="—")
        self.share.configure(value=0)
        for value in self.values.values():
            value.set("—")
        self.table.delete(*self.table.get_children())
        self.view(self.grouped.get())
        self.status.set("「絞り込み」のチェックをすべて外すと、全行を集計します。")
        self.enable()

    def view(self, grouped):
        """Show either the totals or the table with one row per key."""
        if grouped:
            for widget in self.single:
                widget.grid_remove()
            columns = ["key", *(key for key, _ in COLUMNS if key != "dot" or self.enabled[0].get())]
            self.table.configure(displaycolumns=columns)
            for key, label in (("key", self.result_by or self.by.get() or "値"), *COLUMNS):
                arrow = ("  ▼" if self.order[1] else "  ▲") if key == self.order[0] else ""
                self.table.heading(key, text=label + arrow)
            self.groups.grid()
        else:
            self.groups.grid_remove()
            for widget in self.single:
                widget.grid()

    def reset(self):
        for flag in self.enabled[1:]:
            flag.set(False)
        self.changed()

    def run(self, status, task, done, *args):
        if self.busy or self.closing:
            return
        self.busy = True
        self.enable()
        self.progress.start(18)
        self.status.set(status)
        future = self.pool.submit(task, *args)

        def poll():
            if not future.done():
                self.after(20, poll)
                return
            self.busy = False
            self.progress.stop()
            if self.closing:
                self.close()
                return
            try:
                done(future.result())
            except Exception as exc:
                detail = str(exc)
                if isinstance(exc, FileExistsError):
                    detail = "出力先にファイルがあります。新しい名前を指定してください。"
                elif isinstance(exc, TooManyGroups):
                    detail = (f"値の種類が {exc.limit:,} を超えました。"
                              "絞り込み条件を足すか、種類の少ない列で分けてください。")
                self.status.set(f"処理に失敗しました。{detail}")
                messagebox.showerror("圧縮集計", detail, parent=self)
            self.enable()

        self.after(20, poll)

    def close(self):
        self.closing = True
        if self.busy:
            self.status.set("処理が終わり次第、閉じます。")
            return
        for value, callback in self.traces:
            value.trace_remove("write", callback)
        self.pool.submit(self.session.close)
        self.pool.shutdown(wait=False)
        self.destroy()

    def choose(self):
        path = filedialog.askopenfilename(parent=self, title="FRQ を開く", filetypes=FRQ_FILES)
        if path:
            self.load(Path(path))

    def create(self):
        source = filedialog.askopenfilename(
            parent=self, title="見出し付き CSV を選択（UTF-8、すべての列が整数）",
            filetypes=[("整数 CSV または圧縮した CSV", ("*.csv", "*.frx"))])
        if not source:
            return
        path = filedialog.asksaveasfilename(parent=self, title="新しい FRQ を保存", filetypes=FRQ_FILES,
                                          initialfile=Path(source).stem + ".frq", defaultextension=".frq",
                                          confirmoverwrite=False)
        if path:
            self.load(Path(path), Path(source))

    def preview(self):
        where = self.conditions()
        if where is not None:
            self.run("条件に合う行を取り出しています…", self.session.preview, self.show_rows, where, PREVIEW)

    def show_rows(self, output):
        rows, more = output
        if not rows:
            self.status.set("条件に合う行はありません。")
            return
        if self.rows_window is not None and self.rows_window.winfo_exists():
            self.rows_window.destroy()
        self.rows_window = RowsWindow(self, f"{self.path.name}   ·   条件に合う行", self.columns, rows, more)
        self.status.set(f"条件に合う行を先頭から {len(rows):,} 行、別のウィンドウに表示しました。")

    def export_selected(self):
        where = self.conditions()
        if where is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="条件に合う行を新しい CSV に書き出す", filetypes=[("CSV", "*.csv")],
            initialfile=self.path.stem + ".selected.csv", defaultextension=".csv", confirmoverwrite=False)
        if path:
            self.run("条件に合う行を CSV に書き出しています…", self.session.export,
                     lambda output: self.status.set(f"条件に合う行を書き出しました。  {output}"),
                     Path(path), where)

    def export(self):
        path = filedialog.asksaveasfilename(
            parent=self, title="全行を新しい CSV に書き出す", filetypes=[("CSV", "*.csv")],
            initialfile=self.path.stem + ".export.csv", defaultextension=".csv", confirmoverwrite=False)
        if path:
            self.run("全行を CSV に書き出しています…", self.session.export,
                     lambda output: self.status.set(f"全行を書き出しました。  {output}"), Path(path))

    def load(self, path, source=None):
        if self.busy:
            self.status.set("別の処理が進行中です。終了後にもう一度開いてください。")
            return
        if path.suffix.lower() != ".frq":
            messagebox.showerror("圧縮集計", "ファイル名の末尾に .frq を付けてください。", parent=self)
            return
        self.run("整数列を圧縮しています…" if source else "FRQ を開いています…",
                 self.session.open, self.loaded, path, source)

    def loaded(self, info):
        self.path, columns, self.total, size, built_ms = info
        self.columns = columns
        self.filename.set(str(self.path))
        self.title(f"{self.path.name}   ·   圧縮集計   ·   FoldRAM")
        raw_bytes = self.total * len(columns) * 8
        ratio = f"    （64ビット整数で並べた場合の {size / raw_bytes:.1%}）" if raw_bytes else ""
        engine = "C 集計" if native else "Python 集計"
        timing = f"    ·    作成 {built_ms:,.1f} ms" if built_ms is not None else ""
        self.summary.set(f"{self.total:,} 行  ×  {len(columns):,} 列    /    FRQ  {size:,} バイト{ratio}{timing}    ·    {engine}")
        path = self.path.absolute()
        log = path == SAMPLE.absolute() and columns == ("row", "stream", "level")
        sales = path == SALES.absolute() and columns == ("store", "units", "price")
        terrain = path == TERRAIN.absolute() and columns == ("aspect", "slope", "elevation")
        demo = log or sales or terrain
        limits = ("7", "50") if log else ("8", "-2") if sales else ("180", "10")
        for widget in (self.column, self.factor, self.by, *(f[0] for f in self.filters)):
            widget.configure(values=columns)
        self.column.current(2 if demo else 0)
        self.factor.current(0 if log or len(columns) == 1 else 1)
        self.by.current(1 if log or terrain else 0)
        self.grouped.set(False)
        self.enabled[0].set(sales)
        for i, (name, op, value, _) in enumerate(self.filters):
            self.enabled[i+1].set(sales or terrain or (log and i == 0))
            name.current(i+1 if log else min(i, len(columns)-1))
            op.set("==" if not i and not (sales or terrain) else ">=")
            value.set(limits[i] if demo else "")
        self.changed()
        if demo:
            self.calculate()

    def conditions(self):
        """The enabled filters, or None after pointing at an entry that is not a number."""
        where = []
        for flag, (name, op, value, entry) in zip(self.enabled[1:], self.filters):
            if not flag.get():
                continue
            try:
                if op.get() in ("in", "not in"):
                    number = [int(part, 10) for part in value.get().replace(",", " ").split()]
                    if not number:
                        raise ValueError
                else:
                    number = int(value.get(), 10)
            except ValueError:
                self.status.set("絞り込み条件には整数を入力してください。"
                                "in と not in はカンマで区切って複数の値を指定できます。")
                entry.focus_set()
                return None
            where.append((name.get(), op.get(), number))
        return where

    def calculate(self):
        if self.busy or self.path is None:
            return
        where = self.conditions()
        if where is None:
            return
        factor = self.factor.get() if self.enabled[0].get() else None
        by = self.by.get() if self.grouped.get() else None
        self.run("圧縮データを集計しています…", self.session.query, self.show_result,
                 self.column.get(), where, factor, by, self.with_median.get())

    def show_result(self, output):
        self.result, ms, self.result_by, median_ms = output
        self.elapsed.configure(text=f"{ms:,.3f} ms")
        if self.result_by is not None:
            return self.show_groups()
        count = self.result["count"]
        fraction = count / self.total if self.total else 0
        self.share.configure(value=fraction)
        for key, value in self.values.items():
            value.set(shown(figure(self.result, key)))
        hint = ("長い数値は「結果をコピー」で全桁を確認できます。" if any(
            len(value.get()) > 21 for value in self.values.values()) else
            "時間は集計処理のみです。" if median_ms is None else
            f"時間は中央値を除く集計処理です。中央値は別に {median_ms:,.1f} ms。")
        self.status.set(f"該当率 {fraction:.2%}    ·    行を復元せずに集計しました。{hint}")

    def ordered(self):
        """The rows of a grouped result in the order the table shows them."""
        key, descending = self.order
        if key == "key":
            return sorted(self.result.items(), reverse=descending)
        return sorted(self.result.items(), key=lambda item: figure(item[1], key), reverse=descending)

    def sort_by(self, key):
        """Order the table by a column. A second click on the same column reverses it."""
        if self.result_by is None or not self.result:
            return
        self.order = (key, not self.order[1] if key == self.order[0] else key != "key")
        self.show_groups()

    def show_groups(self):
        self.view(True)
        self.table.delete(*self.table.get_children())
        for key, stats in self.ordered():
            self.table.insert("", "end", values=(f"{key:,}", *(
                shown(figure(stats, name)) for name, _ in COLUMNS)))
        count = sum(stats["count"] for stats in self.result.values())
        fraction = count / self.total if self.total else 0
        self.share.configure(value=fraction)
        self.status.set(f"{len(self.result):,} 種類    ·    該当率 {fraction:.2%}    ·    "
                        "見出しを押すと並べ替えます。「結果をコピー」で表計算ソフトに貼り付けられます。")

    def copy(self):
        if self.result_by is None:
            text = "\n".join(f"{label}\t{plain(figure(self.result, key))}" for key, label in FIELDS
                             if figure(self.result, key) is not None)
        else:
            with_dot = any("dot" in stats for stats in self.result.values())
            fields = [(key, label) for key, label in COLUMNS if key != "dot" or with_dot]
            lines = ["\t".join([self.result_by, *(label for _, label in fields)])]
            lines += ["\t".join([str(key), *(plain(figure(stats, name)) for name, _ in fields)])
                      for key, stats in self.ordered()]
            text = "\n".join(lines)
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status.set("集計結果をコピーしました。")


def main():
    root = tk.Tk()
    root.withdraw()
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TButton", font=(UI, 10), padding=(12, 5), width=0,
                    foreground=INK, background="#e7eff2")
    style.configure("Go.TButton", background=ACCENT, foreground="white", font=(UI, 10, "bold"))
    style.map("Go.TButton", background=[("active", "#005851"), ("disabled", "#dae4e5")],
              foreground=[("disabled", MUTED)])
    window = QueryWindow(root)
    root.wait_window(window)
    root.destroy()


if __name__ == "__main__":
    main()
