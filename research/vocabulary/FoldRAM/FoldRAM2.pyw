"""Windows desktop reader for FoldRAM 2 snapshots and legacy FoldRAM files."""

import os
import random
import sys
import tkinter as tk
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from tkinter import filedialog, messagebox, ttk
from tkinter.font import Font


MIB = 1 << 20
LENGTH = 256
ARCHIVES = [("FoldRAM", ("*.frx", "*.fram", "*.frq")), ("読み出し用", "*.frx"),
            ("編集対応", "*.fram"), ("圧縮集計", "*.frq")]
ADAPTIVE_BUILDS = {"FRX   重複を再評価": "a", "FRX   境界も探索": "ab", "FRX   類似も探索": "abc",
                   "FRX   語句・語順も探索": "abcd", "FRX   学習辞書も探索": "abcd-train",
                   "FRX   学習効果を予測": "abcd-predict", "FRX   圧縮履歴から学習": "abcd-learn"}
FORMATS = {"FRX   高速読み出し": 0, **dict.fromkeys(ADAPTIVE_BUILDS, 0),
           "FRAM   編集用  4 KiB": 4,
           "FRAM   編集用  16 KiB": 16, "FRAM   編集用  64 KiB": 64}
WORKERS = {"自動": 0, "実測で調整": 0, **{str(n): n for n in (1, 2, 4, 8, 12, 16, 20)}}
DECISIONS = {"warmup": "初期測定", "probe_up": "増やして試す", "probe_down": "減らして試す",
             "hold": "維持", "accept": "採用", "restore": "元に戻す", "phase": "入力の変化",
             "pressure": "混雑を検知", "recover": "混雑解消", "settle": "移行中", "tail": "最終区間"}
POLICIES = {"LRU": "lru", "適応型": "adaptive"}
INK, MUTED, ACCENT = "#112e3f", "#4a6272", "#006e64"
TITLE = "FoldRAM 2"
UI = "Yu Gothic UI"


def amount(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:,} B" if unit == "B" else f"{n:,.2f} {unit}"
        n /= 1024


def build_summary(stats):
    """Report actual worker limits, including small files capped at one."""
    timing = f"作成 {stats['built_ms']:,.1f} ms"
    info = stats.get("build_info")
    if not info:
        return timing
    if "adaptive" in info:
        groups = info["adaptive"]["groups"]
        if info["adaptive"].get("mode") in ("abcd-train", "abcd-predict", "abcd-learn"):
            saved = sum(g["train_saved_bytes"] for g in groups)
            timing += f"  ·  ABCD比 {amount(saved)} 削減" if saved else "  ·  ABCDと同容量"
            if info["adaptive"]["mode"] in ("abcd-predict", "abcd-learn"):
                skipped = sum(t["status"] == "skipped" for g in groups for t in g["train_trials"])
                timing += f"  ·  学習省略 {skipped}回"
                if info["adaptive"]["mode"] == "abcd-learn":
                    history = info["adaptive"]["history"]
                    if history["status"] in ("saved", "unchanged"):
                        timing += f"  ·  履歴 {history['entries']}件"
                    else:
                        timing += "  ·  履歴更新なし（競合または書込エラー）"
        else:
            saved = sum(g["legacy_bytes"] - g["estimated_bytes"] for g in groups)
            timing += f"  ·  従来比 {amount(saved)} 削減" if saved else "  ·  従来と同容量"
    workers, tuning = info["workers"], info.get("tuning", {})
    if workers == 1:
        return timing + "  ·  直列"
    if not tuning:
        return timing + f"  ·  最大{workers}並列・計{info['threads_used']}スレッド"
    mode = "実測で調整" if stats["tuning_mode"] == "live" else "自動"
    first, last = tuning["initial_workers"], tuning["final_workers"]
    label = f"{first}→{last}" if first != last else str(last)
    if first == last and tuning["changes"]:
        label = f"最終{last}"
    return timing + f"  ·  {mode} {label}並列・{tuning['changes']}回調整"


def unused(path):
    if os.path.lexists(path):
        raise FileExistsError("出力先にファイルがあります。新しい名前を指定してください。")
    return path


class Cancelled(Exception):
    """Raised inside the worker when the user stops a long operation."""


NO_PARTIAL = "作りかけのファイルは残していません。"


class Meter:
    """Progress of one long operation. The worker reports, the window reads and may stop it."""

    def __init__(self, note=""):
        self.done = self.total = 0
        self.stop = False
        self.note = note
        self.started = perf_counter_ns()

    def __call__(self, done, total):
        if self.stop:
            raise Cancelled("処理を中止しました。" + self.note)
        self.done, self.total = done, total

    def summary(self):
        seconds = max((perf_counter_ns() - self.started) / 1e9, 1e-9)
        share = self.done / self.total if self.total else 0
        return share, (f"{share:.0%}   ·   {amount(self.done)} / {amount(self.total)}"
                       f"   ·   {self.done / MIB / seconds:,.0f} MiB/秒")


def archive_type(path, low_memory=False, cache_policy="lru", prefetch=False, cache_split="fixed"):
    if path.suffix.lower() == ".frx":
        from foldfast import Image
        return partial(Image, low_memory=low_memory, cache_policy=cache_policy, prefetch=prefetch,
                       cache_split=cache_split)
    if path.suffix.lower() == ".fram":
        from foldram import Store
        return Store
    raise ValueError("拡張子が .frx または .fram のファイルを選んでください。")


def measure(reader, offsets, length):
    crc = 0
    started = perf_counter_ns()
    for offset in offsets:
        data = reader.read_at(offset, length)
        if len(data) != length:
            raise ValueError("読み出したバイト数が一致しません。")
        crc = zlib.crc32(data, crc)
    return crc, (perf_counter_ns() - started) / 1e6


def benchmark(path, size, mib, low_memory=False, split_policy=None, first_pass=False):
    """Use the same offsets for all readers and preserve the preview cache."""
    frx = path.suffix.lower() == ".frx"
    budget = int(mib * MIB)
    readers = [(0, "lru", "fixed"), (budget, "lru", "fixed")]
    if frx and split_policy:
        readers[1] = (budget, split_policy, "fixed")
        readers.append((budget, split_policy, "auto"))
        if first_pass:
            readers = [readers[1], readers[2], readers[2]]
    elif frx:
        readers.append((budget, "adaptive", "fixed"))
    length = min(4096, size)
    pages = size // length
    traces = []
    focus = max(1, min(pages // 4, 8 * MIB // length))
    for name, hot in (("集中", round(2048 * .95)), ("全域ランダム", 0)):
        rng = random.Random(20261214)
        offsets = [length * rng.randrange(focus) for _ in range(hot)]
        offsets.extend(length * rng.randrange(pages) for _ in range(2048 - hot))
        rng.shuffle(offsets)
        traces.append((name, offsets))
    if first_pass:
        # The local trace uses the same offsets as bench_carry.py.
        focus = min(pages, 512 * 1024 // length)
        rng = random.Random(20261221)
        traces[0] = ("先頭に集中", [length * rng.randrange(focus) for _ in range(4096)])
    if frx and pages >= 8:
        # Revisit a working set after a one-pass scan, then shift it to the
        # opposite end of the file. Bound the trace even for a large budget.
        width = min(256, pages // 8, budget // length // 4)
        scan = min(5120, pages - 2 * width)
        mixed = []
        for start in (0, pages - width):
            zone = [length * (start + j) for j in range(width)]
            mixed.extend(zone * 3)
            mixed.extend(length * (width + j) for j in range(scan))
            mixed.extend(zone)
        traces.append(("走査と再訪", mixed))
    results = []
    for name, offsets in traces:
        expected, pair = None, []
        for column, (limit, policy, split) in enumerate(readers):
            archive = archive_type(path, low_memory, policy, cache_split=split)
            options = {"carry_pages": column == 2} if first_pass else {}
            started = perf_counter_ns()
            with archive(path, cache_bytes=limit, **options) as reader:
                if first_pass:
                    before = dict(hot_hits=0, warm_hits=0, disk_reads=0)
                else:
                    warmup_crc, _ = measure(reader, offsets, length)
                    before = reader.stats()
                crc, elapsed = measure(reader, offsets, length)
                if first_pass:
                    elapsed = (perf_counter_ns() - started) / 1e6
                after = reader.stats()
            if (not first_pass and warmup_crc != crc) or (expected is not None and crc != expected):
                raise ValueError("読み出したデータの CRC32 が一致しません。")
            expected = crc
            hits = sum(after[k] - before[k] for k in ("hot_hits", "warm_hits"))
            misses = after["disk_reads"] - before["disk_reads"]
            pair.append((elapsed, hits / max(1, hits + misses)))
        results.append((name, len(offsets), pair))
    return length, focus * length, results


class Reader:
    """The executor's single worker owns the store for its entire lifetime."""

    store = None
    server = None

    def open(self, path, budget, source=None, block_kib=0, low_memory=False,
             workers=0, cache_policy="lru", prefetch=False, tuning="static", progress=None, *,
             cache_split="fixed", adaptive=False):
        if sys.version_info < (3, 14):
            raise RuntimeError("Python 3.14 以降で起動してください。")
        archive = archive_type(path, low_memory, cache_policy, prefetch, cache_split)
        built_ms = None
        build_info = None
        if source:
            start = perf_counter_ns()
            if block_kib:
                from foldram import create
                create(source, unused(path), block_size=block_kib * 1024, progress=progress)
            else:
                from foldfast import build
                build_info = build(source, unused(path), workers=workers, tuning=tuning,
                                   progress=progress, adaptive=adaptive)
            built_ms = (perf_counter_ns() - start) / 1e6
        new = archive(path, cache_bytes=budget)
        try:
            result = path, path.stat().st_size, dict(new.stats(), built_ms=built_ms,
                                                      build_info=build_info, tuning_mode=tuning,
                                                      prefetch_requested=prefetch)
            self.close()
        except BaseException:
            new.close()
            raise
        self.store = new
        self.scanned = 0
        return result

    def preview(self, offset):
        if not 0 <= offset <= self.store.size:
            raise ValueError("指定した位置はファイルの範囲外です。")
        data = self.store.read_at(offset, min(LENGTH, self.store.size - offset))
        return offset, data, self.stats()

    def start(self, path, budget, low_memory=False, cache_policy="lru", prefetch=False,
              cache_split="fixed"):
        from foldserve import LocalFile
        self.stop()
        self.server = LocalFile(path, cache_bytes=budget, low_memory=low_memory,
                                cache_policy=cache_policy, prefetch=prefetch, cache_split=cache_split)
        try:
            return self.server.start()
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.server is not None:
            self.server.close()
            self.server = None

    def stats(self):
        stats = self.store.stats()
        # Verification and export bypass the preview cache.
        stats["disk_reads"] -= self.scanned
        return stats

    def scan(self, action, *args):
        before = self.store.stats()["disk_reads"]
        try:
            return action(*args)
        finally:
            self.scanned += self.store.stats()["disk_reads"] - before

    def find(self, pattern, after, progress=None):
        """Next place after `after` where the pattern begins. Starts over from the top once."""
        import foldfind
        place = self.scan(lambda: foldfind.find(
            self.store, pattern, after + 1, wrap=True, progress=progress))
        wrapped = place <= after
        if place < 0:
            return None, wrapped, None
        return place, wrapped, self.preview(place)

    def verify(self, progress=None):
        digest = self.scan(self.store.verify, progress)
        return f"検証済み    SHA-256   {digest}", self.stats()

    def export(self, path, progress=None):
        self.scan(self.store.export, unused(path), progress)
        return f"復元先   {path}", self.stats()

    def close(self):
        try:
            self.stop()
        finally:
            if self.store is not None:
                self.store.close()
                self.store = None


class Desktop:
    def __init__(self, root):
        self.root = root
        self.reader = Reader()
        self.build_info = None
        self.queries = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FoldRAM")
        self.path, self.busy, self.closing = None, False, False
        self.data, self.start, self.size = b"", 0, 0
        self.address = tk.StringVar(value="0")
        self.needle = tk.StringVar()
        self.hex = tk.BooleanVar(value=False)
        self.path_text = tk.StringVar(value="ファイルを選んでください")
        self.status = tk.StringVar(value="保存形式を選んで作成するか、既存の .frx または .fram を開いてください。")
        self.limit = tk.StringVar(value="16")
        self.low_memory = tk.BooleanVar(value=False)
        self.active_low = False
        self.prefetch = tk.BooleanVar(value=False)
        self.active_prefetch = False
        self.cache_split = tk.StringVar(value="fixed")
        self.active_split = "fixed"
        self.policy = tk.StringVar(value="LRU")
        self.active_policy = POLICIES[self.policy.get()]
        self.workers = tk.StringVar(value="自動")
        self.profile = tk.StringVar(value=next(iter(FORMATS)))
        self.format = tk.StringVar(value="16進数")
        self.url = tk.StringVar()
        self.controls = []
        root.title(TITLE)
        root.configure(bg="white")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=(UI, 10), padding=(12, 5), width=0,
                        foreground=INK, background="#edf2f6", borderwidth=0, relief="flat")
        style.map("TButton", background=[("pressed", "#c5d6e3"), ("active", "#dce7ee")])
        style.configure("Go.TButton", background=ACCENT, foreground="white")
        style.map("Go.TButton", background=[("disabled", "#c6d2d6"), ("pressed", "#004d49"),
                                             ("active", "#158679")])
        style.configure("TCombobox", padding=4, font=(UI, 10))
        style.configure("TEntry", padding=4)
        style.configure("Horizontal.TProgressbar", thickness=4, background=ACCENT)
        head = tk.Frame(root, bg=INK, padx=18, pady=11)
        head.grid(row=0, sticky="ew")
        tk.Label(head, text=TITLE, bg=INK, fg="white", font=("Segoe UI", 17, "bold")).pack(side="left")
        tk.Label(head, text="作成形式", bg=INK, fg="white", font=(UI, 10)).pack(side="left", padx=(24, 5))
        self.unit = ttk.Combobox(head, width=21, textvariable=self.profile, state="readonly",
                                 values=tuple(FORMATS), font=(UI, 10))
        self.unit.pack(side="left")
        self.unit.bind("<<ComboboxSelected>>", lambda _: self.enable())
        tk.Label(head, text="FRX 圧縮並列数", bg=INK, fg="white", font=(UI, 10)).pack(side="left", padx=(14, 5))
        self.parallel = ttk.Combobox(head, width=10, textvariable=self.workers,
                                     values=tuple(WORKERS), state="readonly", font=(UI, 10))
        self.parallel.pack(side="left")
        self.button(head, "開く…", self.choose, False, "right")
        self.button(head, "作成…", self.create, False, "right")
        self.button(head, "圧縮集計…", self.open_queries, False, "right").configure(style="Go.TButton")

        bar = self.row(1)
        settings = tk.Frame(bar, bg="white")
        settings.pack(side="top", fill="x", pady=(0, 10))
        self.label(settings, "キャッシュ上限（MiB）", 10, INK).pack(side="left", padx=(0, 5))
        # All fractional MiB choices are exact binary fractions.
        self.budget = ttk.Combobox(settings, width=7, textvariable=self.limit, state="readonly",
                                   values=(0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75,
                                           1, 4, 8, 16, 32, 64, 128, 256, 512))
        self.budget.pack(side="left")
        self.budget.bind("<<ComboboxSelected>>", self.change_cache)
        self.label(settings, "FRX 方式", 10, INK).pack(side="left", padx=(16, 5))
        self.cache_mode = ttk.Combobox(settings, width=7, textvariable=self.policy, state="readonly",
                                       values=tuple(POLICIES), font=(UI, 10))
        self.cache_mode.pack(side="left")
        self.cache_mode.bind("<<ComboboxSelected>>", self.change_cache)
        self.saver = tk.Checkbutton(settings, text="省メモリ", variable=self.low_memory,
            bg="white", activebackground="white", fg=INK, font=(UI, 10), command=self.change_cache)
        self.saver.pack(side="left", padx=(12, 0))
        self.prefetch_box = tk.Checkbutton(settings, text="先読み", variable=self.prefetch,
            bg="white", activebackground="white", fg=INK, font=(UI, 10), command=self.change_cache)
        self.prefetch_box.pack(side="left", padx=(6, 0))
        self.split_box = tk.Checkbutton(settings, text="自動配分", variable=self.cache_split,
            onvalue="auto", offvalue="fixed", bg="white", activebackground="white",
            fg=INK, font=(UI, 10), command=self.change_cache)
        self.split_box.pack(side="left", padx=(6, 0))
        self.build_note = self.label(settings, "", 9, ACCENT)
        self.build_note.pack(side="right")
        self.button(bar, "閉じる", lambda: self.run("閉じています", self.reader.close, self.closed), side="right")
        self.button(bar, "別名で復元…", self.export, side="right")
        self.button(bar, "検証", lambda: self.run("検証中", self.reader.verify, self.report, track=True),
                    side="right")
        self.button(bar, "速度比較", self.compare, side="right").configure(style="Go.TButton")
        self.history_button = self.button(bar, "並列履歴", self.show_history, side="right")
        self.kind = self.label(bar, "未選択", 10, ACCENT)
        self.kind.pack(side="left", padx=(0, 10))
        ttk.Entry(bar, textvariable=self.path_text, state="readonly", font=(UI, 10)).pack(
            side="left", fill="x", expand=True, padx=(0, 8))

        stats = self.row(2)
        self.metrics = []
        for i, title in enumerate(("元のサイズ", "保存サイズ", "キャッシュ使用量", "キャッシュ命中率")):
            stats.columnconfigure(i, weight=1, uniform="stats")
            self.label(stats, title).grid(row=0, column=i, sticky="w")
            value = self.label(stats, "—", 15, ACCENT)
            note = self.label(stats, " ")
            value.grid(row=1, column=i, sticky="w")
            note.grid(row=2, column=i, sticky="w")
            self.metrics.append((value, note))

        self.tools = tools = self.row(3)
        place = tk.Frame(tools, bg="white")
        place.pack(fill="x")
        self.label(place, "開始位置（バイト）", 10, INK).pack(side="left")
        self.offset = ttk.Entry(place, textvariable=self.address, width=16, font=("Consolas", 11))
        self.offset.pack(side="left", padx=(6, 4))
        self.offset.bind("<Return>", lambda _: self.read())
        self.button(place, "読み出す", self.read).configure(style="Go.TButton")
        self.previous = self.button(place, "前へ", lambda: self.read(max(0, self.start - LENGTH)))
        self.next = self.button(place, "次へ", lambda: self.read(self.start + LENGTH))
        mode = ttk.Combobox(place, textvariable=self.format, values=("16進数", "UTF-8"), state="readonly", width=8)
        mode.pack(side="right")
        mode.bind("<<ComboboxSelected>>", lambda _: self.render())
        self.prefetch_note = self.label(place, "", 9, ACCENT)
        self.prefetch_note.pack(side="right", padx=(5, 12))
        # The search has a line of its own, so the read-ahead note above keeps its room.
        finder = tk.Frame(tools, bg="white")
        finder.pack(fill="x", pady=(8, 0))
        self.label(finder, "検索", 10, INK).pack(side="left")
        self.search = ttk.Entry(finder, textvariable=self.needle, width=28, font=("Consolas", 11))
        self.search.pack(side="left", padx=(6, 4))
        self.search.bind("<Return>", lambda _: self.find_next())
        self.as_hex = tk.Checkbutton(finder, text="16進", variable=self.hex, bg="white",
                                     activebackground="white", fg=INK, font=(UI, 10))
        self.as_hex.pack(side="left")
        self.button(finder, "次を探す", self.find_next)
        self.split_note = self.label(finder, "", 9, ACCENT)
        self.split_note.pack(side="right")
        self.pane = pane = tk.Frame(root, bg="#f2f6fa")
        pane.grid(row=4, sticky="nsew", padx=18, pady=(9, 6))
        scroller = ttk.Scrollbar(pane, orient="vertical")
        scroller.pack(side="right", fill="y")
        self.text = tk.Text(pane, font=("Consolas", 11), fg=INK, bg="#f2f6fa", wrap="char",
                            relief="flat", width=86, height=16, padx=12, pady=10,
                            state="disabled", yscrollcommand=scroller.set)
        self.text.pack(fill="both", expand=True)
        scroller.configure(command=self.text.yview)
        self.results = tk.Frame(root, bg="white")
        self.results.grid(row=3, rowspan=2, sticky="nsew", padx=18, pady=(8, 2))
        self.results.grid_remove()
        self.history = tk.Frame(root, bg="white")
        self.history.grid(row=3, rowspan=2, sticky="nsew", padx=18, pady=(8, 2))
        self.history.grid_remove()
        transfer = self.row(5)
        self.state = self.label(transfer, "配信停止中", 10)
        self.state.pack(side="left", padx=(0, 12))
        self.serve = self.button(transfer, "このPCで配信", self.toggle, side="right")
        self.copy = self.button(transfer, "URLをコピー", self.copy_url, side="right")
        self.local = ttk.Entry(transfer, textvariable=self.url, state="readonly", font=("Consolas", 10))
        self.hint = self.label(transfer, "配信中だけ、このPCの別アプリから読み出せます。")
        self.hint.pack(side="left", fill="x", expand=True)
        self.working = tk.Frame(root, bg="white")
        self.working.grid(row=6, column=0, sticky="ew", padx=18)
        self.working.grid_remove()
        self.meter = None
        self.stopper = ttk.Button(self.working, text="中止", command=self.cancel)
        self.progress = ttk.Progressbar(self.working, mode="indeterminate")
        self.progress.pack(side="left", fill="x", expand=True)
        ttk.Entry(root, textvariable=self.status, state="readonly", font=(UI, 10)).grid(
            row=7, sticky="ew", padx=18, pady=(8, 14))
        self.enable()
        root.update_idletasks()
        height = min(root.winfo_reqheight(), max(540, root.winfo_screenheight() - 110))
        # Reserve room for the build timing and worker counts at the current DPI.
        note_width = Font(root=root, font=(UI, 9)).measure("作成 123,456.0 ms  ·  実測で調整 20→16並列・123回調整")
        width = max(root.winfo_reqwidth(), settings.winfo_reqwidth() + note_width + 48)
        root.minsize(width, min(height, round(root.winfo_reqheight() * .85)))
        root.geometry(f"{width}x{height}")

    def row(self, n):
        frame = tk.Frame(self.root, bg="white")
        frame.grid(row=n, padx=18, pady=(12, 0), sticky="ew")
        return frame

    @staticmethod
    def label(parent, value, size=9, color=MUTED):
        return tk.Label(parent, text=value, font=(UI, size), fg=color, bg="white", padx=0, pady=0)

    def button(self, parent, title, action, needs_store=True, side="left"):
        widget = ttk.Button(parent, text=title, command=action)
        widget.pack(side=side, padx=3)
        self.controls.append((widget, needs_store))
        return widget

    def change_cache(self, event=None):
        if self.path and (float(self.limit.get()) != self.active_limit or
                          self.path.suffix.lower() == ".frx" and (
                              POLICIES[self.policy.get()] != self.active_policy or
                              self.prefetch.get() != self.active_prefetch or
                              self.cache_split.get() != self.active_split or
                              self.low_memory.get() != self.active_low)):
            self.open(self.path)
        else:
            self.enable()

    def enable(self):
        for widget, needs_store in self.controls:
            off = self.busy or (needs_store and self.path is None)
            widget.configure(state="disabled" if off else "normal")
        self.budget.configure(state="disabled" if self.busy else "readonly")
        self.unit.configure(state="disabled" if self.busy else "readonly")
        self.parallel.configure(state="disabled" if self.busy or FORMATS[self.profile.get()] else "readonly")
        if not self.build_info or not self.build_info.get("tuning", {}).get("trace"):
            self.history_button.configure(state="disabled")
        legacy = self.path and self.path.suffix.lower() != ".frx"
        off = self.busy or legacy or not float(self.limit.get())
        self.cache_mode.configure(state="disabled" if off else "readonly")
        self.saver.configure(state="disabled" if self.busy or legacy else "normal")
        self.prefetch_box.configure(state="disabled" if off or self.low_memory.get() else "normal")
        self.split_box.configure(state="disabled" if off else "normal")
        if not self.url.get():
            self.copy.configure(state="disabled")
        self.offset.configure(state="disabled" if self.busy or not self.path else "normal")
        self.search.configure(state="disabled" if self.busy or not self.path else "normal")
        self.as_hex.configure(state="disabled" if self.busy or not self.path else "normal")
        if not self.start:
            self.previous.configure(state="disabled")
        if self.start + LENGTH >= self.size:
            self.next.configure(state="disabled")

    def run(self, message, job, success, *args, track=False):
        """Run a job on the worker. A tracked job reports to a Meter and can be stopped.

        Pass track=True, or the sentence to add when the user stops the job.
        """
        if self.busy or self.closing:
            return
        self.busy = True
        self.enable()
        self.status.set(message + "…")
        meter = self.meter = Meter(track if isinstance(track, str) else "") if track else None
        if meter:
            self.progress.configure(mode="determinate", maximum=1, value=0)
            self.stopper.configure(state="normal")
            self.stopper.pack(side="right", padx=(8, 0))
            future = self.pool.submit(job, *args, progress=meter)
        else:
            # start() moves the bar one unit per tick, so a range of 1 left by a
            # tracked job would make it jump from end to end.
            self.progress.configure(mode="indeterminate", maximum=100)
            self.progress.start(18)
            future = self.pool.submit(job, *args)
        self.working.grid()

        def poll():
            if not future.done():
                if meter and meter.total and not meter.stop:
                    share, detail = meter.summary()
                    self.progress.configure(value=share)
                    self.status.set(f"{message}…   {detail}")
                self.root.after(35, poll)
                return
            self.progress.stop()
            self.stopper.pack_forget()
            self.working.grid_remove()
            self.busy = False
            self.meter = None
            if self.closing:
                self.close()
                return
            try:
                success(future.result())
            except Exception as exc:
                if self.path:
                    self.limit.set(f"{self.active_limit:g}")
                    if self.path.suffix.lower() == ".frx":
                        self.low_memory.set(self.active_low)
                        self.prefetch.set(self.active_prefetch)
                        self.cache_split.set(self.active_split)
                        self.policy.set(next(k for k, v in POLICIES.items() if v == self.active_policy))
                if isinstance(exc, Cancelled):
                    self.status.set(str(exc))
                else:
                    self.status.set(f"処理に失敗しました。{exc}")
                    messagebox.showerror(TITLE, str(exc), parent=self.root)
            self.enable()
        self.root.after(35, poll)

    def cancel(self):
        if self.meter is not None and not self.meter.stop:
            self.meter.stop = True
            self.stopper.configure(state="disabled")
            self.status.set("中止しています…")

    def close(self):
        self.closing = True
        if self.busy:
            if self.meter is not None:
                # Nothing of an unfinished file is kept, so leaving need not wait for it.
                self.cancel()
                self.status.set("処理を中止して終了します。")
            else:
                self.status.set("処理が終わり次第、終了します。")
            return
        self.busy = True
        self.enable()
        self.status.set("処理を終えてファイルを閉じています。")
        if self.queries is not None and self.queries.winfo_exists():
            self.queries.close()
        future = self.pool.submit(self.reader.close)

        def finish():
            if not future.done() or (self.queries is not None and self.queries.winfo_exists()):
                self.root.after(30, finish)
                return
            self.pool.shutdown(wait=False)
            self.root.destroy()
        finish()

    def toggle(self):
        if self.url.get():
            self.run("配信停止中", self.reader.stop, self.serving)
        else:
            self.run("配信準備中", self.reader.start, self.serving, self.path, int(self.active_limit * MIB),
                     self.active_low, self.active_policy, self.active_prefetch, self.active_split)

    def serving(self, url):
        self.url.set(url or "")
        self.local.pack_forget()
        self.hint.pack_forget()
        if url:
            self.state.configure(text="このPCで配信中", fg=ACCENT)
            self.serve.configure(text="配信を停止")
            self.local.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.status.set("このPCのアプリでURLを開けます。ファイル、キャッシュ、先読み、省メモリ設定の変更で配信を終了します。")
        else:
            self.state.configure(text="配信停止中", fg=MUTED)
            self.serve.configure(text="このPCで配信")
            self.hint.pack(side="left", fill="x", expand=True)
            self.status.set("配信を停止しました。")

    def copy_url(self):
        if self.url.get():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.url.get())
            self.status.set("このPC専用のURLをコピーしました。")

    def choose(self):
        path = filedialog.askopenfilename(parent=self.root, title="圧縮ファイルを開く", filetypes=ARCHIVES)
        if path:
            self.open(Path(path))

    def create(self):
        ext = ".fram" if FORMATS[self.profile.get()] else ".frx"
        source = filedialog.askopenfilename(parent=self.root, title="圧縮するファイルを選ぶ")
        if source:
            path = filedialog.asksaveasfilename(parent=self.root, title="新しい圧縮ファイルを保存",
                initialfile=Path(source).name + ext, defaultextension=ext,
                filetypes=[("FoldRAM", "*" + ext)], confirmoverwrite=False)
            if path:
                if Path(path).suffix.lower() != ext:
                    messagebox.showerror(TITLE, f"作成形式に合わせて末尾に {ext} を付けてください。", parent=self.root)
                    return
                self.open(Path(path), Path(source))

    def export(self):
        name = self.path.stem
        path = filedialog.asksaveasfilename(parent=self.root, title="復元するファイルの新しい名前",
            initialfile=Path(name).stem + ".restored" + Path(name).suffix, confirmoverwrite=False)
        if path:
            self.run("復元中", self.reader.export, self.report, Path(path), track=NO_PARTIAL)

    def open_queries(self, path=None):
        from foldquery_ui import QueryWindow
        if self.queries is None or not self.queries.winfo_exists():
            self.queries = QueryWindow(self.root, path)
        else:
            self.queries.deiconify()
            self.queries.lift()
            if path:
                self.queries.load(path)

    def open(self, path, source=None):
        if path.suffix.lower() == ".frq":
            self.open_queries(path)
            return
        if self.url.get():
            def stopped(_):
                self.serving(None)
                self.open(path, source)
            self.run("配信停止中", self.reader.stop, stopped)
            return
        adaptive = ADAPTIVE_BUILDS.get(self.profile.get(), False) if source else False
        load = partial(self.reader.open, cache_split=self.cache_split.get(), adaptive=adaptive)
        self.run("作成中" if source else "読み込み中", load, self.opened,
                 path, int(float(self.limit.get()) * MIB), source, FORMATS[self.profile.get()], self.low_memory.get(),
                 WORKERS[self.workers.get()], POLICIES[self.policy.get()], self.prefetch.get(),
                 "live" if self.workers.get() == "実測で調整" else "static",
                 track=NO_PARTIAL if source else False)

    def show_history(self):
        """Display decisions from this session's build, never a saved archive."""
        self.tools.grid_remove()
        self.pane.grid_remove()
        self.results.grid_remove()
        frame = self.history
        frame.grid()
        for widget in frame.winfo_children():
            widget.destroy()
        header = tk.Frame(frame, bg="white")
        header.pack(fill="x", pady=(0, 8))
        ttk.Button(header, text="プレビューに戻る", command=self.show_preview).pack(side="right")
        self.label(header, "圧縮時の並列履歴", 13, INK).pack(side="left")
        info = self.build_info
        self.label(header, f"最大{info['workers']}並列　圧縮に参加したスレッド数 {info['threads_used']}").pack(
            side="left", padx=16)
        self.label(frame, "CPU使用率は全論理プロセッサに対する割合です。次の上限が変わった区間を緑で示します。").pack(
            side="bottom", anchor="w", pady=(6, 0))
        columns = ("処理位置（MiB）", "速度（MiB/s）", "FoldRAMのCPU", "PC全体のCPU", "並列上限", "次の上限", "判断")
        scroll = ttk.Scrollbar(frame, orient="vertical")
        scroll.pack(side="right", fill="y")
        font_height = Font(root=self.root, font=(UI, 10)).metrics("linespace")
        ttk.Style().configure("History.Treeview", font=(UI, 10), rowheight=font_height + 8)
        table = ttk.Treeview(frame, columns=columns, show="headings", height=6,
                             style="History.Treeview", yscrollcommand=scroll.set)
        scroll.configure(command=table.yview)
        table.pack(fill="both", expand=True)
        table.tag_configure("changed", background="#e1f3ef", foreground="#005547")
        for col in columns:
            table.heading(col, text=col)
            table.column(col, width=110, anchor="center")
        for row in info["tuning"]["trace"]:
            cpu, system = row["cpu_pct"], row["system_pct"]
            values = (f"{row['end_mib']:,.1f}", f"{row['mib_s']:,.1f}",
                      "—" if cpu is None else f"{cpu:.1f}%", "—" if system is None else f"{system:.1f}%",
                       row["workers"], row["next_workers"], DECISIONS.get(row["action"], row["action"]))
            table.insert("", "end", values=values,
                         tags=("changed",) if row["workers"] != row["next_workers"] else ())
        dropped = info["tuning"].get("trace_dropped", 0)
        omitted = f"途中の{dropped}区間は省略しました。" if dropped else ""
        self.status.set(omitted + "今回の作成中に記録した値です。履歴は圧縮ファイルに保存されません。")

    def compare(self, first_pass=False):
        if self.busy:
            return
        first_pass = first_pass and self.active_split == "auto"
        if not self.size:
            self.status.set("空のファイルでは速度を比較できません。")
        elif not self.active_limit:
            self.status.set("速度を比較するにはキャッシュ上限に 0 より大きい値を選んでください。")
        else:
            self.run("同じ読み出し位置でキャッシュの効果を測定中", benchmark,
                     partial(self.compared, first_pass=first_pass),
                     self.path, self.size, self.active_limit, self.active_low,
                     self.active_policy if self.active_split == "auto" else None, first_pass)

    def compared(self, result, first_pass=False):
        length, focus, pairs = result
        self.history.grid_remove()
        self.tools.grid_remove()
        self.pane.grid_remove()
        self.results.grid()
        frame = self.results
        for widget in frame.winfo_children():
            widget.destroy()
        frx = self.path.suffix.lower() == ".frx"
        title = f"読み出し速度の比較    ·    上限 {self.active_limit:g} MiB"
        if frx:
            title += "    ·    先読みなし"
            if self.active_split == "auto":
                title += "・適応型" if self.active_policy == "adaptive" else "・LRU"
        self.label(frame, title, 13, INK).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        header = (("読み出し位置", "キャッシュなし", "LRU", "適応型", "適応型の速度比") if frx
                  else ("読み出し位置", "キャッシュなし", "キャッシュあり", "速度比"))
        if frx and self.active_split == "auto":
            header = ("読み出し位置", "キャッシュなし", "固定配分", "自動配分", "自動の速度比")
            if first_pass:
                header = ("読み出し位置", "固定配分", "自動・破棄", "自動・引継ぎ", "引継ぎの速度比")
            ttk.Button(frame, text="2周目を比較" if first_pass else "初回を比較",
                       command=partial(self.compare, not first_pass)).grid(row=0, column=3, sticky="e")
        columns = len(header)
        ttk.Button(frame, text="プレビューに戻る", command=self.show_preview).grid(
            row=0, column=columns-1, sticky="e", pady=(0, 4))
        frame.columnconfigure(4, weight=0, uniform="")
        for column, title in enumerate(header):
            frame.columnconfigure(column, weight=1, uniform="bench")
            self.label(frame, title, 10).grid(row=1, column=column, sticky="w")
        for i, (name, count, pair) in enumerate(pairs):
            row = 2 + i * 3
            ttk.Separator(frame).grid(row=row, column=0, columnspan=columns, sticky="ew", pady=3)
            self.label(frame, name, 11, INK).grid(row=row + 1, column=0, sticky="w")
            self.label(frame, f"{count:,} 回").grid(row=row + 2, column=0, sticky="w")
            for col, (ms, rate) in enumerate(pair, 1):
                self.label(frame, f"{ms:,.2f} ms", 11, INK).grid(row=row + 1, column=col, sticky="w")
                self.label(frame, f"命中率 {rate:.1%}").grid(row=row + 2, column=col, sticky="w")
            speed = pair[-2][0] / max(pair[-1][0], 1e-9)
            self.label(frame, f"{speed:.2f} 倍", 12, ACCENT if speed >= 1 else "#975121").grid(
                row=row + 1, column=columns-1, sticky="w")
        note = f"1 回 {length:,} バイト。同じ順序の 2 周目を計測。集中では約 95% を先頭 {amount(focus)} から読みます。"
        if first_pass:
            note = f"1 回 {length:,} バイト。開き直しから初回を計測。「先頭に集中」は先頭 {amount(focus)} を使います。"
        if len(pairs) == 3:
            note += "\n走査と再訪では、連続して読んだ後に元の範囲を再読し、よく使う範囲を先頭から末尾へ移します。"
        self.label(frame, note).grid(row=2+len(pairs)*3, column=0, columnspan=columns, sticky="w", pady=(2, 0))
        faster = "適応型が LRU より" if frx else "キャッシュありが"
        if frx and self.active_split == "auto":
            faster = "自動配分が固定配分より"
            if first_pass:
                faster = "引継ぎが破棄より"
        self.status.set(f"CRC32 は全条件で一致。1 倍を超えると{faster}高速です。上部の統計はプレビュー専用です。")

    def show_preview(self):
        self.history.grid_remove()
        self.results.grid_remove()
        self.tools.grid()
        self.pane.grid()

    def opened(self, result):
        same_file = self.path == result[0]
        self.path, self.stored, stats = result
        self.show_preview()
        self.active_low = stats.get("low_memory", False)
        self.active_policy = stats.get("cache_policy", "lru")
        frx = self.path.suffix.lower() == ".frx"
        self.active_prefetch = frx and stats.get("prefetch_requested", False)
        self.active_split = stats.get("cache_split", "fixed")
        kind = "FRX  読み出し用" if frx else "FRAM  編集対応"
        if stats.get("built_ms") is not None:
            self.build_info = stats.get("build_info")
            self.build_note.configure(text=build_summary(stats))
        elif not same_file:
            self.build_info = None
            self.build_note.configure(text="")
        self.kind.configure(text=kind)
        self.active_limit = stats["cache_bytes"] / MIB
        self.path_text.set(str(self.path))
        self.root.title(f"{self.path.name}   ·   {TITLE}")
        self.size = stats["size"]
        self.start, self.data = (self.start if same_file and self.start < self.size else 0), b""
        self.address.set(str(self.start))
        self.render()
        self.report(("圧縮ファイルを開きました。", stats))
        if self.size:
            self.read(self.start)
        else:
            self.status.set("空のファイルです。")

    def closed(self, result):
        self.serving(None)
        self.show_preview()
        self.root.title(TITLE)
        self.kind.configure(text="未選択")
        self.build_info = None
        self.build_note.configure(text="")
        self.path_text.set("ファイルを選んでください")
        self.address.set("0")
        self.path, self.size, self.data, self.start = None, 0, b"", 0
        self.active_low = False
        self.active_prefetch = False
        self.prefetch_note.configure(text="")
        self.active_split = "fixed"
        self.split_note.configure(text="")
        for label, note in self.metrics:
            label.configure(text="—")
            note.configure(text=" ")
        self.render()
        self.status.set("ファイルを閉じ、キャッシュを解放しました。")

    def read(self, offset=None):
        if self.busy or not self.path:
            return
        if offset is None:
            try:
                raw = self.address.get().strip()
                offset = int(raw, 16 if raw.lower().startswith("0x") else 10)
            except ValueError:
                self.status.set("位置には整数を入力してください。16進数には 0x を付けます。")
                return
        self.run("読み出し中", self.reader.preview, self.previewed, offset)

    def find_next(self):
        """Jump to the next place where the text in the search box occurs in the original bytes."""
        if self.busy or not self.path:
            return
        text = self.needle.get()
        try:
            # Text is searched as typed, also when it begins with 0x. Bytes need the tick.
            pattern = (bytes.fromhex(text[2:] if text[:2].lower() == "0x" else text) if self.hex.get()
                       else text.encode("utf-8"))
            if not pattern:
                raise ValueError
        except ValueError:
            self.status.set("探す文字を入力してください。「16進」にチェックを入れると、0d 0a のようなバイト列を探せます。")
            self.search.focus_set()
            return
        self.run("検索中", self.reader.find, self.found, pattern, self.start,
                 track="表示中の位置は変わっていません。")

    def found(self, result):
        place, wrapped, preview = result
        if place is None:
            self.status.set("見つかりませんでした。ファイルは復元せずに調べました。")
            return
        only = wrapped and place == self.start
        self.previewed(preview)
        if only:
            self.status.set("ほかには見つかりませんでした。表示中の位置が唯一の一致です。")
        else:
            again = "末尾まで見つからなかったので、先頭から探し直しました。" if wrapped else ""
            self.status.set(f"位置 {place:,} で見つかりました。{again}もう一度押すと次を探します。")

    def previewed(self, result):
        self.start, self.data, stats = result
        self.address.set(str(self.start))
        self.render()
        self.report((f"位置 {self.start:,} から {len(self.data):,} バイトを読み出しました。", stats))

    def render(self):
        if self.format.get() == "UTF-8":
            content = self.data.decode("utf-8", "replace").replace("\x00", "·")
        else:
            lines = []
            for i in range(0, len(self.data), 16):
                part = self.data[i:i + 16]
                text = "".join(chr(b) if 32 <= b < 127 else "." for b in part)
                lines.append(f"{self.start + i:012X}  {part.hex(' '):47}  {text}")
            content = "\n".join(lines)
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.text.configure(state="disabled")

    def report(self, result):
        status, s = result
        self.status.set(status)
        prediction = s.get("prefetch", {})
        note = ""
        if prediction.get("enabled"):
            reserved = amount(prediction["reserved_bytes"])
            note = f"先読み枠 {reserved}　利用 {prediction['hits']:,} / 予測 {prediction['submitted']:,} ページ"
        elif self.active_prefetch:
            reason = {"low_memory": "省メモリ設定", "cache": "キャッシュ容量不足",
                      "native": "拡張なし", "small": "小さいファイル"}
            note = f"先読み停止中（{reason.get(prediction.get('reason'), '利用不可')}）"
        self.prefetch_note.configure(text=note)
        split = ""
        if s.get("cache_split") == "auto" and s["cache_bytes"]:
            slots = s["allocation"]
            split = (f"辞書 {slots['dictionary_slots']:,} 枠・ページ {slots['page_slots']:,} 枠"
                     f"・配分変更 {slots['changes']:,} 回")
        self.split_note.configure(text=split)
        hits = s["hot_hits"] + s["warm_hits"]
        total = hits + s["disk_reads"]
        hot, warm = s["hot_bytes"], s["warm_bytes"]
        kind = "辞書" if self.path.suffix.lower() == ".frx" else "圧縮"
        cache = f"展開 {amount(hot)}   {kind} {amount(warm)}"
        if not s["cache_bytes"]:
            cache = "キャッシュなし"
        elif s.get("adaptive"):
            info = s["adaptive"]
            cache = f"新規 {info['recent_pages']:,}・保護 {info['protected_pages']:,} ページ"
        metrics = [
            (amount(self.size), f"ブロック {s['block_size'] // 1024:,} KiB"),
            (amount(self.stored), f"元の {self.stored / self.size:.1%}" if self.size else "空のファイル"),
            (amount(hot + warm), cache),
            (f"{hits / total:.1%}" if total else "—", f"{hits:,} / {total:,} ブロック"),
        ]
        for (label, note), (value, info) in zip(self.metrics, metrics):
            label.configure(text=value)
            note.configure(text=info)


if __name__ == "__main__":
    window = tk.Tk()
    app = Desktop(window)
    if len(sys.argv) > 1:
        app.open(Path(sys.argv[1]))
    else:
        demo = Path(__file__).with_name("example.frx")
        if demo.is_file():
            app.format.set("UTF-8")
            app.open(demo)
    window.mainloop()
