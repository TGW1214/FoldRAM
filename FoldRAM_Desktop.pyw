"""Windows desktop reader for FoldRAM. Run with Python 3.14 or later."""

import os
import random
import sys
import tkinter as tk
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns
from tkinter import filedialog, messagebox, ttk


MIB = 1 << 20
LENGTH = 256
ARCHIVES = [("FoldRAM", "*.fram"), ("すべてのファイル", "*.*")]
INK, MUTED, ACCENT = "#192e49", "#56657c", "#006d65"
UI = "Yu Gothic UI"


def amount(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:,} B" if unit == "B" else f"{n:,.2f} {unit}"
        n /= 1024


def unused(path):
    if os.path.lexists(path):
        raise FileExistsError("出力先にファイルがあります。新しい名前を指定してください。")
    return path


class Reader:
    """The executor's single worker owns the store for its entire lifetime."""

    store = None

    def open(self, path, budget, source=None, block_kib=64):
        if sys.version_info < (3, 14):
            raise RuntimeError("Python 3.14 以降で起動してください。")
        from foldram import Store, create
        if source:
            create(source, unused(path), block_size=block_kib * 1024)
        new = Store(path, cache_bytes=budget)
        try:
            result = path, path.stat().st_size, new.stats()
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

    def compare(self, path, mib):
        """Time separate readers without changing the preview's cache or hit counters."""
        from foldram import Store
        rng = random.Random(20261214)
        size = self.store.size
        length = min(4096, size)
        pages = size // length
        hot = round(2048 * .95)
        offsets = [length * rng.randrange(min(pages, 8 * MIB // length)) for _ in range(hot)]
        offsets.extend(length * rng.randrange(pages) for _ in range(2048 - hot))
        rng.shuffle(offsets)
        expected, results = None, []
        for limit in (0, mib):
            with Store(path, cache_bytes=limit * MIB) as reader:
                for _ in range(2):  # Discard the first pass's elapsed time and counters.
                    before = reader.stats()
                    crc = 0
                    start = perf_counter_ns()
                    for offset in offsets:
                        crc = zlib.crc32(reader.read_at(offset, length), crc)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if expected is not None and crc != expected:
                        raise ValueError("読み出したデータの CRC32 が一致しません。")
                    expected = crc
                after = reader.stats()
                hits = sum(after[k] - before[k] for k in ("hot_hits", "warm_hits"))
                misses = after["disk_reads"] - before["disk_reads"]
                results.append((elapsed, hits / (hits + misses)))
        return length, results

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

    def verify(self):
        digest = self.scan(self.store.verify)
        return f"検証済み    SHA-256   {digest}", self.stats()

    def export(self, path):
        self.scan(self.store.export, unused(path))
        return f"復元先   {path}", self.stats()

    def close(self):
        if self.store is not None:
            self.store.close()
            self.store = None


class Desktop:
    def __init__(self, root):
        self.root = root
        self.reader = Reader()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FoldRAM")
        self.path, self.busy, self.closing = None, False, False
        self.data, self.start, self.size = b"", 0, 0
        self.address = tk.StringVar(value="0")
        self.path_text = tk.StringVar(value="ファイルを選んでください")
        self.status = tk.StringVar(value="元ファイルを残したまま、新しい .fram ファイルを作成できます。")
        self.limit = tk.StringVar(value="16")
        self.block_kib = tk.StringVar(value="64")
        self.format = tk.StringVar(value="16進数")
        self.controls = []
        root.title("FoldRAM")
        root.configure(bg="white")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)
        ttk.Style().configure("TButton", font=(UI, 10), padding=(6, 3))
        head = tk.Frame(root, bg=INK, padx=18, pady=11)
        head.grid(row=0, sticky="ew")
        tk.Label(head, text="FoldRAM", bg=INK, fg="white", font=("Segoe UI", 17, "bold")).pack(side="left")
        tk.Label(head, text="キャッシュ上限（MiB）", bg=INK, fg="white", font=(UI, 10)).pack(side="left", padx=(30, 6))
        self.budget = ttk.Combobox(head, width=5, textvariable=self.limit, state="readonly",
                                   values=(0, 1, 4, 8, 16, 32, 64, 128, 256, 512))
        self.budget.pack(side="left")
        self.budget.bind("<<ComboboxSelected>>", lambda _: self.open(self.path) if self.path else None)
        tk.Label(head, text="作成単位（KiB）", bg=INK, fg="white", font=(UI, 10)).pack(side="left", padx=(18, 5))
        self.unit = ttk.Combobox(head, width=4, textvariable=self.block_kib, state="readonly",
                                 values=(4, 16, 64))
        self.unit.pack(side="left")
        self.button(head, "作成…", self.create, False, "right")
        self.button(head, "開く…", self.choose, False, "right")

        bar = self.row(1)
        self.button(bar, "閉じる", lambda: self.run("閉じています", self.reader.close, self.closed), side="right")
        self.button(bar, "別名で復元…", self.export, side="right")
        self.button(bar, "検証", lambda: self.run("検証中", self.reader.verify, self.report), side="right")
        self.button(bar, "速度比較", self.compare, side="right")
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

        tools = self.row(3)
        self.label(tools, "開始位置（バイト）", 10, INK).pack(side="left")
        self.offset = ttk.Entry(tools, textvariable=self.address, width=16, font=("Consolas", 11))
        self.offset.pack(side="left", padx=(6, 4))
        self.offset.bind("<Return>", lambda _: self.read())
        self.button(tools, "読み出す", self.read)
        self.previous = self.button(tools, "前へ", lambda: self.read(max(0, self.start - LENGTH)))
        self.next = self.button(tools, "次へ", lambda: self.read(self.start + LENGTH))
        mode = ttk.Combobox(tools, textvariable=self.format, values=("16進数", "UTF-8"), state="readonly", width=8)
        mode.pack(side="right")
        mode.bind("<<ComboboxSelected>>", lambda _: self.render())
        pane = tk.Frame(root, bg="#f2f6fa")
        pane.grid(row=4, sticky="nsew", padx=18, pady=(9, 6))
        scroller = ttk.Scrollbar(pane, orient="vertical")
        scroller.pack(side="right", fill="y")
        self.text = tk.Text(pane, font=("Consolas", 11), fg=INK, bg="#f2f6fa", wrap="char",
                            relief="flat", width=86, height=16, padx=12, pady=10,
                            state="disabled", yscrollcommand=scroller.set)
        self.text.pack(fill="both", expand=True)
        scroller.configure(command=self.text.yview)
        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.progress.grid(row=5, column=0, sticky="ew", padx=18)
        self.progress.grid_remove()
        ttk.Entry(root, textvariable=self.status, state="readonly", font=(UI, 10)).grid(
            row=6, sticky="ew", padx=18, pady=(3, 12))
        self.enable()
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), 460)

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

    def enable(self):
        for widget, needs_store in self.controls:
            off = self.busy or (needs_store and self.path is None)
            widget.configure(state="disabled" if off else "normal")
        self.budget.configure(state="disabled" if self.busy else "readonly")
        self.unit.configure(state="disabled" if self.busy else "readonly")
        self.offset.configure(state="disabled" if self.busy or not self.path else "normal")
        if not self.start:
            self.previous.configure(state="disabled")
        if self.start + LENGTH >= self.size:
            self.next.configure(state="disabled")

    def run(self, message, job, success, *args):
        if self.busy or self.closing:
            return
        self.busy = True
        self.enable()
        self.status.set(message + "…")
        self.progress.grid()
        self.progress.start(18)
        future = self.pool.submit(job, *args)

        def poll():
            if not future.done():
                self.root.after(35, poll)
                return
            self.progress.stop()
            self.progress.grid_remove()
            self.busy = False
            if self.closing:
                self.close()
                return
            try:
                success(future.result())
            except Exception as exc:
                if self.path:
                    self.limit.set(str(self.active_limit))
                self.status.set(f"処理に失敗しました。{exc}")
                messagebox.showerror("FoldRAM", str(exc), parent=self.root)
            self.enable()
        self.root.after(35, poll)

    def close(self):
        self.closing = True
        if self.busy:
            self.status.set("処理が終わり次第、終了します。")
            return
        self.pool.submit(self.reader.close)
        self.pool.shutdown(wait=False)
        self.root.destroy()

    def choose(self):
        path = filedialog.askopenfilename(parent=self.root, title="圧縮ファイルを開く", filetypes=ARCHIVES)
        if path:
            self.open(Path(path))

    def create(self):
        source = filedialog.askopenfilename(parent=self.root, title="圧縮するファイルを選ぶ")
        if source:
            path = filedialog.asksaveasfilename(parent=self.root, title="新しい圧縮ファイルを保存",
                initialfile=Path(source).name + ".fram", defaultextension=".fram",
                filetypes=ARCHIVES, confirmoverwrite=False)
            if path:
                self.open(Path(path), Path(source))

    def export(self):
        name = self.path.stem
        path = filedialog.asksaveasfilename(parent=self.root, title="復元するファイルの新しい名前",
            initialfile=Path(name).stem + ".restored" + Path(name).suffix, confirmoverwrite=False)
        if path:
            self.run("復元中", self.reader.export, self.report, Path(path))

    def open(self, path, source=None):
        self.run("作成中" if source else "読み込み中", self.reader.open, self.opened,
                 path, int(self.limit.get()) * MIB, source, int(self.block_kib.get()))

    def compare(self):
        if not self.size:
            self.status.set("空のファイルでは速度を比較できません。")
        elif not self.active_limit:
            self.status.set("速度を比較するにはキャッシュ上限を 1 MiB 以上にしてください。")
        else:
            self.run("キャッシュの効果を測定中", self.reader.compare, self.compared,
                     self.path, self.active_limit)

    def compared(self, result):
        length, ((base, cold_rate), (cached, rate)) = result
        summary = (f"キャッシュなし   {base:.2f} ms（命中率 {cold_rate:.1%}）\n"
                   f"上限 {self.active_limit} MiB   {cached:.2f} ms（命中率 {rate:.1%}）")
        self.status.set(summary.replace("\n", "    /    "))
        region = ("先頭 8 MiB から約 95%、残りは全域から読みます。"
                  if self.size > 8 * MIB else "ファイル全域を対象に読みます。")
        messagebox.showinfo("読み出し速度の比較", summary, parent=self.root,
                            detail=f"{length:,} バイトずつ 2,048 回。{region}\n"
                                   "同じ位置を 2 周し、2 周目を計測しました。CRC32 は一致しました。")

    def opened(self, result):
        self.path, self.stored, stats = result
        self.active_limit = stats["cache_bytes"] // MIB
        self.path_text.set(str(self.path))
        self.root.title(f"{self.path.name}   ·   FoldRAM")
        self.size = stats["size"]
        self.start, self.data = 0, b""
        self.address.set("0")
        self.render()
        self.report(("圧縮ファイルを開きました。", stats))
        if self.size:
            self.read(0)
        else:
            self.status.set("空のファイルです。")

    def closed(self, result):
        self.root.title("FoldRAM")
        self.path_text.set("ファイルを選んでください")
        self.address.set("0")
        self.path, self.size, self.data, self.start = None, 0, b"", 0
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
        hits = s["hot_hits"] + s["warm_hits"]
        total = hits + s["disk_reads"]
        hot, warm = s["hot_bytes"], s["warm_bytes"]
        metrics = [
            (amount(self.size), f"ブロック {s['block_size'] // 1024:,} KiB"),
            (amount(self.stored), f"元の {self.stored / self.size:.1%}" if self.size else "空のファイル"),
            (amount(hot + warm), f"展開 {amount(hot)}   圧縮 {amount(warm)}"),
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
        demo = Path(__file__).with_name("example.fram")
        if demo.is_file():
            app.format.set("UTF-8")
            app.open(demo)
    window.mainloop()
