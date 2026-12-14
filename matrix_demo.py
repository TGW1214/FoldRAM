"""Local CPU handwriting demo for a packed FoldRAM digit model."""
import math
from pathlib import Path
import sys
from time import perf_counter_ns
import tkinter as tk
from tkinter import messagebox

HERE = Path(__file__).resolve().parent
UI = "Yu Gothic UI"
INK, TEAL, MUTED = "#112e3f", "#006e64", "#506a78"
PAPER, PALE, MINT = "#f2f6f7", "#e0eeed", "#89e2cc"
BOARD = "#102a3b"
GRAY = tuple("#%02x%02x%02x" % tuple(v + round((255-v) * i / 255) for v in (16, 42, 59))
             for i in range(256))


def normalize(strokes):
    """Fit pen paths into a 20-pixel box, antialias and center by pixel mass."""
    points = [p for path in strokes for p in path]
    if not points:
        return None
    xs, ys = zip(*points)
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    if span < 6:
        return None
    # Draw at four samples per axis, including a 1.25 pixel pen radius.
    scale = 69 / span
    ox = 55.5 - (max(xs) + min(xs)) * scale / 2
    oy = 55.5 - (max(ys) + min(ys)) * scale / 2
    mask = bytearray(112 * 112)
    for path in strokes:
        x0, y0 = path[0][0] * scale + ox, path[0][1] * scale + oy
        for x, y in path:
            x1, y1 = x * scale + ox, y * scale + oy
            steps = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0)))
            for i in range(1, steps + 1):
                cx = round(x0 + (x1 - x0) * i / steps)
                cy = round(y0 + (y1 - y0) * i / steps)
                for dy in range(-5, 6):
                    half = math.isqrt(25 - dy * dy)
                    pos = (cy + dy) * 112 + cx
                    mask[pos-half:pos+half+1] = b"\1" * (2 * half + 1)
            x0, y0 = x1, y1
    counts = [0] * 784
    for i, value in enumerate(mask):
        if value:
            counts[(i // 448) * 28 + (i % 112) // 4] += 1
    mass = sum(counts)
    dx = round(13.5 - sum(i % 28 * v for i, v in enumerate(counts)) / mass)
    dy = round(13.5 - sum(i // 28 * v for i, v in enumerate(counts)) / mass)
    dx, dy = (max(-4, min(v, 4)) for v in (dx, dy))
    pixels = bytearray(784)
    for i, value in enumerate(counts):
        x, y = i % 28 + dx, i // 28 + dy
        if 0 <= x < 28 and 0 <= y < 28:
            pixels[28*y+x] = round(255 * value / 16)
    return bytes(pixels)


def softmax(logits):
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


def examples(data):
    result = [[] for _ in range(10)]
    for offset in range(0, len(data), 785):
        digit = data[offset]
        image = data[offset+1:offset+785]
        if digit > 9 or len(image) != 784:
            raise ValueError("サンプルが破損しています。")
        result[digit].append(image)
    if not all(result):
        raise ValueError("サンプルの数字が不足しています。")
    return result


class Demo:
    def __init__(self, root, model, samples, model_size):
        self.root, self.model, self.samples = root, model, samples
        self.strokes = []
        self.digit = None
        self.index = -1
        self.zoom = max(6, min(round(11 * root.winfo_fpixels("1i") / 96),
                               (root.winfo_screenheight() - 70) // 62,
                               (root.winfo_screenwidth() - 30) // 79))
        self.size = self.zoom * 28
        s = self.px
        root.title("FoldRAM Matrix   ·   手書き数字の判定")
        root.configure(bg=PAPER)
        root.resizable(False, False)
        head = tk.Frame(root, bg=INK, padx=s(22), pady=s(13))
        head.pack(fill="x")
        self.label(head, "FoldRAM", 22, "white", bold=True).pack(side="left")
        self.label(head, " Matrix", 22, MINT, bold=True).pack(side="left")
        self.view = None
        if (HERE / "measurements2" / "matrix" / "run3.json").is_file():
            self.results_button = self.button(head, "推論速度を比較", self.results, True)
            self.results_button.pack(side="right", padx=(s(16), 0))
        self.label(head, f"この PC の CPU    /    1 ビット重み    /    {model_size/1024:,.1f} KiB",
                   13, "#d6e8ed").pack(side="right")
        body = tk.Frame(root, bg=PAPER, padx=s(22), pady=s(16))
        body.pack(fill="both")
        self.label(body, "0 から 9 の数字を 1 つ描いてください", 21, bold=True).pack(anchor="w")
        self.label(body, "描き始めると見本が消え、ペンを離すたびに圧縮した重みで判定します。",
                   14, MUTED).pack(anchor="w", pady=(0, s(14)))
        left = tk.Frame(body, bg=PAPER)
        left.pack(side="left", anchor="n")
        self.board = tk.Canvas(left, bg=BOARD, highlightthickness=0, cursor="crosshair",
                               width=self.size, height=self.size)
        self.board.pack()
        self.board.bind("<ButtonPress-1>", self.start)
        self.board.bind("<B1-Motion>", self.move)
        self.board.bind("<ButtonRelease-1>", self.finish)
        controls = tk.Frame(left, bg=PAPER)
        controls.pack(fill="x", pady=(s(8), s(12)))
        self.source = self.label(controls, "", 13, MUTED)
        self.source.pack(side="left")
        self.button(controls, "消去", self.clear, True).pack(side="right")
        self.label(left, "MNIST の見本   ·   同じ数字で次の画像", 13, MUTED).pack(anchor="w")
        row = tk.Frame(left, bg=PAPER)
        row.pack(fill="x", pady=(s(4), 0))
        self.buttons = []
        for d in range(10):
            row.columnconfigure(d, weight=1, uniform="sample")
            button = self.button(row, str(d), lambda n=d: self.sample(n))
            button.grid(row=0, column=d, sticky="ew", padx=1)
            self.buttons.append(button)
            root.bind(str(d), lambda _, n=d: self.sample(n))
        root.bind("<Escape>", self.clear)

        panel = tk.Frame(body, bg="white", padx=s(20), pady=s(15))
        panel.pack(side="left", fill="both", expand=True, padx=(s(18), 0))
        top = tk.Frame(panel, bg="white")
        top.pack(fill="x")
        self.label(top, "推論結果", 17, bold=True).pack(side="left")
        self.timing = self.label(top, "", 14, TEAL, bold=True)
        self.timing.pack(side="right")
        result = tk.Frame(panel, bg="white")
        result.pack(fill="x", pady=(s(6), s(4)))
        self.winner = self.label(result, "—", 66, TEAL, bold=True)
        self.winner.pack(side="left", padx=(0, s(12)))
        self.note = self.label(result, "", 14, MUTED)
        self.note.pack(side="left")
        self.thumb = tk.Label(result, bg=BOARD, padx=0, pady=0, bd=0)
        self.thumb.pack(side="right")
        self.chart = tk.Canvas(panel, width=s(334), height=s(240), bg="white", highlightthickness=0)
        self.chart.pack(pady=(s(4), s(6)))
        self.label(panel, "右上は 28 × 28 の入力。時間は 1 枚の推論のみ。", 13, MUTED).pack(anchor="w")
        self.label(panel, "スコアは相対値で、数字以外にも反応します。", 13, MUTED).pack(anchor="w")
        footer = tk.Frame(root, bg=PAPER, padx=s(22))
        footer.pack(fill="x", pady=(0, s(16)))
        total = sum(map(len, samples))
        self.batch = self.button(footer, f"見本 {total} 枚を一括判定", self.run_batch, True)
        self.batch.configure(bg=TEAL, fg="white")
        self.batch.pack(side="left")
        self.summary = self.label(footer, "全見本での正解数と CPU 推論時間を確認できます。", 14, MUTED)
        self.summary.pack(side="left", padx=s(14))
        self.sample(7)

    def results(self):
        from matrix_results import Results
        if self.view is None or not self.view.winfo_exists():
            try:
                self.view = Results(self)
            except (ValueError, KeyError, OSError) as exc:
                messagebox.showerror("実測結果を開けません", str(exc), parent=self.root)
                return
        self.view.deiconify()
        self.view.lift()

    def px(self, n):
        return round(n * self.zoom / 11)

    def label(self, parent, text, size, color=INK, bold=False):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color, padx=0, pady=0,
                        font=(UI, -self.px(size), "bold" if bold else "normal"))

    def button(self, parent, text, command, clear=False):
        return tk.Button(parent, text=text, command=command, relief="flat", bd=0, cursor="hand2",
                         font=(UI, -self.px(14), "bold"), bg=PALE if clear else "white", fg=INK,
                         activebackground=MINT, activeforeground=INK,
                         padx=self.px(14) if clear else 0, pady=self.px(4))

    def photo(self, pixels, zoom, *, binary=False):
        image = tk.PhotoImage(master=self.root, width=28, height=28)
        colors = [GRAY[255 if p >= 128 else 0] if binary else GRAY[p] for p in pixels]
        image.put(" ".join("{" + " ".join(colors[i:i+28]) + "}" for i in range(0, 784, 28)))
        return image.zoom(zoom, zoom)

    def select(self, value):
        self.digit = value
        for i, button in enumerate(self.buttons):
            button.configure(bg=TEAL if i == value else "white", fg="white" if i == value else INK)

    def sample(self, digit):
        self.strokes.clear()
        group = self.samples[digit]
        self.index = (self.index + 1) % len(group) if self.digit == digit else 0
        self.select(digit)
        image = group[self.index]
        self.source.configure(text=f"正解  {digit}     ·     見本  {self.index + 1} / {len(group)}")
        self.board.delete("all")
        self.large = self.photo(image, self.zoom)
        self.board.create_image(0, 0, anchor="nw", image=self.large)
        self.classify(image)

    def clear(self, *_):
        self.strokes.clear()
        self.select(None)
        self.board.delete("all")
        self.source.configure(text="手書き入力")
        self.classify(None)

    def start(self, e):
        if self.digit is not None:
            self.clear()
        self.strokes.append([(e.x, e.y)])
        radius = self.size * 0.045
        self.board.create_oval(e.x-radius, e.y-radius, e.x+radius, e.y+radius, fill="white", outline="")

    def move(self, e):
        if not self.strokes:
            return
        point = tuple(max(0, min(self.size-1, v)) for v in (e.x, e.y))
        last = self.strokes[-1][-1]
        if point != last:
            self.board.create_line(*last, *point, fill="white", width=self.size * .09, capstyle="round")
            self.strokes[-1].append(point)

    def finish(self, e):
        self.move(e)
        if self.digit is None:
            self.classify(normalize(self.strokes))

    def classify(self, image):
        if image is None:
            winner, scores = None, [0] * 10
            self.timing.configure(text="")
            self.winner.configure(text="—")
            self.note.configure(text="入力待ち")
        else:
            start = perf_counter_ns()
            logits = self.model.predict(image)[0]
            ms = (perf_counter_ns() - start) / 1e6
            scores = softmax(logits)
            winner = max(range(10), key=scores.__getitem__)
            self.timing.configure(text=f"CPU   {ms:.3f} ms")
            self.winner.configure(text=str(winner))
            self.note.configure(text="最上位の候補\nSoftmax スコア")
        self.mini = self.photo(image or bytes(784), max(2, self.zoom // 4), binary=True)
        self.thumb.configure(image=self.mini)
        self.chart.delete("all")
        s = self.px
        for digit, score in enumerate(scores):
            y = 12 + digit * 24
            color = TEAL if digit == winner else MUTED
            font = ("Segoe UI", -s(14), "bold" if digit == winner else "normal")
            self.chart.create_text(s(5), s(y), text=str(digit), fill=color, font=font)
            self.chart.create_rectangle(s(24), s(y-4), s(254), s(y+4), fill="#edf2f4", width=0)
            if score:
                self.chart.create_rectangle(s(24), s(y-4), s(24+230*score), s(y+4),
                                            fill=TEAL if digit == winner else "#82b5b2", width=0)
            self.chart.create_text(s(332), s(y), anchor="e", font=font, fill=color,
                                   text=f"{score:.1%}" if winner is not None else "—")

    def run_batch(self):
        cases = [(i, image) for i, group in enumerate(self.samples) for image in group]
        images = b"".join(image for _, image in cases)
        start = perf_counter_ns()
        logits = self.model.predict(images)
        ms = (perf_counter_ns() - start) / 1e6
        good = sum(max(range(10), key=output.__getitem__) == label
                   for (label, _), output in zip(cases, logits, strict=True))
        self.summary.configure(text=f"正解  {good} / {len(cases)} 枚     ·     一括  {ms:.2f} ms"
                                    f"     ·     1 枚あたり  {ms/len(cases):.3f} ms")


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.withdraw()
    try:
        from foldmatrix import Model
        path = HERE / "digits.fmx"
        samples = examples((HERE / "digit_examples.bin").read_bytes())
        with Model(path) as model:
            Demo(root, model, samples, path.stat().st_size)
            root.deiconify()
            root.mainloop()
    except Exception as exc:
        messagebox.showerror("FoldRAM Matrix", f"起動できませんでした。\n{exc}", parent=root)
        root.destroy()


if __name__ == "__main__":
    main()
