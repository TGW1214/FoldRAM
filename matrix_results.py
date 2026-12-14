"""Read the three local benchmark runs and display comparable batch latencies."""
import hashlib
import json
from pathlib import Path
from statistics import median
import tkinter as tk

HERE = Path(__file__).resolve().parent
DATA = HERE / "measurements2" / "matrix"
MODES = ("CPU  1スレッド", "CPU  最大8スレッド", "GPU  計算のみ", "GPU  転送込み")
BATCHES = (1, 32, 256, 10000)
NAMES = dict(packed="1ビット直算", one_byte="同じ重み  ·  1バイト",
             bnn_f32="同じ重み  ·  FP32", bnn_f16="同じ重み  ·  FP16",
             fp32="通常モデル  ·  FP32", fp16="通常モデル  ·  FP16")
INK, TEAL, MUTED, BG = "#112e3f", "#006e64", "#506a78", "#f2f6f7"


def read_runs(directory=DATA):
    runs = [json.loads((directory / f"run{i}.json").read_text(encoding="utf-8"))
            for i in (1, 2, 3)]
    digest = hashlib.sha256((HERE / "digits.fmx").read_bytes()).hexdigest()
    for run in runs:
        if run["fmx_sha256"] != digest:
            raise ValueError("測定時のモデルと異なります。")
        for device in ("cpu", "gpu"):
            if not run[device]["checks"]["packed"]["identical_scores"]:
                raise ValueError("圧縮モデルの検証が完了していません。")
    return runs


def results(runs, mode, batch):
    def select(d):
        if mode < 2:
            key = "1t" if mode == 0 else "8t"
            if batch == 1:
                return d["cpu"]["consecutive"][key]
            return d["cpu"]["latency"][f"{key}_b{batch}"]
        return d["gpu"]["latency"][f"b{batch}"]["device" if mode == 2 else "round_trip"]
    tables = [select(d) for d in runs]
    return {k: median(t[k]["median_us"] for t in tables) for k in NAMES if k in tables[0]}


class Results(tk.Toplevel):
    def __init__(self, app):
        self.runs = read_runs()
        super().__init__(app.root)
        self.title("FoldRAM Matrix   ·   保存済みの実測結果")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.mode, self.batch = 2, 256
        s = self.s = app.px
        head = tk.Frame(self, bg=INK, padx=s(22), pady=s(14))
        head.pack(fill="x")
        app.label(head, "推論時間の比較", 21, "white", True).pack(side="left")
        app.label(head, "i7-14700F    /    RTX 5070 Ti    ·    MNIST", 14, "#bbebdf").pack(side="right")
        body = tk.Frame(self, bg=BG, padx=s(22), pady=s(16))
        body.pack()
        self.choices = []
        for title, options in (("測定条件", MODES), ("一括処理", [f"{n:,} 枚" for n in BATCHES])):
            row = tk.Frame(body, bg=BG)
            row.pack(fill="x", pady=(0,s(9)))
            app.label(row, title, 14, MUTED, True).pack(side="left", padx=(0,s(9)))
            buttons = []
            slot = len(self.choices)
            for i, text in enumerate(options):
                b = app.button(row, text, lambda p=slot,k=i:self.choose(p,k), True)
                b.pack(side="left", fill="x", expand=True, padx=s(2))
                buttons.append(b)
            self.choices.append(buttons)
        self.title_line = app.label(body, "", 19, TEAL, True)
        self.title_line.pack(anchor="w", pady=(s(10),s(8)))
        self.canvas = tk.Canvas(body, width=s(665), height=s(246), bg="white", highlightthickness=0)
        self.canvas.pack()
        self.detail = app.label(body, "", 14, MUTED)
        self.detail.pack(anchor="w",pady=(s(12),s(5)))
        app.label(body, "単位は1回あたりの時間。短いほど高速です。3回の独立測定から各中央値の中央値を表示。", 13,
                  MUTED).pack(anchor="w")
        app.label(body, "正解率はテスト1万枚で測定。「通常モデル」は別に学習した同じ層構成のモデルです。", 13,
                  MUTED).pack(anchor="w")
        self.paint()

    def choose(self, slot, index):
        if slot == 0:
            self.mode = index
            if index < 2 and self.batch == 10000:
                self.batch = 256
        else:
            self.batch = BATCHES[index]
        self.paint()

    def paint(self):
        for buttons, chosen in zip(self.choices, (self.mode, BATCHES.index(self.batch))):
            for i, b in enumerate(buttons):
                b.configure(bg=TEAL if i == chosen else "white", fg="white" if i == chosen else INK)
        self.choices[1][-1].configure(state="disabled" if self.mode < 2 else "normal")
        values = results(self.runs, self.mode, self.batch)
        ratio = values["bnn_f32"]/values["packed"]
        self.title_line.configure(text=f"同じ重みを FP32 に展開した場合と比較    ·    速度比 {ratio:.2f} 倍")
        c, s = self.canvas, self.s
        c.delete("all")

        def label(x,y,text,color=MUTED,anchor="w",bold=False):
            c.create_text(s(x), s(y), text=text, fill=color, anchor=anchor,
                          font=("Yu Gothic UI",-s(14),"bold" if bold else "normal"))

        label(14,21,"モデルと重みの形式")
        label(194,21,"処理時間")
        label(558,21,"マイクロ秒",anchor="e")
        label(650,21,"正解率",anchor="e")
        checks = self.runs[0]["cpu" if self.mode < 2 else "gpu"]["checks"]
        for i, (k, time) in enumerate(values.items()):
            y = 60+i*40
            color = TEAL if k == "packed" else INK
            label(14,y,NAMES[k],color,bold=k=="packed")
            c.create_rectangle(s(194),s(y-6),s(194+max(2,255*time/max(values.values()))),s(y+6),
                               fill=TEAL if k=="packed" else "#799eb1" if k.startswith("fp") else "#35566a",
                               width=0)
            label(558,y,f"{time:,.2f}",color,"e",True)
            label(650,y,f"{checks[k]['correct']/checks[k]['total']:.2%}",color,"e")
        note = ("同じモデルに1枚ずつ連続で入力。1ビット版の1枚処理には1スレッドを使います。"
                if self.batch == 1 else "1ビット版はCで画像を分担。入力の2値化と10個の出力値の計算を含みます。")
        if self.mode == 2:
            note = "GPU内の入力画像から10個の出力値まで。CUDA Graphの準備とCPU間の転送を除きます。"
        if self.mode == 3:
            note = "CPUから画像を送り、出力値をCPUに戻し、処理完了を待つまでの時間です。"
        self.detail.configure(text=note)
