# FoldRAM 2

[English](#english) · [日本語](#日本語) · [Download for Windows x64](https://github.com/TGW1214/FoldRAM/releases/download/v2.0.0/FoldRAM2.zip)

## English

FoldRAM lets you read a range of bytes from a compressed file without unpacking the whole file first. For example, you can jump to the last line of a log or seek into a video. The Windows app and Python library keep frequently read pages in RAM. You choose the cache size. FoldRAM leaves Windows memory settings unchanged.

### Try the sample

1. Install 64-bit Python 3.14 with Tcl/Tk and SQLite. Make sure `python.exe` is on your PATH.
2. Extract [FoldRAM2.zip](https://github.com/TGW1214/FoldRAM/releases/download/v2.0.0/FoldRAM2.zip) and run `Start_FoldRAM2.cmd`. The app opens `example.frx`, a compressed copy of a 16 MiB synthetic log.
3. Click **速度比較** (Compare speed) to run the same reads with and without the cache. Try **省メモリ（FRX）** (Low memory) to map only the index and read compressed pages from the file on demand.

The desktop interface is in Japanese. To try your own file, click **作成…** (Create), select the input and choose a new output path. Click **検証** (Verify) to check the entire file or **別名で復元…** (Restore as) to write the original bytes to a new file.

**Keep your originals.** This is a prototype. Each archive stores the contents of one file. It does not encrypt data or preserve timestamps, permissions or folder structure.

### Choose a format

| Format | Best for | How it works |
|---|---|---|
| `.frx` | Read-only snapshots, logs and other data you revisit | Stores identical 4 KiB pages once. An index maps byte offsets to pages. Repeated reads can use cached, decoded pages. |
| `.fram` | Files you update or append to | Supports block writes through [Python or the CLI](foldram.py). The desktop app can open and export the result. |
| `.fold` | Counting repeated lines in text | Uses the original [Fold command-line tool](fold.py). |

To stream a file such as `movie.mp4.frx`, open it with **開く…** (Open), click **このPCで配信** (Serve on this PC), then **URLをコピー** (Copy URL). Paste the temporary URL into a player that supports HTTP byte ranges. The server listens on `127.0.0.1`. Other programs on the same PC can use the URL, so keep it private and click **配信を停止** (Stop serving) when done.

### Read the last record with Python

Run this from the extracted folder or the repository root. The sample contains 64-byte records. The final record starts at byte 16,777,152.

```python
from foldfast import Image

with Image("example.frx", cache_bytes=16 * 1024**2, low_memory=True) as image:
    record = image.read_at(image.size - 64, 64)
    print(record.decode("ascii").rstrip())
```

To create, verify and restore an FRX archive, use an existing `input.bin` and two unused output paths. Verification and export both read the entire archive and check its SHA-256 digest.

```powershell
python.exe foldfast.py build input.bin input.bin.frx
python.exe foldfast.py verify input.bin.frx --low-memory
python.exe foldfast.py export input.bin.frx restored.bin
```

### Read speed and memory use

On one Windows 11 PC, FRX compressed eight synthetic snapshots totaling 1 GiB to **141.62 MiB**. Each pass read 12,000 random 4 KiB pages using a new set of offsets. The table shows the median time of three passes after warm-up and the peak process working set for each run.

| Reader | Time per pass | Peak working set |
|---|---:|---:|
| FRX, full file mapped | 44.77 ms | 156.53 MiB |
| FRX, index only mapped | 103.37 ms | 46.43 MiB |
| Uncompressed file, standard reads | 68.62 ms | 24.91 MiB |
| Uncompressed file, memory mapped | 25.60 ms | 195.29 MiB |

Both FRX runs used a 16 MiB decoded-page cache. The process also uses memory for Python, indexes and resident file mappings. The test used the native extension and left the Windows file cache intact. Repeated records favor compression. A separate 64 MiB pseudorandom input grew to 64.22 MiB.

[Raw benchmark results and methodology](measurements2/comparison/snapshots.json) · [Other workloads](measurements2/comparison) · [Full report in Japanese](FoldRAM2_実測.md)

### Run from source

The Python 3.14 standard library is sufficient. The Windows release includes `_foldrows.pyd`, an optional extension for fixed-width records. Without it, Python can still decode existing FRX archives, but new builds skip the specialized predictor.

```powershell
python.exe -B -m unittest -v test_fold test_foldram test_foldfast test_foldserve
```

Tests for the native extension are skipped when it is absent. To build it in a clean Windows x64 checkout, install the CPython headers and import library, put Zig on your PATH, then run `.\build_rows.ps1`. The release used Zig 0.14.1.

## 日本語

ファイルを圧縮したまま必要な位置を読み出す、Windows向けのデスクトップアプリとPythonライブラリです。繰り返し読むページをRAMに残し、キャッシュの上限を指定できます。Windowsの設定は変更しません。

[Windows x64 用の配布ZIP](https://github.com/TGW1214/FoldRAM/releases/download/v2.0.0/FoldRAM2.zip) · [使い方](FoldRAM2_使い方.md) · [速度とメモリの実測](FoldRAM2_実測.md)

### サンプルを開く

1. Python 3.14の64ビット版を、Tcl/TkとSQLiteを含めてインストールします。
2. 配布ZIPを展開して `Start_FoldRAM2.cmd` を実行します。架空のログを圧縮した `example.frx` が開きます。
3. **速度比較** を押すと、集中読み出しと全域ランダム読み出しのそれぞれでキャッシュの効果を確認できます。**省メモリ（FRX）** を選ぶと、メモリマップの対象を索引に限定します。

手元のファイルで試す場合は **作成…** から新しい保存先を指定します。**検証** で全体を確認し、**別名で復元…** で元のバイト列を書き出せます。試作段階のため、原本は残してください。

### 用途で選ぶ

| 形式 | 用途 | 操作 |
|---|---|---|
| `.frx` | 確定したデータの高速な部分読み出し | 4 KiB単位の読み出し、検証、復元 |
| [`.fram`](FoldRAM_使い方と実測.md) | 追記や部分更新が必要なデータ | 読み出し、PythonまたはCLIからの書き込み |
| [`.fold`](Fold_使い方と実測.md) | 同じ行が繰り返されるテキストの集計 | 初代の専用CLIで出現回数を集計 |

FRXとFRAMは、**このPCで配信** を押した間だけ、対応アプリから一時的なローカルURLで読み出せます。例えば `movie.mp4.frx` を開き、**URLをコピー** でプレーヤーへ渡せます。配信は127.0.0.1に限定されます。URLは同じPC上の別プロセスでも利用できるので、扱いに注意してください。

### Pythonで試す

```python
from foldfast import Image

with Image("example.frx", cache_bytes=16 * 1024**2) as image:
    print(image.read_at(0, 64).decode("utf-8"))
    print(image.verify())
```

新しいFRXの作成と復元もコマンドで行えます。

```powershell
python.exe foldfast.py build input.bin input.bin.frx
python.exe foldfast.py verify input.bin.frx
python.exe foldfast.py export input.bin.frx restored.bin
```

### 開発と検証

ソースだけでもPython 3.14の標準ライブラリで動きます。配布ZIPには固定長レコード向けの拡張 `_foldrows.pyd` が入っています。拡張がない環境では既存のFRXをPythonで復号し、新規作成時は固定長レコード向けの専用予測を省きます。

Windows x64で拡張をビルドする場合は、CPythonのヘッダーとインポートライブラリ、Zigが必要です。実測時はZig 0.14.1を使用しました。

```powershell
.\build_rows.ps1
python.exe -B -m unittest -v test_fold test_foldram test_foldfast test_foldserve
```

拡張がない場合は、ネイティブ専用テストがスキップされます。動画と音声の任意の再生試験にはFFmpegとffprobeを使います。データ別の数値、メモリの測定範囲、入力の再現方法は[実測レポート](FoldRAM2_実測.md)にまとめています。
