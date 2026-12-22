# FoldRAM 2

> **Research branch · 研究用ブランチ**  [FRX vocabulary-based dictionary retraining / 語彙による辞書再学習](research/vocabulary/README.md) · [Download this branch / 実験版 ZIP](https://github.com/TGW1214/FoldRAM/archive/refs/heads/codex/vocabulary-retraining.zip)
>
> The experiment runs in `research/vocabulary/`. The root application and the main ZIP below are unchanged.  実験は専用フォルダーで実行します。下記の main 版 ZIP には含まれません。

[English](#english) · [日本語](#日本語) · [Download current source and demos / 最新版 ZIP](https://github.com/TGW1214/FoldRAM/archive/refs/heads/main.zip) · [Older v2.0.0 release](https://github.com/TGW1214/FoldRAM/releases/tag/v2.0.0)

Read individual pages of a compressed file, query bit-packed integer columns and run a small neural network with one-bit weights.

圧縮ファイルの部分読み出し、整数表の圧縮集計、1ビットの重みを使った手書き数字の判定を試せます。**新機能は上の最新版 ZIP に含まれます。**

## English

FoldRAM lets you read a range of bytes from a compressed file without unpacking the whole file first. For example, you can jump to the last line of a log or seek into a video. The Windows app and Python library keep frequently read pages in RAM. You choose the cache size. FoldRAM leaves Windows memory settings unchanged.

### Try the sample

1. Install 64-bit Python 3.14 with Tcl/Tk and SQLite. The launchers use `python.exe` from your PATH and otherwise ask the `py` launcher for 3.14.
2. Extract the [current source ZIP](https://github.com/TGW1214/FoldRAM/archive/refs/heads/main.zip) or clone this repository. Run `Start_FoldRAM2.cmd` to open `example.frx`, a compressed copy of a 16 MiB synthetic log.
3. Click **速度比較** (Compare speed) to run the same reads with and without the cache. Try **省メモリ（FRX）** (Low memory) to map only the index and read compressed pages from the file on demand.

The desktop interface is in Japanese. To try your own file, click **作成…** (Create), select the input and choose a new output path. Click **検証** (Verify) to check the entire file or **別名で復元…** (Restore as) to write the original bytes to a new file. All three show the share done, the volume and the speed. **中止** (Stop) ends the job and deletes the unfinished file. Your original and the file that was open stay as they were.

**Keep your originals.** This is a prototype. Each archive stores the contents of one file. It does not encrypt data or preserve timestamps, permissions or folder structure.

### New on main

The v2.0.0 release predates the optimized FRX reader, Query and Matrix. The current source includes offline demos. All three launchers work with standard Python on Windows.

* **Query** — Run `Start_FoldQuery.cmd` to try the million-row sales demo. Filter and aggregate signed integers without reconstructing rows. Tick **値ごとに分ける** (Split by value) for one result per store or per value of any column with up to 4,096 distinct values. A single total also shows the mean and the median, filters accept lists of values with `in`, and the rows that pass can be written to CSV. To import your own table, use a UTF-8 CSV with a header and one integer per field.
* **Find** — `python.exe -B foldfind.py example.frx "stream 07" --count` counts a text in the original bytes of an FRX or FRAM without restoring the file, and the **検索** (Search) box of the reader jumps to the next match. A page that an FRX stores once is searched once, however often the file repeats it. [Usage and timings in Japanese](FoldRAM_検索.md)
* **Matrix** — Run `Start_FoldMatrix.cmd` to draw a digit or classify 100 examples using a packed one-bit model. The comparison window shows recorded CPU and GPU timings. The interactive demo runs on the CPU.

```powershell
python.exe -B foldquery.py query example.frq level --where stream "==" 7
python.exe -B foldquery.py query sales.frq price --group-by store --where units ">=" 1
python.exe -B foldquery.py query sales.frq price --where store in 3,5,8 --quantile 0.5
python.exe -B foldquery.py build input.csv data.frq
```

The first command returns 20,165 matching rows and a sum of 998,215. The second prints the count, sum, minimum and maximum of `price` for each of the 64 stores. The third prints the same totals and the median for three stores, found on the bit planes without rebuilding rows. The last requires an existing CSV and a new output filename.

The source ZIP ships no native modules, so the changes of 2026-12-19 target the standard-library paths it runs. On the same PC and against the previous commit, restoring a 16 MiB `.fold` of source code took 0.66 s versus 31.1 s, importing the 1,048,576-row sales CSV 1.05 s versus 3.62 s and classifying one digit 0.57 ms versus 2.27 ms. With the native modules, 12,000 reads of a 16 MiB text FRX took 28.3 ms versus 74.0 ms, because less of the cache is set aside for dictionaries. While one download was paused, a second range request was answered in 2.3 ms instead of 3.7 s. Formats and C sources are unchanged. With the native query module, totals per value take as long as 64 separate queries did. [Details and method in Japanese](FoldRAM_操作性と標準Pythonの高速化.md) · [Raw results](measurements2/changes.json)

On a Core i7-14700F with optional native modules, importing 581,012 three-column Covertype rows from CSV took 120 ms versus 1,124 ms previously. For the original full CSV, the updated FRX took 44.86 ms for 12,000 random 4 KiB reads versus 104.66 ms previously and 43.46 ms for seekable Zstd with a matching 16 MiB cache. FRX used 10.73 MiB versus 11.64 MiB for seekable Zstd. These are workload-specific measurements. Open [the interactive comparison](measurements2/upgrade.html) locally after extracting the ZIP. [Methodology in Japanese](FoldRAM_高速化.md) · [Earlier format comparisons](FoldRAM_形式比較.md)

### Choose a format

| Format | Best for | How it works |
|---|---|---|
| `.frx` | Read-only snapshots, logs and other data you revisit | Stores identical 4 KiB pages once. An index maps byte offsets to pages. Repeated reads can use cached, decoded pages. |
| [`.frq`](FoldRAM_圧縮集計.md) | Integer tables | Computes counts, sums, extrema and dot products on bit planes. |
| [`.fmx`](FoldRAM_Matrix.md) | Handwritten digit inference | Stores bit-packed signs, thresholds and output coefficients. |
| `.fram` | Files you update or append to | Supports block writes through [Python or the CLI](foldram.py). The desktop app can open and export the result. |
| `.fold` | Counting repeated lines in text | Uses the original [Fold command-line tool](fold.py). |

To stream a file such as `movie.mp4.frx`, open it with **開く…** (Open), click **このPCで配信** (Serve on this PC), then **URLをコピー** (Copy URL). Paste the temporary URL into a player that supports HTTP byte ranges, or into a Chromium-based browser. Each connection is answered on its own thread, so a paused download does not delay a seek. The server listens on `127.0.0.1`. Other programs on the same PC can use the URL, so keep it private and click **配信を停止** (Stop serving) when done.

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
python.exe foldfast.py read input.bin.frx 4096 256 part.bin
python.exe foldfast.py info input.bin.frx --layout
```

`read` writes one byte range to a new file. `info --layout` counts the stored pages by kind. In a terminal, `build`, `verify` and `export` show progress on one line, and Ctrl+C stops them without leaving a partial file.

One archive holds one file. To keep a folder, put it in an uncompressed ZIP or TAR first. `zipfile.ZipFile(Image("backup.zip.frx"))` then reads single members from the pages that hold them.

### Earlier v2.0.0 measurements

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
python.exe -B -m unittest discover -v
```

Native-only tests skip when the corresponding modules are absent. The window tests drive the real Tk windows while hidden and skip where no display is available.

To enable acceleration, run the following in a clean Windows x64 checkout with CPython headers, its import library and Zig 0.14.1 on PATH. The page decoder build downloads and verifies Zstandard 1.5.7. The matrix DLL targets the build machine's CPU.

```powershell
.\build_rows.ps1 -Module rows
.\build_rows.ps1 -Module bits
.\build_rows.ps1 -Module pack
.\build_seek.ps1 -Pages
.\build_matrix.ps1
python.exe -B -W error -m unittest discover -q
```

### Sample data

The log and sales examples are synthetic. `terrain.frq` contains aspect, slope and elevation in original row order from J. Blackard (1998), [Covertype](https://doi.org/10.24432/C50K5N), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `digits.fmx` was trained with [matrix_train.py](matrix_train.py). `digit_examples.bin` contains the first ten test images per class and their labels from [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Y. LeCun, C. Cortes and C. J. C. Burges. The demo runs without downloading the training set.

## 日本語

ファイルを圧縮したまま必要な位置を読み出す、Windows向けのデスクトップアプリとPythonライブラリです。繰り返し読むページをRAMに残し、キャッシュの上限を指定できます。Windowsの設定は変更しません。

[最新版 ZIP](https://github.com/TGW1214/FoldRAM/archive/refs/heads/main.zip) · [使い方](FoldRAM2_使い方.md) · [進捗表示・値ごとの集計・拡張なしの高速化](FoldRAM_操作性と標準Pythonの高速化.md) · [改良前後の実測](FoldRAM_高速化.md) · [Zstd・Parquetとの比較](FoldRAM_形式比較.md)

圧縮集計・行列演算・FRXの高速化を試すには最新版を使ってください。公開済みの v2.0.0 はこれらの変更より前の版です。比較グラフは ZIP を展開して `measurements2/upgrade.html` をブラウザーで開くと操作できます。

2026年12月19日の変更で、作成・検証・復元の進み具合の表示と中止、値ごとの集計、配信の同時接続に対応しました。あわせて、ZIPから起動したときに通る「拡張なし」の経路を速くしました。同じPCで直前の版と比べると、16 MiBのソースコードを入れた `.fold` の全文復元が31.1秒から0.66秒、104万行のCSVの取り込みが3.62秒から1.05秒、手書き数字1枚の判定が2.27 msから0.57 msです。ファイル形式は変えていません。[変更内容と新旧の実測](FoldRAM_操作性と標準Pythonの高速化.md)

2026年12月20日には、圧縮集計に平均・中央値・複数の値での絞り込み・条件に合う行の書き出しを加えました。[圧縮集計の説明](FoldRAM_圧縮集計.md)　FRXとFRAMを復元せずに文字列やバイト列を探す `foldfind.py` も追加しました。[検索の説明と実測](FoldRAM_検索.md)

### サンプルを開く

1. Python 3.14の64ビット版を、Tcl/TkとSQLiteを含めてインストールします。起動用ファイルはPATH上の `python.exe` を使い、それが古い場合は `py` ランチャーで3.14を探します。
2. 最新版 ZIP を展開して `Start_FoldRAM2.cmd` を実行します。架空のログを圧縮した `example.frx` が開きます。
3. **速度比較** を押すと、集中読み出しと全域ランダム読み出しのそれぞれでキャッシュの効果を確認できます。**省メモリ（FRX）** を選ぶと、メモリマップの対象を索引に限定します。

手元のファイルで試す場合は **作成…** から新しい保存先を指定します。**検証** で全体を確認し、**別名で復元…** で元のバイト列を書き出せます。この3つは進み具合を割合・容量・速度で表示し、**中止** で止められます。中止すると作りかけのファイルは削除され、原本と開いていたファイルは残ります。試作段階のため、原本は残してください。

### 用途で選ぶ

| 形式 | 用途 | 操作 |
|---|---|---|
| `.frx` | 確定したデータの高速な部分読み出し | 4 KiB単位の読み出し、検証、復元 |
| [`.frq`](FoldRAM_圧縮集計.md) | 圧縮した整数表の絞り込みと集計 | `Start_FoldQuery.cmd` で模擬売上や地形データを集計。店舗別など値ごとの集計、平均と中央値、条件に合う行の書き出しにも対応 |
| [`.fmx`](FoldRAM_Matrix.md) | 1ビットの重みを使った推論 | `Start_FoldMatrix.cmd` で手書き数字を判定 |
| [`.fram`](FoldRAM_使い方と実測.md) | 追記や部分更新が必要なデータ | 読み出し、PythonまたはCLIからの書き込み |
| [`.fold`](Fold_使い方と実測.md) | 同じ行が繰り返されるテキストの集計 | 初代の専用CLIで出現回数を集計 |

FRXとFRAMは、**このPCで配信** を押した間だけ、対応アプリから一時的なローカルURLで読み出せます。例えば `movie.mp4.frx` を開き、**URLをコピー** でプレーヤーやChromium系ブラウザーへ渡せます。一時停止した接続が残っていても、別の接続からのシークにすぐ応えます。配信は127.0.0.1に限定されます。URLは同じPC上の別プロセスでも利用できるので、扱いに注意してください。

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

3つのデモはPython 3.14の標準ライブラリで動きます。最新版 ZIP にビルド済みの拡張は含めていません。拡張がない環境では既存のFRXをPythonで復号し、新規作成時は固定長レコード向けの専用予測を省きます。

Windows x64で拡張をビルドする場合は、CPythonのヘッダーとインポートライブラリ、Zigが必要です。実測時はZig 0.14.1を使用しました。[ビルド手順](#run-from-source)に従って各拡張を作成できます。

```powershell
python.exe -B -m unittest discover -v
```

拡張がない場合は、ネイティブ専用テストがスキップされます。画面のテストは実際のウィンドウを非表示のまま操作し、表示できない環境ではスキップされます。動画と音声の任意の再生試験にはFFmpegとffprobeを使います。データ別の数値、メモリの測定範囲、入力の再現方法は[実測レポート](FoldRAM2_実測.md)にまとめています。
