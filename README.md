# FoldRAM 2

ファイルを圧縮したまま必要な位置を読み出す、Windows向けのデスクトップアプリとPythonライブラリです。繰り返し読むページをRAMに残し、キャッシュの上限を指定できます。Windowsの設定は変更しません。

[Windows x64 用の配布ZIP](https://github.com/TGW1214/FoldRAM/releases/download/v2.0.0/FoldRAM2.zip) · [使い方](FoldRAM2_使い方.md) · [速度とメモリの実測](FoldRAM2_実測.md)

## サンプルを開く

1. Python 3.14の64ビット版を、Tcl/TkとSQLiteを含めてインストールします。
2. 配布ZIPを展開して `Start_FoldRAM2.cmd` を実行します。架空のログを圧縮した `example.frx` が開きます。
3. **速度比較** を押すと、集中読み出しと全域ランダム読み出しのそれぞれでキャッシュの効果を確認できます。**省メモリ（FRX）** を選ぶと、メモリマップの対象を索引に限定します。

手元のファイルで試す場合は **作成…** から新しい保存先を指定します。**検証** で全体を確認し、**別名で復元…** で元のバイト列を書き出せます。試作段階のため、原本は残してください。

## 用途で選ぶ

| 形式 | 用途 | 操作 |
|---|---|---|
| `.frx` | 確定したデータの高速な部分読み出し | 4 KiB単位の読み出し、検証、復元 |
| [`.fram`](FoldRAM_使い方と実測.md) | 追記や部分更新が必要なデータ | 読み出し、PythonまたはCLIからの書き込み |
| [`.fold`](Fold_使い方と実測.md) | 同じ行が繰り返されるテキストの集計 | 初代の専用CLIで出現回数を集計 |

FRXとFRAMは、**このPCで配信** を押した間だけ、対応アプリから一時的なローカルURLで読み出せます。例えば `movie.mp4.frx` を開き、**URLをコピー** でプレーヤーへ渡せます。配信は127.0.0.1に限定されます。URLは同じPC上の別プロセスでも利用できるので、扱いに注意してください。

## Pythonで試す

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

## 開発と検証

ソースだけでもPython 3.14の標準ライブラリで動きます。配布ZIPには固定長レコード向けの拡張 `_foldrows.pyd` が入っています。拡張がない環境では既存のFRXをPythonで復号し、新規作成時は固定長レコード向けの専用予測を省きます。

Windows x64で拡張をビルドする場合は、CPythonのヘッダーとインポートライブラリ、Zigが必要です。実測時はZig 0.14.1を使用しました。

```powershell
.\build_rows.ps1
python.exe -B -m unittest -v test_fold test_foldram test_foldfast test_foldserve
```

拡張がない場合は、ネイティブ専用テストがスキップされます。動画と音声の任意の再生試験にはFFmpegとffprobeを使います。データ別の数値、メモリの測定範囲、入力の再現方法は[実測レポート](FoldRAM2_実測.md)にまとめています。
