# 再現手順　FoldRAM 2 辞書再学習の判定実験

Windows 11、Core i7-14700F、20コア・28論理CPU、メモリ128 GiB、64 bit CPython 3.14.6、標準 compression.zstd 1.5.7 で実行した。FoldRAM の任意拡張なし、workers=1。Windows のプロセス計測 API を使うため本計測は Windows 用。デスクトップの設定検査には標準の Tk が必要。FoldRAM/FoldRAM2.pyw は設定検査用に同梱した。実験には CLI または Python を使い、GUI は起動しない。research/vocabulary/ に移動して実行する。

## まず確認

```powershell
python.exe -I -B -X utf8 verify.py
```

SHA256SUMS.txt との照合、ソースとの対応、既存の生データからの表の再生成、各方式の一致性と旧リーダーの確認件数を検査する。記録に対する整合性検査であり、実測し直すには下記を使う。別環境で時間や履歴のハッシュが一致することは期待しない。

## テストと本測定

```powershell
Push-Location FoldRAM
python.exe -B -W error -X utf8 -m unittest -v test_vocab test_learn test_predict test_train test_reuse test_vault
Pop-Location
python.exe -I -B -X utf8 prepare_comparison.py fresh-study
Push-Location fresh-study
python.exe -I -B -X utf8 benchmark.py --out fresh
python.exe -I -B -X utf8 summarize.py fresh fresh-summary
python.exe -I -B -X utf8 multigroup.py --root FoldRAM --old previous --out fresh-stream.json
python.exe -I -B -X utf8 crossover.py fresh-cross.json
Pop-Location
```

fresh 等は未使用のファイル名やディレクトリ名にする。元の proof/ を変更せずに比較できる。圧縮対象、FRX、学習情報は一時領域にだけ作る。CPUと実時間の比較は各ベンチを順番に実行して行う。日常のバックグラウンド処理は停止しておらず、OSのキャッシュも消去していない。I/Oを含むウォーム寄りの測定。コールド起動や複数ワーカーへの外挿はできない。

- FoldRAM/ は実行用のコード。baseline/ は変更前の評価用モジュール、previous/ は独立した旧読取実装。main と同一とは仮定しない。共通ファイルは1部だけ収録し、prepare_comparison.py で比較専用の作業フォルダーを生成する。
- 検証記録に含まれていたベンチマークで未使用の foldmatrix.py、foldquery.py、foldquery_ui.py、foldserve.py は配布していない。verify.py は除外対象を明示し、配布した実験ソースと組み立て後のファイルを照合する。ベンチマーク自体と生データは実測時のまま。
- 上のテストは辞書関連の54件。README.md の discover ではこのディレクトリの全テストを実行する。元の開発用評価版全体の試験には別機能のコードとデモデータも使用した。
- benchmark.py の各 seed は2入力で履歴を用意してから、同一の直前状態を毎回コピー。matched は既存の candidate の propose だけを無効化。learn と cap256 は系列指定なし。shortcut は従来の省略方式。vocab と vocab-exact は同じ開始プロファイルを使う。結果の各 seed の index=-1 は準備、0,1,2 が計測。初回と準備のファイルを旧リーダーで読み、他の2反復の出力はSHA-256で初回と照合。
- proof/Results.csv は区分ごとの集計。vs_default は系列を指定しない abcd-learn に対する時間比。FoldRAM 自体の既定値は adaptive=False。vs_matched は旧辞書の保管条件を合わせた対照に対する時間比。いずれも大きいほど速い。peak_process_MiB は区分共通。proof/Cases.csv は個別の差と時間の中央値。state_B は保存後の履歴・辞書庫・語彙ファイルの合計であり、FRX_B に含まれない。時刻を含む学習履歴などにより試行間で少し変動する。
- multigroup.py はファイルごとに4 MiBの1グループ。10世代で履歴を実際に持ち越す。各方式1周なので速度評価には用いない。
- crossover.py は追加のシードで実行順の影響を調べる。新しい実装の同一プロセスで既存の公開引数を変更し、4方式を各位置に1回ずつ割り当てる。各入力・方式ごとに4回の中央値を取り、さらに合計。初期状態は learn だけ系列なし。candidate は提案を無効化せず通常の候補比較を行う。RAMの方式別比較には使わない。

## アプリから使う場合

```python
from foldfast import build
r = build(source, new_destination, adaptive="abcd-learn", workers=1,
          history=local_history, series="private-series-a", reuse="vocab")
print(r["adaptive"]["train_calls"])
for g in r["adaptive"]["groups"]:
    print(g.get("vocab"))
```

FoldRAM/ が import できる場所で使用。保存先は未使用の名前にする。履歴の親フォルダーは既存の信頼できるローカルフォルダーを指定し、系列ごとに別ファイルを使う。辞書庫は入力の一部を含む。語彙のハッシュからも語の推測は可能。FRXを復元する際に外部の学習ファイルは不要。異なる機密範囲で履歴・辞書・FRXを共用しない。出力バイトの再現性を優先する場合は reuse="vocab-exact" を選ぶ。系列なしの従来動作や既定値は変更していない。
