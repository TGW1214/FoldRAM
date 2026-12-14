"""Make an offline comparison of old and current FRX/FRQ implementations."""
import json
from pathlib import Path

from format_chart import HTML, MIB, metric

ROOT = Path(__file__).resolve().parent / "measurements2"


def runs(name):
    return [json.loads((ROOT / f"{name}-upgrade-{i}.json").read_text(encoding="utf-8"))
            for i in range(1, 4)]


def comparisons():
    charts = {}
    files = runs("frx")
    for key, title in (("csv", "Covertype CSV"), ("snapshots", "8世代のバックアップ"),
                       ("random", "疑似乱数")):
        datasets = [d["datasets"][key] for d in files]
        for ds in datasets:
            if not (ds["verified_sha256"] and ds["verified_crc32"] and
                    len({v["sha256"] for v in ds["scan"].values()}) == 1):
                raise ValueError("Unverified file comparison")
        writers = {"new": "FoldRAM 改良版", "old": "旧版 FRX", "seek4k": "Seekable Zstd · 4 KiB"}
        names = dict(writers)
        if not datasets[0]["identical_frx"]:
            names["new_on_old"] = "旧ファイルを改良版で読む"
        charts[f"FRX　{title}（{datasets[0]['input_bytes']/MIB:,.2f} MiB）"] = [
            "4 KiBずつ12,000回の合計時間。集中時は95%を先頭8 MiBから選びます。"
            "キャッシュは16 MiBで、Seekable Zstdは公式Cに出力LRUを追加。"
            "部分読み出しは5周の中央値、作成と全走査は各1回。実行順を変えた3試行の中央値を表示します。", {
                "全体からランダムに読み出し": metric("ms", names, datasets,
                                            lambda d,k: d["uniform"][k]["warm_median_ms"]),
                "集中して読み出し": metric("ms", names, datasets,
                                        lambda d,k: d["hot"][k]["warm_median_ms"]),
                "保存容量": metric("MiB", writers, datasets, lambda d,k: d["builds"][k]["stored_bytes"]/MIB),
                "作成時間": metric("ms", writers, datasets, lambda d,k: d["builds"][k]["create_ms"]),
                "全走査とSHA-256": metric("ms", names, datasets, lambda d,k: d["scan"][k]["scan_ms"]),
                "ランダム読み出し時のピーク常駐メモリ": metric("MiB", names, datasets,
                                            lambda d,k: d["uniform"][k]["peak_working_set_bytes"]/MIB)}]

    query = json.loads((ROOT / "frq-upgrade.json").read_text(encoding="utf-8"))
    for key, title in (("terrain", "Covertype"), ("sales", "模擬売上")):
        d = query["datasets"][key]
        if not d["verified_identical"]:
            raise ValueError("Unverified FRQ writer")
        charts[f"FRQ　{title}（{d['rows']:,}行）"] = [
            "同じ整数3列を、全く同じFRQファイルに変換。CSVはヘッダー付きのテキストから読み込みます。"
            "行入力はRAM上のint32を1行ずつ変換し、直接入力はそのバイト列をまとめて処理します。"
            "各方式の作成・同期までを別プロセスで3回測った中央値です。", {
                label: metric("ms", readers, [d], lambda data,k: data["methods"][k]["median_ms"])
                for label, readers in [
                    ("CSVから作成", {"old_csv": "旧版", "new_csv": "FoldRAM 改良版"}),
                    ("整数データから作成", {"old_rows": "旧版 · 行入力", "new_rows": "FoldRAM 改良版 · 行入力",
                                       "new_buffer": "FoldRAM 改良版 · int32直接入力"})]}]

    trials = runs("terrain")
    tables = [d["datasets"]["terrain"]["methods"] for d in trials]
    methods = {"frq": "FoldRAM 改良版 · 行入力", "pq_zstd_8": "Parquet＋Zstd",
               "pq_snappy_8": "Parquet＋Snappy", "zstd_once": "Zstd · 展開して常駐",
               "raw": "非圧縮 · int32行"}
    charts["初回と反復集計　Covertype（581,012行）"] = [
        "RAM上の整数3列で、条件を満たす行数・標高の合計・最小・最大を計算。"
        "初回は作成、開き直し、最初の集計の合計です。非圧縮だけは元のファイルを開きます。"
        "ParquetはDuckDBを8スレッドで実行。反復は15回の中央値。3試行の中央値を表示します。", {
            "作成から初回集計まで": metric("ms", methods, trials, initial),
            "反復集計": metric("ms", methods, tables, lambda d,k: d[k]["cases"]["broad"]["median_ms"])}]
    return charts


def initial(run, key):
    ds = run["datasets"]["terrain"]
    method = ds["methods"][key]
    return ds["files"][method["file"]]["build_ms"] + method["first_broad_including_setup_ms"]


if __name__ == "__main__":
    raw = json.dumps(comparisons(), ensure_ascii=False, allow_nan=False)
    html = HTML.replace("用途別に見る圧縮形式の比較", "FoldRAM 改良前後の実測比較")
    html = html.replace("形式・読み出し方", "比較対象").replace("形式別ベンチマーク", "改良前後の比較")
    (ROOT / "upgrade.html").write_text(html.replace("__RESULTS__", raw), encoding="utf-8")
