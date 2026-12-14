"""Build the offline Japanese comparison from local benchmark JSON files."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "measurements2" / "formats"
MIB = 1 << 20
RAM = "ピーク常駐メモリ"
FILES = {"raw": "非圧縮", "zstd": "Zstd", "seek_4k": "Seekable Zstd · 4 KiB",
         "seek_64k": "Seekable Zstd · 64 KiB", "frx": "FoldRAM FRX"}
READERS = {
    "file": "非圧縮 · ファイル", "mmap": "非圧縮 · mmap",
    "frx": "FoldRAM FRX · 標準", "frx_low": "FoldRAM FRX · 省メモリ",
    "frx_zero": "FoldRAM FRX · キャッシュなし",
    **{prefix + key: FILES[key] + " · " + label
       for key in ("seek_4k", "seek_64k")
       for prefix, label in [("", "pyzstd"), ("native_", "公式C"),
                             ("native_cached_", "公式C＋LRU")]}}
TABLES = {"raw": "非圧縮 int32 行", "compact": "非圧縮 int16 列", "zstd": "Zstd",
          "seek64": FILES["seek_64k"], "pq_zstd": "Parquet + Zstd",
          "pq_snappy": "Parquet + Snappy", "frq": "FoldRAM FRQ"}
MODELS = {"fmx": "FoldRAM FMX", "fmx_zstd": "FMX + Zstd",
          "fmx_seekable": "FMX + Seekable Zstd", "fmx_parquet": "FMX + Parquet",
          "byte": "1バイト重み", "byte_zstd": "1バイト重み + Zstd",
          "byte_seekable": "1バイト重み + Seekable Zstd",
          "byte_parquet": "1バイト重み + Parquet", "bool_parquet": "Parquet BOOLEAN"}


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def metric(unit, names, runs, get):
    return [unit, {label: median(get(run, key) for run in runs) for key, label in names.items()}]


def comparisons():
    out = {}
    for key, label in [("snapshots", "8世代のバックアップ"), ("csv", "Covertype CSV"),
                       ("random", "疑似乱数")]:
        d = load(key)
        scan = dict(READERS, zstd="Zstd · ストリーム")
        seek = dict(READERS, zstd="Zstd · 全量展開済み")
        title = f"ファイル　{label}（{d['input_bytes']/MIB:,.2f} MiB）"
        out[title] = ["部分読み出しは4 KiBずつ12,000回の合計時間を3周分測り、中央値を表示。集中時は95%を先頭8 MiBから選択。"
                      "FRXの標準・省メモリは16 MiBのキャッシュを使用。公式C＋LRUは出力に16 MiBのキャッシュを追加。"
                      "Zstdの全量展開は準備時間に含め、反復読み出しから除外。メモリは均等読み出し時。"
                      "全走査はSHA-256込み、部分読み出しはCRC32込み。作成・準備・全走査は各1回。", {
            "保存容量": metric("MiB", FILES, [d], lambda r,k: r["builds"][k]["stored_bytes"]/MIB),
            "作成時間": metric("ms", {k:v for k,v in FILES.items() if k != "raw"}, [d],
                           lambda r,k: r["builds"][k]["create_ms"]),
            "均等に読み出し": metric("ms", seek, [d], lambda r,k: r["uniform"][k]["warm_median_ms"]),
            "集中して読み出し": metric("ms", seek, [d], lambda r,k: r["hot"][k]["warm_median_ms"]),
            "準備から最初の4 KiBまで": metric("ms", seek, [d], lambda r,k: r["uniform"][k]["open_plus_first_ms"]),
            "全走査": metric("ms", {k:v for k,v in scan.items() if "cached" not in k}, [d],
                         lambda r,k: r["scan"][k]["scan_ms"]),
            RAM: metric("MiB", seek, [d], lambda r,k: r["uniform"][k]["peak_working_set_bytes"]/MIB)}]

    suffix = ("", "-2", "-3")
    tables = [load("tables"+s)["datasets"] for s in suffix]
    sql = dict(TABLES, zstd_once="Zstd · 全量展開済み", pq_resident_8="DuckDB常駐 · 8スレッド")
    for k in ("pq_zstd", "pq_snappy"):
        sql[k+"_8"] = TABLES[k] + " · 8スレッド"
        sql[k] += " · 1スレッド"
    for key, label in [("terrain", "Covertype"), ("sales", "模擬売上"), ("ordered_sales", "店舗順の模擬売上")]:
        ds = [t[key] for t in tables]
        runs = [d["methods"] for d in ds]
        title = f"表集計　{label}（{ds[0]['rows']:,}行）"
        out[title] = ["整数3列を2条件で絞り、件数・合計・最小・最大を取得。積和では2列の積の合計を追加。"
                      "FRQは専用処理、ParquetはDuckDBのSQL。単体のZstdとSeekable Zstdは常駐版を除き毎回全量展開してCで集計。"
                      "反復は15回の中央値。作成は変換と書き込みを含み、FRQは同期処理も実行。各値は3試行の中央値。", {
            **{name: metric("ms", sql, runs, lambda r,k: r[k]["cases"][case]["median_ms"])
               for case, name in [("broad","範囲指定"), ("selective","等値指定"), ("weighted","積和あり")]},
            "準備から初回の範囲集計まで": metric("ms", sql, runs, lambda r,k: r[k]["first_broad_including_setup_ms"]),
            "保存容量": metric("MiB", TABLES, ds, lambda r,k: r["files"][k]["bytes"]/MIB),
            "作成時間": metric("ms", {k:v for k,v in TABLES.items() if k != "raw"}, ds,
                           lambda r,k: r["files"][k]["build_ms"]),
            RAM: metric("MiB", sql, runs, lambda r,k: r[k]["peak_working_set_bytes"]/MIB)}]

    runs = [load("matrix"+s)["methods"] for s in suffix]
    paths = MODELS.copy()
    for key in ("fmx_zstd", "fmx_seekable"):
        paths[key+"_native"] = MODELS[key] + " · 公式C"
        paths[key] += " · Python"
    out["AI推論　MNIST 手書き数字"] = [
        "各形式から同一の1ビットモデルを復元。読み込みには必要な変換と検証を含み、31回の中央値を使用。"
        "常駐後は全方式が同じCPU処理で1枚ずつ2,048回推論。ここでの小差は保存形式の効果とは判断できません。"
        "各値は3試行の中央値。公式Cは全量を一括展開。ParquetはすべてZstd圧縮で、FMXはBINARY列に格納。", {
            "読み込みから最初の判定まで": metric("µs", paths, runs, lambda r,k: r[k]["times"]["load_plus_first"]["median_us"]),
            "常駐後の推論（1枚）": metric("µs", paths, runs, lambda r,k: r[k]["resident_forward"]["median_us"]),
            "保存容量": metric("B", MODELS, runs, lambda r,k: r[k]["stored_bytes"]),
            RAM: metric("MiB", paths, runs, lambda r,k: r[k]["after"]["peak_working_set_bytes"]/MIB)}]
    return out


HTML = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FoldRAM | 形式別ベンチマーク</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:4vh 5vw;max-width:1100px;background:#f4f6fa;
font:15px/1.65 system-ui,"Yu Gothic UI",sans-serif;color:#152b43}
header{color:#04695d;font-weight:750;letter-spacing:.15em}h1{margin:4px 0 18px;font-size:clamp(22px,4vw,34px)}
section{background:white;border:1px solid #d9e1eb;border-radius:16px;padding:clamp(14px,3vw,30px)}
form{display:flex;flex-wrap:wrap;gap:15px}label{flex:1 1 250px;font-weight:bold}
select{color:inherit;width:100%;padding:10px 5px;border-radius:7px;background:#f7f9fc;border:1px solid #97a9bc;font:inherit}
p,footer{font-size:14px;color:#465e72}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e4ebf2;padding:7px 0;text-align:left}tbody th{font-weight:500;width:40%}
td:last-child,th:last-child{text-align:right;white-space:nowrap;padding-left:10px}td:nth-child(2){width:45%}
i{display:block;background:#6986ae;height:13px;border-radius:0 4px 4px 0}
.fold th{color:#006857;font-weight:bold}.fold i{background:#008373}tr:hover{background:#f3f8fb}
footer{margin-top:15px}@media(max-width:640px){table{font-size:12px}td:nth-child(2){width:21%}tbody th{width:54%}}
</style>
<header>FOLDRAM　/　LOCAL BENCHMARK</header><h1>用途別に見る圧縮形式の比較</h1>
<section><form><label>データ<select id="source"></select></label><label>比較する指標<select id="choice"></select></label></form>
<p id="notes"></p>
<table><thead><tr><th>形式・読み出し方</th><th>短いほど良好</th><th id="unit"></th></tr></thead><tbody id="rows"></tbody></table>
</section><footer>2026年12月14日　Windows 11 · Core i7-14700F · 128 GiB　<br>OSのキャッシュを保持し、ライブラリの読み込みは計時から除外しました。
ピーク常駐メモリにはPythonやライブラリ、常駐したマップ領域も含まれます。1 MiB = 1,048,576 B。</footer>
<script>
const data=__RESULTS__;
const byId=id=>document.getElementById(id), source=byId('source'), choice=byId('choice');
function fill(select,obj){select.replaceChildren(...Object.keys(obj).map(k=>new Option(k,k)))}
function render(){
 const [unit,values]=data[source.value][1][choice.value], max=Math.max(...Object.values(values));
 byId('unit').textContent='実測値（'+unit+'）';
 const rows=byId('rows'); rows.replaceChildren();
 for(const [name,value] of Object.entries(values).sort((a,b)=>a[1]-b[1])){
  const row=rows.insertRow(), title=document.createElement('th');
  title.scope='row';title.textContent=name;row.append(title);
  if(name.startsWith('FoldRAM'))row.className='fold';
  const bar=document.createElement('i');bar.style.width=(value/max*100)+'%';row.insertCell().append(bar);
  row.insertCell().textContent=value.toLocaleString('ja-JP',{maximumFractionDigits:value<1?4:value<10?3:2});
 }
}
function change(){
 const [note,options]=data[source.value], old=choice.value;
 byId('notes').textContent=note;fill(choice,options);if(old in options)choice.value=old;render();
}
fill(source,data);source.onchange=change;choice.onchange=render;change();
</script></html>"""

def generate():
    report = json.dumps(comparisons(), ensure_ascii=False, allow_nan=False)
    (ROOT/"index.html").write_text(HTML.replace("__RESULTS__", report), encoding="utf-8")


if __name__ == "__main__":
    generate()
