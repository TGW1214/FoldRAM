"""Run or audit the complete local FoldRAM format comparison on Windows."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import zipfile

from query_bench import UCI_SHA256
from ram_bench import SEED
import ram_fixture

ROOT = Path(__file__).resolve().parent
FIXTURES = {"snapshots": "snapshots-1GiB.bin", "csv": "covtype.csv",
            "random": "random-64MiB.bin"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def samples(values, center, n):
    check(len(values) == n and min(values) > 0 and median(values) == center,
          "Missing or inconsistent timing samples")


def audit(folder):
    """Cross-check all results, even outside the benchmark environment."""
    def load(key):
        return json.loads((folder / (key + ".json")).read_text(encoding="utf-8"))

    for key, filename in FIXTURES.items():
        r = load(key)
        check(r["input"] == filename and r["verified_sha256"] and r["verified_crc32"], key)
        modes = set(r["storage"])
        check({"native_cached_seek_4k", "native_seek_4k", "native_seek_64k",
               "native_cached_seek_64k", "frx_zero", "frx", "mmap", "file", "zstd",
               "seek_4k", "seek_64k", "frx_low"} == modes, "Missing readers")
        check(r["input_bytes"] == r["builds"]["raw"]["stored_bytes"], key)
        check(set(r["scan"]) == modes and len({v["sha256"] for v in r["scan"].values()}) == 1,
              "Full scan mismatch")
        for pattern in ("uniform", "hot"):
            check(set(r[pattern]) == modes, pattern)
            base = r[pattern]["file"]
            for mode, v in r[pattern].items():
                check(v["probe_sha256"] == r["zstd_stream_probe"]["probe_sha256"], mode)
                check(len(v["crc32_by_pass"]) == r["repeats"] + 1 and
                      v["crc32_by_pass"] == base["crc32_by_pass"], mode)
                samples(v["warm_ms"], v["warm_median_ms"], r["repeats"])
        print(key, len(modes), "readers verified")

    reference = None
    for i, suffix in enumerate(("", "-2", "-3")):
        t, m = load("tables" + suffix), load("matrix" + suffix)
        check(t["order_seed"] == SEED+i and m["order_seed"] == 314159+i, "Trial order")
        audit_compute(t, m)
        signature = ([(key, data["answers"], data["params"],
                       {k: (v["recovered_sha256"], v["bytes"]) for k,v in data["files"].items()})
                      for key, data in t["datasets"].items()], m["model_sha256"],
                     m["logits_reference_sha256"], m["correct"],
                     {k:v["stored_bytes"] for k,v in m["methods"].items()})
        if reference is not None:
            check(reference == signature, "Different data or answers across full runs")
        reference = signature


def audit_compute(t, m):
    check(t["uci_gzip_sha256"] == UCI_SHA256, "Covertype source mismatch")
    n = t["warm_repeats"]
    for name in ("sales", "ordered_sales", "terrain"):
        ds = t["datasets"][name]
        check(ds["verified_all_rows_and_answers"], name)
        check(len({f["recovered_sha256"] for f in ds["files"].values()}) == 1, name)
        check(set(ds["methods"]) == {"raw", "compact", "zstd", "zstd_once", "seek64",
                                     "pq_zstd", "pq_snappy", "pq_zstd_8", "pq_snappy_8",
                                     "pq_resident_8", "frq"}, "Table readers")
        check(ds["files"]["raw"]["bytes"] == ds["rows"] * 12, name)
        for case in ("broad", "selective", "weighted"):
            check(len(ds["answers"][case]) == len(ds["params"][case]) == n+1, case)
            for method in ds["methods"].values():
                v = method["cases"][case]
                samples(v["warm_ms"], v["median_ms"], n)
        print(name, ds["rows"], "rows verified")
    check(t["datasets"]["sales"]["answers"] == t["datasets"]["ordered_sales"]["answers"],
          "Sorted and original sales have different results")

    check(m["verified_all_results"] and len(m["methods"]) == 11, "Matrix methods")
    for method in ("fmx_zstd", "fmx_seekable"):
        check(m["methods"][method]["stored_bytes"] == m["methods"][method+"_native"]["stored_bytes"], method)
    check(m["n_logits"] == 10*m["total"] == 100000, "Holdout size")
    for k, v in m["methods"].items():
        check(v["exact_fmx"] and v["logits_sha256"] == m["logits_reference_sha256"], k)
        for timing in v["times"].values():
            samples(timing["samples_us"], timing["median_us"], m["repeats"])
        v = v["resident_forward"]
        samples(v["samples_us"], v["median_us"], 2048)
    print("matrix", m["n_logits"], "scores verified per method")


def benchmark(folder):
    def run(script, name, *args):
        print("Measuring", name, flush=True)
        subprocess.run([sys.executable, "-B", script, *args, "--out", folder / (name+".json")],
                       cwd=ROOT, check=True)

    archive = ROOT / "trial" / "covertype.zip"
    with zipfile.ZipFile(archive) as z, z.open("covtype.data.gz") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == UCI_SHA256, "Covertype source")
    # Preserve earlier runs. Scratch files are confined to a new temporary directory.
    folder.mkdir(parents=True, exist_ok=False)
    for i, suffix in enumerate(("", "-2", "-3")):
        run("compare_tables.py", "tables"+suffix, "--order-seed", str(SEED+i))
        run("compare_matrix_formats.py", "matrix"+suffix, "--order-seed", str(314159+i))
    with tempfile.TemporaryDirectory(dir=ROOT/"trial", prefix="seek-fixtures-") as tmp:
        p = Path(tmp)
        ram_fixture.build(p)
        with zipfile.ZipFile(archive) as z, z.open("covtype.data.gz") as f:
            with gzip.GzipFile(fileobj=f) as g, (p / FIXTURES["csv"]).open("xb") as out:
                shutil.copyfileobj(g, out)
        for key, src in FIXTURES.items():
            run("compare_seek.py", key, p/src, "--ops", "12000", "--repeats", "3", "--native")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="Only audit existing JSON files")
    args = parser.parse_args()
    output = args.directory.resolve()
    if not args.check:
        benchmark(output)
    audit(output)
