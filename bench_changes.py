"""Measure this checkout against the revision before the 2026-12-19 changes.

python.exe -B bench_changes.py --out trial/changes.json

Needs a Git clone with history. The earlier revision is extracted into a private
folder under trial/ and run by the same interpreter. Optional native modules
found beside this file are copied there, because no C source changed.
Use --case to repeat one group and --trials for more or fewer repetitions.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import socket
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import zlib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
BEFORE = "a4c29af"  # Speed up FRX reads and add compressed table queries and one-bit inference
NATIVE = ("_foldrows", "_foldpages", "_foldbits", "_foldpack")
BINARIES = tuple(name + ".pyd" for name in NATIVE) + ("foldmatrix_cpu.dll",)
MODULES = ("fold.py", "foldfast.py", "foldmatrix.py", "foldquery.py", "foldram.py", "foldserve.py")
MIB = 1 << 20
SEED = 20261219
READS = 12000
CASES = ("fold", "csv", "query", "query-native", "matrix", "rows", "dictionary", "serve")
METHOD = [
    "Fresh process per sample. The order of the two revisions alternates. OS caches retained.",
    "Both revisions read the same input and archive files. Inputs are created once, outside the timings.",
    "fold: 16 MiB of this interpreter's standard library sources, one archive. Open, restore to a new "
    "file with SHA-256, three single-line counts after one warm-up and one 29-byte count across a line break.",
    "csv: the bundled sales.frq exported to CSV, converted back without native modules. Output bytes must match.",
    "query: bundled sales.frq without native modules. Median and best of 60 totals with a product sum and "
    "changing limits after one warm-up. Per-store totals use group() where present, otherwise 64 equality "
    "queries. query-native repeats this with the C kernel and is skipped without _foldbits.",
    "matrix: digits.fmx without the native kernel. 32 single images after 4 warm-ups, then all 100 at once.",
    "rows: 64 MiB of 64-byte records built once with the native row predictor, then read without native "
    "modules. 12,000 aligned 4 KiB reads per pass, one warm-up and three passes with new offsets.",
    "dictionary: the 16 MiB text as FRX with shared dictionaries, 16 MiB cache, same read passes, "
    "whichever engine is installed. Hit rate is taken over the three measured passes.",
    "serve: one download of the 16 MiB text is left unread after the first byte. Time for a 100-byte "
    "range on a second connection, limited to 15 s.",
]


def clock():
    return time.perf_counter_ns()


def ms(start):
    return round((clock() - start) / 1e6, 3)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_source(target, size=16 * MIB):
    """Real text that every Python installation already has."""
    folder = Path(sysconfig.get_paths()["stdlib"])
    with target.open("xb") as out:
        for item in sorted(folder.rglob("*.py")):
            if "site-packages" in item.parts:
                continue
            out.write(item.read_bytes()[:size - out.tell()])
            if out.tell() >= size:
                return


def passes(reader, size, stats=None):
    times, crc = [], 0
    before = None
    for trace in range(4):
        rng = random.Random(SEED + trace)
        if trace == 1 and stats:
            before = stats()
        start = clock()
        for _ in range(READS):
            crc = zlib.crc32(reader.read_at(4096 * rng.randrange(size // 4096), 4096), crc)
        times.append(ms(start))
    result = dict(median_ms=statistics.median(times[1:]), passes_ms=times, crc32=crc)
    if before:
        after = stats()
        hits = after["hot_hits"] - before["hot_hits"]
        result["hit_rate"] = round(hits / (hits + after["disk_reads"] - before["disk_reads"]), 4)
    return result


# Workers. Each runs in its own process with one revision first on sys.path.

def work_fold(work):
    import fold
    archive = work / "text.fold"
    data = (work / "text.bin").read_bytes()
    middle = data.index(b"\n", len(data) // 2)
    across = data[middle - 14:middle + 15]  # Long enough to take the streaming path.
    start = clock()
    with fold.Archive(archive) as a:
        result = dict(open_ms=ms(start), nodes=len(a.lengths), pages=len(a.pages))
        counts = {}
        for pattern in (b"import", b"self.assertEqual(", b"zipfile"):
            first = clock()
            counts[pattern.decode()] = a.count(pattern)
            result.setdefault("first_count_ms", ms(first))
        start = clock()
        for pattern in counts:
            a.count(pattern.encode())
        result["three_counts_ms"] = ms(start)
        start = clock()
        counts["across a line break"] = a.count(across)
        result["count_across_lines_ms"] = ms(start)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        target = Path(tmp) / "restored"
        start = clock()
        fold.unpack(archive, target)
        result["restore_ms"] = ms(start)
        result["restored_sha256"] = sha(target)
    result["counts"] = counts
    return result


def work_csv(work):
    import foldquery
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        target = Path(tmp) / "table.frq"
        start = clock()
        foldquery.build(work / "sales.csv", target)
        return dict(build_ms=ms(start), frq_sha256=sha(target), native=bool(foldquery.packer))


def work_query(work):
    import foldquery
    with foldquery.Table(work / "sales.frq") as table:
        times = []
        answers = []
        for i in range(61):
            where = [("store", ">=", 8 + i % 5), ("units", ">=", -2 + i % 3)]
            start = clock()
            answers.append(table.query("price", where=where, multiply="units"))
            times.append(ms(start))
        # A sub-millisecond total varies with the core the process lands on, so keep the best too.
        result = dict(total_ms=statistics.median(times[1:]), total_best_ms=min(times[1:]),
                      totals_ms=times, native=bool(foldquery.native))
        where = [("units", ">=", 1)]
        grouped = []
        for _ in range(3):
            start = clock()
            if hasattr(table, "group"):
                stores = table.group("store", "price", where=where, multiply="units")
            else:
                stores = {}
                for key in range(64):
                    stats = table.query("price", where=[*where, ("store", "==", key)], multiply="units")
                    if stats["count"]:
                        stores[key] = stats
            grouped.append(ms(start))
        result.update(per_store_ms=statistics.median(grouped), per_store_samples_ms=grouped,
                      per_store_method="group" if hasattr(table, "group") else "64 queries",
                      stores=len(stores))
        digest = json.dumps([answers, sorted(stores.items())], sort_keys=True).encode()
        result["answers_sha256"] = hashlib.sha256(digest).hexdigest()
    return result


def work_matrix(work):
    import foldmatrix
    code = Path(foldmatrix.__file__).parent
    data = (code / "digit_examples.bin").read_bytes()
    images = [data[p + 1:p + 785] for p in range(0, len(data), 785)]
    with foldmatrix.Model(code / "digits.fmx", portable=True) as model:
        for image in images[:4]:
            model.scores(image)
        single = []
        for image in images[4:36]:
            start = clock()
            model.scores(image)
            single.append(ms(start))
        start = clock()
        scores = model.scores(b"".join(images))
        return dict(one_image_ms=statistics.median(single), hundred_images_ms=ms(start),
                    scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest())


def work_rows(work):
    import foldfast
    with foldfast.Image(work / "records.frx", cache_bytes=16 * MIB) as image:
        result = passes(image, image.size)
        start = clock()
        result["verify_sha256"] = image.verify()
        result["verify_ms"] = ms(start)
        result["native_rows"] = image.stats()["native_rows"]
    return result


def work_dictionary(work):
    import foldfast
    with foldfast.Image(work / "text.txt.frx", cache_bytes=16 * MIB) as image:
        result = passes(image, image.size, image.stats)
        stats = image.stats()
        result.update(page_cache_bytes=stats["hot_bytes"], dictionary_bytes=stats["warm_bytes"],
                      native_pages=stats["native_pages"])
    return result


def work_serve(work):
    import http.client
    from foldserve import LocalFile
    with LocalFile(work / "text.txt.frx") as service:
        parts = urlsplit(service.url)
        with socket.socket() as first:
            first.settimeout(5)
            first.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            first.connect((parts.hostname, parts.port))
            first.sendall(f"GET {parts.path} HTTP/1.0\r\nHost: {parts.netloc}\r\n\r\n".encode("ascii"))
            first.recv(1)
            time.sleep(0.3)  # The server has filled the send buffer and waits for the player.
            connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=15)
            start = clock()
            try:
                connection.request("GET", parts.path, headers={"Range": "bytes=8000000-8000099"})
                response = connection.getresponse()
                body = response.read()
                return dict(second_request_ms=ms(start), status=response.status,
                            body_sha256=hashlib.sha256(body).hexdigest())
            except OSError as exc:
                return dict(second_request_ms=ms(start), status=None, error=type(exc).__name__)
            finally:
                connection.close()


WORKERS = {"fold": work_fold, "csv": work_csv, "query": work_query, "query-native": work_query,
           "matrix": work_matrix, "rows": work_rows, "dictionary": work_dictionary, "serve": work_serve}
# Cases that measure the standard-library paths hide the native modules.
PURE = {"csv", "query", "matrix", "rows"}


def worker(args):
    if args.worker in PURE:
        for name in NATIVE:
            sys.modules[name] = None
    sys.path.insert(0, str(args.code))
    print(json.dumps(WORKERS[args.worker](args.work)))


# Orchestration.

def earlier(folder):
    """Extract the earlier revision and give it the same optional binaries."""
    if subprocess.run(["git", "diff", "--quiet", BEFORE, "--", "*.c", "*.cu"], cwd=ROOT).returncode:
        raise SystemExit("A C source differs from the earlier revision. Binaries cannot be shared.")
    folder.mkdir()
    archive = folder.with_suffix(".tar")
    subprocess.check_call(["git", "archive", "--output", str(archive), BEFORE], cwd=ROOT)
    shutil.unpack_archive(archive, folder, filter="data")
    archive.unlink()
    for name in BINARIES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, folder / name)
    return folder


def prepare(work, cases):
    """Create every input with the current code. No timing includes this."""
    sys.path.insert(0, str(ROOT))
    import fold
    import foldfast
    import foldquery
    import ram_fixture
    made = {}
    if {"fold", "dictionary", "serve"} & set(cases):
        text_source(work / "text.bin")
        made["text_sha256"] = sha(work / "text.bin")
    if "fold" in cases:
        fold.pack(work / "text.bin", work / "text.fold")
        made["fold_bytes"] = (work / "text.fold").stat().st_size
    if {"dictionary", "serve"} & set(cases):
        made["text_frx"] = foldfast.build(work / "text.bin", work / "text.txt.frx")
        with foldfast.Image(work / "text.txt.frx") as image:
            made["text_frx_layout"] = image.layout()
    if {"csv", "query", "query-native"} & set(cases):
        shutil.copy2(ROOT / "sales.frq", work / "sales.frq")
        with foldquery.Table(work / "sales.frq") as table:
            table.export(work / "sales.csv")
        made["sales_csv_bytes"] = (work / "sales.csv").stat().st_size
    if "rows" in cases and foldfast.native:
        with (work / "records.bin").open("xb") as out:
            for generation in range(2):
                out.writelines(ram_fixture.page(generation, index) for index in range(512))
        made["records_frx"] = foldfast.build(work / "records.bin", work / "records.frx")
        with foldfast.Image(work / "records.frx") as image:
            made["records_frx_layout"] = image.layout()
    return made


def summarize(samples):
    summary = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if key.endswith("_ms") and all(isinstance(value, (int, float)) for value in values):
            summary[key] = statistics.median(values)
        elif key == "hit_rate":
            summary[key] = statistics.median(values)
    return summary


def same(before, after, keys):
    for key in keys:
        values = {json.dumps(sample.get(key), sort_keys=True) for sample in before + after}
        if len(values) != 1:
            raise SystemExit(f"The two revisions disagree on {key}")


CHECKS = {"fold": ("restored_sha256", "counts"), "csv": ("frq_sha256",),
          "query": ("answers_sha256", "stores"), "query-native": ("answers_sha256", "stores"),
          "matrix": ("scores_sha256",), "rows": ("crc32", "verify_sha256"), "dictionary": ("crc32",),
          "serve": ()}


def measure(args):
    (ROOT / "trial").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "trial", prefix="changes-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        old = earlier(Path(tmp) / "before")
        report = dict(
            date=time.strftime("%Y-%m-%d"), python=platform.python_version(), os=platform.platform(),
            processor=platform.processor(), logical_processors=os.cpu_count(), before=BEFORE,
            after=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            uncommitted=bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                                     cwd=ROOT)),
            measured_sha256={name: sha(ROOT / name) for name in MODULES},
            native_modules=[name for name in BINARIES if (ROOT / name).is_file()],
            trials=args.trials, reads_per_pass=READS, methodology=METHOD, inputs=prepare(work, args.case),
            cases={})
        for case in args.case:
            if case == "rows" and not (work / "records.frx").exists():
                report["cases"][case] = dict(skipped="Needs _foldrows to write the test file")
                continue
            if case == "query-native" and not (ROOT / "_foldbits.pyd").is_file():
                report["cases"][case] = dict(skipped="Needs _foldbits")
                continue
            samples = dict(before=[], after=[])
            for trial in range(args.trials):
                order = [("before", old), ("after", ROOT)]
                for label, code in order[::-1] if trial % 2 else order:
                    command = [sys.executable, "-B", __file__, "--worker", case, "--code", code, "--work", work]
                    samples[label].append(json.loads(subprocess.check_output(command)))
                print(f"{case} trial {trial + 1}/{args.trials}", file=sys.stderr, flush=True)
            same(samples["before"], samples["after"], CHECKS[case])
            report["cases"][case] = dict(before=summarize(samples["before"]), after=summarize(samples["after"]),
                                         verified_identical=list(CHECKS[case]), samples=samples)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save a new JSON file instead of printing")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--code", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if args.trials < 1 or (args.out and args.out.exists()):
        parser.error("Use a positive number of trials and a new output path")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)  # Now, not after minutes of measuring.
    text = json.dumps(measure(args), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:  # As .gitattributes asks
            out.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
