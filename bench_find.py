"""Time a search of an FRX against a start-to-end scan of it and a search of the original file.

The input is the repository's standard snapshot fixture: eight 128 MiB generations
in which a quarter of the 64 KiB blocks change each time. Every count is compared
with the count in the original bytes before a time is kept.
"""
import argparse
import hashlib
import json
import mmap
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE = ("_foldrows", "_foldpages")
METHOD = [
    "Fresh process per sample, alternating the engines. OS caches retained. Building the FRX is not timed.",
    "Patterns: stamp, the 8-byte time stamp of one record. late, 12 random bytes of a block that changed in the "
    "seventh generation. common, a text that every record contains. absent, a text that never occurs.",
    "frx: foldfind.count() on the FRX, which decodes each stored page once.",
    "frx_scan: the same count from read_at() over the FRX from start to end in 1 MiB steps, without a page cache.",
    "original: bytes.find over a memory map of the uncompressed 1 GiB file.",
]


def fixture(path):
    """The snapshots of ram_fixture.build(), without its second file."""
    sys.path.insert(0, str(ROOT))
    import ram_fixture
    with path.open("xb") as out:
        pages = [ram_fixture.page(0, i) for i in range(2048)]
        for generation in range(8):
            if generation:
                for i in range(generation % 4, 2048, 4):
                    pages[i] = ram_fixture.page(generation, i)
            out.writelines(pages)


def patterns(source):
    with source.open("rb") as f:
        f.seek(7 * 128 * 2**20 + 1234 * 65536 + 40 * 64 + 44)     # inside the random field of a record
        late = f.read(12)
    return dict(stamp=struct.pack("<Q", 1700000000 + 777 * 1024 + 300), late=late,
                common=b"telemetry", absent=b"no such bytes here")


def clock(call):
    start = time.perf_counter_ns()
    result = call()
    return round((time.perf_counter_ns() - start) / 1e6, 3), result


def worker(engine, work):
    if engine == "pure":
        for name in NATIVE:
            sys.modules[name] = None
    sys.path.insert(0, str(ROOT))
    import foldfast
    import foldfind
    source = work / "snapshots.bin"
    wanted = patterns(source)
    out = dict(native_pages=bool(foldfast.pages_codec), native_rows=bool(foldfast.native))
    with source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as original:
        def direct(pattern, data=original):
            total, at = 0, data.find(pattern)
            while at >= 0:
                total, at = total + 1, data.find(pattern, at + 1)
            return total

        def scan(image, pattern):
            total, keep, at = 0, len(pattern) - 1, 0
            while at + keep < image.size:
                total += direct(pattern, image.read_at(at, min(2**20 + keep, image.size - at)))
                at += 2**20
            return total

        for name, pattern in wanted.items():
            out[f"original_{name}_ms"], expected = clock(lambda: direct(pattern))
            with foldfind.open_file(work / "snapshots.bin.frx") as image:
                out[f"frx_{name}_ms"], found = clock(lambda: foldfind.count(image, pattern))
            if name == "stamp":
                with foldfast.Image(work / "snapshots.bin.frx", cache_bytes=0) as image:
                    out["frx_scan_stamp_ms"], scanned = clock(lambda: scan(image, pattern))
                if scanned != expected:
                    raise SystemExit("The scan of the FRX disagrees with the original")
            if found != expected:
                raise SystemExit(f"The count of {name} disagrees with the original")
            out[f"{name}_matches"] = expected
    print(json.dumps(out))


def measure(trials):
    sys.path.insert(0, str(ROOT))
    import foldfast
    engines = ["pure"] + (["native"] if foldfast.pages_codec else [])
    (ROOT / "trial").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "trial", prefix="find-") as tmp:
        work = Path(tmp)
        fixture(work / "snapshots.bin")
        built = foldfast.build(work / "snapshots.bin", work / "snapshots.bin.frx")
        with foldfast.Image(work / "snapshots.bin.frx") as image:
            layout = image.layout()
        samples = {engine: [] for engine in engines}
        for trial in range(trials):
            for engine in engines[::-1] if trial % 2 else engines:
                command = [sys.executable, "-B", __file__, "--worker", engine, "--work", work]
                samples[engine].append(json.loads(subprocess.check_output(command)))
            print(f"trial {trial + 1}/{trials}", file=sys.stderr, flush=True)
    cases = {}
    for engine, runs in samples.items():
        if any(run["native_pages"] != (engine == "native") for run in runs):
            raise SystemExit(f"The {engine} sample ran with the wrong engine")
        summary = {key: statistics.median(run[key] for run in runs) for key in runs[0] if key.endswith("_ms")}
        summary.update({key: runs[0][key] for key in runs[0] if key.endswith("_matches")})
        cases[engine] = dict(summary, samples=runs)
    digests = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("foldfind.py", "foldfast.py")}
    return dict(date=time.strftime("%Y-%m-%d"), python=platform.python_version(), os=platform.platform(),
                processor=platform.processor(), logical_processors=os.cpu_count(), trials=trials,
                measured_sha256=digests, methodology=METHOD, frx=built, frx_layout=layout, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save a new JSON file instead of printing")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--worker", choices=("pure", "native"), help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.work)
    if args.trials < 1 or (args.out and args.out.exists()):
        parser.error("Use a positive number of trials and a new output path")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)  # Now, not after minutes of measuring.
    text = json.dumps(measure(args.trials), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
