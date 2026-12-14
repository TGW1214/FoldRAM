"""Compare CPU startup from FMX, Zstd, seekable Zstd and Parquet.

Use the same compressed FoldMatrix kernel after every load. There is no inference
engine in the storage codecs. All alternate files live in a temporary directory.
"""
import argparse
from compression import zstd
import hashlib
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import foldmatrix as fm
from ram_bench import memory

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "trial" / "matrix"
FRAME = 65536
HEADER = fm.HEADER.size
FILES = ("fmx", "fmx_zstd", "fmx_seekable", "fmx_parquet",
         "byte", "byte_zstd", "byte_seekable", "byte_parquet", "bool_parquet")
MODES = (*FILES, "fmx_zstd_native", "fmx_seekable_native")


def write_file(path, mode, packed, expanded):
    """Two inputs carrying the same signs, thresholds and final affine terms."""
    src = packed if mode.startswith("fmx") else expanded
    if mode.endswith("_zstd"):
        path.write_bytes(zstd.compress(src, level=3))
    elif mode.endswith("_seekable"):
        from pyzstd import SeekableZstdFile
        with SeekableZstdFile(path, "xb", level_or_option=3, max_frame_content_size=FRAME) as f:
            f.write(src)
        with SeekableZstdFile(path, "rb") as f:
            count, _, length = f.seek_table_info
            if count != (len(src)+FRAME-1)//FRAME or length != len(src):
                raise ValueError("Wrong seek table")
            f.seek(FRAME-27)
            if f.read(65) != src[FRAME-27:FRAME+38]:
                raise ValueError("Cross-frame seek failed")
    elif mode.endswith("_parquet"):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        if mode == "fmx_parquet":
            blocks = [src[i:i+FRAME] for i in range(0, len(src), FRAME)]
            table = pa.table({"fmx": pa.array(blocks, type=pa.binary())})
        else:
            raw = np.frombuffer(src, np.uint8, fm.UNPACKED, HEADER)
            signs = raw if mode == "byte_parquet" else raw.view(np.bool_)
            table = pa.table({"sign": pa.array(signs)})
        with pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=3,
                              use_dictionary=mode == "byte_parquet", store_schema=False,
                              write_statistics=False) as writer:
            if mode != "fmx_parquet":
                writer.add_key_value_metadata({b"fmx": src[:HEADER]+src[-fm.META:]})
            writer.write_table(table, row_group_size=table.num_rows)
    else:
        path.write_bytes(src)


def reader(mode):
    """Import only the matching libraries in this format's measurement process."""
    if mode.endswith("_native"):
        from native_seek import _load
        decode = _load().decode_all
        return lambda path: decode(path.read_bytes(), HEADER + fm.PACKED + fm.META)
    if mode.endswith("_seekable"):
        from pyzstd import SeekableZstdFile

        def seekable(path):
            with SeekableZstdFile(path, "rb") as f:
                return f.read()
        return seekable
    if mode.endswith("_zstd"):
        return lambda path: zstd.decompress(path.read_bytes())
    if mode.endswith("_parquet"):
        import pyarrow.parquet as pq

        def parquet(path):
            with pq.ParquetFile(path, pre_buffer=False) as file:
                column = file.read(use_threads=False).column(0)
                if mode == "fmx_parquet":
                    return b"".join(column.to_pylist())
                info = file.metadata.metadata[b"fmx"]
                if len(column) != fm.UNPACKED or column.null_count:
                    raise ValueError("Unexpected sign column")
                # Arrow BOOLEAN already contains one bit per sign. Consume it
                # directly instead of expanding and re-packing the column.
                values = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
                if values.offset:
                    raise ValueError("Unexpected nonzero Arrow offset")
                n = fm.UNPACKED if mode == "byte_parquet" else fm.UNPACKED//8
                bits = values.buffers()[1].slice(0, n).to_pybytes()
                return info[:HEADER] + bits + info[HEADER:]
        return parquet
    return Path.read_bytes


def prepare(data, mode):
    """Obtain the same verified FMX payload for all readers."""
    magic, digest = fm.HEADER.unpack_from(data)
    if mode.startswith("fmx"):
        payload = data[HEADER:]
    else:
        import numpy as np
        if mode == "bool_parquet":
            signs = data[HEADER:-fm.META]
        else:
            view = np.frombuffer(data, np.uint8, fm.UNPACKED, HEADER)
            if view.max() > 1:
                raise ValueError("Invalid byte sign")
            signs = np.packbits(view, bitorder="little").tobytes()
        # Only layer 0 has padding. Restore two zero bytes per 784-bit row.
        n, m = fm.LAYERS[0]
        end = m*n//8
        first = np.frombuffer(signs, np.uint8, end).reshape(m, n//8)
        padded = np.zeros((m, fm.STRIDES[0]), np.uint8)
        padded[:, :n//8] = first
        payload = padded.tobytes() + signs[end:] + data[-fm.META:]
    if magic != fm.MAGIC or hashlib.sha256(payload).digest() != digest:
        raise ValueError("FMX checksum failed")
    fm._validate(payload)
    return payload


def timings(samples):
    return {"median_us": median(samples), "samples_us": samples}


def measure(folder, mode, repeats):
    load = reader(mode)
    if not mode.startswith("fmx"):
        import numpy  # noqa: F401 - exclude library import from format timings
    if fm._library() is None:
        raise RuntimeError("Build the CPU DLL before running this benchmark")
    path = folder / mode.removesuffix("_native")
    pictures = (folder / "first-images").read_bytes()
    first_image = pictures[:784]
    baseline = memory()
    samples = {key: [] for key in ("read_decode", "prepare_verify", "load",
                                   "first_forward", "load_plus_first")}
    for i in range(repeats + 1):
        t0 = perf_counter_ns()
        data = load(path)
        t1 = perf_counter_ns()
        payload = prepare(data, mode)
        del data
        t2 = perf_counter_ns()
        result = fm._native_forward(payload, first_image)
        t3 = perf_counter_ns()
        row = {key: ns/1000 for key, ns in zip(samples, (t1-t0, t2-t1, t2-t0, t3-t2, t3-t0))}
        if not i:
            initial = row
            first_scores = result.tobytes()
        else:
            if result.tobytes() != first_scores:
                raise ValueError("Unstable prediction")
            for key in samples:
                samples[key].append(row[key])
        if i < repeats:
            del payload

    # Same resident model and same sequence of images after all storage paths.
    warm = []
    for _ in range(17):
        for j in range(0, len(pictures), 784):
            image = pictures[j:j+784]
            start = perf_counter_ns()
            fm._native_forward(payload, image)
            warm.append((perf_counter_ns()-start)/1000)
    after = memory()
    # Leave the evaluation set and all-output verification out of measured RAM.
    expected = (ROOT / "digits.fmx").read_bytes()
    if payload != expected[HEADER:] or fm.HEADER.pack(fm.MAGIC, hashlib.sha256(payload).digest()) != expected[:HEADER]:
        raise ValueError("Different model after restoration")
    scores = fm._native_forward(payload, (folder / "holdout").read_bytes())
    if first_scores != scores[:10].tobytes():
        raise ValueError("First prediction differs from full batch")
    return dict(stored_bytes=path.stat().st_size, first_pass_us=initial,
                times={key: timings(values) for key, values in samples.items()},
                resident_forward=timings(warm[128:]), baseline=baseline, after=after,
                logits_sha256=hashlib.sha256(scores).hexdigest(), exact_fmx=True)


def benchmark(folder, repeats, order_seed):
    import numpy as np
    import pyarrow
    import pyzstd
    from matrix_export import encode
    fmx_path = ROOT / "digits.fmx"
    packed = fmx_path.read_bytes()
    with np.load(DATA / "bnn.npz", allow_pickle=False) as params:
        if encode(params, packed=True) != fm.read_model(fmx_path):
            raise ValueError("Training export differs from FMX")
        expanded = packed[:HEADER] + encode(params, packed=False)
    with np.load(DATA / "test.npz", allow_pickle=False) as test:
        images, labels = test["images"], test["labels"]
    if images.shape != (10000, 784) or images.dtype != np.uint8:
        raise ValueError("Unexpected holdout")
    (folder / "holdout").write_bytes(images.tobytes())
    (folder / "first-images").write_bytes(images[:128].tobytes())
    # Independent control uses the one-byte AVX2 kernel for all 100,000 scores.
    control = fm._native_forward(expanded[HEADER:], images.tobytes(), packed=False)
    digest = hashlib.sha256(control).hexdigest()
    correct = int((np.asarray(control).reshape(-1, 10).argmax(1) == labels).sum())
    for mode in FILES:
        write_file(folder / mode, mode, packed, expanded)
    order = list(MODES)
    random.Random(order_seed).shuffle(order)
    methods = {}
    for mode in order:
        cmd = [sys.executable, "-B", __file__, "--worker", mode, "--directory", folder,
               "--repeats", str(repeats)]
        result = json.loads(subprocess.check_output(cmd))
        if result["logits_sha256"] != digest:
            raise ValueError(f"Logits differ from the byte-per-sign control for {mode}")
        methods[mode] = result
    return dict(python=platform.python_version(), os=platform.platform(),
                numpy=np.__version__, pyarrow=pyarrow.__version__, pyzstd=pyzstd.__version__,
                 zstd=zstd.zstd_version, frame_bytes=FRAME, level=3, repeats=repeats, order_seed=order_seed,
                model_sha256=hashlib.sha256(packed).hexdigest(),
                logits_reference_sha256=digest, verified_all_results=True,
                correct=correct, total=len(labels), n_logits=len(control),
                methods={k: methods[k] for k in MODES},
                methodology=[
                    "fmx variants contain the exact same FMX bytes. Plain, single-frame Zstd, "
                    "pyzstd seekable (64 KiB) or Parquet BINARY rows of up to 64 KiB.",
                    "byte variants store a 40-byte FMX header, one uint8 per sign (0/1), "
                    "and the original thresholds/scales/biases. Repack once before inference.",
                    "Parquet sign variants use one UINT8 dictionary or BOOLEAN column and "
                    "embedded header and tail metadata. BOOLEAN goes directly from Arrow "
                    "bits to padded FMX rows. All Parquet files have one row group and Zstd 3.",
                    "One fresh process per method. Library imports and DLL loading excluded. "
                    "OS caches left intact. No claim of cold disk times. Reopen and load the "
                    "entire model each time. Report first pass separately, then medians.",
                    "load includes decoding, repacking if needed, FMX SHA-256 and validation. "
                    "load_plus_first includes the first single-image native CPU forward. "
                    "resident_forward reports 2048 single-image calls after 128 warm-ups.",
                    "The _native paths decode the same Zstd and seekable files in one call to ZSTD_decompress 1.5.7 with known size.",
                    "All paths use the same packed FMX CPU kernel. The formats do not "
                    "execute inference. Compare all holdout logits with a byte-per-sign kernel.",
                    "baseline and after are process counters in bytes including Python and "
                    "method-specific dependencies, measured before reading all test images."
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--order-seed", type=int, default=314159)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    if args.worker:
        report = measure(args.directory, args.worker, args.repeats)
    else:
        with tempfile.TemporaryDirectory(prefix="fold-matrix-formats-") as temp:
            report = benchmark(Path(temp), args.repeats, args.order_seed)
    data = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(data, encoding="utf-8")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
