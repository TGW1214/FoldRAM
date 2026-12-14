"""Compare changing queries over a prepared archive and its in-memory original."""

import argparse
import json
import random
import statistics
import tempfile
from pathlib import Path
from time import perf_counter_ns

from bench import select_counter
from fold import Archive, pack


def benchmark(path):
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("Need at least 8 bytes")
    rng = random.Random(42)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        packed = Path(tmp) / "check.fold"
        pack(path, packed)
        with Archive(packed) as archive:
            # Warm up both representations on a different query.
            archive.count(b"!")
            raw.count(b"!")
            for trial in range(32):
                pos = rng.randrange(len(raw) - 7)
                term = raw[pos:pos + 8]
                counter = select_counter(term)
                row = dict(offset=pos, hex=term.hex(), raw_method=counter.__name__)
                actions = {"raw": lambda: counter(raw, term), "fold": lambda: archive.count(term)}
                for mode in (("raw", "fold") if trial % 2 else ("fold", "raw")):
                    start = perf_counter_ns()
                    count = actions[mode]()
                    row[mode + "_ms"] = (perf_counter_ns() - start) / 1e6
                    if count != row.setdefault("matches", count):
                        raise ValueError(f"Count mismatch at offset {pos}")
                rows.append(row)
    return dict(input=path.name, seed=42, trials=len(rows),
                distinct_patterns=len({r["hex"] for r in rows}),
                fold_faster=sum(r["fold_ms"] < r["raw_ms"] for r in rows),
                raw_median_ms=statistics.median(r["raw_ms"] for r in rows),
                fold_median_ms=statistics.median(r["fold_ms"] for r in rows),
                raw_total_ms=sum(r["raw_ms"] for r in rows),
                fold_total_ms=sum(r["fold_ms"] for r in rows), queries=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(benchmark(parser.parse_args().source), indent=2))
