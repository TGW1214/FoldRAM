"""Make deterministic benchmark inputs in a new/empty testing directory."""
import argparse
import random
import struct
from pathlib import Path

BLOCK = 65536
SEED = 20261214


def page(version, index):
    # Each unique page contains 1,024 synthetic 64-byte fixed-width records.
    # The random part occupies 24 bytes, and the remainder has structured fields.
    rng = random.Random(SEED + version * 2048 + index)
    raw = bytearray(BLOCK)
    for i in range(1024):
        struct.pack_into("<QII24s24s", raw, i * 64, 1700000000 + index * 1024 + i,
                         i % 80, version, b"sample/telemetry/v1", rng.randbytes(24))
    return raw


def build(directory):
    directory.mkdir(exist_ok=True)
    with (directory / "snapshots-1GiB.bin").open("xb") as f:
        # Eight 128 MiB snapshots. One quarter of the blocks change per generation.
        pages = [page(0, i) for i in range(2048)]
        for generation in range(8):
            if generation:
                for i in range(generation % 4, 2048, 4):
                    pages[i] = page(generation, i)
            f.writelines(pages)
    rng = random.Random(SEED)
    with (directory / "random-64MiB.bin").open("xb") as f:
        for _ in range(64):
            f.write(rng.randbytes(1024**2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
