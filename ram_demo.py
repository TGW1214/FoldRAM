"""Build a small, non-private demo archive for the desktop app."""
from pathlib import Path
import tempfile

from foldram import create


def build(target):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "sample.log"
        with log.open("xb") as f:
            for i in range(1 << 18):
                text = (f"FoldRAM  DEMO  |  row {i:06d}  |  stream {i % 13:02d}  |  "
                        f"level {(i * 7) % 100:02d}  |  OK")
                f.write(text.encode("ascii").ljust(63, b" ") + b"\n")
        create(log, target, block_size=16384)


if __name__ == "__main__":
    build(Path(__file__).with_name("example.fram"))
