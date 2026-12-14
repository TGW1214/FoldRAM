"""End-to-end FoldRAM 2 tests. Run python -B -m unittest -v test_foldfast."""

import hashlib
import random
import tempfile
import unittest
from unittest.mock import patch
from compression import zstd
from pathlib import Path

import foldfast
from foldfast import Image, build

try:
    import _foldrows
except ImportError:
    _foldrows = None


PAGE = 4096
MIB = 1024**2


def records(width, seed):
    """Mix a linear column, exceptions, constant bytes and an unpredictable column."""
    rng = random.Random(seed)
    base = rng.randbytes(width)
    output = bytearray()
    for i in range(PAGE // width):
        row = bytearray(base)
        row[0] = (base[0] + 19 * i) % 256
        if i == 7:
            row[1] ^= 123
        row[-width // 4:] = rng.randbytes(width // 4)
        output.extend(row)
    return bytes(output)


class ImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="test-fast-")
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.source = folder / "原文.bin"
        self.target = folder / "保存.frx"
        self.output = folder / "復元.bin"

    def encode(self, data):
        self.source.write_bytes(data)
        build(self.source, self.target)

    def roundtrip(self, data):
        self.encode(data)
        sha = hashlib.sha256(data).hexdigest()
        n = len(data)
        for budget in (0, 16 * MIB):
            with self.subTest(cache=budget), Image(self.target, cache_bytes=budget) as f:
                self.assertEqual(f.size, n)
                self.assertIsInstance(f.stats(), dict)
                self.assertEqual(f.read_at(n, 0), b"")
                self.assertEqual(f.read_at(0, n), data)
                self.assertEqual(f.verify(), sha)
                rng = random.Random(332)
                for _ in range(96):
                    start = rng.randrange(n + 1)
                    count = rng.randrange(min(n - start, 3 * PAGE) + 1)
                    self.assertEqual(f.read_at(start, count), data[start:start + count])
        with Image(self.target) as f:
            f.export(self.output)
        self.assertEqual(self.source.read_bytes(), data)
        self.assertEqual(self.output.read_bytes(), data)

    def test_empty(self):
        self.roundtrip(b"")

    def test_tiny(self):
        self.roundtrip(b"\xff")

    def test_exact_page(self):
        self.roundtrip(bytes(range(256)) * 16)

    def test_binary_and_tail(self):
        self.roundtrip(random.Random(47).randbytes(MIB + 819))

    def test_repeated_and_zero_pages(self):
        random_page = random.Random(592).randbytes(PAGE)
        self.roundtrip((random_page + bytes(PAGE) + random_page + b"a" * PAGE) * 93)

    def test_multimegabyte_text(self):
        rows = [f"{i:05d}\t東京計測所\tpressure={i % 97}  status=OK\r\n".encode()
                for i in range(4096)]
        data = b"".join(rows) * 17 + "終端".encode()
        self.assertGreater(len(data), 2 * MIB)
        self.roundtrip(data)

    def test_fixed_width_records(self):
        pages = [records(8 << (i % 6), i) for i in range(100)]
        self.roundtrip(b"".join(pages + pages[::-1]) + b"tail")

    def test_shared_dictionary_memory_modes(self):
        rng = random.Random(8675)
        base = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz ", k=31117))
        source = b"".join(base + str(i).encode() for i in range(45))
        self.encode(source)
        self.assertLess(self.target.stat().st_size, len(source) // 3)
        for low in (True, False):
            with Image(self.target, cache_bytes=65536, low_memory=low) as f:
                self.assertEqual(f.read_at(4091, 38421), source[4091:42512])
                self.assertEqual(f.verify(), hashlib.sha256(source).hexdigest())
                self.assertEqual(f.stats()["dictionaries_loaded"], 1)
                self.assertLessEqual(f.stats()["warm_bytes"] + f.stats()["hot_bytes"], 65536)

    def test_portable_reader_and_builder(self):
        source = b"".join(records(64, n) for n in range(80))
        self.encode(source)
        with patch.object(foldfast, "native", None):
            with Image(self.target, low_memory=True) as f:
                self.assertEqual(f.read(), source)
            build(self.source, self.output)
            with Image(self.output) as f:
                self.assertEqual(f.read(), source)

    def test_seek_and_readinto(self):
        self.encode(b"0123456789" * 2000)
        with Image(self.target, low_memory=True) as f:
            self.assertEqual(f.seek(4094), 4094)
            buff = bytearray(7)
            self.assertEqual(f.readinto(buff), 7)
            self.assertEqual(buff, b"4567890")
            self.assertEqual(f.tell(), 4101)
            self.assertEqual(f.seek(-3, 2), 19997)
            self.assertEqual(f.read(4), b"789")
            self.assertEqual(f.read(1), b"")

    def test_page_boundaries_with_one_page_cache(self):
        data = b"".join(bytes([i]) * PAGE for i in range(13)) + b"!"
        self.encode(data)
        with Image(self.target, cache_bytes=PAGE) as f:
            for i in [1, 2, 12, 3, 1, 12, 13]:
                for delta in (-1, 0, 1):
                    start = i * PAGE + delta
                    for size in (0, 1, PAGE, PAGE + 1, PAGE * 3):
                        length = min(size, len(data) - start)
                        self.assertEqual(f.read_at(start, length), data[start:start + length])

    def test_reject_invalid_ranges(self):
        self.encode(b"123")
        with Image(self.target) as f:
            for start, length in [(-1, 1), (0, -1), (1, 3), (3, 1), (4, 0), (2**70, 5)]:
                with self.subTest(start=start, length=length), self.assertRaises(ValueError):
                    f.read_at(start, length)

    def test_preserve_existing_files(self):
        self.encode(b"original")
        original = self.target.read_bytes()
        self.source.write_bytes(b"changed")
        with self.assertRaises(FileExistsError):
            build(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), original)
        with Image(self.target) as f, self.assertRaises(FileExistsError):
            f.export(self.source)
        self.assertEqual(self.source.read_bytes(), b"changed")

    def test_detect_corruption_on_open_or_verify(self):
        self.encode(random.Random(183).randbytes(8 * PAGE + 10))
        raw = self.target.read_bytes()
        for name, damaged in {
            "magic": bytes([raw[0] ^ 1]) + raw[1:],
            "short": raw[:4],
            "truncated": raw[:-1],
            "payload": raw[:len(raw) // 2] + bytes([raw[len(raw) // 2] ^ 1]) + raw[len(raw) // 2 + 1:],
        }.items():
            with self.subTest(name=name):
                self.target.write_bytes(damaged)
                with self.assertRaises((ValueError, OSError, EOFError, zstd.ZstdError)):
                    with Image(self.target) as f:
                        f.verify()


@unittest.skipUnless(_foldrows is not None, "Optional native codec not installed")
class NativeTests(unittest.TestCase):
    def test_native_and_python_decoders(self):
        for width in (8, 16, 32, 64, 128, 256):
            for seed in range(5):
                with self.subTest(width=width, seed=seed):
                    raw = records(width, seed)
                    payload = _foldrows.encode(raw)
                    self.assertIsInstance(payload, bytes)
                    self.assertEqual(_foldrows.decode(payload), raw)
                    self.assertEqual(foldfast._unrows(payload), raw)

    def test_native_falls_back(self):
        self.assertIsNone(_foldrows.encode(random.Random(194).randbytes(PAGE)))


if __name__ == "__main__":
    unittest.main()
