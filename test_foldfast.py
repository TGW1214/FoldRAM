"""End-to-end FoldRAM 2 tests. Run python -B -m unittest -v test_foldfast."""

import hashlib
import io
import random
import tarfile
import tempfile
import unittest
import zipfile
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

    def test_folder_as_an_uncompressed_zip_or_tar_inside_one_image(self):
        # One image holds one file, so a folder travels as an archive that the
        # standard library can read member by member straight from the image.
        rng = random.Random(12)
        members = {"notes/readme.txt": "同じ行\n".encode() * 3000, "data/a.bin": rng.randbytes(70000),
                   "data/b.bin": bytes(50000), "data/copy of a.bin": None}
        members["data/copy of a.bin"] = members["data/a.bin"]
        for kind in ("zip", "tar"):
            source = self.source.with_suffix("." + kind)
            target = self.target.with_suffix(f".{kind}.frx")
            if kind == "zip":
                with zipfile.ZipFile(source, "w", zipfile.ZIP_STORED) as archive:
                    for name, data in members.items():
                        archive.writestr(name, data)
            else:
                with tarfile.open(source, "w") as archive:
                    for name, data in members.items():
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
            build(source, target)
            # Members are not aligned to pages, so the repeated file is not shared.
            # The text and the zeros still shrink.
            self.assertLess(target.stat().st_size, source.stat().st_size * 3 // 4)
            for low in (False, True):
                with self.subTest(kind=kind, low_memory=low), Image(target, low_memory=low) as f:
                    if kind == "zip":
                        with zipfile.ZipFile(f) as archive:
                            self.assertEqual(sorted(archive.namelist()), sorted(members))
                            self.assertIsNone(archive.testzip())
                            found = {name: archive.read(name) for name in members}
                    else:
                        with tarfile.open(fileobj=f, mode="r:") as archive:
                            found = {m.name: archive.extractfile(m).read() for m in archive}
                    self.assertEqual(found, members)
                    # Only the pages that hold the members were decoded.
                    self.assertLess(f.stats()["disk_reads"], 3 * f.pages)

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

    def test_progress_summary_and_cancel(self):
        data = random.Random(5).randbytes(9 * MIB + 123)
        n, sha = len(data), hashlib.sha256(data).hexdigest()
        self.source.write_bytes(data)
        calls = []
        summary = build(self.source, self.target, progress=lambda *step: calls.append(step))
        # Once before every 4 MiB group and once at the end.
        self.assertEqual(calls, [(0, n), (4 * MIB, n), (8 * MIB, n), (n, n)])
        self.assertEqual(summary, dict(pages=2305, unique_pages=2305, source_bytes=n,
                                       stored_bytes=self.target.stat().st_size, source_sha256=sha))

        class Stop(Exception):
            pass

        def cancel(done, total):
            if done:
                raise Stop

        with Image(self.target) as f:
            for action in (f.verify, lambda report: f.export(self.output, report)):
                calls.clear()
                self.assertEqual(action(lambda *step: calls.append(step)), sha)
                self.assertEqual((calls[0], calls[-1]), ((0, n), (n, n)))
                self.assertEqual(calls, sorted(set(calls)))
                self.assertGreater(len(calls), 9)
            self.assertEqual(self.output.read_bytes(), data)
            self.output.unlink()
            with self.assertRaises(Stop):
                f.export(self.output, cancel)
            self.assertFalse(self.output.exists())
            with self.assertRaises(Stop):
                f.verify(cancel)
            self.assertEqual(f.read_at(n - 5, 5), data[-5:])
        self.target.unlink()
        with self.assertRaises(Stop):
            build(self.source, self.target, progress=cancel)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), data)

    def test_layout_counts_each_stored_record_once(self):
        rng = random.Random(77)
        noise = rng.randbytes(3 * PAGE)
        base = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz ", k=31117))
        text = b"".join(base + str(i).encode() for i in range(45))
        data = noise * 2 + bytes(5 * PAGE) + text
        self.encode(data)
        for low in (False, True):
            with self.subTest(low_memory=low), Image(self.target, low_memory=low) as f:
                layout = f.layout()
                records = layout["records"]
                self.assertEqual(layout["pages"], f.pages)
                self.assertEqual(layout["stored_pages"], f.unique)
                self.assertEqual(sum(records.values()), f.unique)
                self.assertLess(f.unique, f.pages - 6)
                self.assertGreaterEqual(records["raw"], 3)
                self.assertGreater(records["shared"], 300)
                self.assertEqual(layout["dictionaries"], 1)
                self.assertEqual(layout["payload_bytes"]["raw"], records["raw"] * PAGE)
                self.assertEqual(layout["stored_bytes"], self.target.stat().st_size)
                self.assertEqual(f.stats()["disk_reads"], 0)
        with self.assertRaises(ValueError):
            f.layout()

    def test_dictionary_reserve_follows_the_number_of_groups(self):
        # One 4 MiB group holds at most one dictionary, so a 1 MiB budget keeps
        # 240 decoded pages beside it instead of setting four slots aside.
        rng = random.Random(8675)
        base = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz ", k=31117))
        self.encode(b"".join(base + str(i).encode() for i in range(45)))
        for low in (False, True):
            with self.subTest(low_memory=low), Image(self.target, MIB, low_memory=low) as f:
                self.assertGreater(f.pages, 300)
                for _ in range(2):
                    for page in range(240):
                        f.read_at(page * PAGE, PAGE)
                stats = f.stats()
                # The page that first needs the dictionary is decoded while the
                # cache is being resized and is the only one read twice.
                self.assertEqual(stats["hot_hits"], 239)
                self.assertEqual(stats["dictionaries_loaded"], 1)
                self.assertEqual(stats["hot_bytes"] + stats["warm_bytes"], MIB)

    def test_portable_row_decoder_follows_the_stored_layout(self):
        # Payloads written by hand from the layout, so this needs no native encoder.
        rng = random.Random(64)
        for width, spans, steps in ((64, [(5, 1), (40, 3)], [(10, 3), (63, 255)]),
                                    (256, [(0, 2), (100, 20)], [(7, 1)]),
                                    (8, [(6, 2)], [(0, 129), (1, 77)]),
                                    (16, [], [])):
            rows = PAGE // width
            base = rng.randbytes(width)
            page = bytearray(base * rows)
            stored = bytearray()
            for row in range(1, rows):
                for start, length in spans:
                    page[row*width+start:row*width+start+length] = part = rng.randbytes(length)
                    stored += part
                for column, step in steps:
                    page[row*width+column] = (base[column] + step*row) % 256
            fixes = [(rng.randrange(PAGE), rng.randrange(256)) for _ in range(9)]
            for position, value in fixes:
                page[position] = value
            payload = (bytes([width % 256, len(spans), len(steps), len(fixes)]) + base
                       + b"".join(bytes([start, length - 1]) for start, length in spans)
                       + b"".join(bytes(pair) for pair in steps)
                       + b"".join(position.to_bytes(2, "little") + bytes([value])
                                  for position, value in fixes) + stored)
            with self.subTest(width=width):
                self.assertEqual(foldfast._unrows(payload), page)
                if _foldrows is not None:
                    self.assertEqual(_foldrows.decode(payload), page)
                header = 4 + width + 2*len(spans) + 2*len(steps)
                damaged = [payload[:-1], payload + b"\0", payload[:3], b"\x07" + payload[1:],
                           payload[:header+1] + b"\x10" + payload[header+2:]]
                if spans:
                    damaged.append(payload[:4+width] + bytes([width - 1, 1]) + payload[6+width:])
                if steps and width < 256:  # One byte cannot name a column past 255.
                    at = 4 + width + 2*len(spans)
                    damaged.append(payload[:at] + bytes([width]) + payload[at+1:])
                for bad in damaged:
                    with self.assertRaises(ValueError):
                        foldfast._unrows(bad)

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

    def test_decoders_agree_on_damaged_payloads(self):
        rng = random.Random(1219)
        valid = [p for p in (_foldrows.encode(records(8 << (i % 6), i)) for i in range(60)) if p]
        self.assertGreater(len(valid), 30)

        def outcome(decode, payload):
            try:
                return decode(payload)
            except ValueError:
                return None

        rejected = 0
        for _ in range(4000):
            payload = bytearray(rng.choice(valid))
            for _ in range(rng.choice((1, 1, 2, 4))):
                if rng.random() < .8:
                    payload[rng.randrange(min(len(payload), 300))] = rng.randrange(256)
                else:
                    del payload[rng.randrange(1, len(payload)):]
            payload = bytes(payload)
            expected = outcome(_foldrows.decode, payload)
            self.assertEqual(outcome(foldfast._unrows, payload), expected)
            rejected += expected is None
        self.assertIn(rejected, range(400, 3600))


if __name__ == "__main__":
    unittest.main()
