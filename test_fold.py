"""Run with Python 3.14+ using python -m unittest -v test_fold."""

import hashlib
import random
import re
import tempfile
import unittest
from compression import zstd
from pathlib import Path

from fold import Archive, LEAF, PAGE, pack, unpack


class FoldTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "input.bin"
        self.packed = root / "archive.fold"
        self.restored = root / "restored.bin"

    def encode(self, data):
        self.source.write_bytes(data)
        pack(self.source, self.packed)

    def check_data(self, data, patterns):
        self.encode(data)
        with Archive(self.packed) as archive:
            self.assertEqual(archive.size, len(data))
            self.assertEqual(archive.digest, hashlib.sha256(data).digest())
            self.assertEqual(archive.read(0, len(data)), data)
            self.assertEqual(archive.read(len(data), 0), b"")
            self.assertEqual(b"".join(archive.chunks()), data)
            for pattern in patterns:
                with self.subTest(pattern=pattern):
                    # A zero-width lookahead includes matches at overlapping offsets.
                    expected = sum(1 for _ in re.finditer(b"(?=" + re.escape(pattern) + b")", data))
                    self.assertEqual(archive.count(pattern), expected)
        unpack(self.packed, self.restored)
        self.assertEqual(self.restored.read_bytes(), data)

    def test_empty(self):
        self.check_data(b"", [b"a", b"\x00"])

    def test_one_byte(self):
        self.check_data(b"\xff", [b"\xff", b"\x00", b"\xff\xff"])

    def test_overlapping_and_absent(self):
        data = b"aaaaa\nabababa\n" * 31 + b"aaaaa"
        self.check_data(data, [b"a", b"aaa", b"aba", b"ababa", b"aa\na", b"z", data, data + b"!"])

    def test_different_weights_for_reused_lines(self):
        rows = [b"X\n", b"XX\n", b"XXXX\n", b"XZXZX\n"]
        data = b"".join(rows[i] for i in [3, 0, 0, 1, 0, 2, 0, 1, 1] * 97) + b"XX"
        self.check_data(data, [b"X", b"XX", b"XXX", b"XZX", b"ZXZ", b"\nX", b"X\nXX"])

    def test_binary_and_line_breaks(self):
        data = (bytes(range(256)) + b"\x00.\r\n\n" + "辞書\n".encode()) * 29
        self.check_data(data, [b"\xff\x00.", b"\t\n\x0b", b".\r\n\n", "書\n".encode() + b"\0", b"\n"])

    def test_long_line_and_exact_leaf_boundary(self):
        data = b"a" * (LEAF - 1) + b"\n" + b"b" * (3 * LEAF + 1) + b"\n" + b"c" * LEAF
        self.check_data(data, [b"aa\nbb", b"bbbbb", b"b\ncc", b"c" * 17, b"\nc\n"])

    def test_crossing_many_rules(self):
        # Even the shortest leaves are much shorter than these search patterns.
        data = (b"\n" * 41 + b"A\nB\nC\n" * 23) * 17 + b"A\nB\n"
        self.check_data(data, [b"\n" * 31, b"A\nB\nC\n" * 12, data[25:208], data[-89:]])
        with Archive(self.packed) as archive:
            self.assertGreater(archive.height, 1)
            for offset in range(len(data) - 32):
                self.assertEqual(archive.read(offset, 33), data[offset:offset + 33])

    def test_multiple_pages_and_random_reads(self):
        rng = random.Random(704)
        data = rng.randbytes(PAGE * 10 + 31)
        self.check_data(data, [b"\0", b"\xff\n", data[PAGE - 12:PAGE + 20], data[-31:]])
        with Archive(self.packed) as archive:
            self.assertGreater(len(archive.pages), 8)
            for _ in range(150):
                start = rng.randrange(len(data) + 1)
                length = rng.randrange(min(4096, len(data) - start) + 1)
                self.assertEqual(archive.read(start, length), data[start:start + length])

    def test_large_pattern_streaming_fallback(self):
        data = b"".join(f"{n:05d} unique line\n".encode() for n in range(11000))
        pattern = data[PAGE - 512:PAGE + 512]
        self.encode(data)
        with Archive(self.packed) as archive:
            self.assertGreater((len(pattern) - 1) * len(archive.lengths), 8 * 1024**2)
            self.assertEqual(archive.count(pattern), 1)
            self.assertEqual(archive.count(pattern + b"!"), 0)

    def test_front_to_back_read_decodes_each_page_once(self):
        # Sorted storage scatters consecutive lines over every dictionary page.
        rng = random.Random(1219)
        lines = [b"%06d %s\n" % (n, rng.randbytes(48).hex().encode()) for n in range(9000)]
        rng.shuffle(lines)
        data = b"".join(lines)
        self.encode(data)
        with Archive(self.packed) as archive:
            pages = len(archive.pages)
            self.assertGreater(pages, 12)
            self.assertEqual(b"".join(archive.chunks()), data)
            self.assertEqual(archive.stats()["page_reads"], pages)
            self.assertEqual(archive.count(lines[77][:20]), 1)
            self.assertEqual(archive.stats()["page_reads"], pages)
        unpack(self.packed, self.restored)
        self.assertEqual(self.restored.read_bytes(), data)
        # With fewer cache slots than pages the lines are restored in batches.
        # A page is decoded once per batch, not once for each of the 9,000 lines.
        with Archive(self.packed, cache_bytes=0) as archive:
            self.assertEqual(archive.stats()["cache_pages"], 8)
            pieces = list(archive.chunks())
            self.assertEqual(b"".join(pieces), data)
            self.assertLessEqual(max(map(len, pieces)), 1024**2)
            batches = -(-len(data) // (8 * PAGE))
            stats = archive.stats()
            self.assertEqual(stats["page_reads"], 0)
            self.assertTrue(pages < stats["batch_page_reads"] <= batches * pages)
            # Random reads still use the cache, and a full read after them is unchanged.
            self.assertEqual(archive.read(500000, 300), data[500000:500300])
            self.assertEqual(b"".join(archive.chunks()), data)
        unpack(self.packed, self.restored.with_name("small-cache.bin"), cache_bytes=0)
        self.assertEqual(self.restored.with_name("small-cache.bin").read_bytes(), data)
        for budget in (-1, 1.5, None):
            with self.assertRaises(ValueError):
                Archive(self.packed, cache_bytes=budget)

    def test_batched_restore_of_repeated_and_long_lines(self):
        rng = random.Random(1220)
        lines = [b"%05d %s\n" % (n, rng.randbytes(rng.randrange(1, 60)).hex().encode()) for n in range(12000)]
        lines += [b"x" * (3 * LEAF + 5) + b"\n", b"", b"\n", rng.randbytes(LEAF)]
        data = b"".join(rng.choice(lines) for _ in range(60000)) + b"no newline at the end"
        self.encode(data)
        for budget in (0, 3 * PAGE, 9 * PAGE):
            with self.subTest(cache=budget), Archive(self.packed, cache_bytes=budget) as archive:
                self.assertGreater(len(archive.pages), archive.stats()["cache_pages"])
                digest = hashlib.sha256()
                for piece in archive.chunks():
                    digest.update(piece)
                self.assertEqual(digest.digest(), archive.digest)
                self.assertGreater(archive.stats()["batch_page_reads"], 0)
                self.assertEqual(archive.count(lines[5][:9]), data.count(lines[5][:9]))
        with Archive(self.packed) as archive:
            self.assertEqual(b"".join(archive.chunks()), data)
            self.assertEqual(archive.stats()["batch_page_reads"], 0)

    def test_sparse_hits_are_assigned_to_their_own_line(self):
        # The unterminated last line sorts before other lines in its page, so a
        # page-wide search sees "xy" + "zq..." joined although no "yz" exists.
        rng = random.Random(907)
        body = [b"zq%04d %s\n" % (n, bytes(rng.choices(b"abcd", k=n % 23))) for n in range(400)]
        data = b"".join(body) * 3 + b"zq0007 tail\n" * 5 + b"xy"
        patterns = [b"yz", b"xy", b"y", b"zq0007", b"q0007 t", b"aa", b"abab", b"0399 ", b"d\n"]
        self.check_data(data, patterns)
        with Archive(self.packed) as archive:
            self.assertTrue(archive.line_aligned)
            self.assertEqual(archive.count(b"yz"), 0)
            self.assertEqual(archive.count(b"zq0007 tail"), 5)

    def test_invalid_ranges_and_empty_pattern(self):
        self.encode(b"abc")
        with Archive(self.packed) as archive:
            for start, length in [(-1, 1), (0, -1), (0, 4), (3, 1), (4, 0), (2**64, 1)]:
                with self.subTest(start=start, length=length), self.assertRaises(ValueError):
                    archive.read(start, length)
            with self.assertRaises(ValueError):
                archive.count(b"")

    def test_never_overwrites_existing_files(self):
        self.encode(b"test\n" * 20)
        before = self.packed.read_bytes()
        self.source.write_bytes(b"changed")
        with self.assertRaises(FileExistsError):
            pack(self.source, self.packed)
        self.assertEqual(self.packed.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            unpack(self.packed, self.source)
        self.assertEqual(self.source.read_bytes(), b"changed")

    def test_corruption_rejected_and_partial_output_removed(self):
        self.encode(random.Random(18).randbytes(PAGE * 2))
        raw = self.packed.read_bytes()
        cases = {
            "bad magic": b"!" + raw[1:],
            "short header": raw[:3],
            "changed header": raw[:32] + bytes([raw[32] ^ 1]) + raw[33:],
            "truncated": raw[:-1],
            "trailing byte": raw + b"\0",
            "changed payload": raw[:-1] + bytes([raw[-1] ^ 1]),
        }
        for name, damaged in cases.items():
            with self.subTest(name=name):
                self.packed.write_bytes(damaged)
                with self.assertRaises((ValueError, zstd.ZstdError)):
                    unpack(self.packed, self.restored)
                self.assertFalse(self.restored.exists())


if __name__ == "__main__":
    unittest.main()
