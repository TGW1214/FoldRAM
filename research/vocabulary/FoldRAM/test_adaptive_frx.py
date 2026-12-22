"""Adaptive FRX wire layout, compatibility fixtures and failure handling."""
from compression import zstd
from hashlib import sha256
from pathlib import Path
import random
import string
import tempfile
import unittest
import zlib

import foldfast as frx
import foldfind

PAGE, GROUP = frx.PAGE, frx.GROUP


def mixed(order, seed=1234):
    """Fixture for both the in-tree tests and the two-checkout check."""
    rng = random.Random(seed)
    words = [[bytes(rng.choices(chars, k=120)) for _ in range(128)]
             for chars in (string.ascii_uppercase.encode(), string.ascii_lowercase.encode())]
    return b"".join(rng.choice(words[group]) + rng.randbytes(8) for group in order for _ in range(32))


def raw_fallback():
    # Group 2 looks dictionary-friendly before deduplication, but all its new
    # pages are noise. Storing its unreferenced dictionary would waste space.
    base = mixed([0] * 128) * 8
    return base + base[:-20*PAGE] + random.Random(412).randbytes(20*PAGE)


def wire(data, path):
    """Audit the actual byte ranges independently of the writer's accounting."""
    raw = path.read_bytes()
    magic, size, unique, digest = frx.HEADER.unpack_from(raw)
    if (magic, size, digest) != (b"FOLDRX02", len(data), sha256(data).digest()):
        raise ValueError("Wrong header")
    pages = -(-size // PAGE)
    start = frx.INDEX_START + frx.REF.size * pages
    checksum = sha256(raw[:frx.HEADER.size] + raw[frx.INDEX_START:start]).digest()
    if checksum != raw[frx.HEADER.size:frx.INDEX_START]:
        raise ValueError("Wrong header/index digest")
    records, dictionaries, first, refs = {}, {}, {}, []
    for index, (address,) in enumerate(frx.REF.iter_unpack(raw[frx.INDEX_START:start])):
        page = data[index*PAGE:(index+1)*PAGE]
        if first.setdefault(page, address) != address:
            raise ValueError("A logical duplicate has two addresses")
        code, crc = frx.RECORD.unpack_from(raw, address)
        kind, n = code >> 13, code & 8191
        if crc != zlib.crc32(page) or not 0 < n <= len(page) or kind > frx.SHARED:
            raise ValueError("Bad page or record length")
        if (kind == frx.RAW) != (n == len(page)):
            raise ValueError("Invalid RAW fallback")
        records[address] = frx.RECORD.size + n  # n includes any SHARED reference
        ref = None
        if kind == frx.SHARED:
            ref, = frx.REF.unpack_from(raw, address + frx.RECORD.size)
            length, _ = frx.DICT_HEADER.unpack_from(raw, ref)
            dictionaries[ref] = frx.DICT_HEADER.size + length
        refs.append(ref)
    if len(records) != len(first) or len(first) != unique or list(records) != sorted(records):
        raise ValueError("Unique record count or first occurrence order changed")
    cursor = start
    for offset, length in sorted([*records.items(), *dictionaries.items()]):
        if cursor != offset:
            raise ValueError("Overlapping records or unreferenced bytes")
        cursor += length
    if cursor != len(raw):
        raise ValueError("Unreferenced trailing bytes")
    return records, dictionaries, refs


class AdaptiveFRXTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.bin"
        self.target = self.folder / "adaptive.frx"

    def encode(self, data, mode="abc", workers=1):
        self.source.write_bytes(data)
        info = frx.build(self.source, self.target, workers=workers, adaptive=mode)
        stored = self.target.stat().st_size
        self.assertEqual(info["adaptive"]["estimated_bytes"], stored)
        self.assertEqual(info["stored_bytes"], stored)
        self.assertEqual(info["source_sha256"], sha256(data).hexdigest())
        records, dictionaries, refs = wire(data, self.target)
        with frx.Image(self.target) as image:
            self.assertEqual(image.verify(), info["source_sha256"])
            layout = image.layout()
            self.assertEqual(layout["stored_pages"], len(records))
            self.assertEqual(layout["dictionaries"], len(dictionaries))
        return info["adaptive"]["groups"], records, dictionaries, refs

    def test_boundaries_and_tail_lengths(self):
        rng = random.Random(31)
        repeated = rng.randbytes(PAGE)
        for n in (0, 1, PAGE-1, PAGE, PAGE+1, GROUP-1, GROUP, GROUP+1, GROUP+831):
            with self.subTest(n=n):
                data = (repeated * (-(-n // PAGE)))[:n]
                self.target = self.folder / f"{n}.frx"
                _, records, _, _ = self.encode(data)
                self.assertEqual(len(records), int(n >= PAGE) + int(n % PAGE != 0))
                with frx.Image(self.target, low_memory=True, cache_bytes=0) as image:
                    self.assertEqual(image.read_at(n, 0), b"")
                    start = max(0, n - PAGE - 1)
                    self.assertEqual(image.read_at(start, n-start), data[start:])

    def test_tied_noise_keeps_legacy_bytes(self):
        data = random.Random(100).randbytes(127*PAGE + 3907)
        groups, *_ = self.encode(data, mode="a")
        self.assertEqual(groups[0]["plan"], "legacy")
        old = self.folder / "legacy.frx"
        frx.build(self.source, old, workers=1)
        self.assertEqual(self.target.read_bytes(), old.read_bytes())

    def test_reused_group_only_needs_its_index(self):
        for name, block in (("zero", bytes(PAGE)), ("repeat", random.Random(33).randbytes(PAGE))):
            self.target = self.folder / (name + ".frx")
            groups, records, dictionaries, _ = self.encode(block * (2*GROUP // PAGE), workers=2)
            self.assertEqual(groups[1]["plan"], "duplicate")
            self.assertEqual(len(records), 1)
            self.assertEqual(len(dictionaries), 0)

    def test_all_new_pages_raw_do_not_leave_a_dictionary(self):
        data = raw_fallback()
        groups, records, _, refs = self.encode(data, mode="a")
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(records), 128+20)
        self.assertEqual(refs[-20:], [None]*20)
        with frx.Image(self.target) as image:
            self.assertGreaterEqual(image.layout()["records"]["raw"], 20)

    def test_split_cluster_and_exact_saving(self):
        for name, order in (("split", [0]*384 + [1]*640), ("cluster", [0, 1]*512)):
            with self.subTest(name=name):
                data = mixed(order)
                self.source.write_bytes(data)
                old = self.folder / f"{name}-default.frx"
                frx.build(self.source, old, workers=1)
                size = old.stat().st_size
                for mode in ("a", "ab", "abc"):
                    self.target = self.folder / f"{name}-{mode}.frx"
                    groups, _, dictionaries, refs = self.encode(data, mode)
                    self.assertLessEqual(self.target.stat().st_size, size)
                    size = self.target.stat().st_size
                    if (name, mode) in (("split", "ab"), ("cluster", "abc")):
                        self.assertEqual(groups[0]["plan"], name)
                        self.assertEqual(len(dictionaries), 2)
                        self.assertTrue(all(r is not None for r in refs))
                        self.assertNotEqual(refs[0], refs[-1])
                        self.assertEqual(refs, [refs[-1] if i else refs[0] for i in order])
                other = self.folder / f"{name}-parallel.frx"
                frx.build(self.source, other, adaptive="abc", workers=3)
                self.assertEqual(self.target.read_bytes(), other.read_bytes())

    def test_duplicates_across_split_and_group_preserve_search_positions(self):
        block = bytearray(mixed([0]*384 + [1]*640))
        # The same adjacent pair occurs on both sides of the split, at a
        # group boundary and again in the second group.
        pair = block[:2*PAGE]
        for page in (420, 890):
            block[page*PAGE:(page+2)*PAGE] = pair
        data = bytes(block[:-PAGE]) + bytes(pair) * 3 + b"tail"
        self.encode(data, workers=2)
        with frx.Image(self.target, low_memory=True) as image:
            self.assertEqual(image.unique, image.pages-10)
            for pos in (119, PAGE-13):
                needle = bytes(pair[pos:pos+23])
                offsets = [page*PAGE+pos for page in (0, 420, 890, 1023, 1025, 1027)]
                self.assertEqual(list(foldfind.positions(image, needle)), offsets)
                self.assertEqual(foldfind.count(image, needle), len(offsets))
                self.assertEqual(foldfind.find(image, needle, offsets[1]+1), offsets[2])

    def test_corrupt_index_second_dictionary_and_record(self):
        data = mixed([0, 1]*512)
        _, records, dictionaries, _ = self.encode(data)
        self.assertEqual(len(dictionaries), 2)
        original = self.target.read_bytes()
        for name, where in (("index", frx.INDEX_START),
                            ("dictionary-crc", max(dictionaries) + frx.DICT_HEADER.size-1),
                            ("record-crc", max(records) + frx.RECORD.size-1)):
            broken = self.folder / (name + ".frx")
            damaged = bytearray(original)
            damaged[where] ^= 0x80
            broken.write_bytes(damaged)
            for low in (False, True):
                with self.subTest(name=name, low=low), self.assertRaises((ValueError, zstd.ZstdError)):
                    with frx.Image(broken, low_memory=low) as image:
                        image.verify()
        self.assertEqual(self.source.read_bytes(), data)

    def test_progress_cancellation_and_protected_files(self):
        data = bytes(GROUP) + b"last"
        self.source.write_bytes(data)
        calls = []

        def interrupt(done, total):
            if done == GROUP:
                raise InterruptedError("cancel")

        with self.assertRaises(InterruptedError):
            frx.build(self.source, self.target, adaptive="abc", workers=2, progress=interrupt)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), data)
        frx.build(self.source, self.target, adaptive="abc", progress=lambda *args: calls.append(args))
        self.assertEqual(calls, [(0, len(data)), (GROUP, len(data)), (len(data), len(data))])
        previous = self.target.read_bytes()
        for path in (self.source, self.target):
            with self.assertRaises(FileExistsError):
                frx.build(self.source, path, adaptive="abc")
        self.assertEqual(self.target.read_bytes(), previous)
        with frx.Image(self.target) as image:
            output = self.folder / "cancelled.bin"
            with self.assertRaises(InterruptedError):
                image.export(output, progress=interrupt)
            self.assertFalse(output.exists())
            with self.assertRaises(FileExistsError):
                image.export(self.source)
        self.assertEqual(self.source.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
