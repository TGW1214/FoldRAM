"""Compatibility, integrity and cache tests for the FRX reader."""
import hashlib
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zlib
from compression import zstd

import foldfast as fr

PAGE = fr.PAGE


def image(data, payload, *, kind=fr.ZSTD, crc=None, aliases=(0,)):
    """One record with a valid header and a caller-controlled index."""
    header = fr.HEADER.pack(fr.MAGIC, len(data), 1, hashlib.sha256(data).digest())
    start = fr.INDEX_START + 8 * len(aliases)
    index = b"".join(fr.REF.pack(start + offset) for offset in aliases)
    checksum = hashlib.sha256(header + index).digest()
    record = fr.RECORD.pack(kind << 13 | len(payload), zlib.crc32(data) if crc is None else crc)
    return header + checksum + index + record + payload


class PageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "input"
        self.file = self.folder / "output.frx"

    def test_lru_dedup_scan_bypass_and_tail(self):
        a = random.Random(1).randbytes(PAGE)
        data = a * 2 + random.Random(7).randbytes(32 * PAGE + 9)
        self.source.write_bytes(data)
        fr.build(self.source, self.file)
        for low in (True, False):
            with fr.Image(self.file, PAGE, low_memory=low) as f:
                self.assertEqual(f.read_at(0, PAGE), a)
                self.assertEqual(f.read_at(PAGE, PAGE), a)
                self.assertEqual(f.stats()["hot_hits"], 1)
                self.assertEqual(f.read_at(2*PAGE, 20*PAGE), data[2*PAGE:22*PAGE])
                self.assertEqual(f.read_at(12, 5), a[12:17])
                self.assertEqual(f.stats()["hot_hits"], 2)
                self.assertEqual(f.read_at(len(data)-10, 10), data[-10:])
                self.assertLessEqual(f.stats()["hot_bytes"], PAGE)
            self.assertEqual(f.stats()["hot_bytes"], 0)
            self.assertEqual(f.stats()["hot_hits"], 2)
            with self.assertRaises(ValueError):
                f.read_at(0, PAGE)

    def test_cached_full_page_cannot_impersonate_tail(self):
        page = b"x" * PAGE
        self.file.write_bytes(image(page+b"x", page, kind=fr.RAW, crc=zlib.crc32(page), aliases=(0, 0)))
        with fr.Image(self.file) as f:
            self.assertEqual(f.read_at(0, PAGE), page)
            with self.assertRaises(ValueError):
                f.read_at(PAGE, 1)

    def test_strict_single_frame_and_checksum(self):
        raw = b"x" * PAGE
        frame = zstd.compress(raw)
        skip = b"\x50\x2a\x4d\x18\0\0\0\0"
        for data in [image(raw, frame+skip), image(raw, frame+zstd.compress(b"")),
                     image(raw, frame[:-1]), image(raw, frame, crc=0),
                     image(raw, zstd.compress(raw+b"y")), image(raw, frame, kind=4),
                     image(raw, frame, aliases=(-1,)), image(raw, frame, aliases=(4096,))]:
            self.file.write_bytes(data)
            for low in (True, False):
                for codec in (None, fr.pages_codec):
                    with patch.object(fr, "pages_codec", codec), fr.Image(self.file, low_memory=low) as f:
                        with self.assertRaises((ValueError, zstd.ZstdError)):
                            f.read_at(0, PAGE)
                        self.assertEqual(f.stats()["hot_bytes"], 0)

    def test_dictionary_selection_and_cache_budget(self):
        # Make a reusable base phrase, not just the dictionary's own pages.
        base = random.Random(6).randbytes(31117)
        data = b"".join(base + str(i).encode() for i in range(44))
        self.source.write_bytes(data)
        fr.build(self.source, self.file)
        for codec in (None, fr.pages_codec):
            for budget in (0, PAGE, fr.DICTIONARY, fr.DICTIONARY + PAGE, 4*fr.DICTIONARY):
                with patch.object(fr, "pages_codec", codec), fr.Image(self.file, budget) as f:
                    for offset in (0, 0, 18*PAGE, 8, PAGE, 256*PAGE):
                        self.assertEqual(f.read_at(offset, PAGE), data[offset:offset+PAGE])
                        stats = f.stats()
                        self.assertLessEqual(stats["warm_bytes"]+stats["hot_bytes"], budget)
                    self.assertGreater(stats["dictionaries_loaded"], 0)
                    self.assertEqual(stats["hot_hits"]+stats["disk_reads"], 7)

    @unittest.skipUnless(fr.pages_codec, "Optional page decoder not installed")
    def test_native_legacy_dictionary_and_decoder_reuse(self):
        lib = fr.pages_codec
        base = random.Random(279).randbytes(fr.DICTIONARY)
        samples = [base[i:i+PAGE] for i in range(0, len(base), PAGE)]
        raw = zstd.finalize_dict(zstd.ZstdDict(base, is_raw=True), samples,
                                 fr.DICTIONARY, 7).dict_content
        self.assertEqual(len(raw), fr.DICTIONARY)
        part = raw[-PAGE:]
        payload = zstd.compress(part, level=7, zstd_dict=zstd.ZstdDict(raw, is_raw=True))
        ctx = lib.context()
        with self.assertRaises(ValueError):
            lib.inflate(ctx, b"truncated", PAGE)
        self.assertEqual(lib.inflate(ctx, payload, PAGE, lib.dictionary(raw)), part)
        self.assertEqual(lib.inflate(ctx, zstd.compress(part[:33]), 33), part[:33])
        for n in (-1, 0, PAGE+1):
            with self.assertRaises(ValueError):
                lib.inflate(ctx, payload, n)
        with self.assertRaises(ValueError):
            lib.dictionary(raw[1:])

    def test_source_can_contain_dictionary_magic(self):
        data = bytearray(b"0123456789zyxwvu" * 16384)
        mid = len(data)//2 - fr.DICTIONARY//2
        data[mid:mid+4] = b"\x37\xa4\x30\xec"
        self.source.write_bytes(data)
        fr.build(self.source, self.file)
        with fr.Image(self.file) as f:
            self.assertEqual(f.read(), data)
        with self.assertRaises(ValueError):
            fr.Image(self.file, -1)

    def test_portable_direct_frames(self):
        data = (b"23,421,12,0,1,0,0,0\n" * 39000) + b"end"
        self.source.write_bytes(data)
        fr.build(self.source, self.file)
        with patch.object(fr, "pages_codec", None), patch.object(fr, "native", None):
            with fr.Image(self.file) as f:
                self.assertEqual(f.read(), data)
                self.assertEqual(f.verify(), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    unittest.main()
