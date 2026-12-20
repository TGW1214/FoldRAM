"""Exercise FoldRAM through its public API. Run python -B -m unittest -v test_foldram."""

import hashlib
import os
import random
import sqlite3
import tempfile
import unittest
import zipfile
from compression import zstd
from pathlib import Path

from foldram import Store, create, import_fold


BLOCK = 65536


class FoldRAMTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "原文.bin"
        self.path = root / "保存.fram"
        self.out = root / "復元.bin"

    def build(self, data):
        self.source.write_bytes(data)
        create(self.source, self.path, block_size=BLOCK)

    def check_budget(self, store, limit):
        stats = store.stats()
        sizes = [stats[key] for key in ("hot_bytes", "warm_bytes", "dirty_bytes")]
        self.assertGreaterEqual(min(sizes), 0)
        self.assertLessEqual(sum(sizes), limit)

    def check_disk(self, expected):
        with Store(self.path, cache_bytes=0) as s:
            self.assertEqual(s.size, len(expected))
            self.assertEqual(s.verify(), hashlib.sha256(expected).hexdigest())
            s.export(self.out)
            self.check_budget(s, 0)
        self.assertEqual(self.out.read_bytes(), expected)

    def test_empty(self):
        self.build(b"")
        with Store(self.path) as s:
            self.assertEqual(s.size, 0)
            self.assertEqual(s.read(), b"")
            self.assertEqual(s.read_at(0, 0), b"")
        self.check_disk(b"")

    def test_append_from_empty_then_cross_boundary(self):
        self.build(b"")
        with Store(self.path, writable=True) as s:
            s.write_at(0, b"z" * (BLOCK - 1))
            s.write_at(s.size, b"end")
            self.assertEqual(s.size, BLOCK + 2)
            self.assertEqual(s.read_at(BLOCK - 2, 4), b"zend")
        self.check_disk(b"z" * (BLOCK - 1) + b"end")

    def test_bounds_and_read_only(self):
        self.build(b"abc")
        with Store(self.path) as s:
            for pos, length in ((-1, 1), (0, -1), (2, 2), (4, 0)):
                with self.subTest(pos=pos, length=length), self.assertRaises(ValueError):
                    s.read_at(pos, length)
            self.assertEqual(s.read_at(3, 0), b"")
            with self.assertRaises((ValueError, OSError)):
                s.write_at(0, b"!")
            with self.assertRaises((ValueError, OSError)):
                s.write(b"!")
        with Store(self.path, writable=True) as s:
            for pos in (-1, 4):
                with self.assertRaises(ValueError):
                    s.write_at(pos, b"!")
        self.check_disk(b"abc")

    def test_cursor_independent_of_random_access(self):
        self.build(b"abcdefgh")
        with Store(self.path, writable=True) as s:
            self.assertEqual(s.read(2), b"ab")
            self.assertEqual(s.read_at(6, 2), b"gh")
            s.write_at(1, b"X")
            self.assertEqual(s.tell(), 2)
            self.assertEqual(s.write(b"CD"), 2)
            self.assertEqual(s.tell(), 4)
            self.assertEqual(s.seek(-2, os.SEEK_CUR), 2)
            self.assertEqual(s.read(10), b"CDefgh")
            self.assertEqual(s.read(1), b"")
            self.assertEqual(s.seek(-1, os.SEEK_END), 7)
            self.assertEqual(s.write(b"HI"), 2)
            self.assertEqual(s.seek(0), 0)
            self.assertEqual(s.read(), b"aXCDefgHI")
        self.check_disk(b"aXCDefgHI")

    def test_repeated_block_updates_are_isolated(self):
        page = random.Random(21).randbytes(BLOCK)
        original = page * 5
        self.build(original)
        expected = bytearray(original)
        with Store(self.path, writable=True, cache_bytes=4 * BLOCK) as s:
            self.assertEqual(s.read(), original)
            for pos in (BLOCK + 5, BLOCK * 3 - 1, 9):
                s.write_at(pos, b"changed")
                expected[pos:pos + 7] = b"changed"
                self.assertEqual(s.read_at(0, len(expected)), expected)
                s.flush()
                self.assertEqual(s.read_at(0, len(expected)), expected)
            s.write_at(BLOCK, page)
            expected[BLOCK:2 * BLOCK] = page
        self.check_disk(expected)
        self.assertEqual(self.source.read_bytes(), original)

    def test_rollback_after_eviction_preserves_last_flush(self):
        original = random.Random(11).randbytes(6 * BLOCK + 29)
        self.build(original)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with Store(self.path, writable=True, cache_bytes=BLOCK) as s:
                s.write_at(0, b"saved")
                s.flush()
                s.write_at(0, b"later")
                s.write_at(BLOCK - 1, b"y" * (7 * BLOCK))
                self.assertEqual(s.read_at(0, 5), b"later")
                self.check_budget(s, BLOCK)
                raise RuntimeError("cancel")
        self.check_disk(b"saved" + original[5:])

    def test_no_overwrite(self):
        self.build(b"first")
        self.source.write_bytes(b"second")
        with self.assertRaises(FileExistsError):
            create(self.source, self.path)
        with Store(self.path) as s:
            with self.assertRaises(FileExistsError):
                s.export(self.source)
        self.assertEqual(self.source.read_bytes(), b"second")
        self.check_disk(b"first")

    def test_repeated_reads_hit_cache(self):
        self.build(bytes(range(256)) * (BLOCK // 256))
        with Store(self.path, cache_bytes=4 * BLOCK) as s:
            for _ in range(10):
                self.assertEqual(s.read_at(0, 3), b"\0\1\2")
            stats = s.stats()
            self.assertGreater(stats["hot_hits"] + stats["warm_hits"], 0)
            self.check_budget(s, 4 * BLOCK)

    def test_mixed_access_against_bytearray(self):
        rng = random.Random(42)
        original = b"".join(bytes([i]) * BLOCK if i % 2 else rng.randbytes(BLOCK)
                            for i in range(12)) + b"tail"
        self.build(original)
        expected = bytearray(original)
        for limit in (0, BLOCK, 3 * BLOCK):
            with self.subTest(cache_bytes=limit), Store(self.path, writable=True, cache_bytes=limit) as s:
                for i in range(60):
                    pos = len(expected) if i % 13 == 0 else rng.randrange(len(expected))
                    length = rng.randrange(BLOCK + 31)
                    if i % 3 == 0 or i % 13 == 0:
                        payload = rng.randbytes(length)
                        s.write_at(pos, payload)
                        expected[pos:pos + length] = payload
                    length = min(len(expected) - pos, length)
                    self.assertEqual(s.size, len(expected))
                    self.assertEqual(s.read_at(pos, length), expected[pos:pos + length])
                    self.check_budget(s, limit)
                    if i % 19 == 0:
                        s.flush()
                self.assertEqual(s.read(), expected)
                self.check_budget(s, limit)
        self.check_disk(expected)
        self.assertEqual(self.source.read_bytes(), original)

    def test_import_old_archive(self):
        import fold
        data = ("圧縮したまま使う。\n".encode() + bytes(range(127))) * 2000
        self.source.write_bytes(data)
        old = self.source.with_suffix(".fold")
        fold.pack(self.source, old)
        import_fold(old, self.path, block_size=4096)
        self.check_disk(data)

    def test_promotion_and_shared_pages(self):
        page = b"0123" * (BLOCK // 4)
        self.build(page * 50)
        with Store(self.path, cache_bytes=BLOCK*2) as s:
            s.read_at(0, 1)
            self.assertTrue(0 < s.stats()["warm_bytes"] < BLOCK)
            s.read_at(3*BLOCK, 1)
            self.assertEqual(s.stats()["hot_bytes"], BLOCK)
            s.read_at(4*BLOCK, 1)
            self.assertEqual(s.stats()["hot_hits"], 1)
            self.assertEqual(s.stats()["unique_stored_blocks"], 1)
            self.check_budget(s, 2*BLOCK)

    def test_data_corruption(self):
        self.build(random.Random(100).randbytes(BLOCK * 2))
        db = sqlite3.connect(self.path)
        try:
            db.execute("UPDATE data SET content=zeroblob(?) WHERE id=2", (BLOCK,))
            db.commit()
        finally:
            db.close()
        with Store(self.path) as s:
            for call in (lambda: s.read_at(BLOCK, 1), s.verify, lambda: s.export(self.out)):
                with self.assertRaises((ValueError, zstd.ZstdError)):
                    call()
            self.assertFalse(self.out.exists())

    def test_mapping_corruption(self):
        self.build(random.Random(11).randbytes(BLOCK * 2))
        db = sqlite3.connect(self.path)
        try:
            db.execute("UPDATE pages SET id=2 WHERE pos=0")
            db.commit()
        finally:
            db.close()
        with self.assertRaises(ValueError):
            Store(self.path)

    def test_progress_and_cancel(self):
        data = random.Random(31).randbytes(3 * 1024**2 + 500)
        n = len(data)
        self.source.write_bytes(data)
        calls = []
        create(self.source, self.path, block_size=BLOCK, progress=lambda *step: calls.append(step))
        self.assertEqual((calls[0], calls[-1]), ((0, n), (n, n)))
        self.assertEqual(calls, sorted(calls))
        self.assertIn(len(calls), range(5, 9))

        class Stop(Exception):
            pass

        def cancel(done, total):
            if done:
                raise Stop

        with Store(self.path, cache_bytes=0) as s:
            for action in (s.verify, lambda report: s.export(self.out, report)):
                calls.clear()
                self.assertEqual(action(lambda *step: calls.append(step)), hashlib.sha256(data).hexdigest())
                self.assertEqual((calls[0], calls[-1]), ((0, n), (n, n)))
                self.assertEqual(calls, sorted(calls))
            self.out.unlink()
            with self.assertRaises(Stop):
                s.export(self.out, cancel)
            self.assertFalse(self.out.exists())
            with self.assertRaises(Stop):
                s.verify(cancel)
            self.assertEqual(s.read_at(n - 3, 3), data[-3:])
        self.path.unlink()
        with self.assertRaises(Stop):
            create(self.source, self.path, block_size=BLOCK, progress=cancel)
        self.assertFalse(self.path.exists())
        self.check_disk_after_rebuild(data)

    def check_disk_after_rebuild(self, data):
        create(self.source, self.path, block_size=BLOCK)
        self.check_disk(data)

    def test_real_file_api_with_zipfile(self):
        self.build(b"")
        payload = "編集テスト\n".encode() * 20000
        with Store(self.path, writable=True) as s, zipfile.ZipFile(s, "w") as z:
            z.writestr("document.txt", payload)
        with Store(self.path) as s, zipfile.ZipFile(s) as z:
            self.assertEqual(z.read("document.txt"), payload)


if __name__ == "__main__":
    unittest.main()
