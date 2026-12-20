"""Damage valid files of every format. A reader may refuse them, never return other content.

Each round flips bits, overwrites a few bytes, truncates or appends. The only
acceptable outcomes are the documented error types or the unchanged content.
"""

import hashlib
import random
import sqlite3
import tempfile
import unittest
from compression import zstd
from pathlib import Path

import fold
import foldfast
import foldfind
import foldmatrix
import foldquery
import foldram

HERE = Path(__file__).resolve().parent
PAGE = 4096
REFUSED = (ValueError, OSError, EOFError, zstd.ZstdError, sqlite3.Error)
ROUNDS = 60


def records(width, seed):
    rng = random.Random(seed)
    base = rng.randbytes(width)
    out = bytearray()
    for i in range(PAGE // width):
        row = bytearray(base)
        row[0] = (base[0] + 19 * i) % 256
        row[-width // 4:] = rng.randbytes(width // 4)
        out += row
    return bytes(out)


def damage(raw, rng):
    data = bytearray(raw)
    for _ in range(rng.choice((1, 1, 1, 2, 3))):
        kind = rng.random()
        if kind < 0.7:
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
        elif kind < 0.85:
            start = rng.randrange(len(data))
            data[start:start + rng.randrange(1, 9)] = rng.randbytes(rng.randrange(1, 9))
        elif kind < 0.93:
            del data[rng.randrange(1, len(data)):]
        else:
            data += rng.randbytes(rng.randrange(1, 40))
    return bytes(data)


class DamageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        rng = random.Random(99)
        text = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz \n", k=31117))
        # Fixed-width records, noise, zeros, text that shares a dictionary and a short tail.
        cls.data = (b"".join(records(8 << (i % 6), i) for i in range(24)) + rng.randbytes(5 * PAGE)
                    + bytes(3 * PAGE) + b"".join(text + str(i).encode() for i in range(12)) + b"tail")
        cls.lines = b"".join(b"line %d of text\n" % (i % 400) for i in range(9000)) + b"end"
        # Enough different lines for more dictionary pages than the smallest cache holds.
        cls.wide = b"".join(b"%06d %s\n" % (i, rng.randbytes(40).hex().encode()) for i in range(9000))
        cls.needle = text[100:120]
        cls.hits = [at for at in range(len(cls.data)) if cls.data.startswith(cls.needle, at)]
        cls.table = [(i % 13 - 4, i * 7 % 1000, -(i % 3)) for i in range(70000)]
        (cls.folder / "data").write_bytes(cls.data)
        (cls.folder / "lines").write_bytes(cls.lines)
        (cls.folder / "wide").write_bytes(cls.wide)
        foldfast.build(cls.folder / "data", cls.folder / "good.frx")
        foldram.create(cls.folder / "data", cls.folder / "good.fram", block_size=16384)
        foldquery.build_rows(cls.folder / "good.frq", ("a", "b", "c"), cls.table)
        fold.pack(cls.folder / "lines", cls.folder / "good.fold")
        fold.pack(cls.folder / "wide", cls.folder / "wide.fold")

    def attack(self, good, check, seed):
        """Return how many damaged copies were refused. The rest read back unchanged."""
        rng = random.Random(seed)
        raw = good.read_bytes()
        target = self.folder / ("damaged" + good.suffix)
        refused = 0
        for number in range(ROUNDS):
            target.write_bytes(damage(raw, rng))
            try:
                check(target, rng)
            except REFUSED:
                refused += 1
            except Exception as exc:  # The command lines and windows expect the types above.
                self.fail(f"Round {number} of {good.name}: {type(exc).__name__}: {exc}")
        self.assertGreater(refused, ROUNDS // 2)
        return refused

    def test_frx(self):
        expected = hashlib.sha256(self.data).hexdigest()

        def check(path, rng):
            for low in (False, True):
                budget = rng.choice((0, 65536, 1 << 20))
                with foldfast.Image(path, cache_bytes=budget, low_memory=low) as image:
                    if image.size == len(self.data):
                        for _ in range(8):
                            start = rng.randrange(image.size)
                            count = min(rng.randrange(1, 3 * PAGE), image.size - start)
                            self.assertEqual(image.read_at(start, count), self.data[start:start + count])
                        # A search either meets the damage or finds exactly the original places.
                        self.assertEqual(list(foldfind.positions(image, self.needle)), self.hits)
                    image.layout()
                    self.assertEqual(image.verify(), expected)

        self.attack(self.folder / "good.frx", check, 1)

    def test_fram(self):
        expected = hashlib.sha256(self.data).hexdigest()

        def check(path, rng):
            with foldram.Store(path, cache_bytes=rng.choice((0, 1 << 20))) as store:
                if store.size == len(self.data):
                    for _ in range(4):
                        start = rng.randrange(store.size)
                        count = min(rng.randrange(1, 70000), store.size - start)
                        self.assertEqual(store.read_at(start, count), self.data[start:start + count])
                    self.assertEqual(foldfind.count(store, self.needle), len(self.hits))
                self.assertEqual(store.verify(), expected)

        self.attack(self.folder / "good.fram", check, 2)

    def test_frq(self):
        def check(path, rng):
            with foldquery.Table(path) as table:
                self.assertEqual(list(table.rows()), self.table)
                table.query("a", where=[("c", ">=", -1)], multiply="b")
                table.group("c", "b")

        # The whole file is covered by one digest, so no damaged copy may open.
        self.assertEqual(self.attack(self.folder / "good.frq", check, 3), ROUNDS)

    def test_fold(self):
        def check(path, rng):
            with fold.Archive(path, cache_bytes=rng.choice((0, 1 << 20))) as archive:
                archive.count(b"of text")
                self.assertEqual(b"".join(archive.chunks()), self.lines)
                self.assertEqual(archive.read(0, archive.size), self.lines)

        self.attack(self.folder / "good.fold", check, 4)

    def test_fold_restored_in_batches(self):
        def check(path, rng):
            with fold.Archive(path, cache_bytes=0) as archive:
                self.assertEqual(b"".join(archive.chunks()), self.wide)
                self.assertGreater(archive.stats()["batch_page_reads"], len(archive.pages))

        self.attack(self.folder / "wide.fold", check, 6)

    def test_fmx(self):
        payload = foldmatrix.read_model(HERE / "digits.fmx")

        def check(path, rng):
            self.assertEqual(foldmatrix.read_model(path), payload)

        self.assertEqual(self.attack(HERE / "digits.fmx", check, 5), ROUNDS)


if __name__ == "__main__":
    unittest.main()
