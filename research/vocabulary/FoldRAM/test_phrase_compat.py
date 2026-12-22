"""Regression cases for same-alphabet phrase groups, in both FRX engines."""
from compression import zstd
from hashlib import sha256
from pathlib import Path
import random
import tempfile
import unittest

PAGE = 4096
GROUP = 4 * 1024 * 1024


def phrases(order, seed=347):
    # Both vocabularies have the same alphabet, record format and noise density.
    rng = random.Random(seed)
    alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    words = [[bytes(rng.choices(alphabet, k=120)) for _ in range(128)] for _ in range(2)]
    return b"".join(rng.choice(words[c]) + rng.randbytes(8) for c in order for _ in range(32))


def repeated_boundary(mixed):
    # Copy the first page pair so that a previously seen phrase straddles
    # the 4 MiB group boundary, and repeat the pair in the final group.
    pair = mixed[:2*PAGE]
    return mixed[:-PAGE] + pair * 3 + b"tail"


class PhraseCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import foldfast
        cls.frx = foldfast
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.data = phrases([0, 1]*512)
        cls.source = cls.folder / "fixture"
        cls.source.write_bytes(cls.data)
        cls.result = cls.folder / "output.frx"
        cls.build = foldfast.build(cls.source, cls.result, workers=1, adaptive="abcd")

    def test_fresh_dictionaries_and_exact_cost(self):
        from test_adaptive_frx import wire
        old = self.folder / "old.frx"
        self.frx.build(self.source, old, workers=1, adaptive="abc")
        info = self.build["adaptive"]
        self.assertEqual(info["groups"][0]["plan"], "phrase")
        self.assertEqual(info["estimated_bytes"], self.result.stat().st_size)
        self.assertLess(self.result.stat().st_size, old.stat().st_size)
        _, dictionaries, refs = wire(self.data, self.result)
        self.assertEqual(len(dictionaries), 2)
        self.assertEqual(set(refs), set(dictionaries))
        with self.frx.Image(self.result) as image:
            self.assertEqual(image.verify(), sha256(self.data).hexdigest())
            self.assertEqual(image.stats()["dictionaries_loaded"], 2)

    def test_other_filename_and_multithreaded_build_match(self):
        src = self.folder / "unrelated.csv"
        src.write_bytes(self.data)
        output = self.folder / "repeated.frx"
        self.frx.build(src, output, adaptive="abcd", workers=4)
        self.assertEqual(output.read_bytes(), self.result.read_bytes())

    def test_corrupt_phrase_reference_and_dictionary(self):
        from test_adaptive_frx import wire
        _, dictionaries, _ = wire(self.data, self.result)
        self.assertEqual(len(dictionaries), 2)
        original = self.result.read_bytes()
        for i, offset in enumerate(sorted(dictionaries)):
            damaged = bytearray(original)
            damaged[offset+self.frx.DICT_HEADER.size-1] ^= 1
            self.check_rejection("dict" + str(i), damaged)
        # An in-range pointer to another valid dictionary must not silently
        # produce different original bytes. Redirect one whole class because
        # a single frame need not use its dictionary.
        refs = sorted(dictionaries)
        damaged = bytearray(original)
        with self.frx.Image(self.result) as image:
            for pointer in image._index:
                address = pointer + self.frx.RECORD.size
                if self.frx.REF.unpack_from(original, address)[0] == refs[0]:
                    self.frx.REF.pack_into(damaged, address, refs[1])
        self.check_rejection("ref", damaged)

    def check_rejection(self, label, blob):
        broken = self.folder / (label + ".frx")
        broken.write_bytes(blob)
        for low in (True, False):
            with self.subTest(label=label, low=low):
                with self.assertRaises((ValueError, zstd.ZstdError)):
                    with self.frx.Image(broken, low_memory=low) as image:
                        image.verify()

    def test_repeated_phrase_search_at_group_boundary(self):
        import foldfind
        src = self.folder / "duplicate"
        data = repeated_boundary(self.data)
        src.write_bytes(data)
        target = self.folder / "duplicate.frx"
        self.frx.build(src, target, workers=3, adaptive="abcd")
        needle = data[PAGE-12:PAGE+12]
        expected = [i*PAGE-12 for i in (1, 1024, 1026, 1028)]
        with self.frx.Image(target, low_memory=True) as image:
            self.assertEqual(image.unique, 1024)
            self.assertEqual(list(foldfind.positions(image, needle)), expected)
            self.assertEqual(foldfind.count(image, needle), 4)
            self.assertEqual(foldfind.find(image, needle, GROUP-12), GROUP-12)
            self.assertEqual(image.read_at(GROUP-12, 24), needle)
            self.assertEqual(image.verify(), sha256(data).hexdigest())

    def test_cancel_after_commit_and_preserve_original(self):
        src = self.folder / "cancel"
        data = self.data + b"last"
        src.write_bytes(data)
        target = self.folder / "cancel.frx"
        calls = []

        def cancel(done, total):
            calls.append((done, total))
            if done == GROUP:
                raise InterruptedError("cancel")

        with self.assertRaises(InterruptedError):
            self.frx.build(src, target, workers=1, adaptive="abcd", progress=cancel)
        self.assertEqual(calls, [(0, len(data)), (GROUP, len(data))])
        self.assertFalse(target.exists())
        self.assertEqual(src.read_bytes(), data)
        with self.assertRaises(FileExistsError):
            self.frx.build(src, src, adaptive="abcd")

    def test_noise_preserves_previous_bytes(self):
        src = self.folder / "noise"
        src.write_bytes(random.Random(933).randbytes(GROUP-13))
        older, newer = self.folder / "noise-abc.frx", self.folder / "noise-abcd.frx"
        self.frx.build(src, older, workers=1, adaptive="abc")
        self.frx.build(src, newer, workers=1, adaptive="abcd")
        self.assertEqual(newer.read_bytes(), older.read_bytes())


if __name__ == "__main__":
    unittest.main()
