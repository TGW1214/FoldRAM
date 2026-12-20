"""Compare searches of compressed files with a search of the original bytes."""

import json
import random
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import foldfast
import foldfind
import foldram
from foldfast import PAGE, Image


def reference(data, pattern, start=0):
    found, at = [], data.find(pattern, start)
    while at >= 0:
        found.append(at)
        at = data.find(pattern, at + 1)
    return found


class FindTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "原本.bin"
        self.frx = self.folder / "原本.bin.frx"

    def image(self, data):
        self.source.write_bytes(data)
        self.frx.unlink(missing_ok=True)
        foldfast.build(self.source, self.frx)
        return Image(self.frx)

    def test_matches_inside_pages_across_boundaries_and_in_the_tail(self):
        rng = random.Random(20)
        pages = [rng.randbytes(PAGE) for _ in range(3)] + [bytes(PAGE), b"ab" * (PAGE // 2)]
        order = [0, 1, 0, 3, 3, 2, 4, 4, 1, 0, 3]
        data = bytearray(b"".join(pages[i] for i in order) + rng.randbytes(700))
        needle = b"needle-\x00\xff!"
        for at in (5, PAGE - 4, 2 * PAGE - len(needle), 3 * PAGE - 1, 7 * PAGE - 3, len(data) - len(needle),
                   11 * PAGE - 2, 11 * PAGE + 100):
            data[at:at + len(needle)] = needle
        data = bytes(data)
        patterns = [needle, b"\x00", b"ab", b"abab", b"ba" * 40, bytes(64), bytes(PAGE), needle[:1],
                    data[PAGE - 30:PAGE + 30], data[-5:], data[:PAGE], data[10:PAGE + 10], b"absent pattern",
                    data[3 * PAGE - 2000:5 * PAGE + 7], data]
        with self.image(data) as image:
            for pattern in patterns:
                expected = reference(data, pattern)
                with self.subTest(pattern=pattern[:12], length=len(pattern)):
                    self.assertEqual(list(foldfind.positions(image, pattern)), expected)
                    self.assertEqual(foldfind.count(image, pattern), len(expected))
                    self.assertEqual(foldfind.find(image, pattern), expected[0] if expected else -1)
                    for start in (1, PAGE - 5, PAGE, 3 * PAGE - 1, 7 * PAGE - 2, len(data) - 6, len(data), len(data) + 9):
                        later = [at for at in expected if at >= start]
                        self.assertEqual(list(foldfind.positions(image, pattern, start)), later)
                        self.assertEqual(foldfind.count(image, pattern, start), len(later))
                        self.assertEqual(foldfind.find(image, pattern, start), later[0] if later else -1)
                    # A budget too small to remember any page still gives the same answer.
                    self.assertEqual(list(foldfind.positions(image, pattern, memory=0)), expected)

    def test_random_files_match_a_search_of_the_original(self):
        rng = random.Random(1220)
        for trial in range(12):
            alphabet = bytes(rng.sample(range(256), rng.choice((2, 3, 200))))
            unique = [bytes(rng.choices(alphabet, k=PAGE)) for _ in range(rng.randrange(1, 6))]
            data = b"".join(rng.choice(unique) for _ in range(rng.randrange(1, 14)))
            data += bytes(rng.choices(alphabet, k=rng.choice((0, 1, 17, PAGE - 1))))
            with self.image(data) as image:
                for _ in range(12):
                    length = rng.choice((1, 2, 3, 9, 33, PAGE, PAGE + 1))
                    at = rng.randrange(max(1, len(data) - length + 1))
                    pattern = data[at:at + length] if rng.random() < 0.8 else bytes(rng.choices(alphabet, k=length))
                    start = rng.choice((0, 0, rng.randrange(len(data) + 1)))
                    with self.subTest(trial=trial, length=length, start=start):
                        self.assertEqual(list(foldfind.positions(image, pattern, start)),
                                         reference(data, pattern, start))

    def test_a_stored_page_is_decoded_once(self):
        rng = random.Random(3)
        pages = [rng.randbytes(PAGE) for _ in range(5)]
        data = b"".join(pages[i % 5] for i in range(400)) + b"tail"
        with self.image(data) as image:
            self.assertEqual(image.unique, 6)
            with patch.object(Image, "_decode", autospec=True, side_effect=Image._decode) as decode:
                self.assertEqual(foldfind.count(image, pages[2][100:120]), 80)
                self.assertEqual(decode.call_count, 6)
                # The last of the 80 repeats is followed by the tail, not by the first page.
                self.assertEqual(foldfind.count(image, pages[4][-8:] + pages[0][:8]), 79)
                self.assertEqual(decode.call_count, 12)
                # find() stops at the first match instead of reading on.
                self.assertEqual(foldfind.find(image, pages[1][:16]), PAGE)
                self.assertEqual(decode.call_count, 14)
            before = image.stats()
            foldfind.count(image, b"anything")
            self.assertEqual(image.stats()["hot_bytes"], before["hot_bytes"])

    def test_store_files_and_command_line(self):
        data = (b"first line\r\n" + b"x" * 70000 + "見出し語 second\r\n".encode("utf-8")) * 3
        self.source.write_bytes(data)
        fram = self.folder / "原本.bin.fram"
        foldram.create(self.source, fram)
        foldfast.build(self.source, self.frx)
        word = "見出し語".encode("utf-8")
        with foldram.Store(fram) as store:
            self.assertEqual(list(foldfind.positions(store, word)), reference(data, word))
            self.assertEqual(foldfind.count(store, b"\r\n", 12), data.count(b"\r\n") - 1)
        base = [sys.executable, "-B", foldfind.__file__]
        for path in (self.frx, fram):
            with self.subTest(path=path.suffix):
                found = json.loads(subprocess.check_output([*base, path, "見出し語"]))
                self.assertEqual(found, dict(offsets=reference(data, word), more=False))
                found = json.loads(subprocess.check_output([*base, path, "0d0a", "--hex", "--limit", "2"]))
                self.assertEqual(found, dict(offsets=reference(data, b"\r\n")[:2], more=True))
                found = json.loads(subprocess.check_output([*base, path, "0d0a", "--hex", "--limit", "6"]))
                self.assertEqual(found, dict(offsets=reference(data, b"\r\n"), more=False))
                counted = json.loads(subprocess.check_output([*base, path, "x", "--count", "--start", "70012"]))
                self.assertEqual(counted, dict(count=140000))
        for arguments in ([self.frx, "zz", "--hex"], [self.source, "x"], [self.frx, ""], [self.frx, "x", "--start", "-1"]):
            failed = subprocess.run([*base, *arguments], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)

    def test_bad_arguments_and_closed_files(self):
        with self.image(b"abc" * 5000) as image:
            for pattern, start, memory in ((b"", 0, 1), (b"a", -1, 1), (b"a", 0.5, 1), (b"a", 0, -1), (b"a", 0, None)):
                with self.subTest(pattern=pattern, start=start, memory=memory), self.assertRaises(ValueError):
                    foldfind.count(image, pattern, start, memory=memory)
            for pattern in ("text", 5, None):
                with self.subTest(pattern=pattern), self.assertRaises(TypeError):
                    foldfind.find(image, pattern)
            with self.assertRaises(TypeError):
                foldfind.count(self.frx, b"a")
            self.assertEqual(foldfind.find(image, bytearray(b"ca")), 2)
        with self.assertRaises(ValueError):
            foldfind.find(image, b"a")
        with self.assertRaises(ValueError):
            foldfind.open_file(self.source)

    def test_what_is_remembered_stays_within_the_budget(self):
        # Every page is different and half of its bytes match, which is the costly case.
        rng = random.Random(5)
        data = b"".join(bytes(rng.choices(b" ab", weights=(2, 1, 1), k=PAGE)) for _ in range(600))
        expected = data.count(b" ")
        with self.image(data) as image:
            tracemalloc.start()
            try:
                found = sum(1 for _ in foldfind.positions(image, b" ", memory=256 * 1024))
                counted = foldfind.count(image, b" ", memory=256 * 1024)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        self.assertEqual((found, counted), (expected, expected))
        self.assertLess(peak, 2 * 1024**2)

    def test_search_leaves_the_page_cache_and_keeps_dictionaries(self):
        rng = random.Random(6)
        words = [bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz", k=rng.randrange(2, 9))) for _ in range(300)]
        data = b" ".join(rng.choice(words) for _ in range(260000))
        with self.image(data) as image:
            layout = image.layout()
            self.assertGreater(layout["records"]["shared"], 100)
            for page in range(8):
                image.read_at(page * PAGE, PAGE)
            before = image.stats()
            for pattern in (words[3] + b" " + words[4], data[5000:5000 + PAGE + 1]):
                self.assertEqual(list(foldfind.positions(image, pattern)), reference(data, pattern))
            after = image.stats()
            self.assertEqual((after["hot_bytes"], after["hot_hits"], after["disk_reads"]),
                             (before["hot_bytes"], before["hot_hits"], before["disk_reads"]))
            # The page that first needed the dictionary is not cached, so look at a later one.
            image.read_at(3 * PAGE, PAGE)
            self.assertEqual(image.stats()["hot_hits"], before["hot_hits"] + 1)
        with foldfind.open_file(self.frx) as image:
            self.assertEqual(foldfind.count(image, b" "), data.count(b" "))
            self.assertLessEqual(image.stats()["dictionaries_loaded"], layout["dictionaries"])

    def test_store_blocks_are_decoded_once_and_pending_writes_are_searched(self):
        rng = random.Random(9)
        blocks = [rng.randbytes(4096) for _ in range(4)]
        data = b"".join(blocks[i % 4] for i in range(60)) + b"short tail"
        self.source.write_bytes(data)
        fram = self.folder / "原本.bin.fram"
        foldram.create(self.source, fram, block_size=4096)
        needle = blocks[2][-6:] + blocks[3][:6]
        with foldram.Store(fram) as store:
            with patch.object(foldram.Store, "_fetch", autospec=True, side_effect=foldram.Store._fetch) as fetch:
                self.assertEqual(list(foldfind.positions(store, needle)), reference(data, needle))
                self.assertEqual(fetch.call_count, 5)
            before = store.stats()
            self.assertEqual(foldfind.count(store, blocks[1][:9]), 15)
            after = store.stats()
            self.assertEqual((after["hot_bytes"], after["warm_bytes"]), (before["hot_bytes"], before["warm_bytes"]))
        with foldram.Store(fram, writable=True) as store:
            store.write_at(3 * 4096 - 3, b"PENDING")
            store.write_at(len(data), b" and PENDING again")
            current = store.read_at(0, store.size)
            self.assertEqual(list(foldfind.positions(store, b"PENDING")), reference(current, b"PENDING"))
            self.assertEqual(list(foldfind.positions(store, needle)), reference(current, needle))
            self.assertEqual(foldfind.count(store, current[-4200:]), 1)
            store.flush()
            self.assertEqual(list(foldfind.positions(store, b"PENDING")), reference(current, b"PENDING"))
        for arguments in ([self.folder / "missing.fram", "x"], [self.folder / "missing.frx", "x"]):
            failed = subprocess.run([sys.executable, "-B", foldfind.__file__, *arguments], capture_output=True)
            self.assertEqual(failed.returncode, 2)
            self.assertNotIn(b"Traceback", failed.stderr)

    def test_progress_is_reported_and_can_stop_the_search(self):
        rng = random.Random(12)
        data = rng.randbytes(3 * 1024**2 + 500)
        self.source.write_bytes(data)
        fram = self.folder / "原本.bin.fram"
        foldram.create(self.source, fram)
        with self.image(data) as image, foldram.Store(fram) as store:
            for reader in (image, store):
                for pattern in (b"\x00\x01\x02\x03\x04", data[100:100 + 2 * 1024**2]):
                    steps = []
                    with self.subTest(reader=type(reader).__name__, length=len(pattern)):
                        expected = len(reference(data, pattern))
                        self.assertEqual(foldfind.count(reader, pattern, progress=lambda *step: steps.append(step)),
                                         expected)
                        self.assertEqual(steps[0], (0, len(data)))
                        self.assertEqual(steps[-1], (len(data), len(data)))
                        self.assertEqual(steps, sorted(steps))
                        self.assertGreaterEqual(len(steps), 3)

            def stop(done, total):
                if done >= 1024**2:
                    raise RuntimeError("stopped by the caller")

            with self.assertRaisesRegex(RuntimeError, "stopped"):
                foldfind.find(image, b"this text is absent", progress=stop)
            # The reader is still usable afterwards.
            self.assertEqual(foldfind.find(image, data[-7:]), len(data) - 7)

    def test_damaged_page_is_reported(self):
        rng = random.Random(8)
        data = rng.randbytes(6 * PAGE)
        with self.image(data) as image:
            start = image._start
        raw = bytearray(self.frx.read_bytes())
        raw[start + 3 * PAGE + 50] ^= 0x40
        self.frx.write_bytes(raw)
        with Image(self.frx) as image, self.assertRaises(ValueError):
            foldfind.count(image, b"\x00\x01\x02\x03")


if __name__ == "__main__":
    unittest.main()
