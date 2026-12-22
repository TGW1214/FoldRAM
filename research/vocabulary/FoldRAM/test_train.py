"""Regression tests for optional learned dictionaries on the existing FRX wire."""
from compression import zstd
from hashlib import sha256
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

import foldfast as frx
import foldfind
from test_adaptive_frx import wire
from test_phrase_compat import phrases, repeated_boundary


MODE = "abcd-train"
PAGE, GROUP = frx.PAGE, frx.GROUP


class TrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        # A repeated page inside the trained group, a fully duplicate group
        # and a boundary-spanning duplicate followed by a four-byte tail.
        raw = repeated_boundary(phrases([0, 1] * 512))
        cls.data = raw[:GROUP] + raw
        cls.source = cls.folder / "data"
        cls.source.write_bytes(cls.data)
        cls.base = cls.folder / "baseline.frx"
        cls.image = cls.folder / "trained.frx"
        cls.before = frx.build(cls.source, cls.base, workers=1, adaptive="abcd")
        cls.trained = []
        train = zstd.train_dict

        def record(*args, **kwargs):
            dictionary = train(*args, **kwargs)
            cls.trained.append(dictionary)
            return dictionary

        with patch("foldadaptive.zstd.train_dict", side_effect=record):
            cls.after = frx.build(cls.source, cls.image, workers=1, adaptive=MODE)

    def test_real_dictionary_on_wire_and_cost(self):
        old, new = self.before["adaptive"], self.after["adaptive"]
        self.assertEqual(new["mode"], MODE)
        self.assertEqual(new["estimated_bytes"], self.image.stat().st_size)
        saving = self.base.stat().st_size - self.image.stat().st_size
        self.assertGreater(saving, 0)
        first, duplicate, tail = new["groups"]
        self.assertEqual(first["train_status"], "selected")
        self.assertEqual(first["train_saved_bytes"], saving)
        self.assertEqual(duplicate["unique"], 0)
        self.assertEqual(tail["unique"], 1)
        self.assertEqual(duplicate["train_status"], "duplicate")
        self.assertEqual(tail["train_status"], "small")
        for a, b in zip(old["groups"], new["groups"], strict=True):
            self.assertLessEqual(b["estimated_bytes"], a["estimated_bytes"])
        _, dictionaries, refs = wire(self.data, self.image)
        self.assertEqual(set(dictionaries), set(refs) - {None})
        blob = self.image.read_bytes()
        seen = set()
        for offset, length in dictionaries.items():
            start = offset + frx.DICT_HEADER.size
            content = zstd.decompress(blob[start:offset+length])
            self.assertEqual(len(content), frx.DICTIONARY)
            seen.add(content)
        self.assertTrue(seen.intersection(d.dict_content[-frx.DICTIONARY:] for d in self.trained))

    def test_boundary_search_tail_and_restore(self):
        needle = self.data[PAGE-12:PAGE+12]
        cross = 2*GROUP-12
        with frx.Image(self.image, low_memory=True, cache_bytes=2*frx.DICTIONARY) as reader:
            self.assertEqual(reader.verify(), sha256(self.data).hexdigest())
            self.assertEqual(reader.read_at(cross, 24), needle)
            self.assertEqual(foldfind.find(reader, needle, cross), cross)
            self.assertEqual(reader.read_at(len(self.data)-9, 9), self.data[-9:])
            self.assertEqual(reader.read_at(0, len(self.data)), self.data)

    def test_multiple_workers_reproduce_bytes(self):
        out = self.folder / "parallel.frx"
        frx.build(self.source, out, workers=4, adaptive=MODE)
        self.assertEqual(out.read_bytes(), self.image.read_bytes())

    def test_error_short_or_magic_dictionary_keeps_original_plan(self):
        # An otherwise useful dictionary whose raw suffix looks formatted
        # must not be passed to a reader expecting arbitrary dictionary bytes.
        content = self.trained[0].dict_content
        tail = content[-frx.DICTIONARY:]
        magic = content[:-frx.DICTIONARY] + b"\x37\xa4\x30\xec" + tail[4:]
        cases = [
            dict(side_effect=zstd.ZstdError("training failed")),
            dict(return_value=zstd.ZstdDict(tail[:8192], is_raw=True)),
            dict(return_value=zstd.ZstdDict(magic, is_raw=True)),
        ]
        for i, result in enumerate(cases):
            with self.subTest(case=i), patch("foldadaptive.zstd.train_dict", **result) as train:
                out = self.folder / f"fallback-{i}.frx"
                info = frx.build(self.source, out, adaptive=MODE, workers=1)
                self.assertTrue(train.called)
                self.assertEqual(info["adaptive"]["groups"][0]["train_status"],
                                 ("training_failed", "short_dictionary", "reserved_prefix")[i])
                self.assertEqual(out.read_bytes(), self.base.read_bytes())

    def test_tiny_and_noise_match_baseline(self):
        for index, data in enumerate((b"", b"x", bytes(PAGE+1), Random(457).randbytes(GROUP-17))):
            with self.subTest(index=index):
                src = self.folder / f"raw-{index}"
                src.write_bytes(data)
                a, b = src.with_suffix(".abcd"), src.with_suffix(".p2")
                frx.build(src, a, adaptive="abcd", workers=1)
                frx.build(src, b, adaptive=MODE, workers=1)
                self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_training_is_opt_in(self):
        src = self.folder / "options"
        src.write_bytes(self.data[:256*PAGE])
        with patch("foldadaptive.zstd.train_dict", side_effect=AssertionError) as train:
            for i, setting in enumerate((False, True, "a", "ab", "abc", "abcd")):
                frx.build(src, self.folder / f"opt-{i}.frx", adaptive=setting, workers=1)
            train.assert_not_called()

    def test_cancel_does_not_publish_partial_image(self):
        out = self.folder / "cancel.frx"

        def stop(done, total):
            if done == GROUP:
                raise InterruptedError("cancel")

        with patch("foldadaptive.zstd.train_dict", return_value=self.trained[0]):
            with self.assertRaises(InterruptedError):
                frx.build(self.source, out, adaptive=MODE, workers=1, progress=stop)
        self.assertFalse(out.exists())
        self.assertEqual(self.source.read_bytes(), self.data)
        with self.assertRaises(FileExistsError):
            frx.build(self.source, self.source, adaptive=MODE)


    def test_cli_and_desktop_mode(self):
        import json
        import runpy
        import subprocess
        import sys
        out = self.folder / "cli.frx"
        cmd = [sys.executable, "-B", str(Path(frx.__file__)), "build", str(self.source), str(out),
               "--workers", "1", "--adaptive", MODE]
        info = json.loads(subprocess.check_output(cmd, stderr=subprocess.PIPE))
        self.assertEqual(out.read_bytes(), self.image.read_bytes())
        try:
            import tkinter
        except ImportError:
            self.skipTest("No Tk")
        gui = runpy.run_path(str(Path(frx.__file__).with_name("FoldRAM2.pyw")))
        self.assertIn(MODE, gui["ADAPTIVE_BUILDS"].values())
        summary = gui["build_summary"]({"build_info": info, "built_ms": 0.0})
        self.assertIn("ABCD比", summary)


if __name__ == "__main__":
    unittest.main()
