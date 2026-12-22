"""Behavior of the optional pre-training filter, with either FRX engine."""
from compression import zstd
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import foldfast as frx
from test_adaptive_frx import wire
from test_phrase_compat import phrases, repeated_boundary


MODE = "abcd-predict"
PAGE, GROUP = frx.PAGE, frx.GROUP


def periodic(seed=237):
    """128 equally spaced positions miss every recurring prefix."""
    from random import Random
    rng = Random(seed)
    word = rng.randbytes(512)
    return b"".join(rng.randbytes(4096) if i % 8 == 4 or 504 <= i < 520
                    else word + rng.randbytes(3584) for i in range(1024))


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        # A profitable group, a duplicate of it and repeated references plus
        # a short tail. No sample may be borrowed from an earlier group.
        raw = repeated_boundary(phrases([0, 1] * 512))
        cls.raw = raw[:GROUP] + raw
        cls.source = cls.folder / "mixed"
        cls.source.write_bytes(cls.raw)
        cls.target = cls.folder / "predicted.frx"
        cls.info = frx.build(cls.source, cls.target, workers=1, adaptive=MODE)

    def test_keep_profitable_dictionary_and_exact_cost(self):
        p2 = self.folder / "p2.frx"
        base = self.folder / "abcd.frx"
        frx.build(self.source, p2, workers=1, adaptive="abcd-train")
        abcd = frx.build(self.source, base, workers=1, adaptive="abcd")
        self.assertLess(p2.stat().st_size, base.stat().st_size)
        self.assertEqual(self.target.read_bytes(), p2.read_bytes())
        report = self.info["adaptive"]
        self.assertEqual(report["mode"], MODE)
        self.assertEqual(report["estimated_bytes"], self.target.stat().st_size)
        for group, old in zip(report["groups"], abcd["adaptive"]["groups"], strict=True):
            self.assertEqual(group["abcd_bytes"], old["estimated_bytes"])
            saved = old["estimated_bytes"] - group["estimated_bytes"]
            self.assertGreaterEqual(saved, 0)
            self.assertEqual(group["train_saved_bytes"], saved)
        first, duplicate, tail = report["groups"]
        self.assertEqual(first["train_status"], "selected")
        self.assertEqual(duplicate["train_trials"], [])
        self.assertEqual(duplicate["unique"], 0)
        self.assertEqual(tail["unique"], 1)
        self.assertEqual(tail["train_status"], "small")
        _, dictionaries, refs = wire(self.raw, self.target)
        self.assertTrue(dictionaries)
        self.assertEqual(set(dictionaries), set(refs) - {None})

    def test_restore_with_boundary_and_tail(self):
        with frx.Image(self.target, low_memory=True, cache_bytes=2*frx.DICTIONARY) as image:
            self.assertEqual(image.verify(), sha256(self.raw).hexdigest())
            for pos in (PAGE, GROUP, 2*GROUP, len(self.raw)-4):
                self.assertEqual(image.read_at(pos-5, 9), self.raw[pos-5:pos+4])
            self.assertEqual(image.read_at(0, len(self.raw)), self.raw)

    def test_noise_rejected_before_training_and_p2_still_trains(self):
        source = self.folder / "noise"
        source.write_bytes(Random(786).randbytes(GROUP))
        base, p2, predicted = [self.folder / name for name in ("a.frx", "b.frx", "c.frx")]
        # Inspect the actual training API. Returning ABCD after training
        # would give identical bytes but would not avoid the work.
        with patch.object(zstd, "train_dict", wraps=zstd.train_dict) as train:
            frx.build(source, base, workers=1, adaptive="abcd")
            info = frx.build(source, predicted, workers=1, adaptive=MODE)
            train.assert_not_called()
            frx.build(source, p2, workers=1, adaptive="abcd-train")
            self.assertTrue(train.called)
        self.assertEqual(predicted.read_bytes(), base.read_bytes())
        self.assertEqual(predicted.read_bytes(), p2.read_bytes())
        group, = info["adaptive"]["groups"]
        self.assertEqual(group["train_saved_bytes"], 0)
        self.assertTrue(group["train_trials"])
        for trial in group["train_trials"]:
            self.assertEqual(trial["status"], "skipped")
            self.assertTrue(trial["reason"])

    def test_no_training_on_fewer_than_64_complete_owners(self):
        full = phrases([0] * 63)
        for i, data in enumerate((b"", full + full[:PAGE] * 100 + full[:PAGE-1])):
            with self.subTest(size=len(data)):
                src, dst = self.folder / f"small{i}", self.folder / f"small{i}.frx"
                src.write_bytes(data)
                with patch.object(zstd, "train_dict", side_effect=AssertionError) as train:
                    info = frx.build(src, dst, workers=1, adaptive=MODE)
                    train.assert_not_called()
                if data:
                    group, = info["adaptive"]["groups"]
                    self.assertEqual(group["unique"], 64)
                    self.assertEqual(group["train_status"], "small")
                with frx.Image(dst) as image:
                    self.assertEqual(image.read(), data)


    def test_joint_probe_rescues_periodic_reuse_missed_by_stride(self):
        raw = periodic()
        src, dst, full = (self.folder / name for name in ("period", "guarded", "complete"))
        src.write_bytes(raw)
        p2 = frx.build(src, full, adaptive="abcd-train", workers=1)
        with patch.object(zstd, "train_dict", wraps=zstd.train_dict) as train:
            result = frx.build(src, dst, adaptive=MODE, workers=1)
            train.assert_called_once()
        g, = result["adaptive"]["groups"]
        self.assertLess(g["probe_stored_bytes"], g["probe_bytes"])
        self.assertEqual(g["probe_bytes"], len(raw))
        self.assertGreater(p2["adaptive"]["groups"][0]["train_saved_bytes"], 0)
        self.assertEqual(full.read_bytes(), dst.read_bytes())

    def test_separated_keeps_local_training(self):
        a = phrases([0]*512, seed=119)
        b = phrases([1]*512, seed=721).lower()
        src, dst = self.folder / "separate", self.folder / "locals"
        src.write_bytes(a+b)
        with patch.object(zstd, "train_dict", wraps=zstd.train_dict) as train:
            info = frx.build(src, dst, adaptive=MODE, workers=1)
            self.assertEqual(train.call_count, 2)
        g, = info["adaptive"]["groups"]
        self.assertGreaterEqual(g["partition_tv_bp"], 6000)
        whole, x, y = g["train_trials"]
        self.assertEqual(whole["reason"], "separated")
        self.assertEqual(x["samples"] + y["samples"], 1024)
        with frx.Image(dst) as image:
            self.assertEqual(image.read(), a+b)

    def test_compact_guard_checks_each_record(self):
        import foldadaptive as ad
        n = 256
        ids = list(range(n))
        part = ad._Part(ids, "dictionary", b"x"*4096, bytearray(n*128),
                        list(range(0, n*128+1, 128)), list(range(n)), 0)
        raw = bytes(n*PAGE)
        self.assertEqual(ad._predict_training(raw, ids, (part,), {}), "compact")
        part.offsets[-1] += 512
        part.records.extend(bytes(512))
        self.assertIsNone(ad._predict_training(raw, ids, (part,), {}))

    def test_cli_parallel_matches_serial(self):
        out = self.folder / "cli.frx"
        cmd = [sys.executable, "-B", str(Path(frx.__file__)), "build", str(self.source),
               str(out), "--workers", "4", "--adaptive", MODE]
        info = json.loads(subprocess.check_output(cmd, stderr=subprocess.PIPE))
        self.assertEqual(info["adaptive"]["mode"], MODE)
        left = info["adaptive"]["groups"]
        right = self.info["adaptive"]["groups"]
        for parallel, serial in zip(left, right, strict=True):
            for key in ("plan", "estimated_bytes", "train_status", "train_saved_bytes"):
                self.assertEqual(parallel[key], serial[key])
        self.assertEqual(out.read_bytes(), self.target.read_bytes())

    def test_desktop_has_both_training_options(self):
        try:
            import tkinter
        except ImportError:
            self.skipTest("No Tk")
        gui = runpy.run_path(str(Path(frx.__file__).with_name("FoldRAM2.pyw")))
        builds = gui["ADAPTIVE_BUILDS"]
        for mode in ("abcd-train", MODE):
            label, = [key for key, value in builds.items() if value == mode]
            self.assertIn(label, gui["FORMATS"])
        summary = gui["build_summary"]({"build_info": self.info, "built_ms": 0.0})
        self.assertIn("ABCD", summary)


if __name__ == "__main__":
    unittest.main()
