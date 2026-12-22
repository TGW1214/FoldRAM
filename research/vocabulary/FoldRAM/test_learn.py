"""Persistent, opt-in learning for the FRX writer. Exercise both engines."""
from compression import zstd
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import foldfast as frx
from test_phrase_compat import phrases


MODE = "abcd-learn"
DEFAULT = "FoldRAM-learning.json"


class LearnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        group = phrases([0, 1] * 512)
        cls.raw = group + group + group[:frx.PAGE] + b"tail"
        cls.source = cls.folder / "private-source-name"
        cls.source.write_bytes(cls.raw)
        cls.reference = cls.folder / "fixed.frx"
        frx.build(cls.source, cls.reference, workers=1, adaptive="abcd-predict")
        cls.history = cls.folder / "explicit.json"
        cls.first, cls.second = cls.folder / "first.frx", cls.folder / "second.frx"
        with patch.object(zstd, "train_dict", wraps=zstd.train_dict) as train:
            cls.cold = frx.build(cls.source, cls.first, workers=1, adaptive=MODE, history=cls.history)
            cls.cold_calls = train.call_count
        cls.initial = cls.history.read_bytes()
        # Reuse the history across a rename, a fresh build, and a worker-count change.
        renamed = cls.folder / "different-name"
        renamed.write_bytes(cls.raw)
        with patch.object(zstd, "train_dict", wraps=zstd.train_dict) as train:
            cls.warm = frx.build(renamed, cls.second, workers=4, adaptive=MODE, history=cls.history)
            cls.warm_calls = train.call_count

    def test_warm_build_retrains_winners_and_prunes_losers(self):
        self.assertEqual(self.cold_calls, 3)
        self.assertGreater(self.warm_calls, 0)
        self.assertLess(self.warm_calls, self.cold_calls)
        self.assertEqual(self.first.read_bytes(), self.reference.read_bytes())
        self.assertEqual(self.second.read_bytes(), self.first.read_bytes())
        self.assertTrue(json.loads(self.initial))
        self.assertNotIn(self.source.name.encode(), self.initial)
        self.assertFalse((self.folder / DEFAULT).exists())

    def test_duplicate_group_and_short_tail_costs(self):
        for info in (self.cold, self.warm):
            report = info["adaptive"]
            self.assertEqual(report["mode"], MODE)
            self.assertEqual(info["source_sha256"], sha256(self.raw).hexdigest())
            self.assertEqual(report["estimated_bytes"], self.first.stat().st_size)
            first, duplicate, tail = report["groups"]
            self.assertGreater(first["train_saved_bytes"], 0)
            self.assertEqual(duplicate["unique"], 0)
            self.assertEqual(duplicate["train_trials"], [])
            self.assertEqual(tail["unique"], 1)
            self.assertEqual(tail["train_status"], "small")
            for g in report["groups"]:
                self.assertLessEqual(g["estimated_bytes"], g["abcd_bytes"])

    def test_standalone_frx_without_history(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "alone.frx"
            copy.write_bytes(self.second.read_bytes())
            with frx.Image(copy, low_memory=True, cache_bytes=256*1024) as image:
                self.assertEqual(image.verify(), sha256(self.raw).hexdigest())
                for pos in (frx.GROUP, 2*frx.GROUP, len(self.raw)-4):
                    self.assertEqual(image.read_at(pos-7, 11), self.raw[pos-7:pos+4])
                self.assertEqual(image.read_at(0, len(self.raw)), self.raw)
            self.assertEqual(list(Path(temp).iterdir()), [copy])

    def test_cancel_after_commit_keeps_previous_history(self):
        history = self.folder / "cancel.json"
        history.write_bytes(self.initial)
        src, dest = self.folder / "new-source", self.folder / "cancel.frx"
        src.write_bytes(phrases([0] * 192, seed=765))

        def stop(done, total):
            if done == total:
                raise InterruptedError("cancel after the final group")

        with self.assertRaises(InterruptedError):
            frx.build(src, dest, workers=1, adaptive=MODE, history=history, progress=stop)
        self.assertEqual(history.read_bytes(), self.initial)
        self.assertFalse(dest.exists())

    def test_malformed_or_foreign_history_is_preserved(self):
        for i, data in enumerate((b'{"truncated":', b'{"other_application": true}', b"[]")):
            history = self.folder / f"invalid-{i}.json"
            dest = self.folder / f"invalid-{i}.frx"
            history.write_bytes(data)
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    frx.build(self.source, dest, workers=1, adaptive=MODE, history=history)
                self.assertEqual(history.read_bytes(), data)
                self.assertFalse(dest.exists())

    def test_same_history_path_as_source_or_destination_is_rejected(self):
        # A valid model doubles as input, so an error cannot be a JSON parse failure.
        model = self.folder / "alias.json"
        model.write_bytes(self.initial)
        dest = self.folder / "alias.frx"
        for history in (model, dest):
            with self.subTest(history=history):
                with self.assertRaises(ValueError):
                    frx.build(model, dest, workers=1, adaptive=MODE, history=history)
                self.assertEqual(model.read_bytes(), self.initial)
                self.assertFalse(dest.exists())

    def test_history_requires_explicit_learning_mode(self):
        history = self.folder / "unexpected.json"
        for i, mode in enumerate((False, True, "abcd", "abcd-train", "abcd-predict")):
            dest = self.folder / f"unwanted-{i}.frx"
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    frx.build(self.source, dest, adaptive=mode, history=history)
                self.assertFalse(history.exists())
                self.assertFalse(dest.exists())

    def test_default_location_and_explicit_cli_path(self):
        outdir = self.folder / "separate"
        outdir.mkdir()
        first, second = outdir / "api.frx", outdir / "cli.frx"
        frx.build(self.source, first, adaptive=MODE, workers=1)
        model = outdir / DEFAULT
        initial = model.read_bytes()
        self.assertTrue(json.loads(initial))
        explicit = self.folder / "cli-history.json"
        cmd = [sys.executable, "-B", str(Path(frx.__file__)), "build", str(self.source),
               str(second), "--adaptive", MODE, "--history", str(explicit), "--workers", "1"]
        stats = json.loads(subprocess.check_output(cmd, stderr=subprocess.PIPE))
        self.assertEqual(stats["adaptive"]["mode"], MODE)
        self.assertTrue(json.loads(explicit.read_bytes()))
        self.assertEqual(model.read_bytes(), initial)
        self.assertEqual(second.read_bytes(), self.reference.read_bytes())
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_desktop_learning_option_and_summary(self):
        try:
            import tkinter
        except ImportError:
            self.skipTest("No Tk")
        app = runpy.run_path(str(Path(frx.__file__).with_name("FoldRAM2.pyw")))
        label, = [k for k, v in app["ADAPTIVE_BUILDS"].items() if v == MODE]
        self.assertIn(label, app["FORMATS"])
        note = app["build_summary"]({"built_ms": 0.0, "build_info": self.warm})
        self.assertIn("ABCD", note)


class FeedbackTests(unittest.TestCase):
    """Isolate feedback transitions from Zstd and from the wall clock."""

    def setUp(self):
        import foldadaptive as encoder
        import foldlearn
        self.learn = foldlearn
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder/"model.json"
        self.parts = (encoder._Part(list(range(256)), "zstd", b"", bytearray(256*500),
                                    [], [], 0),)
        self.coarse = [[256]*16 for _ in range(256)]

    def model(self):
        return self.learn.History(self.folder/"src", self.folder/"dst", self.path, [False,False])

    def decide(self, seed, saved=0, probe=False):
        model = self.model()
        context = model.context(seed.to_bytes(4,"little"), 0)
        stats = dict(abcd_plan="legacy", plan="trained" if saved else "legacy",
                     train_saved_bytes=saved, train_trials=[dict(status="priced")])
        if probe:
            stats.update(probe_bytes=1048576,probe_stored_bytes=820000)
        with patch.object(self.learn, "perf_counter_ns", side_effect=[0,20_000_000]):
            d = self.learn.Decision(context, bytes(1<<20), self.parts, stats, self.coarse, None)
            if d.skip(0):
                stats["train_trials"] = [dict(status="skipped")]
            d.record(self.parts,self.parts,stats)
        result = model.finish([stats])
        self.assertNotIn("_feedback", stats)
        return d.action, result

    def test_no_self_reinforcement_and_periodic_positive(self):
        for i in range(4):
            self.assertEqual(self.decide(i)[0], "observe")
        for i in range(4,7):
            action,result = self.decide(i)
            self.assertEqual(action,"similar")
            self.assertEqual((result["entries"],result["observations"]), (4,0))
        self.assertEqual(self.decide(7,1500)[0],"audit")
        self.assertEqual(self.decide(8)[0],"observe")
        self.assertEqual(self.decide(7)[0],"replay")

    def test_joint_probe_protects_repeated_fragments(self):
        for i in range(4):
            self.decide(i)
        self.assertEqual(self.decide(100, 20000, probe=True)[0], "observe")

    def test_joint_band_reacts_to_new_cross_page_reuse(self):
        from random import Random
        history = self.model()
        novel = Random(9151).randbytes(1<<20)
        repeated = novel[:4096]*256
        groups = []
        for seed, raw in enumerate((novel, repeated)):
            stats = dict(abcd_plan="legacy")
            _, bucket = self.learn._signature(history, bytes([seed])*32, raw, self.parts,
                                               stats, self.coarse, None)
            groups.append((bucket,stats["transfer_band"]))
        self.assertNotEqual(groups[0][0],groups[1][0])
        self.assertLess(groups[0][1],groups[1][1])

    def test_duplicate_examples_do_not_increase_support(self):
        for _ in range(6):
            self.decide(0)
        self.assertEqual(len(self.model().rows),1)
        self.assertEqual(self.decide(1)[0],"observe")

    def test_eviction_checksum_and_lock(self):
        model = self.model()
        model.lock.write_bytes(b"busy")
        self.assertEqual(self.decide(1)[1]["status"],"busy")
        self.assertFalse(self.path.exists())
        self.assertEqual(model.lock.read_bytes(),b"busy")
        model.lock.unlink()
        n = self.learn.LIMIT
        pending = [{"_feedback":(f"{i:064x}","0"*32,[0,0,5000])} for i in range(n+2)]
        self.assertEqual(model.finish(pending)["entries"],n)
        self.assertNotIn("0"*64,self.model().rows)
        original = self.path.read_bytes()
        self.path.write_bytes(original.replace(b"5000",b"5001",1))
        with self.assertRaises(ValueError):
            self.model()

    def test_same_input_different_ownership_is_distinct(self):
        self.decide(34)
        self.parts[0].ids[-1] = 256
        self.coarse.append([256]*16)
        self.assertEqual(self.decide(34)[0],"observe")


if __name__ == "__main__":
    unittest.main()
