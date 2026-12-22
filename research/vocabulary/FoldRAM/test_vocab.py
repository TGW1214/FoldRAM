"""Synthetic end-to-end tests for opt-in vocabulary decisions (CPython 3.14)."""
from hashlib import sha256
from pathlib import Path
from random import Random
import tempfile
import unittest

import foldfast as fr
import foldvocab as vocab
from test_adaptive_frx import mixed, wire


PAGE = fr.PAGE
BASE = mixed([0]*192, seed=532)


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/"source"
        self.history = self.root/"history"
        self.vault = self.root/"history.dicts"
        self.profile = self.root/"history.dicts.vocab"
        self.serial = 0

    def encode(self, data, mode="vocab", series="A", limit=None, cold=False):
        self.serial += 1
        history = self.root/f"cold-{self.serial}" if cold else self.history
        target = self.root/f"test-{self.serial}.frx"
        self.source.write_bytes(data)
        info = fr.build(self.source, target, workers=1, adaptive="abcd-learn",
                        history=history, series=series, reuse=mode, sample_limit=limit)
        report = info["adaptive"]
        group, = report["groups"]
        self.assertLessEqual(group["estimated_bytes"], group["abcd_bytes"])
        self.assertNotIn("_vocab", group)
        self.assertEqual(info["stored_bytes"], target.stat().st_size)
        self.assertEqual(report["estimated_bytes"], info["stored_bytes"])
        self.assertEqual(report["vocab_us"], group.get("vocab", {}).get("us", 0))
        wire(data, target)
        with fr.Image(target, cache_bytes=0, low_memory=True) as image:
            self.assertEqual(image.verify(), sha256(data).hexdigest())
            self.assertEqual(image.read_at(0, len(data)), data)
            self.assertEqual(image.read_at(PAGE-7, 29), data[PAGE-7:PAGE+22])
        return report, group, target

    def seed(self, mode="vocab", limit=None):
        info,g,p = self.encode(BASE, mode, limit=limit)
        self.assertEqual(g["vocab"]["decision"], "cold")
        self.assertEqual(info["train_calls"], 1)
        self.assertEqual(info["profile_update"], "saved")
        self.assertEqual(info["profile_bytes"], self.profile.stat().st_size)
        self.assertLessEqual(info["profile_bytes"], vocab.MAX_BYTES)
        return p.read_bytes()

    def test_exact_hit_reprices_references_and_tail(self):
        before = self.seed("vocab-exact")
        r,g,p = self.encode(BASE, "vocab-exact")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (0, "exact"))
        self.assertEqual(before, p.read_bytes())
        # Same training stream, different physical and logical representation.
        data = BASE[:PAGE] + BASE + b"\x00short tail"
        r,g,p = self.encode(data, "vocab-exact")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (0, "exact"))
        _,_,fresh = self.encode(data, "vocab-exact", cold=True)
        self.assertEqual(p.read_bytes(), fresh.read_bytes())
        self.assertNotEqual(before, p.read_bytes())

    def test_capped_training_binds_only_actual_samples_and_limit(self):
        self.seed("vocab-exact", limit=64)
        # Midpoints of 64 strata on 192 pages are 1, 4, 7, ... . Page 0 is out.
        edited = bytes([BASE[0]^5]) + BASE[1:]
        r,g,p = self.encode(edited, "vocab-exact", limit=64)
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (0, "exact"))
        _,_,fresh = self.encode(edited, "vocab-exact", limit=64, cold=True)
        self.assertEqual(p.read_bytes(), fresh.read_bytes())
        r,g,_ = self.encode(edited, "vocab-exact")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (1, "cold"))

    def test_exact_mode_retrains_when_training_input_changes(self):
        self.seed("vocab-exact")
        data = BASE[:-1]+bytes([BASE[-1]^1])
        r,g,p = self.encode(data, "vocab-exact")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (1, "changed"))
        _,_,fresh = self.encode(data, "vocab-exact", cold=True)
        self.assertEqual(p.read_bytes(), fresh.read_bytes())

    def test_stable_bypass_and_fourth_audit_across_files(self):
        self.seed()
        prior_history = self.history.read_bytes()
        for i in range(1,5):
            data = BASE[:-1] + bytes([BASE[-1]^i])
            r,g,p = self.encode(data)
            q = g["vocab"]
            self.assertEqual((q["added"], q["lost"], q["skips"]), (0, 0, i-1))
            if i < 4:
                self.assertEqual((q["decision"], r["train_calls"]), ("stable",0))
                self.assertEqual(g["plan"], "reused")
                self.assertEqual(self.history.read_bytes(), prior_history)
            else:
                self.assertEqual((q["decision"], r["train_calls"]), ("audit",1))
                self.assertEqual(q["miss_if_skipped_B"],
                                 g["candidates"]["reused"]-g["estimated_bytes"])
                _,_,fresh = self.encode(data, cold=True)
                self.assertEqual(p.read_bytes(), fresh.read_bytes())

    def test_stable_tokens_cannot_override_high_actual_cost(self):
        self.seed()
        rng = Random(712)
        edited = bytearray(BASE)
        # These offsets are outside the aligned token windows in each row.
        for pos in range(0, len(BASE), 128):
            edited[pos+86:pos+103] = rng.randbytes(17)
        data = bytes(edited)
        r,g,p = self.encode(data)
        q = g["vocab"]
        self.assertEqual((q["added"], q["lost"]), (0,0))
        self.assertEqual((q["decision"], r["train_calls"]), ("cost",1))
        self.assertGreater(q["delta"]*512, q["anchor_B"])
        _,_,fresh = self.encode(data, cold=True)
        self.assertEqual(p.read_bytes(), fresh.read_bytes())

    def test_changed_vocabulary_trains_and_raw_noise_has_no_dictionary(self):
        self.seed()
        r,g,_ = self.encode(mixed([0]*192,seed=513))
        self.assertEqual((g["vocab"]["decision"], r["train_calls"]), ("drift",1))
        self.assertGreater(g["vocab"]["added"], 0)
        self.assertGreater(g["vocab"]["lost"], 0)
        prior = self.profile.read_bytes(), self.vault.read_bytes()
        noise = Random(1129).randbytes(len(BASE))
        r,g,p = self.encode(noise)
        self.assertEqual(r["reused"], 0)
        records, books, _ = wire(noise, p)
        self.assertFalse(books)
        self.assertEqual(sum(records.values()), len(noise)+192*fr.RECORD.size)
        self.assertEqual(prior,(self.profile.read_bytes(), self.vault.read_bytes()))

    def test_stale_valid_profile_cannot_authorize_a_different_dictionary(self):
        expected = self.seed()
        saved = self.profile.read_bytes()
        first = self.vault.read_bytes()
        self.encode(mixed([0]*192, seed=513))
        self.assertNotEqual(first, self.vault.read_bytes())
        # As if publishing an updated vault succeeded and the profile write
        # subsequently failed. The old checksum remains valid.
        self.profile.write_bytes(saved)
        r,g,p = self.encode(BASE, "vocab-exact")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (1, "cold"))
        self.assertEqual(p.read_bytes(), expected)

    def test_damage_falls_back_without_replacing_profile(self):
        expected = self.seed()
        trusted = self.profile.read_bytes()
        for bad in (trusted[:-1]+bytes([trusted[-1]^1]), bytes(vocab.MAX_BYTES+1)):
            self.profile.write_bytes(bad)
            r,g,p = self.encode(BASE)
            self.assertEqual((r["profile_update"], r["train_calls"]), ("invalid",1))
            self.assertEqual(g["vocab"]["decision"], "cold")
            self.assertEqual(p.read_bytes(), expected)
            self.assertEqual(self.profile.read_bytes(), bad)

    def test_domain_mismatch_and_no_plaintext_in_token_profile(self):
        expected = self.seed()
        profile = self.profile.read_bytes()
        self.assertNotIn(BASE[:16],profile)
        self.assertNotIn(BASE[:16],self.history.read_bytes())
        # Equal content can lead to equal dictionaries, but the other domain
        # must pay for its own first training even if they happen to match.
        r,g,p = self.encode(BASE, series="a")
        self.assertEqual((r["train_calls"], r["reused"]), (1,0))
        self.assertEqual(g["vocab"]["decision"], "cold")
        self.assertEqual(p.read_bytes(), expected)
        r,g,_ = self.encode(BASE, series="A")
        self.assertEqual((r["train_calls"], g["vocab"]["decision"]), (1,"cold"))

    def test_untrusted_options_and_destination_alias(self):
        self.source.write_bytes(BASE)
        for mode, series, adaptive in (("vocab",None,"abcd-learn"),
                                      ("vocab-exact",None,"abcd-learn"),
                                      ("vocab"," ","abcd-learn"),
                                      ("vocab","A","abcd-predict"),
                                      ("vocab-unknown","A","abcd-learn")):
            dest = self.root/"bad.frx"
            with self.assertRaises(ValueError):
                fr.build(self.source,dest,workers=1,history=self.history,
                         adaptive=adaptive,series=series,reuse=mode)
            self.assertFalse(dest.exists())
        with self.assertRaises(ValueError):
            fr.build(self.source, self.profile, workers=1, history=self.history,
                     adaptive="abcd-learn",series="A",reuse="vocab")
        self.assertFalse(self.profile.exists())
        self.assertFalse(self.vault.exists())


if __name__ == "__main__":
    unittest.main()
