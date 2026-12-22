"""Integration checks for explicit series, actual costs and learning time."""
from compression import zstd
from pathlib import Path
from random import Random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import foldadaptive as ad
import foldfast as fr
import foldreuse as reuse
import foldvault as fv
from test_adaptive_frx import wire
from test_phrase_compat import phrases


def drift(seed):
    code = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"*4
    rng = Random(seed)
    words = [rng.randbytes(128).translate(code) for _ in range(256)]
    return b"".join(rng.choice(words) + rng.randbytes(384).translate(code)
                    for _ in range(3072))


class ReuseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = phrases([0]*1024, seed=1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.dst, self.hist = (root/k for k in ("data","file.frx","history"))
        self.bank = root/"history.dicts"

    def run_one(self, data, series=None, mode="candidate", **kw):
        self.dst = self.dst.with_name(self.dst.stem + "x.frx")
        self.src.write_bytes(data)
        result = fr.build(self.src, self.dst, workers=1, adaptive="abcd-learn",
                          history=self.hist, series=series, reuse=mode, **kw)
        report = result["adaptive"]
        g, = report["groups"]
        with fr.Image(self.dst) as image:
            self.assertEqual(image.verify(), result["source_sha256"])
        rec, books, _ = wire(data, self.dst)
        buf = self.dst.read_bytes()
        self.assertEqual(len(buf), report["estimated_bytes"])
        self.assertLessEqual(g["estimated_bytes"], g["abcd_bytes"])
        self.assertEqual(sum(rec.values()) + sum(books.values()) + g["index_bytes"],
                         g["estimated_bytes"])
        self.assertEqual(report["train_us"], sum(t.get("train_us",0) for t in g["train_trials"]))
        self.books = [zstd.decompress(buf[o+fr.DICT_HEADER.size:o+n]) for o,n in books.items()]
        return report, g

    def test_price_and_skip_are_distinct(self):
        info, _ = self.run_one(self.data,"A")
        self.assertGreater(info["train_us"],0)
        self.assertEqual(info["vault_bytes"], self.bank.stat().st_size)
        info,g = self.run_one(self.data,"A")
        self.assertEqual(info["gate_passed"],1)
        self.assertIn("reused",g["candidates"])
        self.assertGreater(info["train_calls"],0)
        self.assertEqual(g["gate"]["actual"]+g["index_bytes"],g["candidates"]["reused"])
        state,g = self.run_one(self.data,"A","shortcut")
        self.assertEqual((state["train_calls"],state["reused"]),(0,1))
        self.assertEqual(g["candidates"]["reused"],g["estimated_bytes"])

    def test_other_series_and_no_series(self):
        self.run_one(self.data,"A")
        old = fv.Vault(self.hist,"A",self.src,self.dst).raw
        self.assertTrue(old)
        new = phrases([0]*1024,seed=300)
        with patch.object(reuse,"gate",side_effect=AssertionError("No lookup expected")):
            for domain,status in ((None,"no_vault"),("a","domain_mismatch")):
                before = self.bank.read_bytes()
                _,g = self.run_one(new,domain)
                self.assertEqual(g["reuse_status"],status)
                self.assertNotIn(old,self.dst.read_bytes())
                self.assertTrue(self.books)
                self.assertNotIn(old,self.books)
                if domain is None:
                    self.assertEqual(before,self.bank.read_bytes())

    def test_changed_alphabet_pool(self):
        self.run_one(drift(109),"A")
        self.assertTrue(self.bank.exists())
        data = drift(110)
        info,g = self.run_one(data,"A")
        self.assertIn(g["reuse_status"],("gated_out","priced"))
        fixed = fr.build(self.src,self.dst.with_name('fixed.frx'),workers=1,adaptive="abcd-predict")
        self.assertLessEqual(info["estimated_bytes"],fixed["stored_bytes"])
        info,g = self.run_one(drift(119),"A","sequential")
        trace = g["sequential"]
        self.assertTrue(trace["stop"])
        self.assertLessEqual(trace["peak_excess"],trace["bound"])
        self.assertEqual(trace["file_switch_bytes"],0)

    def test_invalid_vault_does_not_block_or_overwrite(self):
        self.run_one(self.data,"A")
        bank = self.bank.read_bytes()
        expected = self.dst.read_bytes()
        for bad in (bank[:-1]+bytes([bank[-1]^1]), bytes(fv.MAX_BYTES+1)):
            self.bank.write_bytes(bad)
            info,g = self.run_one(self.data,"A")
            self.assertEqual(g["reuse_status"],"invalid")
            self.assertEqual(info["gate_count"],0)
            self.assertEqual(self.dst.read_bytes(),expected)
            self.assertEqual(self.bank.read_bytes(),bad)

    def test_failure_timing_and_strata(self):
        with patch.object(zstd,"train_dict",side_effect=zstd.ZstdError("test")) as spy:
            info,g = self.run_one(self.data,sample_limit=64)
            t = g["train_trials"][0]
            self.assertEqual(t["status"],"training_failed")
            self.assertEqual((t["samples"],t["available"]),(64,1024))
            self.assertGreaterEqual(t["train_us"],0)
            self.assertEqual(info["train_calls"],spy.call_count)
            self.assertEqual([bytes(v) for v in spy.call_args_list[0].args[0]],
                [self.data[i*4096:(i+1)*4096] for i in range(8,1024,16)])
        self.assertFalse(self.bank.exists())
        ids = list(range(515))
        chosen = reuse._sample(ids,b"sig")
        self.assertEqual(chosen,reuse._sample(ids,b"sig"))
        self.assertEqual(len(set(chosen)),32)
        self.assertTrue(all(i*515//32<=x<(i+1)*515//32 for i,x in enumerate(chosen)))

    def test_gate_audit_and_total_cost(self):
        # The two records save bytes, but cannot cover random padding.
        rng = Random(77)
        word = rng.randbytes(80)
        tiny = bytes(fr.DICTIONARY-80)+word
        padded = rng.randbytes(20*1024)+tiny[20*1024:]
        data = b"".join(rng.randbytes(8)+word+rng.randbytes(4096-88)
                        for _ in range(2)) + rng.randbytes(62*4096)
        ids = list(range(64))
        plain = ad._encode(data,ids,(fr.ZSTD,b"","plain"))
        index = len(ids)*fr.REF.size
        small = ad._encode(data,ids,(fr.SHARED,tiny,"small"))
        large = ad._encode(data,ids,(fr.SHARED,padded,"padded"))
        self.assertLessEqual(abs(small.size-plain.size),32)
        self.assertLess(len(large.records),len(plain.records))
        self.assertGreater(large.size,plain.size)
        vault = SimpleNamespace(raw=padded,cost=len(large.dictionary),status="ready")
        hist = SimpleNamespace(vault=vault,reuse="candidate")
        for n in (0,3):
            stats = dict(index_bytes=index,estimated_bytes=plain.size+index,candidates={})
            offer = reuse.propose(data,ids,[plain],stats,(hist,b"test",n))
            self.assertIsNone(offer)
            self.assertEqual(stats["gate"]["audit"],n==3)
            self.assertEqual("error" in stats["gate"],n==3)
            if n==3:
                self.assertEqual(stats["candidates"]["reused"],large.size+index)
