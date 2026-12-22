"""Temporary synthetic cases for the optional per-series FRX dictionary store."""
from compression import zstd
import hashlib
import os
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

import foldvault as fv


class VaultTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.h = self.root / "local-history.json"
        self.src = self.root / "private-source"
        self.dst = self.root / "image.frx"
        self.path = Path(str(self.h)+".dicts")
        self.raw = Random(77).randbytes(fv.DICTIONARY)

    def open(self, series="Sales/東京"):
        return fv.Vault(self.h, series, self.src, self.dst)

    def test_domain_round_trip_and_same_key_replace(self):
        vault = self.open()
        self.assertEqual((vault.status,vault.raw,vault.size),("no_vault",None,0))
        self.assertEqual(vault.save(self.raw,123), "saved")
        data = self.path.read_bytes()
        self.assertNotIn("Sales/東京".encode(), data)
        self.assertNotIn(self.src.name.encode(), data)
        self.assertFalse(self.h.exists())
        other = self.open("sales/東京")
        self.assertEqual((other.status,other.raw,other.cost),("domain_mismatch",None,0))
        loaded = self.open()
        self.assertEqual((loaded.status,loaded.raw,loaded.saved_bytes),("ready",self.raw,123))
        self.assertEqual(loaded.cost, fv.DICT_HEADER.size+len(zstd.compress(self.raw,level=6)))
        replacement = b"x" * fv.DICTIONARY
        self.assertEqual(loaded.save(replacement,321), "saved")
        self.assertEqual(self.open().raw, replacement)
        self.assertEqual(self.path.stat().st_size,len(data))

    def test_reload_under_lock_and_bounded_eviction(self):
        a,b = self.open("a"),self.open("b")
        a.save(self.raw,100)
        b.save(self.raw[::-1],123)
        self.assertEqual(self.open("a").raw,self.raw)
        self.assertEqual(self.open("b").raw,self.raw[::-1])
        for i in range(fv.MAX_SERIES-2):
            self.open(str(i)).save(self.raw,i)
        self.open("a").save(self.raw,456)
        self.assertEqual(self.open("new").save(self.raw,12),"saved")
        self.assertEqual(self.open("a").saved_bytes,456)
        self.assertIsNone(self.open("b").raw)
        self.assertEqual(self.path.stat().st_size,fv.MAX_BYTES)
        self.assertLessEqual(fv.MAX_BYTES,1 << 20)

    def test_corrupt_foreign_truncated_or_huge_disables_updates(self):
        v = self.open()
        v.save(self.raw,2)
        valid = self.path.read_bytes()
        corrupt = valid[:-1]+bytes([valid[-1]^1])
        duplicate = valid[fv.HEADER.size:]*2
        bad = fv.HEADER.pack(fv.MAGIC,hashlib.sha256(duplicate).digest()) + duplicate
        for data in (corrupt, bad, b"", b"unrelated", valid[:-1], bytes(fv.MAX_BYTES+1)):
            self.path.write_bytes(data)
            with self.subTest(length=len(data)):
                loaded = self.open()
                self.assertEqual((loaded.status,loaded.raw,loaded.cost),("invalid",None,0))
                self.assertEqual(loaded.size,len(data))
                self.assertEqual(loaded.save(self.raw,7),"invalid")
                self.assertEqual(self.path.read_bytes(),data)
        self.assertEqual(v.save(self.raw,9),"invalid")
        self.assertIsNone(v.raw)
        self.assertEqual(self.path.read_bytes(),data)

    def test_busy_or_failed_replace_keeps_old_record(self):
        v=self.open()
        v.save(self.raw,8)
        v.lock.write_bytes(b"someone else")
        self.assertEqual(v.save(self.raw,10),"busy")
        self.assertEqual(v.lock.read_bytes(),b"someone else")
        v.lock.unlink()
        with patch.object(fv.os,"replace",side_effect=OSError("injected")):
            self.assertEqual(v.save(self.raw,16),"not_saved")
        self.assertEqual(list(self.root.iterdir()),[self.path])
        self.assertEqual(self.open().saved_bytes,8)

    def test_invalid_candidates_and_missing_series(self):
        for name in ("",None,False,"  "):
            with self.assertRaises(ValueError):
                self.open(name)
        v = self.open()
        for raw in (b"",self.raw[:-1],self.raw+b"x",b"\x37\xa4\x30\xec"+self.raw[4:]):
            self.assertEqual(v.save(raw,1),"invalid")
        self.assertEqual(v.save(self.raw,-1),"invalid")
        self.assertFalse(self.path.exists())

    def test_input_output_and_lock_aliases(self):
        for candidate in (self.path,Path(str(self.path)+".lock")):
            for src,dst in ((candidate,self.dst),(self.src,candidate)):
                with self.assertRaises(ValueError):
                    fv.Vault(self.h,"x",src,dst)
        self.src.write_bytes(b"important")
        try:
            os.link(self.src,self.path)
        except OSError:
            self.skipTest("Hardlinks unavailable")
        with self.assertRaises(ValueError):
            self.open()
        self.assertEqual(self.src.read_bytes(),b"important")


if __name__=="__main__":
    unittest.main()
