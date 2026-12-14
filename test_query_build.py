"""Ensure every input path emits exactly the original FRQ bytes."""
import random
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import foldquery as fq


class WriterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "table.frq"

    def compare(self, names, rows, *, raw=None, csv=None):
        expected = self.root / "reference.frq"
        with patch.object(fq, "packer", None):
            fq.build_rows(expected, names, iter(rows))
        basic = expected.read_bytes()
        expected.unlink()
        fq.build_rows(self.target, names, iter(rows))
        self.assertEqual(self.target.read_bytes(), basic)
        self.target.unlink()
        if raw is not None:
            for mode in (None, fq.packer):
                with patch.object(fq, "packer", mode):
                    fq.build_int32(self.target, names, raw)
                self.assertEqual(self.target.read_bytes(), basic)
                self.target.unlink()
        if csv:
            fq.build(csv, self.target)
            self.assertEqual(self.target.read_bytes(), basic)
            self.target.unlink()

    def test_all_widths_and_tail_padding(self):
        rng = random.Random(71)
        for width in range(65):
            count = 2 + width
            base = fq.LOW if width == 64 else -7
            top = base + (1 << width) - 1
            rows = [(base,), (top,)] + [(rng.randint(base, top),) for _ in range(count)]
            with self.subTest(bits=width):
                self.compare(["v"], rows)

    def test_int32_unaligned_partial_and_multiple_blocks(self):
        names = ("店", "price", "units")
        rng = random.Random(172)
        for count in (0, 1, 63, 64, 65, fq.BLOCK_ROWS + 33):
            data = rng.randbytes(count * 12)
            view = memoryview(b"!" + data)[1:]
            self.compare(names, list(struct.iter_unpack("<iii", view)), raw=view)

    def test_wide_table(self):
        fields = tuple(f"v{i}" for i in range(256))
        rows = [list(range(i, i+256)) for i in range(300)]
        self.compare(fields, rows, raw=b"".join(struct.pack("<256i", *r) for r in rows))

    def test_csv_whitespace_signs_quoted_fields_and_limits(self):
        src = self.root / "values.csv"
        src.write_text('\ufeff"a,b",c\n"  +001 ",-0\n'
                       f'{fq.LOW},\u3000{fq.HIGH}\t\n'
                       '"\n3\n",000000000000000000000000000004\n', encoding="utf-8")
        self.compare(["a,b", "c"], [(1, 0), (fq.LOW, fq.HIGH), (3, 4)], csv=src)

    def test_invalid_csv(self):
        src = self.root / "values.csv"
        for value in ("+", "-", "１１", "1_2", "0xA", '"1 1"', '"\t "', "1.0", "1\x00",
                      "9"*32, str(fq.HIGH+1), str(fq.LOW-1), "+-1"):
            src.write_text("x\n" + value + "\n", encoding="utf-8")
            for mode in (None, fq.packer):
                with self.subTest(value=value, native=bool(mode)), patch.object(fq, "packer", mode):
                    with self.assertRaises(ValueError):
                        fq.build(src, self.target)
                    self.assertFalse(self.target.exists())

    def test_rejections_and_cleanup(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            fq.build_int32(self.target, ["a", "b"], b"\x00"*12)
        self.assertFalse(self.target.exists())
        with self.assertRaisesRegex(ValueError, "Row 65537"):
            fq.build_rows(self.target, ["x"], [(0,)]*fq.BLOCK_ROWS + [(True,)])
        self.assertFalse(self.target.exists())

    @unittest.skipUnless(fq.packer, "Optional FRQ packer is unavailable")
    def test_native_dimensions_checked(self):
        for width, data in [(0, b"x"), (-1, b"x"), (257, b"x"), (2, b"1234"),
                            (1, b""), (1, b"\0" * (fq.BLOCK_ROWS*4 + 4))]:
            with self.assertRaises(ValueError):
                fq.packer.int32(data, width)
        with self.assertRaises(ValueError):
            fq.packer.rows([], 1, 1, False)
        with self.assertRaises(ValueError):
            fq.packer.rows(iter([]), 0, 1, False)


if __name__ == "__main__":
    unittest.main()
