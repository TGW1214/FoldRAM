"""Standard-library checks for bit-packed matrix products and FMX1 inference."""
import hashlib
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest

import foldmatrix as fm


HERE = Path(__file__).resolve().parent


def synthetic():
    # Every neuron in the first layer has a negative weight only at pixel 783.
    # Subsequent stages preserve the shared sign if all 1024 terms match.
    first = (b"\xff" * 97 + b"\x7f\0\0") * 1024
    hidden = b"\xff" * (128 * 1024)
    # The final outputs have 0, 96, ..., 864 positive weights.
    final = b"".join((b"\xff" * (12 * i)).ljust(128, b"\0") for i in range(10))
    thresholds = struct.pack("<i", 0) * 1024 + struct.pack("<i", 1024) * 2048
    affine = struct.pack("<20f", *([0.5] * 10), *range(10))
    return first + hidden + hidden + final + thresholds + affine


def byte_weights(data):
    """Independent byte-per-sign control. Omit the two pad bytes on each input row."""
    lookup = [bytes((value >> k) & 1 for k in range(8)) for value in range(256)]
    first = b"".join(data[p:p+98] for p in range(0, 102400, 100))
    return b"".join(map(lookup.__getitem__, first + data[102400:fm.PACKED])) + data[fm.PACKED:]


class MatrixTests(unittest.TestCase):
    def test_hand_calculation(self):
        a = fm.SignMatrix.pack([[1, 1, -1], [-1, -1, 1]])
        b = fm.SignMatrix.pack([[1, 1], [1, -1], [-1, 1]], right=True)
        self.assertEqual(a @ b, [[3, -1], [-3, 1]])
        self.assertEqual(a.words, (3, 4))

    def test_random_rectangular_products(self):
        rng = random.Random(45)
        for width in (1, 2, 7, 8, 15, 31, 32, 33, 63, 64, 65, 783, 784, 1024, 1025):
            with self.subTest(width=width):
                left = [rng.choices((-1, 1), k=width) for _ in range(4)]
                right = [rng.choices((-1, 1), k=3) for _ in range(width)]
                expected = [[sum(x*y for x, y in zip(row, col)) for col in zip(*right)]
                            for row in left]
                packed = fm.SignMatrix.pack(map(iter, left))
                self.assertEqual(packed @ fm.SignMatrix.pack(iter(right), right=True), expected)

    def test_bad_shapes_and_entries(self):
        for rows in ([], [[]], [[1], [1, -1]], [[0]], [[2]], [[-2]], [[None]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fm.SignMatrix.pack(rows)
        for width, words in ((0, (0,)), (2, ()), (1, (2,)), (1, (-1,)), (2, (1.5,)), (1.5, (1,))):
            with self.assertRaises(ValueError):
                fm.SignMatrix(width, words)
        left = fm.SignMatrix.pack([[1, 1]])
        right = fm.SignMatrix.pack([[1]], right=True)
        for a, b in ((left, right), (left, left), (right, right)):
            with self.assertRaises(ValueError):
                _ = a @ b
        with self.assertRaises(TypeError):
            _ = left @ 42


class FMXTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.fmx"
        self.data = synthetic()
        fm.save_model(self.path, self.data)

    def test_layout_and_no_overwrite(self):
        self.assertEqual(self.path.stat().st_size, 378232)
        self.assertEqual(fm.read_model(self.path), self.data)
        with self.assertRaises(FileExistsError):
            fm.save_model(self.path, self.data)
        layers, scale, bias = fm.split_layers(self.data)
        self.assertEqual([(len(w), len(t) if t is not None else 0, n) for w, t, n in layers],
                         [(102400, 4096, 784), (131072, 4096, 1024),
                          (131072, 4096, 1024), (1280, 0, 1024)])
        self.assertEqual(struct.unpack("<10f", scale), (0.5,) * 10)
        self.assertEqual(struct.unpack("<10f", bias), tuple(range(10)))

    def test_parallel_batches(self):
        for count in (-1, 0, 33, 2.5):
            with self.assertRaises(ValueError):
                fm.Model(self.path, threads=count)
        pixels = random.Random(714).randbytes(259*784)
        with fm.Model(self.path) as single, fm.Model(self.path, threads=8) as parallel:
            for n in (0, 1, 2, 15, 127, 128, 259):
                batch = pixels[:n*784]
                self.assertEqual(parallel.scores(batch), single.scores(batch))

    def test_truncated_header_unknown_format_and_digest(self):
        data = self.path.read_bytes()
        for broken in (b"", data[:39], data[:-1], data + b"\0"):
            self.path.write_bytes(broken)
            with self.assertRaises(ValueError):
                fm.Model(self.path)
        for index in (0, 7, 8, 39, 40, 5000, -1):
            broken = bytearray(data)
            broken[index] ^= 1
            self.path.write_bytes(broken)
            with self.assertRaises(ValueError):
                fm.read_model(self.path)

    def test_rehashed_invalid_payloads(self):
        def reject(payload):
            # The checksum alone is insufficient to validate a model.
            self.path.write_bytes(b"FOLDFMX1" + hashlib.sha256(payload).digest() + payload)
            with self.assertRaises(ValueError):
                fm.read_model(self.path)
            with self.assertRaises(ValueError):
                fm.split_layers(payload)
            bad = self.path.with_name("invalid.fmx")
            with self.assertRaises(ValueError):
                fm.save_model(bad, payload)
            self.assertFalse(bad.exists())

        reject(self.data[:-1])
        reject(self.data + b"\0")
        for offset in (98, 99, 102398, 102399):
            broken = bytearray(self.data)
            broken[offset] |= 128
            reject(bytes(broken))
        for offset, value in ((-80, math.nan), (-44, math.inf), (-4, -math.inf)):
            broken = bytearray(self.data)
            struct.pack_into("<f", broken, offset, value)
            reject(bytes(broken))

    def test_pixel_threshold_padding_hidden_tie_and_affine(self):
        # Probe both the 127/128 boundary and the very last pixel. Signed dots
        # of exactly zero and exactly 1024 must pass the two >= comparisons.
        images = [bytes(784), b"\xff" * 784,
                  b"\x80"*392 + b"\x7f"*391 + b"\x80",
                  b"\x80"*391 + b"\x7f"*392 + b"\x80",
                  b"\x80"*391 + b"\x7f"*393]
        expected = []
        for image in images:
            signs = [1 if p >= 128 else -1 for p in image]
            hidden = 1 if sum(signs[:-1]) - signs[-1] >= 0 else -1
            expected.append([(192*i - 1024)*hidden*0.5 + i for i in range(10)])
        for portable in (True, False):
            with fm.Model(self.path, portable=portable) as model:
                self.assertEqual(model.predict(b"".join(images)), expected)
                self.assertEqual(model.predict(images[2]), [expected[2]])

    def test_inputs_and_lifetime(self):
        for portable in (True, False):
            with fm.Model(self.path, portable=portable) as model:
                self.assertEqual(model.predict(b""), [])
                for invalid in (None, "", b"\0", bytes(783), bytes(785),
                                bytearray(784), memoryview(bytes(784))):
                    with self.assertRaises(ValueError):
                        model.scores(invalid)
            model.close()
            with self.assertRaises(ValueError):
                model.predict(bytes(784))
            with self.assertRaises(ValueError):
                model.scores(b"")

    def test_native_byte_control_and_dimensions(self):
        if fm._library() is None:
            self.skipTest("Optional native kernel unavailable")
        images = random.Random(7).randbytes(784*13)
        ref = fm._portable(self.data, images)
        unpacked = byte_weights(self.data)
        self.assertEqual(len(unpacked), fm.UNPACKED + fm.META)
        for payload, packed in ((self.data, True), (unpacked, False)):
            self.assertEqual(fm._native_forward(payload, images, packed=packed), ref)
            for bad in (payload[:-1], payload+b"\0", bytearray(payload)):
                with self.assertRaises(ValueError):
                    fm._native_forward(bad, images, packed=packed)
            with self.assertRaises(ValueError):
                fm._native_forward(payload, images[:-1], packed=packed)

    @unittest.skipUnless((HERE/"digits.fmx").is_file() and (HERE/"digit_examples.bin").is_file(),
                         "Local MNIST examples unavailable")
    def test_all_demo_images(self):
        examples = (HERE/"digit_examples.bin").read_bytes()
        self.assertEqual(len(examples), 78500)
        targets = examples[::785]
        self.assertEqual(targets, bytes(range(10))*10)
        images = b"".join(examples[p+1:p+785] for p in range(0, len(examples), 785))
        path = HERE/"digits.fmx"
        with fm.Model(path, portable=True) as model:
            reference = model.scores(images)
        self.assertEqual(len(reference), 1000)
        self.assertTrue(all(map(math.isfinite, reference)))
        predicted = [max(range(10), key=reference[i:i+10].__getitem__) for i in range(0, 1000, 10)]
        self.assertGreaterEqual(sum(a == b for a, b in zip(predicted, targets)), 90)
        if fm._library() is not None:
            with fm.Model(path) as model:
                self.assertTrue(model.native)
                self.assertEqual(model.scores(images), reference)
            control = byte_weights(fm.read_model(path))
            self.assertEqual(fm._native_forward(control, images, packed=False), reference)


if __name__ == "__main__":
    unittest.main()
