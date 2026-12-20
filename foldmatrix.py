"""FoldRAM binary matrix multiplication and the local FMX1 digit classifier.

The public inference path never materializes a dense weight or hidden matrix.
Model input is row-major uint8, 784 bytes per picture. Outputs are ten logits.
"""
from array import array
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import struct
import sys

MAGIC = b"FOLDFMX1"
HEADER = struct.Struct("<8s32s")
SHAPE = (784, 1024, 1024, 1024, 10)
LAYERS = tuple(zip(SHAPE, SHAPE[1:]))
STRIDES = tuple(4 * ((n + 31) // 32) for n, _ in LAYERS)
PACKED = sum(stride * m for stride, (_, m) in zip(STRIDES, LAYERS))
UNPACKED = sum(n*m for n, m in LAYERS)
META = (sum(SHAPE[1:-1]) + 2*SHAPE[-1]) * 4


def _pack(row):
    if any(x not in (-1, 1) for x in row):
        raise ValueError("Binary matrix entries must be -1 or +1")
    return sum((1 << j) for j, x in enumerate(row) if x == 1)


@dataclass(frozen=True)
class SignMatrix:
    """One integer per packed row, or per column when prepared as a right operand."""
    width: int
    words: tuple[int, ...]
    by_column: bool = False

    def __post_init__(self):
        if type(self.width) is not int or self.width < 1 or not self.words or any(
                not isinstance(w, int) or w < 0 or w.bit_length() > self.width for w in self.words):
            raise ValueError("Invalid packed sign matrix")

    @classmethod
    def pack(cls, rows, *, right=False):
        rows = [tuple(row) for row in rows]
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Expected a nonempty rectangular matrix")
        groups = zip(*rows) if right else rows
        return cls(len(rows) if right else len(rows[0]), tuple(map(_pack, groups)), right)

    def __matmul__(self, other):
        if not isinstance(other, SignMatrix):
            return NotImplemented
        if self.by_column or not other.by_column or self.width != other.width:
            raise ValueError("Pack the left operand by row and the compatible right operand by column")
        return [[self.width - 2 * (a ^ b).bit_count() for b in other.words] for a in self.words]


def _validate(payload):
    if len(payload) != PACKED + META:
        raise ValueError("Bad FMX size")
    # All padded bits in the first layer must be zero.
    if any(payload[98:102400:100]) or any(payload[99:102400:100]):
        raise ValueError("Nonzero FMX padding")
    if not all(map(math.isfinite, struct.unpack_from("<20f", payload, len(payload)-80))):
        raise ValueError("Invalid FMX scaling")


def save_model(path, payload):
    _validate(payload)
    with Path(path).open("xb") as f:
        f.write(HEADER.pack(MAGIC, hashlib.sha256(payload).digest()))
        f.write(payload)


def read_model(path):
    with Path(path).open("rb") as f:
        header = f.read(HEADER.size)
        payload = f.read(PACKED + META + 1)
    if len(header) != HEADER.size:
        raise ValueError("Truncated FMX header")
    magic, digest = HEADER.unpack(header)
    if magic != MAGIC or digest != hashlib.sha256(payload).digest():
        raise ValueError("Unsupported or damaged FMX file")
    _validate(payload)
    return payload


def split_layers(payload):
    """Return byte views of the compressed rows, thresholds and final affine terms."""
    _validate(payload)
    data = memoryview(payload)
    wpos, tpos = 0, PACKED
    layers = []
    for i, ((n, m), stride) in enumerate(zip(LAYERS, STRIDES)):
        t = data[tpos:tpos+4*m] if i < 3 else None
        layers.append((data[wpos:wpos+stride*m], t, n))
        wpos += stride*m
        if t is not None:
            tpos += m*4
    return layers, data[tpos:tpos+40], data[tpos+40:]


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_name("foldmatrix_cpu.dll")
    if not path.is_file() or sys.platform != "win32":
        return None
    lib = ct.CDLL(str(path.resolve()))
    for func in (lib.fm_packed, lib.fm_byte):
        func.argtypes = (ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.c_void_p)
        func.restype = ct.c_int
    lib.fm_batch.argtypes = tuple(lib.fm_packed.argtypes) + (ct.c_int, ct.c_int)
    lib.fm_batch.restype = ct.c_int
    return lib


def _native_forward(payload, images, *, packed=True, threads=1):
    """Call the local CPU kernel. The byte-per-sign mode is a benchmark control."""
    lib = _library()
    if lib is None:
        raise RuntimeError("Build foldmatrix_cpu.dll on this CPU first")
    if type(images) is not bytes or len(images) % 784 or type(payload) is not bytes:
        raise ValueError("Expected complete uint8 images and a bytes payload")
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Expected 1 to 32 threads")
    batch = len(images) // 784
    result = array("f", [0]) * (10*batch)
    func = lib.fm_packed if packed else lib.fm_byte
    if batch:
        args = (payload, len(payload), images, batch, result.buffer_info()[0])
        ok = (lib.fm_batch(*args, int(packed), threads) if threads > 1 and batch > 1
              else func(*args))
        if not ok:
            raise ValueError("Bad FMX kernel input or unavailable thread pool")
    return result


_BRIGHT = bytes(49 if value >= 128 else 48 for value in range(256))  # "1" or "0" per pixel


def _prepare(payload):
    """Parse the packed rows once. No row is unpacked to individual weights.

    Large Python integers hold the same 1-bit rows the native kernel uses. Each
    hidden row is paired with the largest number of mismatched signs that still
    fires, last neuron first, so a layer's outputs join into the next input.
    """
    layers, scale, bias = split_layers(payload)
    hidden, final = [], []
    for (data, t, n), stride in zip(layers, STRIDES):
        rows = [int.from_bytes(data[p:p+stride], "little") for p in range(0, len(data), stride)]
        if t is None:
            final = rows
        else:
            # n - 2 * mismatches >= threshold  <=>  mismatches <= (n - threshold) // 2
            limits = [(n - value) // 2 for value in struct.unpack("<1024i", t)]
            hidden.append(list(zip(rows[::-1], limits[::-1])))
    return hidden, final, struct.unpack("<10f", scale), struct.unpack("<10f", bias)


def _portable(payload, images, prepared=None):
    hidden, final, s, b = prepared or _prepare(payload)
    result = array("f")
    for p in range(0, len(images), 784):
        x = int(images[p:p+784].translate(_BRIGHT)[::-1], 2)
        for layer in hidden:
            x = int("".join(["1" if (x ^ w).bit_count() <= most else "0" for w, most in layer]), 2)
        for j, w in enumerate(final):
            dot = SHAPE[-2] - 2*(x ^ w).bit_count()
            result.append(ct.c_float(dot*s[j]).value + b[j])
    return result


class Model:
    def __init__(self, path, *, portable=False, threads=1):
        if type(threads) is not int or not 1 <= threads <= 32:
            raise ValueError("Expected 1 to 32 threads")
        self.threads = threads
        self._payload = read_model(path)
        self._prepared = None
        self.native = not portable and _library() is not None

    def scores(self, images):
        """Return a flat float32 array of logits, one row per 784 input bytes."""
        payload = self._payload
        if payload is None:
            raise ValueError("Closed model")
        if type(images) is not bytes or len(images) % 784:
            raise ValueError("Expected 784 uint8 bytes per image")
        if self.native:
            return _native_forward(payload, images, threads=self.threads)
        if self._prepared is None:
            self._prepared = _prepare(payload)
        return _portable(payload, images, self._prepared)

    def predict(self, images):
        scores = self.scores(images)
        return [scores[i:i+10].tolist() for i in range(0, len(scores), 10)]

    def close(self):
        self._payload = self._prepared = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
