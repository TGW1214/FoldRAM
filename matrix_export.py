"""Create a portable FoldMatrix model and the demo samples after matrix_train.py."""
from pathlib import Path

import numpy as np

import foldmatrix as fm

ROOT = Path(__file__).resolve().parent
TRIAL = ROOT / "trial" / "matrix"


def encode(params, *, packed):
    chunks = []
    for i, (n, m) in enumerate(fm.LAYERS):
        w = params[f"w{i}"]
        if w.shape != (m, n) or not np.all((w == 1) | (w == -1)):
            raise ValueError("Expected a signed binary weight matrix")
        bits = np.asarray(w > 0, dtype=np.uint8)
        if packed:
            bits = np.packbits(bits, axis=1, bitorder="little")
            bits = np.pad(bits, ((0, 0), (0, fm.STRIDES[i] - bits.shape[1])))
        chunks.append(bits.tobytes())
    for i in range(3):
        t = params[f"t{i}"]
        if t.shape != (1024,) or t.dtype != np.int32:
            raise ValueError("Invalid folded threshold")
        chunks.append(t.astype("<i4").tobytes())
    for key in ("scale", "bias"):
        if params[key].shape != (10,):
            raise ValueError("Expected ten scaling terms")
        chunks.append(params[key].astype("<f4").tobytes())
    return b"".join(chunks)


def main():
    with np.load(TRIAL / "bnn.npz", allow_pickle=False) as params:
        payload = encode(params, packed=True)
    with np.load(TRIAL / "test.npz", allow_pickle=False) as test:
        images, labels = test["images"], test["labels"]
        samples = [np.flatnonzero(labels == digit)[:10] for digit in range(10)]
        examples = b"".join(bytes([int(labels[i])])+images[i].tobytes()
                            for i in np.asarray(samples).T.flat)
    if len(examples) != 78500:
        raise ValueError("Unexpected demo data")
    target = ROOT / "digits.fmx"
    preview = ROOT / "digit_examples.bin"
    if target.exists() or preview.exists():
        raise FileExistsError("Export in a folder without digits.fmx and digit_examples.bin")
    fm.save_model(target, payload)
    with preview.open("xb") as output:
        output.write(examples)
    with fm.Model(target) as model:
        logits = np.frombuffer(model.scores(images.tobytes()), np.float32).reshape(-1, 10)
        print("native", model.native, "bytes", target.stat().st_size,
              "correct", int((logits.argmax(1) == labels).sum()), "of", len(labels))


if __name__ == "__main__":
    main()
