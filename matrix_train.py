"""Train two local MNIST classifiers, then export their inference-only parameters.

Run with Python, NumPy and CUDA PyTorch. No downloaded model or executable code.
The two networks see exactly the same training order and random translations.
The test set is evaluated after training and never selects a checkpoint.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import time
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent / "trial" / "matrix"
# https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/mnist.txt
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DIGESTS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
SHAPE = (784, 1024, 1024, 1024, 10)
SEED = 314159
BATCH = 512


def read_idx(folder, split, images):
    name = split + ("-images-idx3-ubyte.gz" if images else "-labels-idx1-ubyte.gz")
    target = folder / name
    if target.is_file():
        data = target.read_bytes()
    else:
        with urlopen(BASE + name, timeout=60) as resp:
            data = resp.read(12_000_000)
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected digest for {name}")
    if not target.exists():
        target.write_bytes(data)
    raw = gzip.decompress(data)
    count = 60000 if split == "train" else 10000
    shape = (count, 784) if images else (count,)
    header = struct.pack(">IIII", 2051, count, 28, 28) if images else struct.pack(">II", 2049, count)
    if not raw.startswith(header):
        raise ValueError(f"Invalid IDX header in {name}")
    return np.frombuffer(raw, np.uint8, offset=len(header)).reshape(shape).copy()


def load(folder):
    folder.mkdir(parents=True, exist_ok=True)
    train_x, train_y = (read_idx(folder, "train", images) for images in (True, False))
    test_x, test_y = (read_idx(folder, "t10k", images) for images in (True, False))
    np.savez(folder / "test.npz", images=test_x, labels=test_y)
    return train_x, train_y, test_x, test_y


def binary(x):
    # Hard sign in the forward pass. Pass gradients through the unsaturated
    # portion of hardtanh during training.
    signs = (x >= 0).float().mul_(2).sub_(1)
    if not torch.is_grad_enabled():
        return signs
    surrogate = x.clamp(-1, 1)
    return signs + (surrogate - surrogate.detach())


class Classifier(nn.Module):
    def __init__(self, is_binary):
        super().__init__()
        self.is_binary = is_binary
        self.layers = nn.ModuleList([nn.Linear(n, m, bias=False)
                                     for n, m in zip(SHAPE, SHAPE[1:])])
        self.norms = nn.ModuleList([nn.BatchNorm1d(n) for n in SHAPE[1:]])
        nn.init.constant_(self.norms[-1].weight, 2.5)

    def forward(self, x):
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = norm(F.linear(x, binary(layer.weight) if self.is_binary else layer.weight))
            if i < len(self.layers) - 1:
                x = binary(x) if self.is_binary else F.relu(x)
        return x


def training_inputs(images, is_binary):
    return (images >= 128).float() * 2 - 1 if is_binary else images.float() / 255


def train(images, labels, is_binary, epochs):
    torch.manual_seed(SEED)
    device = images.device
    net = Classifier(is_binary).to(device)
    prefix = "BNN" if is_binary else "FP32"
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=device.type == "cuda",
                            weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    padded = F.pad(images.view(-1, 28, 28), (2, 2, 2, 2)).flatten(1)
    coords = torch.arange(28, device=device)
    patch = (coords[:, None] * 32 + coords[None, :]).reshape(1, -1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(epochs):
        order = torch.randperm(len(images), device=device)
        correct = torch.zeros((), device=device)
        if epoch < epochs * 4 // 5:
            shift = torch.randint(5, (2, len(images)), device=device)
            start_pix = torch.where(torch.rand(len(images), device=device) < 0.5,
                                    shift[0] * 32 + shift[1], 66)
            features = padded.gather(1, patch + start_pix[:, None])
        else:
            features = images
        features = training_inputs(features, is_binary)
        for index in order.split(BATCH):
            x = features[index]
            y = labels[index]
            opt.zero_grad(set_to_none=True)
            scores = net(x)
            correct += (scores.detach().argmax(1) == y).sum()
            F.cross_entropy(scores, y).backward()
            opt.step()
        sched.step()
        if epoch == 0 or (epoch+1) % 5 == 0 or epoch == epochs - 1:
            print(f"{prefix} epoch {epoch+1:2}/{epochs}: train {correct.item()/len(images):.2%}"
                  f"  elapsed {time.perf_counter()-start:.1f}s", flush=True)
    net.eval()
    return net, time.perf_counter() - start


@torch.no_grad()
def calibrate(net, images):
    """Recompute population statistics once on unshifted training data."""
    x = training_inputs(images, net.is_binary)
    for layer, norm in zip(net.layers, net.norms):
        weight = binary(layer.weight) if net.is_binary else layer.weight
        x = F.linear(x, weight)
        variance, mean = torch.var_mean(x, dim=0, correction=0)
        norm.running_mean.copy_(mean)
        norm.running_var.copy_(variance)
        x = norm(x)
        x = binary(x) if net.is_binary else F.relu(x)


@torch.no_grad()
def export(net, images, labels, target):
    """Fold batch norm into thresholds or affine parameters and check the export."""
    x = training_inputs(images, net.is_binary)
    original = net(x)
    params = {}
    for i, (layer, norm) in enumerate(zip(net.layers, net.norms)):
        w = layer.weight
        scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        shift = norm.bias - scale * norm.running_mean
        if not net.is_binary:
            params[f"w{i}"] = w * scale[:, None]
            params[f"b{i}"] = shift
            x = F.linear(x, params[f"w{i}"], shift)
            if i < 3:
                x = x.relu()
            continue
        weight = binary(w)
        if i == 3:
            params["w3"] = weight.to(torch.int8)
            params["scale"], params["bias"] = scale, shift
            x = F.linear(x, weight) * scale + shift
            continue
        # Evaluate each possible discrete signed dot product. This avoids
        # threshold rounding errors even when a normalized value is near zero.
        n = w.shape[1]
        flip = torch.where(scale < 0, -1, 1)
        scores = torch.arange(-n, n+1, 2, device=w.device)[:, None]
        positive = norm((scores * flip).float()) >= 0
        threshold = torch.where(positive, scores, n+2).amin(0)
        if not torch.equal(positive, scores >= threshold):
            raise RuntimeError("Threshold failed to represent batch normalization")
        weight = weight * flip[:, None]
        params[f"w{i}"] = weight.to(torch.int8)
        params[f"t{i}"] = threshold.to(torch.int32)
        x = (F.linear(x, weight) >= threshold).float() * 2 - 1
    predictions = x.argmax(1)
    if not torch.equal(predictions, original.argmax(1)):
        raise RuntimeError("Export changed held-out predictions")
    if not torch.isfinite(x).all():
        raise RuntimeError("Nonfinite logits")
    np.savez(target, **{k: v.cpu().numpy() for k, v in params.items()})
    correct = int((predictions == labels).sum().item())
    return dict(correct=correct, accuracy=correct / len(labels),
                predictions_equal_before_and_after_folding=True,
                max_abs_logit_error_folding=float((x - original).abs().max().item()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Provide at least one epoch")
    torch.set_num_threads(4)
    train_x, train_y, test_x, test_y = [
        torch.as_tensor(x, device=args.device) for x in load(args.out)]
    train_y, test_y = train_y.long(), test_y.long()
    device = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    info = dict(dataset="MNIST", url=BASE, sha256=DIGESTS, train=len(train_y),
                test=len(test_y), shape=SHAPE, seed=SEED, batch=BATCH, epochs=args.epochs,
                torch=torch.__version__, numpy=np.__version__, device=device,
                methodology=[
                    "Final epoch only. The test set was not used for training or calibration.",
                    "Same shuffles and 50% random translations up to two pixels on both axes "
                    "during the first four fifths of training. AdamW with cosine decay.",
                    "BNN uses pixels >= 128, signed weights and hidden activations. "
                    "Straight-through gradients use hardtanh. FP32 uses pixels / 255 and ReLU.",
                    "Batch norm statistics recomputed on the 60,000 unshifted training images. "
                    "Each hidden BNN unit uses an integer threshold after folding the BN sign.",
                ])
    for key in ("bnn", "fp"):
        net, seconds = train(train_x, train_y, key == "bnn", args.epochs)
        calibrate(net, train_x)
        report = export(net, test_x, test_y, args.out / f"{key}.npz")
        info[key] = dict(train_seconds=seconds, **report)
        print(key, info[key], flush=True)
    (args.out / "training.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
