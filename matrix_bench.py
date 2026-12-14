"""Compare packed and dense classifiers on the same 10,000 held-out images.

Requires NumPy and PyTorch. Only the GPU section uses CUDA. No network access.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

import foldmatrix as fm
from matrix_export import ROOT, TRIAL, encode


BATCHES = (1, 32, 256)
SEED = 314159


def duration(start):
    return (perf_counter_ns() - start) / 1000


def summary(values):
    return dict(median_us=median(values), p10_us=float(np.percentile(values, 10)),
                p90_us=float(np.percentile(values, 90)), samples_us=values)


def dense(params, device, dtype, binary):
    """Torch baseline. Keep weights resident in the chosen dtype throughout."""
    def tensor(name, dt=dtype):
        return torch.as_tensor(params[name], device=device, dtype=dt)

    layers = [tensor(f"w{i}") for i in range(4)]
    if binary:
        thresholds = [tensor(f"t{i}") for i in range(3)]
        scale = tensor("scale", torch.float32)
        bias = tensor("bias", torch.float32)
        pos = torch.ones((), dtype=dtype, device=device)
        neg = -pos

        def forward(images):
            x = torch.where(images >= 128, pos, neg)
            for w, t in zip(layers, thresholds):
                x = torch.where(F.linear(x, w) >= t, pos, neg)
            return F.linear(x, layers[-1]).float() * scale + bias

        weights = layers + thresholds + [scale, bias]
    else:
        biases = [tensor(f"b{i}") for i in range(4)]

        def forward(images):
            x = images.to(dtype) / 255
            for i in range(3):
                x = F.linear(x, layers[i], biases[i]).relu_()
            return F.linear(x, layers[3], biases[3]).float()

        weights = layers + biases
    forward.storage_bytes = sum(x.nbytes for x in weights)
    return forward


def compare(scores, labels, reference=None):
    if scores.shape != (len(labels), 10) or not np.isfinite(scores).all():
        raise ValueError("Invalid model output")
    pred = scores.argmax(1)
    result = dict(correct=int((pred == labels).sum()), total=len(labels),
                  top1_sha256=hashlib.sha256(pred.astype("u1").tobytes()).hexdigest())
    if reference is not None:
        result.update(identical_scores=bool(np.array_equal(scores, reference)),
                      max_abs_error=float(np.max(np.abs(scores - reference))),
                      changed_top1=int((pred != reference.argmax(1)).sum()))
        if result["changed_top1"] or not np.allclose(scores, reference, rtol=1e-6, atol=3e-6):
            raise ValueError(f"Packed and expanded BNN disagree: {result}")
    return result


def torch_scores(net, images, device):
    return torch.cat([net(part.to(device)).cpu() for part in images.split(256)]).numpy()


def cpu_run(images, labels, fp, bnn, path):
    torch.set_num_threads(1)
    ref = dense(bnn, "cpu", torch.float32, True)
    control = dense(fp, "cpu", torch.float32, False)
    expected = torch_scores(ref, images, "cpu")
    actual_fp = torch_scores(control, images, "cpu")
    packed = fm.Model(path)
    if not packed.native:
        raise RuntimeError("Build foldmatrix_cpu.dll for timed CPU comparisons")
    single_byte = encode(bnn, packed=False)

    threads = 1

    def byte_forward(buf):
        return fm._native_forward(single_byte, buf, packed=False, threads=threads)

    def packed_forward(buf):
        return packed.scores(buf)

    checks = dict(bnn_f32=compare(expected, labels), fp32=compare(actual_fp, labels))
    all_pixels = images.numpy().tobytes()
    for name, call in (("packed", packed_forward), ("one_byte", byte_forward)):
        scores = np.frombuffer(call(all_pixels), np.float32).reshape(-1, 10)
        checks[name] = compare(scores, labels, expected)
    sizes = dict(packed=path.stat().st_size, one_byte=len(single_byte),
                 bnn_f32=ref.storage_bytes, fp32=control.storage_bytes)
    trials, consecutive = {}, {}
    for threads in (1, 8):
        torch.set_num_threads(threads)
        packed.threads = threads
        if threads > 1:
            for name, call in (("packed", packed_forward), ("one_byte", byte_forward)):
                scores = np.frombuffer(call(all_pixels), np.float32).reshape(-1, 10)
                checks[name + "_parallel"] = compare(scores, labels, expected)
        for batch in BATCHES:
            functions = dict(packed=packed_forward, one_byte=byte_forward,
                             fp32=control, bnn_f32=ref)
            samples = {name: [] for name in functions}
            count = {1: 101, 32: 43, 256: 23}[batch]
            rng = random.Random(SEED + batch)
            for iteration in range(count + 8):
                start = (iteration * 317) % (len(images) - batch + 1)
                tensor = images[start:start+batch]
                buf = tensor.numpy().tobytes()
                names = list(functions)
                rng.shuffle(names)
                for name in names:
                    arg = buf if name in ("packed", "one_byte") else tensor
                    call = functions[name]
                    t = perf_counter_ns()
                    scores = call(arg)
                    us = duration(t)
                    if iteration >= 8:
                        samples[name].append(us)
                    elif name != "fp32":
                        actual = np.asarray(scores).reshape(batch, 10)
                        if not np.array_equal(actual, expected[start:start+batch]):
                            raise ValueError(f"Warm-up mismatch: {name}/{batch}/{threads}")
            trials[f"{threads}t_b{batch}"] = {k: summary(v) for k,v in samples.items()}
            print("CPU", threads, batch, {k: round(median(v),2) for k,v in samples.items()}, flush=True)
            if batch == 1:
                # Avoid repeatedly evicting a tiny model by switching networks.
                # Each block holds 32 different requests to a single already hot model.
                blocks = {name: [] for name in functions}
                for iteration in range(21):
                    names = list(functions)
                    rng.shuffle(names)
                    start = iteration * 64
                    tensors = list(images[start:start+36].split(1))
                    buffers = [t.numpy().tobytes() for t in tensors]
                    for name in names:
                        call = functions[name]
                        source = buffers if name in ("packed", "one_byte") else tensors
                        for arg in source[:4]:
                            call(arg)
                        items = source[4:]
                        t = perf_counter_ns()
                        for arg in items:
                            call(arg)
                        blocks[name].append(duration(t)/len(items))
                consecutive[f"{threads}t"] = {k:summary(v) for k,v in blocks.items()}
    packed.close()
    return dict(checks=checks, storage_bytes=sizes, latency=trials, consecutive=consecutive), expected


def capture(net, x):
    for _ in range(8):
        net(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = net(x)
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def gpu_run(images, labels, fp, bnn, path, expected):
    from matrix_gpu import PackedGPU
    torch.cuda.init()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        packed = PackedGPU.from_file(path)
        torch.cuda.synchronize()
        load_ms = duration(start) / 1000
        nets = {"packed": packed,
                "bnn_f32": dense(bnn, "cuda", torch.float32, True),
                "bnn_f16": dense(bnn, "cuda", torch.float16, True),
                "fp32": dense(fp, "cuda", torch.float32, False),
                "fp16": dense(fp, "cuda", torch.float16, False)}
        checks = {}
        for name, net in nets.items():
            scores = torch_scores(net, images, "cuda")
            checks[name] = compare(scores, labels, expected if name in ("packed","bnn_f32","bnn_f16") else None)
        sizes = {name: net.storage_bytes for name, net in nets.items()}
        pinned = images.pin_memory()
        trials = {}
        for batch in (*BATCHES, 10000):
            x = pinned[:batch].to("cuda")
            out = torch.empty((batch, 10), dtype=torch.float32, pin_memory=True)
            graphs = {name: capture(net, x) for name, net in nets.items()}
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            repeats = 128 if batch < 256 else 48 if batch == 256 else 5
            devices = {name: [] for name in nets}
            walls = {name: [] for name in nets}
            rng = random.Random(SEED + batch)
            rounds = 51 if batch < 10000 else 21
            for iteration in range(3 + rounds):
                names = list(nets)
                rng.shuffle(names)
                begin = (iteration * 317) % (len(images) - batch + 1)
                host = pinned[begin:begin+batch]
                for name in names:
                    graph, scores = graphs[name]
                    # One synchronous request, including host-device copies.
                    t = perf_counter_ns()
                    x.copy_(host, non_blocking=True)
                    graph.replay()
                    out.copy_(scores, non_blocking=True)
                    stream.synchronize()
                    wall = duration(t)
                    if iteration >= 3:
                        walls[name].append(wall)
                    if name in ("packed", "bnn_f32", "bnn_f16") and not np.array_equal(
                            out.numpy(), expected[begin:begin+batch]):
                        raise ValueError(f"CUDA graph output mismatch for {name} b{batch}")
                    # Steady-state throughput. Each replay still binarizes uint8 input.
                    start_event.record(stream)
                    for _ in range(repeats):
                        graph.replay()
                    end_event.record(stream)
                    end_event.synchronize()
                    if iteration >= 3:
                        devices[name].append(start_event.elapsed_time(end_event)*1000 / repeats)
            trials[f"b{batch}"] = dict(device={k:summary(v) for k,v in devices.items()},
                                        round_trip={k:summary(v) for k,v in walls.items()},
                                        replays_per_event=repeats)
            for key in ("device","round_trip"):
                print("GPU",batch,key,{k:round(v["median_us"],2)
                      for k,v in trials[f"b{batch}"][key].items()}, flush=True)
            del graphs
            gc.collect()
        return dict(name=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                    compressed_load_and_compile_ms=load_ms, storage_bytes=sizes,
                    checks=checks, latency=trials)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpu-only", action="store_true")
    cli.add_argument("--out", type=Path, default=TRIAL / "results.json")
    args = cli.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    path = ROOT / "digits.fmx"
    with np.load(TRIAL / "test.npz", allow_pickle=False) as test:
        images = torch.from_numpy(test["images"])
        labels = test["labels"]
    if images.shape != (10000,784) or images.dtype != torch.uint8 or labels.shape != (10000,):
        raise ValueError("Incomplete holdout")
    with (np.load(TRIAL / "bnn.npz", allow_pickle=False) as binary,
          np.load(TRIAL / "fp.npz", allow_pickle=False) as real):
        bnn, fp = dict(binary), dict(real)
    if fm.read_model(path) != encode(bnn, packed=True):
        raise ValueError("FMX weights differ from the training export")
    training = json.loads((TRIAL / "training.json").read_text())
    cpu, expected = cpu_run(images, labels, fp, bnn, path)
    if (cpu["checks"]["fp32"]["correct"] != training["fp"]["correct"] or
            cpu["checks"]["packed"]["correct"] != training["bnn"]["correct"]):
        raise ValueError("Accuracy changed since training")
    result = dict(os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                  cuda=torch.version.cuda, numpy=np.__version__, training=training,
                  fmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  methodology=[
                      "Output is 10 float32 logits per example from uint8 pixels, including input conversion, three hidden layers and head.",
                      "CPU timings in microseconds per batch, randomized order, 8 warm-ups. Packed and one_byte use up to 8 native workers for batch > 1 in the 8-thread run.",
                      "CPU consecutive uses the median of 21 blocks. Each block has 4 warmups then 32 different single images, with no switch of model in the middle.",
                      "GPU uses CUDA graphs for every method. Device time is per replay averaged within each pair of CUDA events. Round trip includes pinned input, one replay, 10 scores back per image and synchronization.",
                      "GPU method order randomized each round. Three warm-ups then 51 timed rounds (21 at batch 10000). Setup, compilation and graph capture excluded. No TF32.",
                      "Storage counts parameter bytes only. CPU packed includes FMX header. GPU packed includes tile padding. OS, framework and scratch memory are excluded.",
                      "FP32 and FP16 are a separately trained ReLU network. bnn_f32, bnn_f16, one_byte and packed all implement the same sign network."
                  ], cpu=cpu)
    if not args.cpu_only:
        result["gpu"] = gpu_run(images, labels, fp, bnn, path, expected)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Saved",args.out.name)


if __name__ == "__main__":
    main()
