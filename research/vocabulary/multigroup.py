"""Chronological duplicate-page stress test. Each file is ONE 4 MiB group.

python -I -B multigroup.py --root FoldRAM --old previous --out stream.json

Every policy starts empty, then carries only its own history through ten
files. One trajectory per policy: timings are diagnostic, not speed claims.
The previous reader runs separately after the encoder's state is discarded.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch


SEED = 961373
PAGE = 4096
OWNERS = 768
PAGES = 1024
POLICIES = ("learn_matched", "shortcut", "vocab", "vocab-exact")
SCRIPT = Path(__file__).resolve()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sequence():
    rng = Random(SEED)
    words = tuple(bytes(rng.choices(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=120))
                  for _ in range(512))
    check(len(set(words)) == 512, "vocabulary collision")
    original, fresh = words[:256], words[256:]

    def sample(book, stream, count):
        draws = Random(f"frx-snapshot-{SEED}-{stream}")
        return [b"".join(draws.choice(book) + draws.randbytes(8)
                         for _ in range(32)) for _ in range(count)]

    owners = sample(original, "warm", OWNERS)
    aliases = rng.sample(range(OWNERS), PAGES-OWNERS)

    def image():
        check(len(set(owners)) == OWNERS, "duplicate first owner")
        return b"".join(owners) + b"".join(owners[i] for i in aliases)

    yield "warmup", image()
    rng.shuffle(aliases)
    yield "duplicate_order", image()
    # Rotate through disjoint owners. All earlier edits remain in the file.
    positions = iter(rng.sample(range(OWNERS), 8))
    for step, count in enumerate((1, 1, 2, 4), 1):
        for page in sample(original, f"edit-{step}", count):
            owners[next(positions)] = page
        yield f"edit_{step}", image()
    # Fix record order and random suffixes across the final four phases.
    for n in (0, 4, 16, 128):
        owners = sample(fresh[:n]+original[n:], "next", OWNERS)
        yield ("redraw" if not n else f"replace_{n}"), image()


def inputs(folder):
    info = {}
    prior = None
    for name, data in sequence():
        check(len(data) == PAGE*PAGES, name)
        pages = [data[i:i+PAGE] for i in range(0, len(data), PAGE)]
        check(len(set(pages[:OWNERS])) == len(set(pages)) == OWNERS, name)
        changed = ([a != b for a, b in zip(prior, pages)] if prior else None)
        prior = pages
        info[name] = dict(sha=sha256(data).hexdigest(),
                          changed_owners=sum(changed[:OWNERS]) if changed else None,
                          changed_logical_pages=sum(changed) if changed else None)
        (folder/(name+".bin")).write_bytes(data)
    check(len(info) == len({v["sha"] for v in info.values()}) == 10, "overlap")
    check([v["changed_owners"] for v in info.values()][:6] == [None, 0, 1, 1, 2, 4],
          "owner edits")
    return info


def no_offer(group, ids, best, stats, context):
    stats["reuse_status"] = "experiment_no_offer"
    return None


def encode(fr, folder, info, policy, state):
    import foldreuse
    from test_adaptive_frx import wire

    matched = policy == "learn_matched"
    history = state/"model.json"
    rows = {}
    with (patch.object(foldreuse, "propose", no_offer) if matched else nullcontext()):
        for name, meta in info.items():
            src = folder/(name+".bin")
            dst = folder/(name+".frx")
            t0, c0 = perf_counter_ns(), process_time_ns()
            report = fr.build(src, dst, workers=1, adaptive="abcd-learn",
                              series="synthetic", history=history,
                              reuse="candidate" if matched else policy)
            elapsed, cpu = perf_counter_ns()-t0, process_time_ns()-c0
            d = report["adaptive"]
            g, = d["groups"]
            check(report["workers"] == 1 and report["source_sha256"] == meta["sha"], name)
            check(d["history"]["status"] in ("saved", "unchanged"), "history update")
            check(d["vault_update"] in ("saved", "unchanged"), "vault update")
            check(not any(t.get("status") == "training_failed" for t in g["train_trials"]),
                  "unexpected training failure")
            records, books, refs = wire(src.read_bytes(), dst)
            check(len(records) == OWNERS and len(refs) == PAGES, "deduplication")
            index = fr.REF.size*PAGES
            cost = fr.INDEX_START + index + sum(records.values()) + sum(books.values())
            size = dst.stat().st_size
            check(size == d["estimated_bytes"] == cost, "wire pricing")
            check(size <= fr.INDEX_START + g["abcd_bytes"], "ABCD bound")
            saved = {f.name: f.stat().st_size for f in sorted(state.iterdir()) if f.is_file()}
            rows[name] = dict(input_sha=meta["sha"], frx_sha=digest(dst), frx_B=size,
                              header_B=fr.INDEX_START, index_B=index,
                              dictionary_B=sum(books.values()), records_B=sum(records.values()),
                              padding_B=size-cost, abcd_B=fr.INDEX_START+g["abcd_bytes"],
                              plan=g["plan"], reuse_status=g.get("reuse_status"),
                              vocab=g.get("vocab"), gate=g.get("gate"),
                              train_status=g.get("train_status"), train_calls=d["train_calls"],
                              train_us=d["train_us"], reuse_us=d.get("reuse_us"),
                              learning=g.get("learning"), vault_update=d["vault_update"],
                              state_files_B=saved, state_B=sum(saved.values()),
                              wall_ns=elapsed, cpu_ns=cpu)
    return rows


def reader(old, folder, info):
    # No model or sidecars in this folder. Check *all* logical pages, including
    # the 256 references. Traverse in an order unrelated to physical placement.
    order = list(range(PAGES))
    Random(SEED + 1).shuffle(order)
    for name, meta in info.items():
        raw = (folder/(name+".bin")).read_bytes()
        with old.Image(folder/(name+".frx"), cache_bytes=0, low_memory=True) as image:
            for i in order:
                off = i*PAGE
                check(image.read_at(off, PAGE) == raw[off:off+PAGE], (name, i))
            for i in range(1, PAGES):
                off = i*PAGE-7
                check(image.read_at(off, 53) == raw[off:off+53], (name, off))
            check(image.verify() == meta["sha"] and image.read_at(0, len(raw)) == raw, name)
    return dict(reader_sha=digest(Path(old.__file__)), full_files=len(info),
                pages=len(info)*PAGES, boundaries=len(info)*(PAGES-1))


def child(args):
    sys.path.insert(0, str(args.root))
    import foldfast as fr
    check(Path(fr.__file__).resolve() == args.root/"foldfast.py", "wrong reader")
    info = json.load(sys.stdin)
    if args.task == "verify":
        result = reader(fr, args.folder, info)
    else:
        with TemporaryDirectory() as temp:
            rows = encode(fr, args.folder, info, args.task, Path(temp))
        result = dict(rows=rows, native=bool(fr.parallel_codec))
    print(json.dumps(result, allow_nan=False))


def invoke(root, folder, task, info):
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(SCRIPT),
           "--root", str(root), "--folder", str(folder), "--task", task]
    return json.loads(subprocess.check_output(cmd, input=json.dumps(info).encode("utf8")))


def totals(rows):
    def aggregate(points):
        return dict(files=len(points), frx_B=sum(v["frx_B"] for v in points),
                    delta_B=sum(v["delta_B"] for v in points),
                    identical=sum(v["identical"] for v in points),
                    train_calls=sum(v["train_calls"] for v in points),
                    peak_state_B=max(v["state_B"] for v in points),
                    final_state_B=points[-1]["state_B"])
    return dict(all=aggregate(list(rows.values())),
                after_warmup=aggregate([r for k, r in rows.items() if k != "warmup"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--task", choices=(*POLICIES, "verify"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.root = a.root.resolve()
    if a.task:
        return child(a)
    from compression import zstd
    check(a.old and a.out and not a.out.exists(), "supply --old and a fresh --out")
    a.old = a.old.resolve()
    check(a.old != a.root, "separate reader required")
    for d in (a.root, a.old):
        check((d/"foldfast.py").is_file(), "missing foldfast.py")
    def sources():
        return {f.name: digest(f) for f in sorted(a.root.iterdir())
                if f.suffix in (".py", ".pyd") and f.name.startswith(("fold", "_fold", "test_adaptive_frx"))}
    result = dict(seed=SEED, python=sys.version, zstd=zstd.zstd_version_info,
                  script_sha=digest(SCRIPT), sources=sources(), workers=1, trials=1,
                  page_B=PAGE, pages=PAGES, owners=OWNERS, groups_per_file=1,
                  policies={})
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        info = result["inputs"] = inputs(folder)
        baseline = None
        for policy in POLICIES:
            # Existing FRX files must never be overwritten. The child gets an
            # empty directory with only this policy's synthetic inputs.
            with TemporaryDirectory(dir=folder) as td:
                destination = Path(td)
                for name in info:
                    p = folder/(name+".bin")
                    (destination/p.name).write_bytes(p.read_bytes())
                record = invoke(a.root, destination, policy, info)
                record["verify"] = invoke(a.old, destination, "verify", info)
            rows = record["rows"]
            check(list(rows) == list(info), "phase order")
            if baseline is None:
                baseline = rows
            for name, row in rows.items():
                ref = baseline[name]
                check(row["input_sha"] == ref["input_sha"], name)
                row.update(delta_B=row["frx_B"]-ref["frx_B"],
                           identical=row["frx_sha"] == ref["frx_sha"])
            record["totals"] = totals(rows)
            result["policies"][policy] = record
    check(sources() == result["sources"], "source drift")
    with a.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
