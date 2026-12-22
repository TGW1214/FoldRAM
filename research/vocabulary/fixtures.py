"""Synthetic 384-page inputs for independent, one-step dictionary decisions.

Only the two 'seed' inputs may update the initial history. Clone that history
for every 'eval' input. Keep 'replay' separate from the unseen aggregate.
Several conditions are paired variants of one random draw, not independent
samples. No files or random state are shared between invocations.
"""
from random import Random

PAGE = 4096
PAGES = 384
REPLACEMENTS = (0, 1, 4, 16, 64, 256)


def _stream(seed, label):
    return Random(f"foldram-vocab-02/{seed}/{label}")


def _pages(book, seed, label, n=PAGES):
    # Resetting a named stream fixes the word indices and 8-byte suffixes
    # across vocabulary variants. All 32 records fit exactly in one page.
    rng = _stream(seed, label)
    return tuple(b"".join(rng.choice(book) + rng.randbytes(8) for _ in range(32))
                 for _ in range(n))


def cases(seed):
    """Yield (name, immutable bytes, split) without inspecting codec outcomes."""
    rng = _stream(seed, "books")
    words = tuple(bytes(rng.choices(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=120))
                  for _ in range(512))
    if len(set(words)) != 512:
        raise ValueError("Synthetic word collision")
    old, fresh = words[:256], words[256:]

    yield "seed_0", b"".join(_pages(old, seed, "first")), "seed"
    last = _pages(old, seed, "last")
    previous = b"".join(last)
    yield "seed_1", previous, "seed"
    yield "replay", previous, "replay"

    stable = _pages(old, seed, "next")
    changed = _pages(fresh, seed, "next")
    for count in REPLACEMENTS:
        if count == 0:
            sample = stable
        elif count == 256:
            sample = changed
        else:
            sample = _pages(fresh[:count] + old[count:], seed, "next")
        yield f"replace_{count}", b"".join(sample), "eval"

    # Both use the same new draw as replace_0. Alter the vocabulary of only
    # 16 pages, either in a contiguous suffix or one random page per stratum.
    yield "tail_16", b"".join(stable[:-16] + changed[-16:]), "eval"
    rng = _stream(seed, "scattered")
    width = PAGES // 16
    positions = {j*width + rng.randrange(width) for j in range(16)}
    yield "scattered_16", b"".join(changed[i] if i in positions else page
                                   for i, page in enumerate(stable)), "eval"

    # Unlike the previous cases, copy unmodified pages from seed_1. The
    # two-page change is a subset of the 32-page change, with identical edits.
    positions = _stream(seed, "edits").sample(range(PAGES), 32)
    edits = _pages(old, seed, "edit-content", 32)
    for count in (2, 32):
        patch = dict(zip(positions[:count], edits[:count]))
        yield f"snapshot_{count}", b"".join(patch.get(i, page)
                                            for i, page in enumerate(last)), "eval"
