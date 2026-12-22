"""Online FRX worker selection. Only the ordered writer calls this controller."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


class AutoPool:
    """Adapt pool size and buffering to the work remaining after deduplication.

    Cheap groups tend to be limited by the ordered SHA-256 and file writer.
    A second consecutive observation is needed to change an established plan.
    Reserve one worker for the ordered digest. Limit unfinished compression
    jobs for light phases and let the executor cap the other phases.
    """
    def __init__(self, ceiling):
        self.ceiling = ceiling
        self.workers = min(8, ceiling)
        self._executor = None
        self._hashes = ThreadPoolExecutor(1, thread_name_prefix="FRX-sha")
        self._active = set()
        self._pending = None
        self._groups = 0
        self.peak = 0
        self.stats = dict(ceiling=ceiling, groups_by_workers={}, reasons={}, changes=0,
                          initial_workers=0, final_workers=0, transitions=[])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._hashes.shutdown(wait=True, cancel_futures=bool(exc[0]))
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=bool(exc[0]))
        self._active.clear()

    def hash_group(self, digest, group):
        return self._hashes.submit(digest.update, group)

    def submit(self, fn, *args):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(self.ceiling - 1, thread_name_prefix="FRX")
        # Bound the queue on the producer side. Completed tasks need not be
        # kept alive here, as their consumer holds the required result.
        if self.workers < self.ceiling:
            while len(self._active) >= self.workers - 1:
                wait(tuple(self._active), return_when=FIRST_COMPLETED)
        future = self._executor.submit(fn, *args)
        self._active.add(future)
        future.add_done_callback(self._active.discard)
        return future

    @staticmethod
    def classify(reason, keys, known):
        # Reuse page hashes already needed by the writer. A bounded, evenly
        # spaced probe includes repeats within the group and in earlier ones.
        if reason not in ("rows", "incompressible"):
            pages = len(keys) // 32
            count = min(32, pages)
            sample = {keys[j:j+32] for j in
                      (32 * ((2*i+1)*pages // (2*count)) for i in range(count))}
            if sum(key not in known for key in sample) * 2 <= count:
                reason = "duplicates"
        return reason

    def observe(self, reason, keys, known):
        reason = self.classify(reason, keys, known)
        light = reason in ("rows", "incompressible", "duplicates")
        target = min(self.ceiling, 8) if light else self.ceiling
        if target == self.workers:
            self._pending = None
        elif self._groups == 0 or target == self._pending:
            self.workers = target
            self._pending = None
            if self._groups:
                self.stats["changes"] += 1
                if len(self.stats["transitions"]) < 16:
                    self.stats["transitions"].append(dict(group=self._groups, workers=target))
        else:
            self._pending = target

        if self._groups == 0:
            self.stats["initial_workers"] = self.workers
        self._groups += 1
        self.peak = max(self.peak, self.workers)
        self.stats["final_workers"] = self.workers
        for field, key in (("groups_by_workers", str(self.workers)), ("reasons", reason)):
            counts = self.stats[field]
            counts[key] = counts.get(key, 0) + 1
        return self.queue_limits(light)

    def queue_limits(self, light):
        # The writer may hold four 1 MiB result buffers per queued group.
        # Keep cheap groups on a short queue, deeper for compute-heavy pages.
        ahead = min(4, 1 + self.workers // 6)
        pending = 3 if light else 2 + (self.workers + 2) // 3
        return ahead, pending
