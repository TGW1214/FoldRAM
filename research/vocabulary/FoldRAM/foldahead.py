"""Bounded, per-image read-ahead for mapped FRX pages.

The caller reports demand misses, never future requests. Predict a signed
stride only after repeated observations. The foreground reader remains the
sole owner of the regular caches and does all fallback/error handling.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

try:
    from _foldahead import batch
except ImportError:
    batch = None

PAGE = 4096
DEPTH = 4


def create(mapping, pages, budget, low_memory):
    if low_memory:
        return None, "low_memory"
    if batch is None:
        return None, "native"
    if pages < 32:
        return None, "small"
    # Keep the entire predicted window inside the user's payload allowance.
    block = min(64, budget // (16 * DEPTH * PAGE))
    if block < 4:
        return None, "cache"
    return ReadAhead(mapping, pages, block), ""


class ReadAhead:
    """Only full, validated pages actually requested can enter the main cache."""
    def __init__(self, mapping, pages, block):
        self.mapping = mapping
        self.pages = pages
        self.block = block
        self.reserved = DEPTH * block * PAGE
        self.pool = None
        self.jobs = deque()
        self.last = self.expected = -1
        self.stride = self.run = self.cursor = 0
        self.current = ()
        self.hits = self.submitted = self.runs = self.breaks = self.fallbacks = 0
        self.threshold = 8
        self.next = -1

    def _discard(self):
        self.current = ()
        self.cursor = 0
        # Don't reuse an in-flight slot until it has relinquished its buffer.
        while self.jobs:
            task = self.jobs.popleft()
            if not task.cancel():
                task.result()

    def _refill(self):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=min(3, os.process_cpu_count() or 1),
                                           thread_name_prefix="FRX-ahead")
        # Probe with a short window, then overlap several larger batches.
        if self.run < 64:
            depth, width = 2, min(16, self.block)
        else:
            depth, width = DEPTH, self.block
        while len(self.jobs) < depth and 0 <= self.next < self.pages:
            first, step = self.next, self.stride
            remaining = (self.pages-1-first)//step if step > 0 else first//-step
            count = min(width, 1 + remaining)
            self.jobs.append(self.pool.submit(batch, self.mapping, first, step, count))
            self.submitted += count
            self.next += step * count

    def lookup(self, page):
        # For a constant stride, the ordinal in the active block is sufficient.
        if page == self.expected:
            self.last = page
            self.expected += self.stride
            self.run += 1
            if self.cursor == len(self.current):
                self.current = ()
                self._refill()
                if not self.jobs:
                    self.expected = -1
                    return None
                self.current = self.jobs.popleft().result()
                self.cursor = 0
            result = self.current[self.cursor]
            self.cursor += 1
            if result is None:
                # Shared dictionaries and malformed records are handled on demand.
                self.fallbacks += 1
                self._discard()
                self.expected = -1
                self.run = 0
                self.threshold = 128
            else:
                self.hits += 1
            return result

        previous = self.last
        self.last = page
        if self.expected != -1:
            self._discard()
            self.breaks += 1
            # A short run followed by a jump needs more evidence next time.
            # Back off exponentially when jumping between short windows.
            # Recover after a long run, even if it began after many misses.
            self.threshold = min(256, self.threshold * 2) if self.run < 384 else 8
            self.expected = -1
        delta = page - previous
        if previous < 0 or delta == 0 or abs(delta) > 64:
            self.run = self.stride = 0
        elif delta != self.stride:
            self.stride, self.run = delta, 1
        else:
            self.run += 1
            if self.run >= self.threshold and 0 <= page + delta < self.pages:
                self.runs += 1
                self.expected = self.next = page + delta
                self._refill()
        return None

    def stats(self):
        return dict(enabled=True, reason="", hits=self.hits, submitted=self.submitted,
                    runs=self.runs, breaks=self.breaks, fallbacks=self.fallbacks,
                    reserved_bytes=self.reserved, stride=self.stride)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.jobs.clear()
        self.current = ()
        self.mapping = None
