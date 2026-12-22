"""Adaptive page cache for immutable FRX records, scoped to one open image.

The two live queues contain each physical page at most once. Reuse after
eviction moves the target split toward the queue that lost the page. Each
ghost queue retains only the most recent maxsize evicted integer pointers.
The total decoded-page count cannot exceed maxsize.
"""
from collections import OrderedDict, namedtuple
from operator import index
from sys import maxsize as _MAX_SIZE

try:
    from _foldcache import Cache as _Native
except ImportError:
    _Native = None

CacheInfo = namedtuple("CacheInfo", "hits misses maxsize currsize")


def adaptive(maxsize, loader):
    """Return a per-image cache that loads missing pages via loader(pointer)."""
    maxsize = index(maxsize)
    if maxsize < 0:
        raise ValueError("Negative page capacity")
    if not callable(loader):
        raise TypeError("A callable page loader is required")
    if _Native is not None:
        return _Native(maxsize, loader, CacheInfo)
    return _Portable(maxsize, loader)


def _capacity(size):
    if isinstance(size, bool):
        raise TypeError("Expected an integer page capacity")
    size = index(size)
    if size < 0:
        raise ValueError("Negative page capacity")
    if size > _MAX_SIZE:
        raise OverflowError("Page capacity is too large")
    return size


def resizable(maxsize, loader, policy):
    """Cache physical pages. The owning Image serializes access and resizing.

    Resize retains counters and admits an in-flight load at the new capacity.
    Only cache_clear() invalidates in-flight admissions. Older native binaries
    remain usable by adaptive() but cannot perform an in-place resize.
    """
    size = _capacity(maxsize)
    if policy not in ("lru", "adaptive"):
        raise ValueError("Unknown cache policy")
    if not callable(loader):
        raise TypeError("A callable page loader is required")
    if hasattr(_Native, "resize"):
        return _Native(size, loader, CacheInfo, policy == "lru")
    return (_LRU if policy == "lru" else _ResizableAdaptive)(size, loader)


class _LRU:
    def __init__(self, size, loader):
        self._max = size
        self._loader = loader
        self.cache_clear()

    def cache_clear(self):
        self._hits = self._misses = 0
        self._pages = OrderedDict()

    def cache_info(self):
        return CacheInfo(self._hits, self._misses, self._max, len(self._pages))

    def resize(self, capacity, /):
        self._max = _capacity(capacity)
        # Keep evicted objects alive until queue sizes and counters agree.
        retired = []
        while len(self._pages) > self._max:
            retired.append(self._pages.popitem(last=False))

    def __call__(self, key):
        if type(key) is not int:
            raise TypeError("FRX page pointers must be integers")
        pages = self._pages
        if key in pages:
            self._hits += 1
            pages.move_to_end(key)
            return pages[key]
        self._misses += 1
        value = self._loader(key)
        if self._max and pages is self._pages and key not in pages:
            pages[key] = value
            if len(pages) > self._max:
                pages.popitem(last=False)
        return value


class _Portable:
    """Reference implementation, also used when the optional extension is absent."""

    def __init__(self, maxsize, loader):
        self._max = maxsize
        self._loader = loader
        self.cache_clear()

    def cache_clear(self):
        # A payload finalizer may re-enter the cache during a clear.
        retired = getattr(self, "_recent", None), getattr(self, "_protected", None)
        self._recent = OrderedDict()
        self._protected = OrderedDict()
        self._recent_ghost = OrderedDict()
        self._protected_ghost = OrderedDict()
        self._target = self._max // 16
        self._pressure = self._stale = 0
        self._hits = self._misses = self._promotions = self._evictions = self._ghost_hits = 0
        del retired

    def cache_info(self):
        return CacheInfo(self._hits, self._misses, self._max,
                         len(self._recent) + len(self._protected))

    def metrics(self):
        return dict(recent_pages=len(self._recent), protected_pages=len(self._protected),
                    recent_target=self._target, ghost_keys=len(self._recent_ghost) + len(self._protected_ghost),
                    ghost_hits=self._ghost_hits, promotions=self._promotions,
                    evictions=self._evictions, stale_evictions=self._stale, native=False)

    def __call__(self, key):
        if type(key) is not int:
            raise TypeError("FRX page pointers must be integers")
        protected, recent = self._protected, self._recent
        if key in protected:
            self._hits += 1
            self._pressure = max(0, self._pressure - 1)
            value = protected[key][0]
            protected[key] = value, self._hits + self._misses
            protected.move_to_end(key)
            return value
        if key in recent:
            self._hits += 1
            self._promotions += 1
            # While full, sustained promotions (>1 in 5 requests) suggest
            # demand is moving to a new working set. A one-off scan adds none.
            if len(protected) + len(recent) >= self._max:
                self._pressure = min(self._max // 8, self._pressure + 4)
            value = recent.pop(key)[0]
            protected[key] = value, self._hits + self._misses
            return value

        self._misses += 1
        self._pressure = max(0, self._pressure - 1)
        value = self._loader(key)
        # Loading the first shared dictionary can replace this cache.
        if (not self._max or recent is not self._recent or
                key in protected or key in recent):
            return value
        rg, pg = self._recent_ghost, self._protected_ghost
        was_protected = key in pg
        reused = was_protected or key in rg
        if reused:
            self._ghost_hits += 1
            own, other = (pg, rg) if was_protected else (rg, pg)
            step = max(1, min(self._max // 8, len(other) // len(own)))
            del own[key]
            self._target = (max(0, self._target - step) if was_protected else
                            min(self._max, self._target + step))
        if len(recent) + len(protected) >= self._max:
            # After a shift, let a stale protected page age out before a
            # more recently seen candidate. Never do this on one promotion.
            prefer_recent = (len(recent) > self._target or
                             (was_protected and len(recent) == self._target))
            if (prefer_recent and recent and protected and
                    self._pressure > min(32, self._max // 32) and
                    protected[next(iter(protected))][1] < recent[next(iter(recent))][1]):
                prefer_recent = False
                self._stale += 1
            if not protected or (recent and prefer_recent):
                victim, ghosts = recent, rg
            else:
                victim, ghosts = protected, pg
            evicted, _ = victim.popitem(last=False)
            ghosts[evicted] = None
            if len(ghosts) > self._max:
                ghosts.popitem(last=False)
            self._evictions += 1
        (protected if reused else recent)[key] = value, self._hits + self._misses
        return value


class _ResizableAdaptive(_Portable):
    def resize(self, capacity, /):
        self._max = _capacity(capacity)
        self._target = min(self._target, self._max)
        self._pressure = min(self._pressure, self._max // 8)
        # A resize is not a demand miss. Keep proven reuse before probationary
        # pages and favor recency within each class. Keep bounded history.
        remaining = len(self._recent) + len(self._protected) - self._max
        retired = []
        for live, ghosts in ((self._recent, self._recent_ghost),
                             (self._protected, self._protected_ghost)):
            while remaining > 0 and live:
                key, payload = live.popitem(last=False)
                retired.append(payload)
                if self._max:
                    ghosts[key] = None
                self._evictions += 1
                remaining -= 1
            while len(ghosts) > self._max:
                ghosts.popitem(last=False)
