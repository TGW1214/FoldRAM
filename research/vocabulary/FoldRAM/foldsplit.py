"""Bounded feedback for the FRX page/dictionary split, driven by cache misses.

One observation is one successful demand load of a physical page. The reader
serializes loads. This class never owns page data, a dictionary or a reader.
"""


class SplitPlanner:
    def __init__(self, pages, pages_per_dict, groups, file_pages):
        self.pages = pages
        self.cost = pages_per_dict
        self.max_dicts = min(groups, pages // pages_per_dict)
        self.all_fit = pages >= file_pages + groups * pages_per_dict
        self.initial = min(self.max_dicts, max(1, pages // (4 * pages_per_dict)))
        self.period = min(4096, max(32, pages * 2))
        self.started = self.loading = False
        self.single_read = False
        self.previous_bypass = -2
        self.reference = None
        self.windows = self.changes = self.samples = 0
        self.reason = "no_dictionary"
        self.last_pages = self.last_dicts = 0
        self.keys = set()
        self.refs = set()
        self.candidate = None
        self.n = 0

    def reset(self, reason):
        self.samples += self.n
        self.previous_bypass = -2
        self.started = True
        self.changes += 1
        self.reason = reason
        self.candidate = None
        self.keys.clear()
        self.refs.clear()
        self.n = 0

    def observe(self, pointer, slots):
        """Return a new dictionary count only after evidence for a different split."""
        self.keys.add(pointer)
        if self.reference is not None:
            self.refs.add(self.reference)
        self.n += 1
        # Once all slots are pages, a distinct miss beyond their total
        # capacity is a reason to stop paying for a dictionary on every miss.
        if self.n < self.period and (slots or len(self.keys) <= self.pages or not self.refs):
            return None
        n, keys, refs = self.n, len(self.keys), len(self.refs)
        self.last_pages, self.last_dicts = keys, refs
        self.windows += 1
        self.samples += n
        # A small hot region mixed with random cold reads can briefly look
        # like a page-only working set. For multiple dictionaries require that
        # the union of two such windows fits before surrendering the last one.
        confirm = refs > 1 and self.pages - self.cost < keys <= self.pages and 2 * keys <= n
        fits = True
        if confirm:
            fits = self.candidate is not None and len(self.candidate | self.keys) <= self.pages
            self.candidate = self.keys
            self.keys = set()
        else:
            self.candidate = None
            self.keys.clear()
        self.refs.clear()
        self.n = 0

        # Misses are a censored stream. A small, recurring set that could fit
        # in the page cache is evidence of thrashing. Leave it room, retaining
        # as many observed dictionaries as still fit. On a wide scan or when
        # the overlap is ambiguous, favor dictionary reuse.
        target = min(refs, self.max_dicts)
        if fits and 2 * keys <= n and keys <= self.pages:
            target = min(target, (self.pages - keys) // self.cost)
        elif not refs:
            # A one-off scan of unrelated pages is weak evidence for clearing
            # the entire cache. Released slots are useful on recurring misses.
            return None
        if target != slots:
            return target
        return None

    def describe(self):
        return dict(changes=self.changes, reason=self.reason, windows=self.windows,
                    window_misses=self.period, sampled_misses=self.samples + self.n,
                    last_unique_pages=self.last_pages, last_unique_dictionaries=self.last_dicts,
                    tracked_pages=len(self.keys), tracked_dictionaries=len(self.refs),
                    pending_pages=len(self.candidate) if self.candidate is not None else 0)
