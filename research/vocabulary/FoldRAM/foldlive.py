"""Feedback control for bounded FRX builds. No persistent calibration data."""
import os
import sys
from time import perf_counter_ns, process_time_ns

from foldtune import AutoPool

MIB = 1 << 20
GROUP = 4 * MIB
TRACE_LIMIT = 128


def system_clock():
    """Return cumulative Windows idle and total ticks, or None if unavailable."""
    if sys.platform != "win32":
        return lambda: None
    import ctypes
    try:
        sample = ctypes.WinDLL("kernel32").GetSystemTimes
    except (OSError, AttributeError):
        return lambda: None
    tick = ctypes.c_ulonglong
    sample.argtypes = [ctypes.POINTER(tick)] * 3
    sample.restype = ctypes.c_int
    idle, kernel, user = tick(), tick(), tick()

    def read():
        if sample(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return idle.value, kernel.value + user.value
        return None
    return read


class Meter:
    def __init__(self):
        self.logical = os.cpu_count() or 1
        self.system = system_clock()
        self.reset()

    def reset(self):
        self.start = perf_counter_ns()
        self.cpu = process_time_ns()
        self.ticks = self.system()

    def sample(self, size):
        now, cpu, ticks = perf_counter_ns(), process_time_ns(), self.system()
        elapsed = max(1, now - self.start)
        used = max(0, cpu - self.cpu)
        load = None
        if ticks is not None and self.ticks is not None:
            idle, total = (a - b for a, b in zip(ticks, self.ticks))
            if total > 0 and 0 <= idle <= total:
                load = 100 * (1 - idle / total)
        self.start, self.cpu, self.ticks = now, cpu, ticks
        return dict(elapsed_ms=elapsed / 1e6, cpu_ms=used / 1e6,
                    cpu_pct=min(100., 100 * used / elapsed / self.logical),
                    system_pct=load, mib_s=(size / MIB) * 1e9 / elapsed)


class Search:
    """Try a nearby limit, compare useful throughput and CPU cost per MiB.

    A small speed difference is treated as noise. Retain a slower candidate
    only inside that margin and only if it materially reduces CPU work.
    """
    def __init__(self, ceiling):
        self.ceiling = ceiling
        self.logical = os.cpu_count() or 1
        self.floor = min(ceiling, 6)
        self.step = 2
        self.reset()

    def reset(self):
        self.trial = None
        self.rejected = None
        self.cooldown = self.busy = self.clear = 0
        self.resume = None
        self.direction = -1

    def decide(self, workers, speed, cpu, system):
        # External pressure is the combined system load minus this process.
        # Require two independent windows to resist clock quantization.
        crowded = system is not None and system >= 90 and system - cpu >= 25
        self.busy = self.busy + 1 if crowded else 0
        self.clear = self.clear + 1 if system is not None and system < 72 else 0
        if self.busy >= 2:
            if self.resume is None:
                self.resume = self.trial[0] if self.trial else workers
            self.trial = None
            self.rejected = None
            self.busy = 0
            target = max(self.floor, workers - 2*self.step)
            return target, "pressure" if target != workers else "hold"
        if self.resume is not None:
            if self.clear < 2:
                return workers, "hold"
            # The input class hasn't changed. Restore the last non-trial
            # setting instead of slowly climbing back from a temporary cap.
            target, self.resume = self.resume, None
            self.cooldown = 2
            self.clear = 0
            return target, "recover"
        if crowded or speed <= 0 or cpu <= 0:
            return workers, "hold"

        cost = cpu / speed  # proportional to process CPU time per input MiB
        if self.trial is not None:
            previous, baseline, previous_cost = self.trial
            self.trial = None
            faster = speed >= 1.04 * baseline and cost <= 1.08 * previous_cost
            cheaper = cost <= .93 * previous_cost and speed >= .97 * baseline
            if faster or cheaper:
                self.rejected = None
                self.cooldown = 1
                return workers, "accept"
            self.rejected = workers, baseline, previous_cost * baseline
            self.direction *= -1
            self.cooldown = 4
            return previous, "restore"
        if self.cooldown:
            self.cooldown -= 1
            return workers, "hold"
        if workers == self.floor:
            self.direction = 1
        elif workers == self.ceiling:
            self.direction = -1
        # Extra workers are unlikely to help if the coordinator or disk
        # limits progress and most of the current slots are already idle.
        if self.direction > 0 and cpu * self.logical / 100 < .60 * workers:
            if workers == self.floor:
                return workers, "hold"
            self.direction = -1
        candidate = max(self.floor, min(self.ceiling, workers + self.direction * self.step))
        if candidate == workers:
            return workers, "hold"
        # Don't keep paying for the same bad trial on an unchanged stream.
        if self.rejected is not None:
            rejected, old_speed, old_cpu = self.rejected
            if (candidate == rejected and abs(cpu - old_cpu) < 10
                    and abs(speed - old_speed) < .15 * old_speed):
                return workers, "hold"
        self.trial = workers, speed, cost
        return candidate, "probe_down" if candidate < workers else "probe_up"


class LivePool(AutoPool):
    """Use actual ordered output progress, including wait and write time.

    An epoch change need not stall the writer. Results queued under the
    previous limit drain normally and are excluded from the next comparison.
    """
    def __init__(self, ceiling, size, meter=None):
        super().__init__(ceiling)
        self.size = size
        self.search = Search(ceiling)
        self.meter = meter or Meter()
        self.kind = None
        self.issued = self.finished = self.window_start = self.drain_until = 0
        self.warming = True
        self.stats.update(mode="live", trace=[], trace_dropped=0, probes=0,
                          accepted=0, restored=0, pressure_events=0)

    def _record(self, action, target):
        count = self.finished - self.window_start
        if count:
            metrics = self.meter.sample(count)
            self._append(metrics, action, target)
        self.window_start = self.finished

    def _append(self, metrics, action, target):
        row = dict(end_mib=self.finished / MIB, workers=self.workers,
                   next_workers=target, kind=self.kind, action=action,
                   **{k: None if v is None else round(v, 4) for k,v in metrics.items()})
        trace = self.stats["trace"]
        if len(trace) < TRACE_LIMIT:
            trace.append(row)
        else:
            trace[-1] = row
            self.stats["trace_dropped"] += 1

    def _change(self, target, action):
        if target != self.workers:
            self.stats["changes"] += 1
            if len(self.stats["transitions"]) < 32:
                self.stats["transitions"].append(dict(group=self._groups, workers=target, action=action))
            self.workers = target
            self.drain_until = self.issued
        self.stats["final_workers"] = self.workers

    def observe(self, reason, keys, known):
        reason = self.classify(reason, keys, known)
        light = reason in ("rows", "incompressible", "duplicates")
        kind = "light" if light else "heavy"
        initial = min(self.ceiling, 8) if light else self.ceiling
        if self.kind is None:
            self.kind = kind
            self.workers = initial
            self.stats["initial_workers"] = initial
        elif self.kind == kind:
            self._pending = None
        elif self._pending == kind:
            self._record("phase", initial)
            self.kind = kind
            self._pending = None
            self.search.reset()
            self.warming = True
            self._change(initial, "phase")
            self.drain_until = self.issued
        else:
            self._pending = kind

        self._groups += 1
        self.issued = min(self.size, self._groups * GROUP)
        self.peak = max(self.peak, self.workers)
        self.stats["final_workers"] = self.workers
        for field, key in (("groups_by_workers", str(self.workers)), ("reasons", reason)):
            counts = self.stats[field]
            counts[key] = counts.get(key, 0) + 1
        # Match AutoPool's buffering at each limit. A shallow prepare queue
        # can starve CPU-heavy encoders, biasing comparisons between limits.
        return self.queue_limits(light)

    def completed(self):
        """Called once after all records and references for a group are written."""
        self.finished = min(self.size, self.finished + GROUP)
        if self.finished <= self.drain_until:
            if self.finished == self.drain_until:
                self._record("settle", self.workers)
            return
        count = self.finished - self.window_start
        if self.finished == self.size:
            self._record("tail", self.workers)
            return
        if self.warming:
            if count >= 16 * MIB:
                self._record("warmup", self.workers)
                self.warming = False
            return
        if count < 40 * MIB or perf_counter_ns() - self.meter.start < 62_500_000:
            return
        metrics = self.meter.sample(count)
        target, action = self.workers, "hold"
        # Do not initiate a trial that cannot be measured on the remaining
        # input, or compare different data classes across a phase boundary.
        remaining = self.size - self.issued
        # Leave space for both evaluation and useful work after the trial.
        required = max(128 * MIB, 2 * count)
        if not self._pending and remaining and (self.search.trial or self.search.resume
                                               or remaining >= required):
            target, action = self.search.decide(self.workers, metrics["mib_s"],
                                                metrics["cpu_pct"], metrics["system_pct"])
        counter = {"probe_up": "probes", "probe_down": "probes", "accept": "accepted",
                   "restore": "restored", "pressure": "pressure_events"}.get(action)
        if counter:
            self.stats[counter] += 1
        self._append(metrics, action, target)
        self.window_start = self.finished
        self._change(target, action)
