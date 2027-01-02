"""Prometheus text exposition (format 0.0.4) without the client library.

Only what ``/metrics?format=prometheus`` needs: a thread-safe latency histogram and a
renderer for counters and gauges.
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Iterable

# Seconds. The offline pipeline answers in a few ms, a Claude call takes seconds.
DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class Histogram:
    def __init__(self, buckets: Iterable[float] = DEFAULT_BUCKETS) -> None:
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[str, list[int]] = {}
        self._sums: dict[str, float] = {}
        self._lock = threading.Lock()

    def observe(self, value: float, label: str) -> None:
        with self._lock:
            counts = self._counts.setdefault(label, [0] * (len(self.buckets) + 1))
            counts[bisect.bisect_left(self.buckets, value)] += 1
            self._sums[label] = self._sums.get(label, 0.0) + value

    def render(self, name: str, help_text: str, label_name: str) -> list[str]:
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        with self._lock:
            for label in sorted(self._counts):
                counts, cumulative = self._counts[label], 0
                tag = f'{label_name}="{escape(label)}"'
                for bound, count in zip(self.buckets, counts[:-1], strict=True):
                    cumulative += count
                    lines.append(f'{name}_bucket{{{tag},le="{bound}"}} {cumulative}')
                cumulative += counts[-1]
                lines.append(f'{name}_bucket{{{tag},le="+Inf"}} {cumulative}')
                lines.append(f"{name}_sum{{{tag}}} {self._sums[label]:.6f}")
                lines.append(f"{name}_count{{{tag}}} {cumulative}")
        return lines


def escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def metric(name: str, kind: str, help_text: str, value: float) -> list[str]:
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value:g}"]
