"""Bootstrap confidence intervals for eval metrics.

The eval set is small (tens of questions), so a single number such as recall@4 = 0.897
hides a lot of uncertainty: one question flipping moves it by 3-4 points. A percentile
bootstrap over questions shows how wide that uncertainty is, without any dependencies.
"""

from __future__ import annotations

import random
from collections.abc import Sequence


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``.

    Deterministic for a given ``seed`` so reports are reproducible. Returns ``(0.0, 0.0)``
    for an empty sample and ``(v, v)`` when every value is the same.
    """
    if not values:
        return (0.0, 0.0)
    data = [float(v) for v in values]
    if min(data) == max(data):
        return (round(data[0], 3), round(data[0], 3))
    rng = random.Random(seed)
    n = len(data)
    means = sorted(sum(rng.choices(data, k=n)) / n for _ in range(n_resamples))
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (round(lo, 3), round(hi, 3))
