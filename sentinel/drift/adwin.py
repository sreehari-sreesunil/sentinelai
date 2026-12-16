"""ADWIN (ADaptive WINdowing, Bifet & Gavalda 2007) for a stream of numbers in [0, 1].

Idea: keep a window of recent values. Try every split point "old part | new part". If the
two means differ by more than chance allows (a statistical bound eps), the stream changed:
drop the old part and report a change. With no change the window just grows (up to
max_window), so it adapts its own length.

We feed it the model's fraud_probability per prediction (prediction drift; no labels needed),
or 0/1 errors once labels arrive.

This is a small, readable version: the window is a plain array (not the paper's bucket
compression), capped at max_window, and checked every `clock` updates.
"""

from collections import deque

import numpy as np


class ADWIN:
    def __init__(self, delta: float = 0.002, max_window: int = 5000, min_side: int = 30,
                 clock: int = 32):
        """These four parameters control ADWIN."""
        self.delta = delta            # false-alarm budget: smaller = stricter
        self.max_window = max_window
        self.min_side = min_side      # never compare against fewer than this many values
        self.clock = clock            # check for a cut every `clock` updates (speed)
        self.window: deque[float] = deque(maxlen=max_window)
        self.n_seen = 0
        self.n_detections = 0

    @property
    def mean(self) -> float:
        """Calculates the average of all values currently in the window."""
        return float(np.mean(self.window)) if self.window else 0.0

    def update(self, value: float) -> bool:
        """Add one value. Returns True if a change was detected at this step."""
        self.window.append(float(value))
        self.n_seen += 1
        if self.n_seen % self.clock or len(self.window) < 2 * self.min_side:
            return False
        changed = False
        while self._cut():   # keep cutting while the old part still disagrees
            changed = True
        if changed:
            self.n_detections += 1
        return changed

    def _cut(self) -> bool:
        x = np.fromiter(self.window, dtype=float)
        n = len(x)
        if n < 2 * self.min_side:
            return False
        splits = np.arange(self.min_side, n - self.min_side + 1)   # size of the OLD part
        csum = np.cumsum(x)
        n0, n1 = splits, n - splits
        mu0 = csum[splits - 1] / n0
        mu1 = (csum[-1] - csum[splits - 1]) / n1
        m = 1.0 / (1.0 / n0 + 1.0 / n1)                 # harmonic-style "effective" size
        var = x.var()
        dd = np.log(2.0 * np.log(n) / self.delta)        # delta' spread over many tests
        eps = np.sqrt(2.0 / m * var * dd) + 2.0 / (3.0 * m) * dd   # Bernstein-style bound
        hit = np.flatnonzero(np.abs(mu0 - mu1) > eps)
        if hit.size == 0:
            return False
        cut = int(splits[hit[0]])
        for _ in range(cut):                             # forget everything before the change
            self.window.popleft()
        return True
