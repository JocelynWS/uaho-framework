"""Online 8-bin monotonic calibration with Pool Adjacent Violators (PAV) (Section 6 & 8)."""

from __future__ import annotations

import numpy as np


def pav_isotonic_increasing(values: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators (PAV) algorithm for non-decreasing isotonic projection."""
    # Each block is [sum, count]
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]

    out = np.empty(len(values), dtype=np.float64)
    idx = 0
    for total, count in blocks:
        mean_val = total / count
        n = int(count)
        out[idx : idx + n] = mean_val
        idx += n
    return out


class MonotonicCalibrator:
    """8-bin piecewise-linear monotonic calibrator g_k: [0, 1] -> [0, 1]."""

    def __init__(self, n_bins: int = 8, beta: float = 0.1) -> None:
        self.n_bins = n_bins
        self.beta = beta
        self.centers = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
        self.g = self.centers.copy()

    def reset(self) -> None:
        self.g = self.centers.copy()

    def map(self, r: float) -> float:
        """Eq. (9): Linear interpolation of g_k at r in [0, 1]."""
        r_clamped = max(0.0, min(1.0, float(r)))
        return float(np.interp(r_clamped, self.centers, self.g))

    def update(self, r_at_tau: float, lo: float, hi: float, kernel_smooth: bool = True) -> None:
        """Eq. (17): Move bin(s) around r_at_tau toward [lo, hi], then apply PAV."""
        r_clamped = max(0.0, min(1.0, float(r_at_tau)))
        b = min(self.n_bins - 1, int(r_clamped * self.n_bins))
        if kernel_smooth:
            # Update center bin (weight 1.0) and immediate neighbors (weight 0.35)
            # to speed up online adaptation across sparse bins before PAV projection.
            for offset, weight in ((-1, 0.35), (0, 1.0), (1, 0.35)):
                idx = b + offset
                if 0 <= idx < self.n_bins:
                    target = min(max(self.g[idx], lo), hi)
                    self.g[idx] = self.g[idx] + (self.beta * weight) * (target - self.g[idx])
        else:
            target = min(max(self.g[b], lo), hi)
            self.g[b] = self.g[b] + self.beta * (target - self.g[b])
        self.g = np.clip(pav_isotonic_increasing(self.g), 0.0, 1.0)
