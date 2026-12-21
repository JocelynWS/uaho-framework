"""3GPP TR 36.777 Annex B air-to-ground channel model (UMa-AV & RMa-AV, Section 4)."""

from __future__ import annotations

import math
import numpy as np

from configs.scenarios import ScenarioName


def p_los_uma_av(h_m: np.ndarray | float, d2d_m: np.ndarray | float) -> np.ndarray:
    """UMa-AV LoS probability (TR 36.777 Table B-1, valid for 22.5 < h <= 300 m).

    Also supports h <= 22.5 m using TR 36.873 (d1=18, d2=63, C'(h)) for reference.
    """
    h = np.asarray(h_m, dtype=np.float64)
    d = np.maximum(np.asarray(d2d_m, dtype=np.float64), 1e-6)
    h, d = np.broadcast_arrays(h, d)

    out = np.ones_like(d, dtype=np.float64)

    # 22.5 < h <= 100 m
    mid = (h > 22.5) & (h <= 100.0)
    if np.any(mid):
        hm = h[mid]
        dm = d[mid]
        log_h = np.log10(hm)
        p1 = 4300.0 * log_h - 3800.0
        d1 = np.maximum(460.0 * log_h - 700.0, 18.0)
        p_mid = np.where(dm <= d1, 1.0, d1 / dm + np.exp(-dm / p1) * (1.0 - d1 / dm))
        out[mid] = p_mid

    # h <= 22.5 m (TR 36.873 reference, d1 = 18, d2 = 63)
    low = h <= 22.5
    if np.any(low):
        hl = h[low]
        dl = d[low]
        d1_l = 18.0
        d2_l = 63.0
        c_prime = np.where(hl <= 13.0, 0.0, np.power(np.maximum(hl - 13.0, 0.0) / 10.0, 1.5))
        base = np.minimum(d1_l / dl, 1.0) * (1.0 - np.exp(-dl / d2_l)) + np.exp(-dl / d2_l)
        corr = 1.0 + c_prime * 1.25e-6 * (dl ** 3) * np.exp(-dl / 150.0)
        out[low] = np.clip(base * corr, 0.0, 1.0)

    # h > 100 m -> already 1.0
    return np.clip(out, 0.0, 1.0)


def p_los_rma_av(h_m: np.ndarray | float, d2d_m: np.ndarray | float) -> np.ndarray:
    """RMa-AV LoS probability (TR 36.777 Table B-1, valid for 10 < h <= 300 m)."""
    h = np.asarray(h_m, dtype=np.float64)
    d = np.maximum(np.asarray(d2d_m, dtype=np.float64), 1e-6)
    h, d = np.broadcast_arrays(h, d)

    out = np.ones_like(d, dtype=np.float64)
    mid = (h > 10.0) & (h <= 40.0)
    if np.any(mid):
        hm = h[mid]
        dm = d[mid]
        log_h = np.log10(hm)
        p1 = np.maximum(15021.0 * log_h - 16053.0, 1000.0)
        d1 = np.maximum(1350.8 * log_h - 1602.0, 18.0)
        out[mid] = np.where(dm <= d1, 1.0, d1 / dm + np.exp(-dm / p1) * (1.0 - d1 / dm))

    return np.clip(out, 0.0, 1.0)


def p_los(scenario: ScenarioName, h_m: np.ndarray | float, d2d_m: np.ndarray | float) -> np.ndarray:
    """Dispatch LoS probability by scenario."""
    if scenario == "UMa-AV":
        return p_los_uma_av(h_m, d2d_m)
    if scenario == "RMa-AV":
        return p_los_rma_av(h_m, d2d_m)
    raise ValueError(f"Unknown scenario: {scenario}")


def pathloss_db(
    scenario: ScenarioName,
    d3d_m: np.ndarray | float,
    h_m: np.ndarray | float,
    fc_ghz: float,
    is_los: np.ndarray | bool,
    min_d3d_m: float = 10.0,
) -> np.ndarray:
    """Path loss [dB] from TR 36.777 Table B-2 for UMa-AV and RMa-AV."""
    d3d = np.maximum(np.asarray(d3d_m, dtype=np.float64), min_d3d_m)
    h = np.asarray(h_m, dtype=np.float64)
    los = np.asarray(is_los, dtype=bool)
    d3d, h, los = np.broadcast_arrays(d3d, h, los)

    log_d3d = np.log10(d3d)
    log_h = np.log10(np.maximum(h, 1.0))

    if scenario == "UMa-AV":
        pl_los = 28.0 + 22.0 * log_d3d + 20.0 * math.log10(fc_ghz)
        pl_nlos = -17.5 + (46.0 - 7.0 * log_h) * log_d3d + 20.0 * math.log10(40.0 * math.pi * fc_ghz / 3.0)
        return np.where(los, pl_los, pl_nlos)

    if scenario == "RMa-AV":
        c_freq = 20.0 * math.log10(40.0 * math.pi * fc_ghz / 3.0)
        pl_los = np.maximum(23.9 - 1.8 * log_h, 20.0) * log_d3d + c_freq
        pl_nlos_raw = -12.0 + (35.0 - 5.3 * log_h) * log_d3d + c_freq
        pl_nlos = np.maximum(pl_los, pl_nlos_raw)
        return np.where(los, pl_los, pl_nlos)

    raise ValueError(f"Unknown scenario: {scenario}")


def shadow_fading_std_db(
    scenario: ScenarioName,
    h_m: np.ndarray | float,
    is_los: np.ndarray | bool,
) -> np.ndarray:
    """Shadow fading standard deviation sigma_SF [dB] from TR 36.777 Table B-3."""
    h = np.asarray(h_m, dtype=np.float64)
    los = np.asarray(is_los, dtype=bool)
    h, los = np.broadcast_arrays(h, los)

    if scenario == "UMa-AV":
        sigma_los = 4.64 * np.exp(-0.0066 * h)
        return np.where(los, sigma_los, 6.0)

    if scenario == "RMa-AV":
        sigma_los = 4.2 * np.exp(-0.0046 * h)
        return np.where(los, sigma_los, 6.0)

    raise ValueError(f"Unknown scenario: {scenario}")
