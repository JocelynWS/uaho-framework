"""3GPP TR 36.873 3D BS antenna element + 8x1 vertical electrical downtilt array (Section 5)."""

from __future__ import annotations

import math
import numpy as np


def wrap_angle_deg(angle_deg: np.ndarray) -> np.ndarray:
    """Wrap angle in degrees to (-180, 180]."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def element_gain_dbi(
    elevation_deg: np.ndarray,
    azimuth_rel_deg: np.ndarray,
    theta_3db: float = 65.0,
    phi_3db: float = 65.0,
    sla_v_db: float = 30.0,
    a_m_db: float = 30.0,
    g_e_max_dbi: float = 8.0,
) -> np.ndarray:
    """TR 36.873 Table 7.1-1 single element radiation pattern A_E(e, phi) [dBi].

    Note: elevation e = 90° - zenith θ'', so θ'' - 90° = -e and (e/65)^2 is identical.
    Elements always point toward the horizon (e = 0°); downtilt is applied electrically via AF.
    """
    phi = wrap_angle_deg(azimuth_rel_deg)
    a_ev = -np.minimum(12.0 * (elevation_deg / theta_3db) ** 2, sla_v_db)
    a_eh = -np.minimum(12.0 * (phi / phi_3db) ** 2, a_m_db)
    a_combined = -np.minimum(-(a_ev + a_eh), a_m_db)
    return g_e_max_dbi + a_combined


def array_factor_power_lin(
    elevation_deg: np.ndarray,
    downtilt_deg: float,
    n_v: int = 8,
    d_v_lambda: float = 0.8,
    smooth_no_nulls: bool = False,
) -> np.ndarray:
    """Linear array factor power |AF(e)|^2 for an N_v-element vertical ULA with electrical downtilt.

    AF(e) = (1 / sqrt(N_v)) * sin(N_v * pi * d_v * (sin e - sin e_t))
                             / sin(pi * d_v * (sin e - sin e_t)),
    where e_t = -downtilt_deg.
    Peak |AF|^2 = N_v (+9.0309 dB for N_v = 8).

    When smooth_no_nulls=True (causal ablation 1a), the oscillating sidelobe numerator sin^2(N_v*x)
    outside the main lobe is replaced by its exact spatial mean power (0.5), preserving peak gain,
    downtilt, and average sidelobe power while removing sidelobe nulls.
    """
    e_rad = np.deg2rad(elevation_deg)
    et_rad = math.radians(-downtilt_deg)
    x = math.pi * d_v_lambda * (np.sin(e_rad) - math.sin(et_rad))

    sin_x = np.sin(x)
    sin_nx = np.sin(n_v * x)

    # Handle 0/0 limit when sin(x) -> 0 (where |AF|^2 -> N_v)
    small = np.abs(sin_x) < 1e-12
    safe_sin_x = np.where(small, 1.0, sin_x)
    af_sq = np.where(small, float(n_v), (sin_nx / safe_sin_x) ** 2 / float(n_v))

    if smooth_no_nulls:
        # Wrap x to (-pi/2, pi/2] to identify main-lobe & grating-lobe cores
        x_mod = np.abs(np.arcsin(np.clip(np.abs(sin_x), 0.0, 1.0)))
        in_sidelobes = x_mod >= (math.pi / (2.0 * n_v))
        smooth_sl = np.minimum(float(n_v), 0.5 / (float(n_v) * np.maximum(safe_sin_x ** 2, 1e-12)))
        af_sq = np.where(in_sidelobes, smooth_sl, af_sq)
    return af_sq


def antenna_gain_lin(
    elevation_deg: np.ndarray,
    azimuth_rel_deg: np.ndarray,
    downtilt_deg: float,
    n_v: int = 8,
    d_v_lambda: float = 0.8,
    smooth_no_nulls: bool = False,
) -> np.ndarray:
    """Total BS antenna gain G(e, phi) in linear scale."""
    a_e_db = element_gain_dbi(elevation_deg, azimuth_rel_deg)
    af_sq = array_factor_power_lin(
        elevation_deg, downtilt_deg, n_v=n_v, d_v_lambda=d_v_lambda, smooth_no_nulls=smooth_no_nulls
    )
    return (10.0 ** (a_e_db / 10.0)) * af_sq


def antenna_gain_dbi(
    elevation_deg: np.ndarray,
    azimuth_rel_deg: np.ndarray,
    downtilt_deg: float,
    n_v: int = 8,
    d_v_lambda: float = 0.8,
) -> np.ndarray:
    """Total BS antenna gain G(e, phi) in dBi (floored at -300 dBi at exact nulls)."""
    g_lin = antenna_gain_lin(elevation_deg, azimuth_rel_deg, downtilt_deg, n_v=n_v, d_v_lambda=d_v_lambda)
    return 10.0 * np.log10(np.maximum(g_lin, 1e-30))


def null_distances_2d_m(
    h_ue_m: float,
    h_bs_m: float,
    downtilt_deg: float,
    n_v: int = 8,
    d_v_lambda: float = 0.8,
) -> np.ndarray:
    """Compute exact 2D horizontal distances [m] of vertical array nulls for h_ue > h_bs.

    Null condition: sin(e) = sin(-downtilt) + k / (N_v * d_v), for k = 1, 2, ...
    with 0 < sin(e) < 1 (and k not a multiple of N_v, which are grating lobes).
    """
    dh = h_ue_m - h_bs_m
    if dh <= 0.0:
        return np.array([], dtype=np.float64)

    sin_et = math.sin(math.radians(-downtilt_deg))
    step = 1.0 / (n_v * d_v_lambda)
    dists = []
    for k in range(1, 32):
        if k % n_v == 0:
            continue
        sin_e = sin_et + k * step
        if sin_e <= 0.0:
            continue
        if sin_e >= 1.0:
            break
        e_rad = math.asin(sin_e)
        d2d = dh / math.tan(e_rad)
        dists.append(d2d)
    return np.asarray(dists, dtype=np.float64)
