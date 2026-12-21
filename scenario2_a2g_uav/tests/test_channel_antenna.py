"""Unit tests for all Section 12.4 channel and 3D antenna verification vectors."""

import math
import numpy as np
import pytest

from configs.scenarios import RMA_AV, UMA_AV
from sim.antenna import antenna_gain_dbi, array_factor_power_lin, element_gain_dbi, null_distances_2d_m
from sim.channel import pathloss_db, p_los, p_los_uma_av, shadow_fading_std_db


def test_uma_p_los_vectors() -> None:
    # Section 12.4: h=50m, r=500/1000/2000m -> 0.889/0.772/0.583
    p50 = p_los_uma_av(50.0, np.array([500.0, 1000.0, 2000.0]))
    np.testing.assert_allclose(p50, [0.889, 0.772, 0.583], atol=0.002)

    # h=100m, r=500/1000/2000m -> 0.945/0.853/0.697
    p100 = p_los_uma_av(100.0, np.array([500.0, 1000.0, 2000.0]))
    np.testing.assert_allclose(p100, [0.945, 0.853, 0.697], atol=0.002)

    # h=100.01m -> 1.0
    p_above = p_los_uma_av(100.01, np.array([500.0, 1000.0, 2000.0]))
    np.testing.assert_allclose(p_above, [1.0, 1.0, 1.0], atol=1e-9)


def test_rma_p_los_above_40m_is_one() -> None:
    for h in (50.0, 100.0, 150.0, 300.0):
        vals = p_los("RMa-AV", h, np.array([100.0, 500.0, 2000.0, 5000.0]))
        np.testing.assert_allclose(vals, 1.0, atol=1e-9)


def test_uma_pl_los_vector() -> None:
    # Section 12.4: PL_LoS at r=500m, h=100m, fc=2GHz (h_BS=25m -> d3D=sqrt(500^2+75^2)) -> 93.5 dB
    d3d = math.hypot(500.0, 100.0 - UMA_AV.h_bs_m)
    pl = float(pathloss_db("UMa-AV", d3d, 100.0, 2.0, True))
    assert math.isclose(pl, 93.5, abs_tol=0.05)


def test_shadow_fading_std_vectors() -> None:
    hs = np.array([50.0, 100.0, 150.0, 300.0])
    # Section 12.4: UMa 3.34/2.40/1.72/0.64 dB; RMa 3.34/2.65/2.11/1.06 dB
    uma_sf = shadow_fading_std_db("UMa-AV", hs, True)
    rma_sf = shadow_fading_std_db("RMa-AV", hs, True)
    np.testing.assert_allclose(uma_sf, [3.34, 2.40, 1.72, 0.64], atol=0.01)
    np.testing.assert_allclose(rma_sf, [3.34, 2.65, 2.11, 1.06], atol=0.01)

    # NLoS sigma = 6 dB
    assert float(shadow_fading_std_db("UMa-AV", 50.0, False)) == 6.0
    assert float(shadow_fading_std_db("RMa-AV", 30.0, False)) == 6.0


def test_antenna_peak_and_null_table() -> None:
    # Peak element gain = 8 dBi at (e=0, phi=0)
    assert math.isclose(float(element_gain_dbi(np.array(0.0), np.array(0.0))), 8.0, abs_tol=1e-9)

    # Peak AF^2 = 8 (+9.0309 dB) at e = -downtilt
    af_peak = float(array_factor_power_lin(np.array(-10.0), downtilt_deg=10.0, n_v=8, d_v_lambda=0.8))
    assert math.isclose(af_peak, 8.0, rel_tol=1e-9)

    # Peak total gain at (e=-10, phi=0)
    g_peak = float(antenna_gain_dbi(np.array(-10.0), np.array(0.0), downtilt_deg=10.0))
    expected_e = 8.0 - 12.0 * (10.0 / 65.0) ** 2
    assert math.isclose(g_peak, expected_e + 10.0 * math.log10(8.0), abs_tol=1e-6)

    # Section 5 null table for UMa (h_BS=25, downtilt=10°)
    uma_expected = {
        50.0: [178, 81, 49, 33, 21, 11],
        100.0: [535, 243, 148, 98, 63, 32],
        150.0: [892, 405, 247, 163, 106, 53],
        300.0: [1961, 890, 544, 359, 232, 117],
    }
    for h, exp in uma_expected.items():
        got = null_distances_2d_m(h, UMA_AV.h_bs_m, UMA_AV.downtilt_deg)
        np.testing.assert_allclose(np.round(got), exp, atol=1.0)

    # Section 5 null table for RMa (h_BS=35, downtilt=6°)
    rma_expected = {
        50.0: [290, 71, 38, 25, 16, 10, 2],
        100.0: [1255, 306, 166, 107, 71, 43, 10],
        150.0: [2220, 541, 294, 189, 125, 76, 17],
        300.0: [5117, 1246, 678, 435, 288, 176, 39],
    }
    for h, exp in rma_expected.items():
        got = null_distances_2d_m(h, RMA_AV.h_bs_m, RMA_AV.downtilt_deg)
        np.testing.assert_allclose(np.round(got), exp, atol=1.0)


def test_noise_and_re_offset() -> None:
    assert math.isclose(UMA_AV.noise_dbm, -95.0, abs_tol=1e-6)
    assert math.isclose(UMA_AV.re_offset_db, 27.7815125, abs_tol=1e-4)
