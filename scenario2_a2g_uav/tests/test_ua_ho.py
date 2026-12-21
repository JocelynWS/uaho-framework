"""Unit tests for UA-HO-A2G calibration (PAV), experts, replay, and controller end-to-end."""

import math
import numpy as np

from algo.baselines import DirectHedgeController
from algo.calibration import MonotonicCalibrator, pav_isotonic_increasing
from algo.experts import ExpertDwellE2, ExpertHoldE3, ExpertTrendE1
from algo.ua_ho import UAHOController
from configs.algorithm import UAHOConfig, action_to_hom_ttt
from configs.scenarios import UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from sim.protocol import run_ue_protocol
from sim.trace import generate_ue_trace


def test_action_mapping_3gpp_reference() -> None:
    hom, ttt = action_to_hom_ttt(0.75)
    assert math.isclose(hom, 2.0, abs_tol=1e-9)
    assert ttt == 160

    hom_fix, ttt_fix = action_to_hom_ttt(0.25, fix_ttt=True, fixed_ttt_ms=160)
    assert math.isclose(hom_fix, 6.0, abs_tol=1e-9)
    assert ttt_fix == 160


def test_pav_monotonicity_and_calibrator() -> None:
    raw = np.array([0.5, 0.2, 0.8, 0.4, 0.9])
    iso = pav_isotonic_increasing(raw)
    assert np.all(np.diff(iso) >= -1e-12)

    cal = MonotonicCalibrator(n_bins=8, beta=0.2)
    for _ in range(10):
        cal.update(0.2, 0.6, 0.8)
        cal.update(0.8, 0.1, 0.3)
    assert np.all(np.diff(cal.g) >= -1e-12)
    assert 0.0 <= cal.map(0.5) <= 1.0


def test_experts_behavior() -> None:
    cfg = UAHOConfig()
    e1 = ExpertTrendE1(cfg)
    # Dropping SINR should produce high r_1 (near 1)
    for i, sinr in enumerate([0.0, -2.0, -4.0, -6.0, -8.0]):
        r1, c1, _ = e1.update(i * 0.2, sinr)
    assert c1 == 1.0
    assert r1 > 0.7

    e2 = ExpertDwellE2(cfg)
    for d in [400.0, 420.0, 450.0, 480.0, 500.0]:
        e2.record_a3_trigger(d, is_ping_pong=False)
    for i in range(6):
        r2, c2 = e2.update(i * 0.2, 300.0 + i * 40.0)
    assert c2 == 1.0
    assert 0.0 <= r2 <= 1.0

    e3 = ExpertHoldE3(cfg)
    for i in range(5):
        rsrp = np.array([-90.0, -90.0 + i * 2.0, -100.0])
        r3, c3 = e3.update(i * 0.2, rsrp, serving=0)
    assert c3 == 1.0
    assert r3 > 0.8


def test_ua_ho_and_direct_hedge_end_to_end() -> None:
    sim_cfg = SimConfig(
        scenario=UMA_AV,
        protocol=ProtocolConfig(),
        sensitivity=SensitivityConfig(),
        trajectory=TrajectoryConfig(altitude_m=100.0, speed_kmh=60.0, duration_s=45.0),
    )
    trace = generate_ue_trace(sim_cfg, seed=7)

    ua = UAHOController(UAHOConfig(), dt_sim_ms=10, seed=7)
    res_ua = run_ue_protocol(trace, ua, sim_cfg.protocol)
    assert res_ua.eval_ticks > 0
    assert "informative_ratio" in res_ua.extra
    assert math.isclose(
        res_ua.extra["w0"] + res_ua.extra["w1"] + res_ua.extra["w2"] + res_ua.extra["w3"],
        1.0,
        abs_tol=1e-6,
    )

    dh = DirectHedgeController(UAHOConfig(), dt_sim_ms=10)
    res_dh = run_ue_protocol(trace, dh, sim_cfg.protocol)
    assert res_dh.eval_ticks > 0

    from algo.ua_ho_2d import UAHO2DController

    ua2d = UAHO2DController(UAHOConfig(e1_use_qin=True, e1_n_w=4, e2_mode="rsrp_crowd"), dt_sim_ms=10, seed=7)
    res_2d = run_ue_protocol(trace, ua2d, sim_cfg.protocol)
    assert res_2d.eval_ticks > 0
    assert math.isclose(
        res_2d.extra["wH0"] + res_2d.extra["wH1"] + res_2d.extra["wH2"] + res_2d.extra["wH3"],
        1.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        res_2d.extra["wT0"] + res_2d.extra["wT1"] + res_2d.extra["wT2"] + res_2d.extra["wT3"],
        1.0,
        abs_tol=1e-6,
    )
