"""Unit tests for RLM, Event A3, HOF (Euler & Benzaghta), Ping-Pong, and CRN determinism."""

import numpy as np

from algo.baselines import StaticPolicy
from configs.scenarios import UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from sim.protocol import run_ue_protocol
from sim.trace import UETrace, generate_ue_trace


def _make_synthetic_trace(
    n_ticks: int,
    n_cells: int = 4,
    rsrp_base: float = -90.0,
    sinr_base: float = 5.0,
) -> UETrace:
    rsrp = np.full((n_ticks, n_cells), rsrp_base - 10.0, dtype=np.float64)
    rsrp[:, 0] = rsrp_base
    sinr = np.full((n_ticks, n_cells), sinr_base, dtype=np.float64)
    d3d = np.full((n_ticks, n_cells), 200.0, dtype=np.float64)
    return UETrace(
        seed=0,
        dt_ms=10,
        n_ticks=n_ticks,
        rsrp_meas_dbm=rsrp,
        rsrp_l1_dbm=rsrp.copy(),
        sinr_qout_db=sinr,
        sinr_qin_db=sinr.copy(),
        d3d_cell_m=d3d,
        altitude_m=np.full(n_ticks, 100.0),
        v_h_mps=15.0,
        v_z_mps=0.0,
        init_serving=0,
    )


def test_a3_handover_and_ping_pong() -> None:
    # 5 s trace, warmup 0 s
    trace = _make_synthetic_trace(500)
    # Cell 1 becomes 5 dB stronger than Cell 0 at tick 50..120 -> HO 0->1
    trace.rsrp_meas_dbm[50:120, 1] = -85.0
    # Cell 0 becomes 5 dB stronger than Cell 1 at tick 85..150 -> HO 1->0 within 1 s -> PP!
    trace.rsrp_meas_dbm[85:150, 0] = -80.0

    proto = ProtocolConfig(warmup_s=0.0)
    res = run_ue_protocol(trace, StaticPolicy(hom_db=2.0, ttt_ms=160), proto)
    assert res.ho_ok == 2
    assert res.pp == 1
    assert res.hof_euler == 0
    assert res.rlf == 0


def test_rlf_in_state1_vs_hof_in_state2() -> None:
    # Case A: State 1 RLF (serving SINR < -8 dB for 100 ticks, no neighbor satisfies A3)
    trace_a = _make_synthetic_trace(300)
    trace_a.sinr_qout_db[20:150, 0] = -10.0
    trace_a.sinr_qin_db[20:150, 0] = -10.0
    proto = ProtocolConfig(warmup_s=0.0)
    res_a = run_ue_protocol(trace_a, StaticPolicy(hom_db=2.0, ttt_ms=160), proto)
    assert res_a.rlf == 1
    assert res_a.rlf_with_candidate == 1
    assert res_a.hof_euler == 0

    # Case B: HOF when T310 is running at HO command arrival
    trace_b = _make_synthetic_trace(300)
    trace_b.sinr_qout_db[20:100, 0] = -10.0
    trace_b.sinr_qin_db[20:100, 0] = -10.0
    trace_b.rsrp_meas_dbm[30:100, 1] = -85.0  # Triggers A3 while T310 is running
    res_b = run_ue_protocol(trace_b, StaticPolicy(hom_db=2.0, ttt_ms=160), proto)
    assert res_b.hof_euler >= 1
    assert res_b.rlf == 0


def test_hof_in_state3_pdcch_failure() -> None:
    trace = _make_synthetic_trace(300)
    trace.rsrp_meas_dbm[20:100, 1] = -85.0  # Triggers A3 -> State 3 around tick 20+16+5 = 41
    trace.sinr_qout_db[35:60, 1] = -10.0  # Target PDCCH fails in State 3
    proto = ProtocolConfig(warmup_s=0.0)
    res = run_ue_protocol(trace, StaticPolicy(hom_db=2.0, ttt_ms=160), proto)
    assert res.hof_euler >= 1
    assert res.hof_benzaghta >= 1


def test_crn_trace_reproducibility() -> None:
    sim_cfg = SimConfig(
        scenario=UMA_AV,
        protocol=ProtocolConfig(),
        sensitivity=SensitivityConfig(),
        trajectory=TrajectoryConfig(altitude_m=100.0, speed_kmh=60.0, duration_s=10.0),
    )
    t1 = generate_ue_trace(sim_cfg, seed=123)
    t2 = generate_ue_trace(sim_cfg, seed=123)
    np.testing.assert_array_equal(t1.rsrp_meas_dbm, t2.rsrp_meas_dbm)
    np.testing.assert_array_equal(t1.sinr_qout_db, t2.sinr_qout_db)
