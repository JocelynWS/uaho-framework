"""Delayed hindsight replay on 21-point action grid a over [tau, tau + D] (Section 8)."""

from __future__ import annotations

from typing import Tuple
import numpy as np

from configs.algorithm import UAHOConfig, action_to_hom_ttt


def compute_replay_sinr_db(
    rsrp_window_dbm: np.ndarray,
    serving_history: np.ndarray,
    measured_sinr_history_db: np.ndarray,
    noise_re_dbm: float = -122.7815125,
) -> np.ndarray:
    """Compute modeled SINR [dB] for every cell over the replay window with serving offset calibration.

    Args:
        rsrp_window_dbm: (M, C) measured RSRP log over [tau, tau + D] on grid Δ_m.
        serving_history: (M,) actual serving cell IDs during [tau, tau + D].
        measured_sinr_history_db: (M,) actual measured SINR of serving during [tau, tau + D].
        noise_re_dbm: Noise power per RE in dBm (-95 - 27.7815 = -122.78 dBm).

    Returns:
        sinr_db: (M, C) calibrated SINR estimate for each cell acting as serving.
    """
    r_mw = 10.0 ** (rsrp_window_dbm / 10.0)
    n_mw = 10.0 ** (noise_re_dbm / 10.0)
    total_mw = np.sum(r_mw, axis=1, keepdims=True)
    interf_mw = np.maximum(total_mw - r_mw + n_mw, 1e-30)
    model_sinr_db = 10.0 * np.log10(np.maximum(r_mw / interf_mw, 1e-30))

    # Mean offset between measured serving SINR and modeled serving SINR
    m_idx = np.arange(len(serving_history))
    model_s = model_sinr_db[m_idx, serving_history]
    offset_db = float(np.mean(measured_sinr_history_db - model_s))
    return model_sinr_db + offset_db


def replay_single_action(
    rsrp_window_dbm: np.ndarray,
    sinr_window_db: np.ndarray,
    s0: int,
    hom_db: float,
    ttt_ms: int,
    cfg: UAHOConfig,
) -> Tuple[int, int, float, int, int]:
    """Replay Event A3 + RLM + TR 36.839 HOF + PP on [tau, tau + D] at resolution Δ_m.

    Returns:
        (rlf_count, hof_count, outage_s, p_count, h_count)
    """
    dt_ms = cfg.replay_grid_ms
    dt_s = dt_ms / 1000.0
    n_steps, n_cells = rsrp_window_dbm.shape
    t310_limit = max(1, int(round(cfg.t310_ms / dt_ms)))
    prep_limit = max(1, int(round(cfg.t_prep_ms / dt_ms)))
    exec_limit = max(1, int(round(cfg.t_exec_ms / dt_ms)))
    pp_limit = max(1, int(round(cfg.t_pp_ms / dt_ms)))

    q_out = cfg.q_out_db
    q_in = cfg.q_in_db

    serving = int(s0)
    state = 1
    t310_running = False
    t310_elapsed = 0

    a3_timers = np.zeros(n_cells, dtype=np.int32)
    in_prep = False
    prep_elapsed = 0
    exec_elapsed = 0
    target = -1

    last_ho_step = -100000
    last_ho_source = -1

    rlf_count = 0
    hof_count = 0
    outage_steps = 0
    p_count = 0
    h_count = 0

    for k in range(n_steps):
        rsrp_k = rsrp_window_dbm[k]
        sinr_k = sinr_window_db[k]
        sinr_s = float(sinr_k[serving])
        if sinr_s < q_out:
            outage_steps += 1

        # RLM in State 1 and State 2
        if state != 3:
            if not t310_running:
                if sinr_s < q_out:
                    t310_running = True
                    t310_elapsed = 1
            else:
                if sinr_s > q_in:
                    t310_running = False
                    t310_elapsed = 0
                else:
                    t310_elapsed += 1

            if t310_running and t310_elapsed >= t310_limit:
                if state == 2:
                    hof_count += 1
                else:
                    rlf_count += 1
                serving = int(np.argmax(rsrp_k))
                a3_timers.fill(0)
                t310_running = False
                t310_elapsed = 0
                in_prep = False
                prep_elapsed = 0
                exec_elapsed = 0
                target = -1
                state = 1
                last_ho_source = -1
                continue

        if state == 3:
            exec_elapsed += 1
            if float(sinr_k[target]) < q_out:
                hof_count += 1
                serving = int(np.argmax(rsrp_k))
                a3_timers.fill(0)
                t310_running = False
                t310_elapsed = 0
                in_prep = False
                prep_elapsed = 0
                exec_elapsed = 0
                target = -1
                state = 1
                last_ho_source = -1
                continue

            if exec_elapsed >= exec_limit:
                h_count += 1
                if last_ho_source == target and (k - last_ho_step) < pp_limit:
                    p_count += 1
                last_ho_source = serving
                last_ho_step = k
                serving = target
                a3_timers.fill(0)
                t310_running = False
                t310_elapsed = 0
                in_prep = False
                prep_elapsed = 0
                exec_elapsed = 0
                target = -1
                state = 1
        elif in_prep:
            prep_elapsed += 1
            if prep_elapsed >= prep_limit:
                if t310_running:
                    hof_count += 1
                    serving = int(np.argmax(rsrp_k))
                    a3_timers.fill(0)
                    t310_running = False
                    t310_elapsed = 0
                    in_prep = False
                    prep_elapsed = 0
                    target = -1
                    state = 1
                    last_ho_source = -1
                else:
                    in_prep = False
                    prep_elapsed = 0
                    exec_elapsed = 0
                    state = 3
        else:
            rsrp_s = float(rsrp_k[serving])
            cond = rsrp_k > (rsrp_s + hom_db)
            cond[serving] = False
            a3_timers = np.where(cond, a3_timers + dt_ms, 0)

            triggered = a3_timers >= ttt_ms
            if np.any(triggered):
                trig_idx = np.flatnonzero(triggered)
                target = int(trig_idx[int(np.argmax(rsrp_k[trig_idx]))])
                in_prep = True
                prep_elapsed = 0
                state = 2
            else:
                state = 2 if np.any(a3_timers > 0) else 1

    return rlf_count, hof_count, outage_steps * dt_s, p_count, h_count


def evaluate_action_grid_hindsight(
    rsrp_window_dbm: np.ndarray,
    serving_history: np.ndarray,
    measured_sinr_history_db: np.ndarray,
    s0: int,
    cfg: UAHOConfig,
    noise_re_dbm: float = -122.7815125,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate J(a) = c_rlf*RLF + c_hof*HOF + c_out*outage_s + c_p*P + c_h*H on 21-point grid."""
    a_grid = np.linspace(0.0, 1.0, cfg.replay_grid_points)
    sinr_window = compute_replay_sinr_db(
        rsrp_window_dbm,
        serving_history,
        measured_sinr_history_db,
        noise_re_dbm=noise_re_dbm,
    )
    costs = np.empty(len(a_grid), dtype=np.float64)
    for i, a_val in enumerate(a_grid):
        hom, ttt = action_to_hom_ttt(
            float(a_val),
            hom_min_db=cfg.hom_min_db,
            hom_max_db=cfg.hom_max_db,
            ttt_max_ms=cfg.ttt_max_ms,
            fix_ttt=cfg.fix_ttt,
            fixed_ttt_ms=cfg.fixed_ttt_ms,
        )
        rlf_c, hof_c, out_s, p_c, h_c = replay_single_action(
            rsrp_window_dbm, sinr_window, s0, hom, ttt, cfg
        )
        costs[i] = (
            cfg.c_rlf * rlf_c
            + cfg.c_hof * hof_c
            + cfg.c_out * out_s
            + cfg.c_p * p_c
            + cfg.c_h * h_c
        )
    return a_grid, costs
