"""Offline supervised ML baselines (Random Forest & Gradient Boosted Trees) using standard RRM features.

Trained on hindsight-optimal actions a* from separate training traces so they can be evaluated
both in-distribution (ID) and under out-of-distribution (OOD) altitude/scenario shifts.
"""

from __future__ import annotations

from collections import deque
from typing import Literal, Sequence, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from algo.experts import ols_predict
from algo.replay import evaluate_action_grid_hindsight
from configs.algorithm import UAHOConfig, action_to_hom_ttt
from configs.scenarios import ProtocolConfig
from sim.protocol import STATE_2, TickObservation
from sim.trace import UETrace


def _extract_rrm_features(
    sinr_hist: Sequence[float],
    t_hist: Sequence[float],
    delta_hist: Sequence[float],
    d_hist: Sequence[float],
    rsrp_meas_dbm: np.ndarray,
    serving: int,
) -> np.ndarray:
    """Build 10-dim standard RRM feature vector (no altitude h, matching UA-HO inputs)."""
    t_arr = np.asarray(t_hist, dtype=np.float64)
    s_arr = np.asarray(sinr_hist, dtype=np.float64)
    dl_arr = np.asarray(delta_hist, dtype=np.float64)
    d_arr = np.asarray(d_hist, dtype=np.float64)

    sinr_now = float(s_arr[-1])
    _, _, sinr_slope, _, sinr_sd = ols_predict(t_arr, s_arr, t_pred=float(t_arr[-1]), sd_floor=0.1)
    delta_now = float(dl_arr[-1])
    _, _, delta_slope, _, delta_sd = ols_predict(t_arr, dl_arr, t_pred=float(t_arr[-1]), sd_floor=0.1)
    d_now = float(d_arr[-1])
    _, _, v_out, _, _ = ols_predict(t_arr, d_arr, t_pred=float(t_arr[-1]), sd_floor=0.1)

    rsrp_s = float(rsrp_meas_dbm[serving])
    neighbors = np.delete(rsrp_meas_dbm, serving)
    top2 = np.sort(neighbors)[-2:]
    best_n = float(top2[-1])
    second_n = float(top2[-2]) if len(top2) >= 2 else best_n - 10.0
    n_within_6db = float(np.sum(neighbors >= (rsrp_s - 6.0)))

    return np.array(
        [
            sinr_now,
            sinr_slope,
            sinr_sd,
            rsrp_s,
            delta_now,
            delta_slope,
            delta_sd,
            best_n - second_n,
            n_within_6db,
            d_now,
            v_out,
        ],
        dtype=np.float64,
    )


def collect_hindsight_dataset(
    traces: Sequence[UETrace],
    cfg: UAHOConfig,
    proto_cfg: ProtocolConfig,
    noise_re_dbm: float = -122.7815125,
    sample_period_s: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (X, y) supervised training data from traces using hindsight replay labels a*."""
    dt_sim_ms = proto_cfg.dt_ms
    ctrl_stride = max(1, int(round(cfg.control_period_ms / dt_sim_ms)))
    replay_stride = max(1, int(round(cfg.replay_grid_ms / dt_sim_ms)))
    replay_steps = max(1, int(round(cfg.hindsight_delay_s * 1000.0 / cfg.replay_grid_ms)))
    sample_stride = max(1, int(round(sample_period_s * 1000.0 / dt_sim_ms)))
    warmup_ticks = int(round(proto_cfg.warmup_s * 1000.0 / dt_sim_ms))

    x_list: list[np.ndarray] = []
    y_list: list[float] = []

    for tr in traces:
        n_ticks = tr.n_ticks
        # Pre-slice replay-grid arrays for this trace
        rsrp_grid = tr.rsrp_meas_dbm[::replay_stride]
        sinr_grid = tr.sinr_qout_db[::replay_stride]
        # Approximate serving trajectory with strongest RSRP cell at each tick for training label collection
        serv_grid = np.argmax(rsrp_grid, axis=1)

        sinr_buf: deque[float] = deque(maxlen=cfg.n_w)
        t_buf: deque[float] = deque(maxlen=cfg.n_w)
        delta_buf: deque[float] = deque(maxlen=cfg.n_w)
        d_buf: deque[float] = deque(maxlen=cfg.dwell_window_ticks)
        t_d_buf: deque[float] = deque(maxlen=cfg.dwell_window_ticks)

        for k in range(0, n_ticks, ctrl_stride):
            rsrp_k = tr.rsrp_meas_dbm[k]
            s_cur = int(np.argmax(rsrp_k))
            t_s = k * (dt_sim_ms / 1000.0)
            best_n = float(np.max(np.delete(rsrp_k, s_cur)))
            d_q = round(float(tr.d3d_cell_m[k, s_cur]) / cfg.ta_step_m) * cfg.ta_step_m

            sinr_buf.append(float(tr.sinr_qout_db[k, s_cur]))
            t_buf.append(t_s)
            delta_buf.append(best_n - float(rsrp_k[s_cur]))
            d_buf.append(d_q)
            t_d_buf.append(t_s)

            if k < warmup_ticks or k % sample_stride != 0 or len(sinr_buf) < 2:
                continue

            g_start = k // replay_stride
            g_end = g_start + replay_steps
            if g_end > len(rsrp_grid):
                break

            rsrp_win = rsrp_grid[g_start:g_end]
            serv_win = serv_grid[g_start:g_end]
            sinr_win = sinr_grid[np.arange(g_start, g_end), serv_win]

            a_grid, costs = evaluate_action_grid_hindsight(
                rsrp_win,
                serv_win,
                sinr_win,
                s0=s_cur,
                cfg=cfg,
                noise_re_dbm=noise_re_dbm,
            )
            min_j = float(np.min(costs))
            max_j = float(np.max(costs))
            if (max_j - min_j) < cfg.min_spread_filter:
                continue

            # Target label: midpoint of optimal set A = {a : J(a) <= min_j + tol}
            opt_a = a_grid[costs <= (min_j + cfg.optimal_set_tol)]
            a_star = 0.5 * float(opt_a[0] + opt_a[-1])

            feat = _extract_rrm_features(
                sinr_hist=list(sinr_buf),
                t_hist=list(t_buf),
                delta_hist=list(delta_buf),
                d_hist=list(d_buf)[-len(sinr_buf) :],
                rsrp_meas_dbm=rsrp_k,
                serving=s_cur,
            )
            x_list.append(feat)
            y_list.append(a_star)

    if not x_list:
        raise RuntimeError("No informative training snapshots collected for ML baseline.")
    return np.asarray(x_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)


def fit_ml_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    model_type: Literal["rf", "gbt"] = "rf",
    seed: int = 0,
):
    """Train Random Forest or HistGradientBoosting regressor predicting a* in [0, 1]."""
    if model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )
    elif model_type == "gbt":
        model = HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=6,
            learning_rate=0.08,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    model.fit(x_train, y_train)
    return model


class OfflineMLController:
    """UE-side controller driven by a pre-trained sklearn regressor (RF or GBT)."""

    def __init__(
        self,
        model,
        cfg: UAHOConfig | None = None,
        dt_sim_ms: int = 10,
        name: str = "RF",
    ) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.name = name
        self.control_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        self.sinr_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.t_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.delta_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.d_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.a_cmd = self.cfg.a_ref
        self.a_latch = self.cfg.a_ref

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        self.sinr_buf.clear()
        self.t_buf.clear()
        self.delta_buf.clear()
        self.d_buf.clear()

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None:
        pass

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        if obs.tick % self.control_stride == 0:
            rsrp_s = float(obs.rsrp_meas_dbm[obs.serving])
            best_n = float(np.max(np.delete(obs.rsrp_meas_dbm, obs.serving)))
            d_q = (
                round(obs.d3d_s / self.cfg.ta_step_m) * self.cfg.ta_step_m
                if self.cfg.quantize_ta
                else obs.d3d_s
            )
            self.sinr_buf.append(obs.sinr_qout_s)
            self.t_buf.append(obs.t_s)
            self.delta_buf.append(best_n - rsrp_s)
            self.d_buf.append(d_q)

            if len(self.sinr_buf) >= 2:
                feat = _extract_rrm_features(
                    sinr_hist=list(self.sinr_buf),
                    t_hist=list(self.t_buf),
                    delta_hist=list(self.delta_buf),
                    d_hist=list(self.d_buf),
                    rsrp_meas_dbm=obs.rsrp_meas_dbm,
                    serving=obs.serving,
                )
                a_pred = float(self.model.predict(feat.reshape(1, -1))[0])
                a_raw = max(0.0, min(1.0, a_pred))
            else:
                a_raw = self.cfg.a_ref

            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_cmd = max(a_raw, self.a_latch)
                self.a_latch = self.a_cmd
            else:
                self.a_cmd = a_raw
                self.a_latch = a_raw

        return action_to_hom_ttt(
            self.a_cmd,
            hom_min_db=self.cfg.hom_min_db,
            hom_max_db=self.cfg.hom_max_db,
            ttt_max_ms=self.cfg.ttt_max_ms,
            fix_ttt=self.cfg.fix_ttt,
            fixed_ttt_ms=self.cfg.fixed_ttt_ms,
        )
