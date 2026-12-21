"""Twin-Head UA-HO-A2G (2D decoupled HOM & TTT sharing the exact same 4 experts and Eq. 9-17)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from algo.calibration import MonotonicCalibrator
from algo.experts import ExpertDwellE2, ExpertHoldE3, ExpertTrendE1
from algo.replay import compute_replay_sinr_db, replay_single_action
from configs.algorithm import UAHOConfig, snap_ttt_ms
from sim.protocol import STATE_2, STATE_3, TickObservation


# 5x5 = 25-point hindsight replay grid over [0, 8] dB x [0, 640] ms (HOM >= 0 dB)
# a_H in [0.50, 0.625, 0.75, 0.875, 1.00] -> HOM in [4.0, 3.0, 2.0, 1.0, 0.0] dB
# a_T in [0.25, 0.50, 0.75, 0.875, 0.9375] -> TTT in [480, 320, 160, 80, 40] ms
DEFAULT_AH_GRID = np.array([0.50, 0.625, 0.75, 0.875, 1.00], dtype=np.float64)
DEFAULT_AT_GRID = np.array([0.25, 0.50, 0.75, 0.875, 0.9375], dtype=np.float64)


@dataclass
class _Snapshot2D:
    log_start_idx: int
    serving: int
    r_k: np.ndarray  # (4,) shared raw scores
    c_k: np.ndarray  # (4,) shared confidences
    u_h: np.ndarray  # (4,) calibrated outputs for HOM head
    p_h: np.ndarray  # (4,) mixing probs for HOM head
    u_t: np.ndarray  # (4,) calibrated outputs for TTT head
    p_t: np.ndarray  # (4,) mixing probs for TTT head


class _ActionHead:
    """Single UA-HO output head (Hedge + Fixed Share + 3 PAV calibrators) — exact Eq. (9)-(17)."""

    def __init__(self, cfg: UAHOConfig, a_ref: float | None = None, use_g_hist: bool = True) -> None:
        self.cfg = cfg
        self.a_ref = cfg.a_ref if a_ref is None else float(a_ref)
        self.use_g_hist = use_g_hist
        self.calibrators = [
            MonotonicCalibrator(n_bins=cfg.n_calib_bins, beta=cfg.beta)
            for _ in range(3)
        ]
        self.reset()

    def reset(self) -> None:
        self.w = np.full(4, 0.25, dtype=np.float64)
        for cal in self.calibrators:
            cal.reset()
        self.a_cmd = self.a_ref
        self.a_latch = self.a_ref

    def predict(
        self,
        r_k: np.ndarray,
        c_k: np.ndarray,
        g_hist: float,
        t_s: float,
        state: int,
        rng: np.random.Generator,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        if self.cfg.random_experts_sanity:
            u_rand = rng.random(3)
            u_k = np.array([self.a_ref, u_rand[0], u_rand[1], u_rand[2]], dtype=np.float64)
        elif self.cfg.enable_calibration:
            u_k = np.array(
                [
                    self.a_ref,
                    self.calibrators[0].map(float(r_k[1])),
                    self.calibrators[1].map(float(r_k[2])),
                    self.calibrators[2].map(float(r_k[3])),
                ],
                dtype=np.float64,
            )
        else:
            u_k = r_k.copy()
            u_k[0] = self.a_ref

        wc = self.w * c_k
        wc_sum = float(np.sum(wc))
        p_k = wc / wc_sum if wc_sum > 0.0 else np.array([1.0, 0.0, 0.0, 0.0])
        u_mix = float(np.dot(p_k, u_k))

        g_eff = g_hist if self.use_g_hist else 1.0
        if t_s < self.cfg.warmup_e0_s:
            a_raw = self.a_ref
        else:
            a_raw = self.a_ref + g_eff * (u_mix - self.a_ref)
        a_raw = max(0.0, min(1.0, a_raw))

        if self.cfg.enable_state2_latch and state == STATE_2:
            self.a_cmd = max(a_raw, self.a_latch)
            self.a_latch = self.a_cmd
        else:
            self.a_cmd = a_raw
            self.a_latch = a_raw

        return self.a_cmd, u_k, p_k

    def update_from_marginal(
        self,
        grid: np.ndarray,
        marg_costs: np.ndarray,
        r_k: np.ndarray,
        c_k: np.ndarray,
        u_k: np.ndarray,
        p_k: np.ndarray,
    ) -> bool:
        min_j = float(np.min(marg_costs))
        max_j = float(np.max(marg_costs))
        spread = max_j - min_j
        if self.cfg.enable_snapshot_filter and spread < self.cfg.min_spread_filter:
            return False

        opt_mask = marg_costs <= (min_j + self.cfg.optimal_set_tol)
        opt_a = grid[opt_mask]
        lo = float(opt_a[0])
        hi = float(opt_a[-1])
        severity = min(1.0, spread / max(self.cfg.c_f, 1e-6))

        if self.cfg.use_cost_loss and spread > 1e-6:
            j_uk = np.interp(u_k, grid, marg_costs)
            losses = np.clip((j_uk - min_j) / spread, 0.0, 1.0)
        else:
            losses = np.maximum(0.0, np.maximum(lo - u_k, u_k - hi))
        l_hat = float(np.dot(p_k, losses))

        exponents = np.clip(self.cfg.eta * c_k * severity * (l_hat - losses), -20.0, 20.0)
        self.w = self.w * np.exp(exponents)
        w_sum = float(np.sum(self.w))
        if w_sum > 0.0 and math.isfinite(w_sum):
            self.w /= w_sum
        else:
            self.w = np.full(4, 0.25, dtype=np.float64)

        if self.cfg.enable_fixed_share:
            self.w = (1.0 - self.cfg.alpha) * self.w + self.cfg.alpha * 0.25

        if self.cfg.enable_calibration:
            for k_idx in range(3):
                if c_k[k_idx + 1] > 0.0:
                    self.calibrators[k_idx].update(
                        float(r_k[k_idx + 1]),
                        lo,
                        hi,
                        kernel_smooth=self.cfg.kernel_calib,
                    )
        return True


class UAHO2DController:
    """Twin-Head UA-HO-A2G: shares E0..E3 & G_hist, decouples HOM head (a_H) and TTT head (a_T)."""

    def __init__(
        self,
        cfg: UAHOConfig | None = None,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
        seed: int = 0,
        a_h_ref: float | None = None,
        a_t_ref: float | None = None,
        use_g_hist_t: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.noise_re_dbm = noise_re_dbm
        self.seed = seed

        self.control_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.replay_stride = max(1, int(round(self.cfg.replay_grid_ms / dt_sim_ms)))
        self.replay_steps = max(1, int(round(self.cfg.hindsight_delay_s * 1000.0 / self.cfg.replay_grid_ms)))

        self.ah_grid = DEFAULT_AH_GRID
        self.at_grid = DEFAULT_AT_GRID
        self._hom_grid_db = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.ah_grid)
        self._ttt_grid_ms = [snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - float(a))) for a in self.at_grid]

        self.e1 = ExpertTrendE1(self.cfg)
        self.e2 = ExpertDwellE2(self.cfg)
        self.e3 = ExpertHoldE3(self.cfg)
        self.head_h = _ActionHead(self.cfg, a_ref=a_h_ref, use_g_hist=True)
        self.head_t = _ActionHead(self.cfg, a_ref=a_t_ref, use_g_hist=use_g_hist_t)
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.e1.reset_buffer()
        self.e2.reset_all()
        self.e3.reset_all()
        self.head_h.reset()
        self.head_t.reset()

        self.loss_base_hist: deque[float] = deque(maxlen=self.cfg.g_hist_window_ticks)
        self.control_tick_count = 0

        self._log_base_idx = 0
        self._rsrp_log: list[np.ndarray] = []
        self._serv_log: list[int] = []
        self._sinr_log: list[float] = []
        self._pending: deque[_Snapshot2D] = deque()

        self.total_snapshots = 0
        self.informative_h = 0
        self.informative_t = 0

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        self.e1.reset_buffer()
        self.e2.reset_serving_buffer()
        self.e3.reset_buffer()
        self.e3.record_serving_change(tick * (self.dt_sim_ms / 1000.0))

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None:
        self.e2.record_a3_trigger(d3d_at_trigger, is_ping_pong=is_ping_pong)
        self.e3.record_ho(tick * (self.dt_sim_ms / 1000.0), is_ping_pong=is_ping_pong)

    def _process_ready_snapshots(self) -> None:
        cur_log_end = self._log_base_idx + len(self._rsrp_log)
        while self._pending and (cur_log_end - self._pending[0].log_start_idx) >= self.replay_steps:
            snap = self._pending.popleft()
            rel_start = snap.log_start_idx - self._log_base_idx
            rel_end = rel_start + self.replay_steps
            if rel_start < 0 or rel_end > len(self._rsrp_log):
                continue

            self.total_snapshots += 1
            rsrp_win = np.asarray(self._rsrp_log[rel_start:rel_end], dtype=np.float64)
            serv_win = np.asarray(self._serv_log[rel_start:rel_end], dtype=np.int64)
            sinr_win = np.asarray(self._sinr_log[rel_start:rel_end], dtype=np.float64)
            sinr_mat = compute_replay_sinr_db(rsrp_win, serv_win, sinr_win, noise_re_dbm=self.noise_re_dbm)

            # Evaluate 5x5 = 25-point (HOM, TTT) cost matrix
            n_h = len(self.ah_grid)
            n_t = len(self.at_grid)
            cost_mat = np.empty((n_h, n_t), dtype=np.float64)
            for i in range(n_h):
                hom_i = float(self._hom_grid_db[i])
                for j in range(n_t):
                    ttt_j = self._ttt_grid_ms[j]
                    rlf_c, hof_c, out_s, p_c, h_c = replay_single_action(
                        rsrp_win, sinr_mat, snap.serving, hom_i, ttt_j, self.cfg
                    )
                    cost_mat[i, j] = (
                        self.cfg.c_rlf * rlf_c
                        + self.cfg.c_hof * hof_c
                        + self.cfg.c_out * out_s
                        + self.cfg.c_p * p_c
                        + self.cfg.c_h * h_c
                    )

            # Marginal best costs for each head: J_H(a_H) = min_{a_T} J, J_T(a_T) = min_{a_H} J
            marg_h = np.min(cost_mat, axis=1)
            marg_t = np.min(cost_mat, axis=0)

            if self.head_h.update_from_marginal(self.ah_grid, marg_h, snap.r_k, snap.c_k, snap.u_h, snap.p_h):
                self.informative_h += 1
            if self.head_t.update_from_marginal(self.at_grid, marg_t, snap.r_k, snap.c_k, snap.u_t, snap.p_t):
                self.informative_t += 1

        if self._pending:
            keep_from = self._pending[0].log_start_idx - self._log_base_idx
        else:
            keep_from = max(0, len(self._rsrp_log) - self.replay_steps)
        if keep_from > 256:
            del self._rsrp_log[:keep_from]
            del self._serv_log[:keep_from]
            del self._sinr_log[:keep_from]
            self._log_base_idx += keep_from

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        if obs.tick % self.replay_stride == 0:
            self._rsrp_log.append(obs.rsrp_meas_dbm.copy())
            self._serv_log.append(obs.serving)
            self._sinr_log.append(obs.sinr_qout_s)

        if obs.tick % self.control_stride == 0:
            sinr_e1 = obs.sinr_qin_s if self.cfg.e1_use_qin else obs.sinr_qout_s
            r_1, c_1, loss_base = self.e1.update(obs.t_s, sinr_e1)
            hom_ref_db = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_ref)
            r_2, c_2 = self.e2.update(
                obs.t_s, obs.d3d_s, obs.rsrp_meas_dbm, obs.serving,
                sinr_s_db=sinr_e1, r1_risk=r_1, hom_ref_db=hom_ref_db,
            )
            r_3, c_3 = self.e3.update(
                obs.t_s, obs.rsrp_meas_dbm, obs.serving,
                sinr_s_db=sinr_e1, r1_risk=r_1,
            )
            self.loss_base_hist.append(loss_base)

            if not self.cfg.enable_e1:
                c_1 = 0.0
            if not self.cfg.enable_e2:
                c_2 = 0.0
            if not self.cfg.enable_e3:
                c_3 = 0.0

            r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
            c_k = np.array([1.0, c_1, c_2, c_3], dtype=np.float64)

            if self.cfg.enable_g_hist and len(self.loss_base_hist) > 0:
                g_hist = math.exp(-self.cfg.mu_gate * float(np.mean(self.loss_base_hist)))
            else:
                g_hist = 1.0

            _, u_h, p_h = self.head_h.predict(r_k, c_k, g_hist, obs.t_s, obs.state, self.rng)
            _, u_t, p_t = self.head_t.predict(r_k, c_k, g_hist, obs.t_s, obs.state, self.rng)

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _Snapshot2D(
                        log_start_idx=self._log_base_idx + len(self._rsrp_log) - 1,
                        serving=obs.serving,
                        r_k=r_k,
                        c_k=c_k,
                        u_h=u_h,
                        p_h=p_h,
                        u_t=u_t,
                        p_t=p_t,
                    )
                )

            self._process_ready_snapshots()
            self.control_tick_count += 1

        hom = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_cmd)
        ttt = snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - self.head_t.a_cmd))
        return hom, ttt

    def get_diagnostics(self) -> dict[str, float]:
        denom = max(self.total_snapshots, 1)
        return {
            "total_snapshots": float(self.total_snapshots),
            "informative_ratio_h": float(self.informative_h / denom),
            "informative_ratio_t": float(self.informative_t / denom),
            "wH0": float(self.head_h.w[0]),
            "wH1": float(self.head_h.w[1]),
            "wH2": float(self.head_h.w[2]),
            "wH3": float(self.head_h.w[3]),
            "wT0": float(self.head_t.w[0]),
            "wT1": float(self.head_t.w[1]),
            "wT2": float(self.head_t.w[2]),
            "wT3": float(self.head_t.w[3]),
        }
