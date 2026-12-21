"""UA-HO-A2G online UE-side handover controller (Sections 3-10)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from algo.calibration import MonotonicCalibrator
from algo.experts import ExpertDwellE2, ExpertHoldE3, ExpertTrendE1
from algo.replay import evaluate_action_grid_hindsight
from configs.algorithm import UAHOConfig, action_to_hom_ttt
from sim.protocol import STATE_2, STATE_3, TickObservation


@dataclass
class _Snapshot:
    log_start_idx: int
    serving: int
    r_k: np.ndarray  # (4,)
    c_k: np.ndarray  # (4,)
    u_k: np.ndarray  # (4,)
    p_k: np.ndarray  # (4,)


class UAHOController:
    """UA-HO-A2G: 4-expert sleeping Hedge + Fixed Share + online PAV calibration + G_hist gate."""

    def __init__(
        self,
        cfg: UAHOConfig | None = None,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.noise_re_dbm = noise_re_dbm
        self.seed = seed

        self.control_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.replay_stride = max(1, int(round(self.cfg.replay_grid_ms / dt_sim_ms)))
        self.replay_steps = max(1, int(round(self.cfg.hindsight_delay_s * 1000.0 / self.cfg.replay_grid_ms)))

        self.e1 = ExpertTrendE1(self.cfg)
        self.e2 = ExpertDwellE2(self.cfg)
        self.e3 = ExpertHoldE3(self.cfg)
        self.calibrators = [
            MonotonicCalibrator(n_bins=self.cfg.n_calib_bins, beta=self.cfg.beta)
            for _ in range(3)
        ]
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.w = np.full(4, 0.25, dtype=np.float64)
        self.e1.reset_buffer()
        self.e2.reset_all()
        self.e3.reset_buffer()
        for cal in self.calibrators:
            cal.reset()

        self.loss_base_hist: deque[float] = deque(maxlen=self.cfg.g_hist_window_ticks)
        self.a_cmd = self.cfg.a_ref
        self.a_latch = self.cfg.a_ref
        self.control_tick_count = 0

        # Replay log on Δ_m grid (stored as Python lists, trimmed periodically)
        self._log_base_idx = 0
        self._rsrp_log: list[np.ndarray] = []
        self._serv_log: list[int] = []
        self._sinr_log: list[float] = []
        self._pending: deque[_Snapshot] = deque()

        # Diagnostics
        self.total_snapshots = 0
        self.informative_snapshots = 0

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        self.e1.reset_buffer()
        self.e2.reset_serving_buffer()
        self.e3.reset_buffer()

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None:
        self.e2.record_a3_trigger(d3d_at_trigger, is_ping_pong=is_ping_pong)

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

            a_grid, costs = evaluate_action_grid_hindsight(
                rsrp_win,
                serv_win,
                sinr_win,
                s0=snap.serving,
                cfg=self.cfg,
                noise_re_dbm=self.noise_re_dbm,
            )

            min_j = float(np.min(costs))
            max_j = float(np.max(costs))
            spread = max_j - min_j

            if self.cfg.enable_snapshot_filter and spread < self.cfg.min_spread_filter:
                continue

            self.informative_snapshots += 1
            opt_mask = costs <= (min_j + self.cfg.optimal_set_tol)
            opt_a = a_grid[opt_mask]
            lo = float(opt_a[0])
            hi = float(opt_a[-1])
            severity = min(1.0, spread / max(self.cfg.c_f, 1e-6))

            # Eq. (14)-(16): Sleeping Hedge + Fixed Share
            if self.cfg.use_cost_loss and spread > 1e-6:
                # Exact normalized counterfactual cost interpolated from the 21-point replay grid
                j_uk = np.interp(snap.u_k, a_grid, costs)
                losses = np.clip((j_uk - min_j) / spread, 0.0, 1.0)
            else:
                losses = np.maximum(0.0, np.maximum(lo - snap.u_k, snap.u_k - hi))
            l_hat = float(np.dot(snap.p_k, losses))

            exponents = self.cfg.eta * snap.c_k * severity * (l_hat - losses)
            exponents = np.clip(exponents, -20.0, 20.0)
            self.w = self.w * np.exp(exponents)
            w_sum = float(np.sum(self.w))
            if w_sum > 0.0 and math.isfinite(w_sum):
                self.w /= w_sum
            else:
                self.w = np.full(4, 0.25, dtype=np.float64)

            if self.cfg.enable_fixed_share:
                self.w = (1.0 - self.cfg.alpha) * self.w + self.cfg.alpha * 0.25

            # Eq. (17): Online monotonic calibration update (E1..E3)
            if self.cfg.enable_calibration:
                for k_idx in range(3):
                    if snap.c_k[k_idx + 1] > 0.0:
                        self.calibrators[k_idx].update(
                            float(snap.r_k[k_idx + 1]),
                            lo,
                            hi,
                            kernel_smooth=self.cfg.kernel_calib,
                        )

        # Trim consumed log prefix to keep memory bounded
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
        # 1. Record replay log on Δ_m = 40 ms grid
        if obs.tick % self.replay_stride == 0:
            self._rsrp_log.append(obs.rsrp_meas_dbm.copy())
            self._serv_log.append(obs.serving)
            self._sinr_log.append(obs.sinr_qout_s)

        # 2. Control decision every Δ_c = 200 ms
        if obs.tick % self.control_stride == 0:
            sinr_e1 = obs.sinr_qin_s if self.cfg.e1_use_qin else obs.sinr_qout_s
            r_1, c_1, loss_base = self.e1.update(obs.t_s, sinr_e1)
            r_2, c_2 = self.e2.update(obs.t_s, obs.d3d_s, obs.rsrp_meas_dbm, obs.serving)
            r_3, c_3 = self.e3.update(obs.t_s, obs.rsrp_meas_dbm, obs.serving)
            self.loss_base_hist.append(loss_base)

            if not self.cfg.enable_e1:
                c_1 = 0.0
            if not self.cfg.enable_e2:
                c_2 = 0.0
            if not self.cfg.enable_e3:
                c_3 = 0.0

            r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
            c_k = np.array([1.0, c_1, c_2, c_3], dtype=np.float64)

            if self.cfg.random_experts_sanity:
                u_1, u_2, u_3 = self.rng.random(3)
                u_k = np.array([self.cfg.a_ref, u_1, u_2, u_3], dtype=np.float64)
            elif self.cfg.enable_calibration:
                u_k = np.array(
                    [
                        self.cfg.a_ref,
                        self.calibrators[0].map(r_1),
                        self.calibrators[1].map(r_2),
                        self.calibrators[2].map(r_3),
                    ],
                    dtype=np.float64,
                )
            else:
                u_k = r_k.copy()

            # Eq. (10)-(11): Sleeping-expert mixing
            wc = self.w * c_k
            wc_sum = float(np.sum(wc))
            p_k = wc / wc_sum if wc_sum > 0.0 else np.array([1.0, 0.0, 0.0, 0.0])
            u_mix = float(np.dot(p_k, u_k))

            # Eq. (12)-(13): G_hist gate
            if self.cfg.enable_g_hist and len(self.loss_base_hist) > 0:
                mean_lb = float(np.mean(self.loss_base_hist))
                g_hist = math.exp(-self.cfg.mu_gate * mean_lb)
            else:
                g_hist = 1.0

            if obs.t_s < self.cfg.warmup_e0_s:
                a_raw = self.cfg.a_ref
            else:
                a_raw = self.cfg.a_ref + g_hist * (u_mix - self.cfg.a_ref)
            a_raw = max(0.0, min(1.0, a_raw))

            # State 2 latch on control variable a (a only increases -> HOM & TTT only decrease)
            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_cmd = max(a_raw, self.a_latch)
                self.a_latch = self.a_cmd
            else:
                self.a_cmd = a_raw
                self.a_latch = a_raw

            # Every 5 control ticks (1 s), record snapshot if not executing HO
            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _Snapshot(
                        log_start_idx=self._log_base_idx + len(self._rsrp_log) - 1,
                        serving=obs.serving,
                        r_k=r_k,
                        c_k=c_k,
                        u_k=u_k,
                        p_k=p_k,
                    )
                )

            self._process_ready_snapshots()
            self.control_tick_count += 1

        return action_to_hom_ttt(
            self.a_cmd,
            hom_min_db=self.cfg.hom_min_db,
            hom_max_db=self.cfg.hom_max_db,
            ttt_max_ms=self.cfg.ttt_max_ms,
            fix_ttt=self.cfg.fix_ttt,
            fixed_ttt_ms=self.cfg.fixed_ttt_ms,
        )

    def get_diagnostics(self) -> dict[str, float]:
        ratio = (
            self.informative_snapshots / self.total_snapshots
            if self.total_snapshots > 0
            else 0.0
        )
        return {
            "total_snapshots": float(self.total_snapshots),
            "informative_snapshots": float(self.informative_snapshots),
            "informative_ratio": float(ratio),
            "w0": float(self.w[0]),
            "w1": float(self.w[1]),
            "w2": float(self.w[2]),
            "w3": float(self.w[3]),
        }
