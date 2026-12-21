"""Baseline handover controllers: Static A3 (3GPP, set-1, set-5, grid) and Direct Hedge on grid a."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from algo.replay import evaluate_action_grid_hindsight
from configs.algorithm import (
    STATIC_GRID_HOM_DB,
    STATIC_GRID_TTT_MS,
    UAHOConfig,
    action_to_hom_ttt,
)
from sim.protocol import STATE_2, STATE_3, TickObservation


class StaticPolicy:
    """Fixed (HOM, TTT) Event A3 policy."""

    def __init__(self, hom_db: float = 2.0, ttt_ms: int = 160, name: str | None = None) -> None:
        self.hom_db = float(hom_db)
        self.ttt_ms = int(ttt_ms)
        self.name = name or f"A3({self.hom_db:g}dB,{self.ttt_ms}ms)"

    def reset(self, init_serving: int) -> None:
        pass

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        return self.hom_db, self.ttt_ms

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        pass

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None:
        pass


def baseline_3gpp_policy() -> StaticPolicy:
    """TR 36.777 baseline: A3 = 2 dB, TTT = 160 ms."""
    return StaticPolicy(hom_db=2.0, ttt_ms=160, name="3GPP_Baseline")


def baseline_set1_policy() -> StaticPolicy:
    """Benzaghta set-1 (low PP): A3 = 3 dB, TTT = 480 ms."""
    return StaticPolicy(hom_db=3.0, ttt_ms=480, name="Set1_LowPP")


def baseline_set5_policy() -> StaticPolicy:
    """Benzaghta set-5 (low HOF): A3 = -1 dB, TTT = 40 ms."""
    return StaticPolicy(hom_db=-1.0, ttt_ms=40, name="Set5_LowHOF")


def build_static_grid_policies() -> list[StaticPolicy]:
    """81-point static grid: A3 in {-1..3 step 0.5} x TTT in {40..480} (Section 10)."""
    return [
        StaticPolicy(hom_db=h, ttt_ms=t)
        for h in STATIC_GRID_HOM_DB
        for t in STATIC_GRID_TTT_MS
    ]


def build_spread_static_baselines(ttt_ms: int = 160) -> dict[str, StaticPolicy]:
    """Spread static A3 baselines across HOM in {2, 3, 5, 8} dB plus Set-1 and Set-5."""
    return {
        "A3_2dB_160ms": StaticPolicy(hom_db=2.0, ttt_ms=ttt_ms, name="A3(2dB,160ms)"),
        "A3_3dB_160ms": StaticPolicy(hom_db=3.0, ttt_ms=ttt_ms, name="A3(3dB,160ms)"),
        "A3_5dB_160ms": StaticPolicy(hom_db=5.0, ttt_ms=ttt_ms, name="A3(5dB,160ms)"),
        "A3_8dB_160ms": StaticPolicy(hom_db=8.0, ttt_ms=ttt_ms, name="A3(8dB,160ms)"),
        "Set1_3dB_480ms": baseline_set1_policy(),
        "Set5_-1dB_40ms": baseline_set5_policy(),
    }


@dataclass
class _DirectSnapshot:
    log_start_idx: int
    serving: int


class DirectHedgeController:
    """Baseline #2: Hedge + Fixed Share directly on the 21-point grid a (no experts)."""

    def __init__(
        self,
        cfg: UAHOConfig | None = None,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
    ) -> None:
        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.noise_re_dbm = noise_re_dbm
        self.a_grid = np.linspace(0.0, 1.0, self.cfg.replay_grid_points)
        self.control_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.replay_stride = max(1, int(round(self.cfg.replay_grid_ms / dt_sim_ms)))
        self.replay_steps = max(1, int(round(self.cfg.hindsight_delay_s * 1000.0 / self.cfg.replay_grid_ms)))
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        n = len(self.a_grid)
        # Center initial prior softly around a_ref so Direct_Hedge starts at (2 dB, 160 ms)
        # instead of uniform mean a=0.50 (4 dB, 320 ms) which handicapped it on RMa.
        prior = np.exp(-0.5 * ((self.a_grid - self.cfg.a_ref) / 0.12) ** 2)
        self.prior = prior / float(np.sum(prior))
        self.w = self.prior.copy()
        self.a_cmd = self.cfg.a_ref
        self.a_latch = self.cfg.a_ref
        self.control_tick_count = 0

        self._log_base_idx = 0
        self._rsrp_log: list[np.ndarray] = []
        self._serv_log: list[int] = []
        self._sinr_log: list[float] = []
        self._pending: deque[_DirectSnapshot] = deque()
        self.total_snapshots = 0
        self.informative_snapshots = 0

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        pass

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None:
        pass

    def _process_ready_snapshots(self) -> None:
        cur_log_end = self._log_base_idx + len(self._rsrp_log)
        n = len(self.a_grid)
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

            _, costs = evaluate_action_grid_hindsight(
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
            # Normalize losses to [0, 1] by spread, weighted by severity
            severity = min(1.0, spread / max(self.cfg.c_f, 1e-6))
            norm_loss = (costs - min_j) / max(spread, 1e-6)
            exponents = np.clip(-self.cfg.eta * severity * norm_loss, -20.0, 20.0)
            self.w = self.w * np.exp(exponents)
            w_sum = float(np.sum(self.w))
            if w_sum > 0.0 and math.isfinite(w_sum):
                self.w /= w_sum
            else:
                self.w = np.full(n, 1.0 / n, dtype=np.float64)

            if self.cfg.enable_fixed_share:
                self.w = (1.0 - self.cfg.alpha) * self.w + self.cfg.alpha * self.prior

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
            a_raw = self.cfg.a_ref if obs.t_s < self.cfg.warmup_e0_s else float(np.dot(self.w, self.a_grid))
            a_raw = max(0.0, min(1.0, a_raw))

            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_cmd = max(a_raw, self.a_latch)
                self.a_latch = self.a_cmd
            else:
                self.a_cmd = a_raw
                self.a_latch = a_raw

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _DirectSnapshot(
                        log_start_idx=self._log_base_idx + len(self._rsrp_log) - 1,
                        serving=obs.serving,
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
        ratio = self.informative_snapshots / self.total_snapshots if self.total_snapshots > 0 else 0.0
        return {
            "total_snapshots": float(self.total_snapshots),
            "informative_snapshots": float(self.informative_snapshots),
            "informative_ratio": float(ratio),
        }


class DirectHedge2DController:
    """Fair 2D Direct Hedge on the exact same 5x5 (HOM, TTT) grid as UAHO2DController.

    Supports anchoring prior at (a_h_ref, a_t_ref), e.g. (0.625, 0.9375) = (3 dB, 40 ms),
    for an apples-to-apples comparison against UA_HO_2D_Anc.
    """

    def __init__(
        self,
        cfg: UAHOConfig | None = None,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
        a_h_ref: float = 0.75,
        a_t_ref: float = 0.75,
    ) -> None:
        from algo.ua_ho_2d import DEFAULT_AH_GRID, DEFAULT_AT_GRID
        from configs.algorithm import snap_ttt_ms

        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.noise_re_dbm = noise_re_dbm
        self.a_h_ref = float(a_h_ref)
        self.a_t_ref = float(a_t_ref)
        self.ah_grid = DEFAULT_AH_GRID
        self.at_grid = DEFAULT_AT_GRID
        self._hom_grid_db = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.ah_grid)
        self._ttt_grid_ms = [snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - float(a))) for a in self.at_grid]
        self.control_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.replay_stride = max(1, int(round(self.cfg.replay_grid_ms / dt_sim_ms)))
        self.replay_steps = max(1, int(round(self.cfg.hindsight_delay_s * 1000.0 / self.cfg.replay_grid_ms)))
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        dh = (self.ah_grid[:, None] - self.a_h_ref) / 0.12
        dt = (self.at_grid[None, :] - self.a_t_ref) / 0.12
        prior = np.exp(-0.5 * (dh * dh + dt * dt))
        self.prior = prior / float(np.sum(prior))
        self.w = self.prior.copy()
        self.a_h_cmd = self.a_h_ref
        self.a_t_cmd = self.a_t_ref
        self.a_h_latch = self.a_h_ref
        self.a_t_latch = self.a_t_ref
        self.control_tick_count = 0

        self._log_base_idx = 0
        self._rsrp_log: list[np.ndarray] = []
        self._serv_log: list[int] = []
        self._sinr_log: list[float] = []
        self._pending: deque[_DirectSnapshot] = deque()
        self.total_snapshots = 0
        self.informative_snapshots = 0

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        pass

    def on_ho_complete(
        self, tick: int, old_serving: int, new_serving: int, d3d_at_trigger: float, is_ping_pong: bool
    ) -> None:
        pass

    def _process_ready_snapshots(self) -> None:
        from algo.replay import compute_replay_sinr_db, replay_single_action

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

            n_h, n_t = len(self.ah_grid), len(self.at_grid)
            cost_mat = np.empty((n_h, n_t), dtype=np.float64)
            for i in range(n_h):
                hom_i = float(self._hom_grid_db[i])
                for j in range(n_t):
                    rlf_c, hof_c, out_s, p_c, h_c = replay_single_action(
                        rsrp_win, sinr_mat, snap.serving, hom_i, self._ttt_grid_ms[j], self.cfg
                    )
                    cost_mat[i, j] = (
                        self.cfg.c_rlf * rlf_c
                        + self.cfg.c_hof * hof_c
                        + self.cfg.c_out * out_s
                        + self.cfg.c_p * p_c
                        + self.cfg.c_h * h_c
                    )

            min_j = float(np.min(cost_mat))
            max_j = float(np.max(cost_mat))
            spread = max_j - min_j
            if self.cfg.enable_snapshot_filter and spread < self.cfg.min_spread_filter:
                continue

            self.informative_snapshots += 1
            severity = min(1.0, spread / max(self.cfg.c_f, 1e-6))
            norm_loss = (cost_mat - min_j) / max(spread, 1e-6)
            self.w = self.w * np.exp(np.clip(-self.cfg.eta * severity * norm_loss, -20.0, 20.0))
            w_sum = float(np.sum(self.w))
            if w_sum > 0.0 and math.isfinite(w_sum):
                self.w /= w_sum
            else:
                self.w = self.prior.copy()

            if self.cfg.enable_fixed_share:
                self.w = (1.0 - self.cfg.alpha) * self.w + self.cfg.alpha * self.prior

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
        from configs.algorithm import snap_ttt_ms

        if obs.tick % self.replay_stride == 0:
            self._rsrp_log.append(obs.rsrp_meas_dbm.copy())
            self._serv_log.append(obs.serving)
            self._sinr_log.append(obs.sinr_qout_s)

        if obs.tick % self.control_stride == 0:
            if obs.t_s < self.cfg.warmup_e0_s:
                ah_raw, at_raw = self.a_h_ref, self.a_t_ref
            else:
                ah_raw = float(np.sum(np.sum(self.w, axis=1) * self.ah_grid))
                at_raw = float(np.sum(np.sum(self.w, axis=0) * self.at_grid))
            ah_raw = max(0.0, min(1.0, ah_raw))
            at_raw = max(0.0, min(1.0, at_raw))

            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_h_cmd = max(ah_raw, self.a_h_latch)
                self.a_t_cmd = max(at_raw, self.a_t_latch)
                self.a_h_latch, self.a_t_latch = self.a_h_cmd, self.a_t_cmd
            else:
                self.a_h_cmd, self.a_t_cmd = ah_raw, at_raw
                self.a_h_latch, self.a_t_latch = ah_raw, at_raw

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _DirectSnapshot(
                        log_start_idx=self._log_base_idx + len(self._rsrp_log) - 1,
                        serving=obs.serving,
                    )
                )

            self._process_ready_snapshots()
            self.control_tick_count += 1

        hom = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.a_h_cmd)
        ttt = snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - self.a_t_cmd))
        return hom, ttt
