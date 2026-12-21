"""Synergy 4-Expert UA-HO-A2G controller (frozen from dev lab).

Architecture:
  - E0: Calm interior prior (3.0 dB, 40 ms)
  - E1: Serving SINR_Qin collapse predictor (0.8 s OLS) on HOM & TTT
  - E2_TTT: 57-cell Herfindahl concentration (r_2 = 1 / N_eff, c_2_T = (1 - r_1)(1 - r_2)) acting strictly on TTT head
  - E3: 3GPP UE Mobility-History anti-return-bounce specialist (prev_serving within MTS = 1 s)
  - Learning: FSSW97 mass-conserving sleeping-expert Hedge + exact actual-HOM slice replay on head_t
"""
from __future__ import annotations

import math
import numpy as np

from algo.experts import norm_cdf
from algo.replay import compute_replay_sinr_db, replay_single_action
from algo.ua_ho_2d import UAHO2DController, _Snapshot2D
from configs.algorithm import UAHOConfig, snap_ttt_ms
from sim.protocol import STATE_3


class SynergyUAHOController(UAHO2DController):
    """Base FSSW97 + E1/E3 Synergy controller (kept for backward compatibility with run_e3_confirm_n60.py)."""

    def __init__(
        self,
        cfg: UAHOConfig,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
        seed: int = 0,
        a_h_ref: float = 0.625,
        a_t_ref: float = 0.9375,
        use_e1: bool = True,
        use_e2: bool = True,
        use_e3: bool = True,
        gate_mode: bool = True,
    ) -> None:
        self.use_e1 = use_e1
        self.use_e2 = use_e2
        self.use_e3 = use_e3
        self.gate_mode = gate_mode
        super().__init__(
            cfg,
            dt_sim_ms=dt_sim_ms,
            noise_re_dbm=noise_re_dbm,
            seed=seed,
            a_h_ref=a_h_ref,
            a_t_ref=a_t_ref,
            use_g_hist_t=False,
        )

    def reset(self, init_serving: int) -> None:
        super().reset(init_serving)
        self.prev_serving = -1
        self.prev2_serving = -1
        self.last_ho_t = -100.0
        self.rho_buf: list[float] = []
        self.isr_buf: list[float] = []

    def on_serving_change(self, tick: int, old_s: int, new_s: int, reason: str) -> None:
        super().on_serving_change(tick, old_s, new_s, reason)
        if reason == "ho_complete":
            self.prev2_serving = self.prev_serving
            self.prev_serving = int(old_s)
            self.last_ho_t = tick * (self.dt_sim_ms / 1000.0)
        else:
            self.prev_serving = -1
            self.prev2_serving = -1

    def _fssw_update(self, head, grid, marg_costs, r_k, c_k, u_k, p_k, u2_cap: float | None = None) -> None:
        min_j = float(np.min(marg_costs))
        max_j = float(np.max(marg_costs))
        spread = max_j - min_j
        if self.cfg.enable_snapshot_filter and spread < self.cfg.min_spread_filter:
            return
        opt_mask = marg_costs <= (min_j + self.cfg.optimal_set_tol)
        opt_a = grid[opt_mask]
        lo, hi = float(opt_a[0]), float(opt_a[-1])
        severity = min(1.0, spread / max(self.cfg.c_f, 1e-6))
        j_uk = np.interp(u_k, grid, marg_costs)
        losses = np.clip((j_uk - min_j) / max(spread, 1e-6), 0.0, 1.0)

        act_mask = np.array([1.0, float(self.use_e1), float(self.use_e2), float(self.use_e3)])
        w_on = head.w * c_k
        w_off = head.w * (1.0 - c_k)
        s_on = float(np.sum(w_on))
        if s_on > 1e-12:
            exps = np.clip(-self.cfg.eta * severity * (losses - float(np.min(losses))), -20.0, 0.0)
            w_on_new = w_on * np.exp(exps)
            z = float(np.sum(w_on_new))
            if z > 0.0:
                w_on_new = s_on * (w_on_new / z)
            head.w = w_off + w_on_new
        if self.cfg.enable_fixed_share:
            unif = act_mask / float(np.sum(act_mask))
            alpha_k = self.cfg.alpha * c_k
            head.w = (1.0 - alpha_k) * head.w + alpha_k * unif
            head.w /= float(np.sum(head.w))

        for k_idx in range(3):
            if c_k[k_idx + 1] > 0.05:
                hi_eff = min(hi, u2_cap) if (k_idx == 1 and u2_cap is not None) else hi
                lo_eff = min(lo, hi_eff)
                head.calibrators[k_idx].update(float(r_k[k_idx + 1]), lo_eff, hi_eff, kernel_smooth=self.cfg.kernel_calib)
                if k_idx == 1 and u2_cap is not None:
                    head.calibrators[k_idx].g = np.minimum(head.calibrators[k_idx].g, u2_cap)

    def _process_ready_snapshots(self) -> None:
        cur_log_end = self._log_base_idx + len(self._rsrp_log)
        while self._pending and (cur_log_end - self._pending[0].log_start_idx) >= self.replay_steps:
            snap = self._pending.popleft()
            rs = snap.log_start_idx - self._log_base_idx
            re = rs + self.replay_steps
            if rs < 0 or re > len(self._rsrp_log):
                continue
            self.total_snapshots += 1
            rw = np.asarray(self._rsrp_log[rs:re], dtype=np.float64)
            sw = np.asarray(self._serv_log[rs:re], dtype=np.int64)
            siw = np.asarray(self._sinr_log[rs:re], dtype=np.float64)
            smat = compute_replay_sinr_db(rw, sw, siw, noise_re_dbm=self.noise_re_dbm)
            cm = np.empty((len(self.ah_grid), len(self.at_grid)))
            for i, hi in enumerate(self._hom_grid_db):
                for j, tj in enumerate(self._ttt_grid_ms):
                    rlf, hof, out_s, pp, ho = replay_single_action(rw, smat, snap.serving, float(hi), tj, self.cfg)
                    cm[i, j] = (
                        self.cfg.c_rlf * rlf
                        + self.cfg.c_hof * hof
                        + self.cfg.c_out * out_s
                        + self.cfg.c_p * pp
                        + self.cfg.c_h * ho
                    )
            self._fssw_update(self.head_h, self.ah_grid, cm.min(axis=1), snap.r_k, snap.c_k, snap.u_h, snap.p_h, u2_cap=0.78)
            self._fssw_update(self.head_t, self.at_grid, cm.min(axis=0), snap.r_k, snap.c_k, snap.u_t, snap.p_t)
        if self._pending:
            kf = self._pending[0].log_start_idx - self._log_base_idx
        else:
            kf = max(0, len(self._rsrp_log) - self.replay_steps)
        if kf > 256:
            del self._rsrp_log[:kf]
            del self._serv_log[:kf]
            del self._sinr_log[:kf]
            self._log_base_idx += kf

    def step(self, obs) -> tuple[float, int]:
        if obs.tick % self.replay_stride == 0:
            self._rsrp_log.append(obs.rsrp_meas_dbm.copy())
            self._serv_log.append(obs.serving)
            self._sinr_log.append(obs.sinr_qout_s)

        if obs.tick % self.control_stride == 0:
            sinr_e1 = obs.sinr_qin_s if self.cfg.e1_use_qin else obs.sinr_qout_s
            r_1, c_1, loss_base = self.e1.update(obs.t_s, sinr_e1)
            self.loss_base_hist.append(loss_base)
            if not self.use_e1:
                r_1, c_1 = self.cfg.a_ref, 0.0

            rsrp = obs.rsrp_meas_dbm
            serv = obs.serving
            p_rel = np.power(10.0, (rsrp - float(np.max(rsrp))) / 10.0)
            p_s = float(p_rel[serv])
            p_non = max(float(np.sum(p_rel)) - p_s, 1e-30)
            n_eff_non = (p_non * p_non) / max(float(np.sum(np.delete(p_rel, serv) ** 2)), 1e-30)

            gamma_s = 10.0 ** (float(sinr_e1) / 10.0)
            m_interf_db = 10.0 * math.log10(max(1.0 / max(gamma_s, 1e-6), 1e-6)) + 10.0 * math.log10(max(n_eff_non / 2.0, 0.5))
            self.isr_buf.append(m_interf_db)
            if len(self.isr_buf) > 5:
                self.isr_buf.pop(0)
            m_bar_db = float(np.mean(self.isr_buf))

            exposure = norm_cdf((m_bar_db - 4.0) / 3.0)
            r_2 = 0.65 + 0.35 * exposure
            c_2 = exposure if self.use_e2 else 0.0

            masked = rsrp.copy()
            masked[serv] = -1e9
            j_best = int(np.argmax(masked))
            t_soj = obs.t_s - self.last_ho_t
            mts_s = self.cfg.t_pp_ms / 1000.0
            is_return_bounce = (j_best == self.prev_serving) and (t_soj < mts_s)
            if self.use_e3 and is_return_bounce and (not obs.t310_running) and (obs.sinr_qout_s > -7.2):
                r_3 = 0.05
                c_3 = 1.0 - max(0.0, min(1.0, t_soj / mts_s))
            else:
                r_3 = 0.5
                c_3 = 0.0

            if not self.use_e1 and not self.use_e2 and not self.use_e3:
                r_k = np.array([self.cfg.a_ref, self.cfg.a_ref, self.cfg.a_ref, self.cfg.a_ref], dtype=np.float64)
                c_k_norm = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                c_k_learn = c_k_norm.copy()
                g_hist = 1.0
            elif not self.gate_mode:
                r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
                c_k_norm = np.array([1.0, float(self.use_e1), float(self.use_e2), float(self.use_e3)], dtype=np.float64)
                c_k_learn = c_k_norm.copy()
                g_hist = math.exp(-self.cfg.mu_gate * float(np.mean(self.loss_base_hist))) if self.loss_base_hist else 1.0
            else:
                hazard = max(r_1 if self.use_e1 else 0.0, 0.8 * c_2)
                c_0 = (1.0 - 0.90 * c_3) * (1.0 - 0.75 * hazard)
                c_1_eff = c_1 * (1.0 - 0.90 * c_3)
                c_2_eff = 1.5 * c_2 * (1.0 - 0.90 * c_3) * (1.0 - 0.5 * (r_1 if self.use_e1 else 0.0))
                c_3_eff = 4.0 * c_3
                r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
                c_k_norm = np.array([max(0.05, c_0), c_1_eff, c_2_eff, c_3_eff], dtype=np.float64)
                c_k_learn = np.minimum(1.0, c_k_norm)
                g_raw = math.exp(-self.cfg.mu_gate * float(np.mean(self.loss_base_hist))) if self.loss_base_hist else 1.0
                urgency = max(hazard, c_3)
                g_hist = g_raw + urgency * (1.0 - g_raw)

            _, u_h, p_h = self.head_h.predict(r_k, c_k_norm, g_hist, obs.t_s, obs.state, self.rng)
            if self.use_e2 and u_h[2] > 0.78:
                u_h[2] = 0.78
                u_mix_h = float(np.dot(p_h, u_h))
                a_raw_h = self.head_h.a_ref if obs.t_s < self.cfg.warmup_e0_s else (self.head_h.a_ref + g_hist * (u_mix_h - self.head_h.a_ref))
                a_raw_h = max(0.0, min(1.0, a_raw_h))
                if self.cfg.enable_state2_latch and obs.state == 2:
                    self.head_h.a_cmd = max(a_raw_h, self.head_h.a_latch)
                    self.head_h.a_latch = self.head_h.a_cmd
                else:
                    self.head_h.a_cmd = a_raw_h
                    self.head_h.a_latch = a_raw_h

            _, u_t, p_t = self.head_t.predict(r_k, c_k_norm, g_hist, obs.t_s, obs.state, self.rng)

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _Snapshot2D(
                        self._log_base_idx + len(self._rsrp_log) - 1,
                        obs.serving,
                        r_k,
                        c_k_learn,
                        u_h,
                        p_h,
                        u_t,
                        p_t,
                    )
                )
            self._process_ready_snapshots()
            self.control_tick_count += 1

        hom = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_cmd)
        ttt = snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - self.head_t.a_cmd))
        return hom, ttt


class SynergyE2TTTController(SynergyUAHOController):
    """Frozen 4-expert Synergy controller where E2 (57-cell Herfindahl 1/N_eff) acts strictly on head_t (TTT),
    with optional actual-HOM slice replay on head_t (slice_t=True)."""

    def __init__(
        self,
        cfg: UAHOConfig,
        dt_sim_ms: int = 10,
        noise_re_dbm: float = -122.7815125,
        seed: int = 0,
        a_h_ref: float = 0.625,
        a_t_ref: float = 0.9375,
        use_e1: bool = True,
        use_e2: bool = True,
        use_e3: bool = True,
        slice_t: bool = True,
    ) -> None:
        self.slice_t = slice_t
        super().__init__(
            cfg,
            dt_sim_ms=dt_sim_ms,
            noise_re_dbm=noise_re_dbm,
            seed=seed,
            a_h_ref=a_h_ref,
            a_t_ref=a_t_ref,
            use_e1=use_e1,
            use_e2=use_e2,
            use_e3=use_e3,
        )

    def reset(self, init_serving: int) -> None:
        super().reset(init_serving)
        self._snap_hom: dict[int, float] = {}
        self._snap_ct: dict[int, np.ndarray] = {}

    def _process_ready_snapshots(self) -> None:
        cur_log_end = self._log_base_idx + len(self._rsrp_log)
        while self._pending and (cur_log_end - self._pending[0].log_start_idx) >= self.replay_steps:
            snap = self._pending.popleft()
            hom_played = self._snap_hom.pop(snap.log_start_idx, 3.0)
            c_t_learn = self._snap_ct.pop(snap.log_start_idx, snap.c_k)
            rs = snap.log_start_idx - self._log_base_idx
            re = rs + self.replay_steps
            if rs < 0 or re > len(self._rsrp_log):
                continue
            self.total_snapshots += 1
            rw = np.asarray(self._rsrp_log[rs:re], dtype=np.float64)
            sw = np.asarray(self._serv_log[rs:re], dtype=np.int64)
            siw = np.asarray(self._sinr_log[rs:re], dtype=np.float64)
            smat = compute_replay_sinr_db(rw, sw, siw, noise_re_dbm=self.noise_re_dbm)
            cm = np.empty((len(self.ah_grid), len(self.at_grid)))
            for i, hi in enumerate(self._hom_grid_db):
                for j, tj in enumerate(self._ttt_grid_ms):
                    rlf, hof, out_s, pp, ho = replay_single_action(rw, smat, snap.serving, float(hi), tj, self.cfg)
                    cm[i, j] = (
                        self.cfg.c_rlf * rlf
                        + self.cfg.c_hof * hof
                        + self.cfg.c_out * out_s
                        + self.cfg.c_p * pp
                        + self.cfg.c_h * ho
                    )
            marg_h = cm.min(axis=1)
            if self.slice_t:
                marg_t = np.empty(len(self.at_grid))
                for j, tj in enumerate(self._ttt_grid_ms):
                    rlf, hof, out_s, pp, ho = replay_single_action(rw, smat, snap.serving, float(hom_played), tj, self.cfg)
                    marg_t[j] = (
                        self.cfg.c_rlf * rlf
                        + self.cfg.c_hof * hof
                        + self.cfg.c_out * out_s
                        + self.cfg.c_p * pp
                        + self.cfg.c_h * ho
                    )
            else:
                marg_t = cm.min(axis=0)
            self._fssw_update(self.head_h, self.ah_grid, marg_h, snap.r_k, snap.c_k, snap.u_h, snap.p_h, u2_cap=None)
            self._fssw_update(self.head_t, self.at_grid, marg_t, snap.r_k, c_t_learn, snap.u_t, snap.p_t, u2_cap=None)
        if self._pending:
            kf = self._pending[0].log_start_idx - self._log_base_idx
        else:
            kf = max(0, len(self._rsrp_log) - self.replay_steps)
        if kf > 256:
            del self._rsrp_log[:kf]
            del self._serv_log[:kf]
            del self._sinr_log[:kf]
            self._log_base_idx += kf

    def step(self, obs) -> tuple[float, int]:
        if obs.tick % self.replay_stride == 0:
            self._rsrp_log.append(obs.rsrp_meas_dbm.copy())
            self._serv_log.append(obs.serving)
            self._sinr_log.append(obs.sinr_qout_s)

        if obs.tick % self.control_stride == 0:
            sinr_e1 = obs.sinr_qin_s if self.cfg.e1_use_qin else obs.sinr_qout_s
            r_1, c_1, loss_base = self.e1.update(obs.t_s, sinr_e1)
            self.loss_base_hist.append(loss_base)
            if not self.use_e1:
                r_1, c_1 = self.cfg.a_ref, 0.0

            rsrp = obs.rsrp_meas_dbm
            serv = obs.serving
            p_rel = np.power(10.0, (rsrp - float(np.max(rsrp))) / 10.0)
            s1 = float(np.sum(p_rel))
            s2 = float(np.sum(p_rel * p_rel))
            r_2 = max(0.0, min(1.0, s2 / max(s1 * s1, 1e-30)))
            c_2_t = ((1.0 - r_1) * (1.0 - r_2)) if self.use_e2 else 0.0

            masked = rsrp.copy()
            masked[serv] = -1e9
            j_best = int(np.argmax(masked))
            t_soj = obs.t_s - self.last_ho_t
            mts_s = self.cfg.t_pp_ms / 1000.0
            is_return_bounce = (j_best == self.prev_serving) and (t_soj < mts_s)
            if self.use_e3 and is_return_bounce and (not obs.t310_running) and (obs.sinr_qout_s > -7.2):
                r_3 = 0.05
                c_3 = 1.0 - max(0.0, min(1.0, t_soj / mts_s))
            else:
                r_3 = 0.5
                c_3 = 0.0

            if not self.use_e1 and not self.use_e2 and not self.use_e3:
                r_k = np.array([self.cfg.a_ref, self.cfg.a_ref, self.cfg.a_ref, self.cfg.a_ref], dtype=np.float64)
                c_h_norm = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                c_t_norm = c_h_norm.copy()
                c_h_learn = c_h_norm.copy()
                c_t_learn = c_h_norm.copy()
                g_hist = 1.0
            else:
                r1_eff = r_1 if self.use_e1 else 0.0
                c_0_h = (1.0 - 0.90 * c_3) * (1.0 - 0.75 * r1_eff)
                c_1_h = c_1 * (1.0 - 0.90 * c_3)
                c_3_h = 4.0 * c_3
                c_h_norm = np.array([max(0.05, c_0_h), c_1_h, 0.0, c_3_h], dtype=np.float64)
                c_h_learn = np.minimum(1.0, c_h_norm)

                c_0_t = (1.0 - 0.90 * c_3) * (1.0 - 0.75 * r1_eff) * (1.0 - 0.75 * c_2_t)
                c_1_t = c_1 * (1.0 - 0.90 * c_3) * (1.0 - 0.50 * c_2_t)
                c_2_t_eff = 2.0 * c_2_t * (1.0 - 0.90 * c_3)
                c_t_norm = np.array([max(0.05, c_0_t), c_1_t, c_2_t_eff, c_3_h], dtype=np.float64)
                c_t_learn = np.minimum(1.0, c_t_norm)

                r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
                g_raw = math.exp(-self.cfg.mu_gate * float(np.mean(self.loss_base_hist))) if self.loss_base_hist else 1.0
                urgency = max(r1_eff, c_3)
                g_hist = g_raw + urgency * (1.0 - g_raw)

            _, u_h, p_h = self.head_h.predict(r_k, c_h_norm, g_hist, obs.t_s, obs.state, self.rng)
            _, u_t, p_t = self.head_t.predict(r_k, c_t_norm, g_hist, obs.t_s, obs.state, self.rng)

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                idx = self._log_base_idx + len(self._rsrp_log) - 1
                self._pending.append(_Snapshot2D(idx, obs.serving, r_k, c_h_learn, u_h, p_h, u_t, p_t))
                self._snap_hom[idx] = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_cmd)
                self._snap_ct[idx] = c_t_learn
            self._process_ready_snapshots()
            self.control_tick_count += 1

        hom = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_cmd)
        ttt = snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - self.head_t.a_cmd))
        return hom, ttt
