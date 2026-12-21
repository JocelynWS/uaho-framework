"""Four UA-HO-A2G experts: E0 baseline, E1 trend, E2 dwell (TA), E3 hold (Section 5)."""

from __future__ import annotations

import math
from collections import deque
from typing import Tuple
import numpy as np

from configs.algorithm import UAHOConfig


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ols_predict(
    t: np.ndarray,
    y: np.ndarray,
    t_pred: float,
    sd_floor: float = 1.0,
) -> Tuple[float, float, float, float, float]:
    """Ordinary least squares linear regression on (t, y).

    Returns:
        (y_pred, sd_pred, slope, sd_slope, sd_resid)
    """
    n = len(y)
    if n == 0:
        return 0.0, sd_floor, 0.0, sd_floor, sd_floor
    if n == 1:
        return float(y[0]), sd_floor, 0.0, sd_floor, sd_floor

    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    dt = t - t_mean
    dy = y - y_mean
    sxx = float(np.dot(dt, dt))

    if sxx <= 1e-12:
        sd_res = max(float(np.std(y, ddof=1)) if n > 1 else sd_floor, sd_floor)
        return y_mean, sd_res, 0.0, sd_floor, sd_res

    slope = float(np.dot(dt, dy) / sxx)
    intercept = y_mean - slope * t_mean
    y_hat = intercept + slope * t
    resid = y - y_hat
    dof = max(n - 2, 1)
    s2 = float(np.dot(resid, resid) / dof)

    y_pred = intercept + slope * t_pred
    pred_var = s2 * (1.0 + 1.0 / n + ((t_pred - t_mean) ** 2) / sxx)
    sd_pred = max(math.sqrt(max(pred_var, 0.0)), sd_floor)
    sd_slope = math.sqrt(max(s2 / sxx, 0.0))
    sd_resid = math.sqrt(max(s2, 0.0))
    return y_pred, sd_pred, slope, sd_slope, sd_resid


class ExpertTrendE1:
    """E1: Predicts whether serving SINR will drop below Q_in at t + T_h (Eq. 3)."""

    def __init__(self, cfg: UAHOConfig) -> None:
        self.cfg = cfg
        self.win = cfg.e1_n_w if cfg.e1_n_w is not None else cfg.n_w
        self.times: deque[float] = deque(maxlen=self.win)
        self.sinrs: deque[float] = deque(maxlen=self.win)
        self.last_sinr_pred_next: float | None = None

    def reset_buffer(self) -> None:
        self.times.clear()
        self.sinrs.clear()
        self.last_sinr_pred_next = None

    def update(self, t_s: float, sinr_s_db: float) -> Tuple[float, float, float]:
        """Push observation and return (r_1, c_1, loss_base_db)."""
        loss_base = 0.0
        if self.last_sinr_pred_next is not None:
            loss_base = max(0.0, self.last_sinr_pred_next - sinr_s_db)

        self.times.append(t_s)
        self.sinrs.append(sinr_s_db)

        n = len(self.sinrs)
        c_1 = min(1.0, n / float(self.win))

        t_arr = np.asarray(self.times, dtype=np.float64)
        y_arr = np.asarray(self.sinrs, dtype=np.float64)
        sinr_pred_th, sd_pred, _, _, _ = ols_predict(
            t_arr,
            y_arr,
            t_pred=t_s + self.cfg.t_h_s,
            sd_floor=self.cfg.sd_floor_db,
        )
        # Prediction for next control tick (for G_hist loss_base Eq. 12)
        dt_c = self.cfg.control_period_ms / 1000.0
        sinr_pred_next, _, _, _, _ = ols_predict(
            t_arr,
            y_arr,
            t_pred=t_s + dt_c,
            sd_floor=self.cfg.sd_floor_db,
        )
        self.last_sinr_pred_next = sinr_pred_next

        r_1 = norm_cdf((self.cfg.q_in_db - sinr_pred_th) / sd_pred)
        return r_1, c_1, loss_base


class ExpertDwellE2:
    """E2: Estimates handover urgency from TA dwell time ('ta') or serving RSRP drop + crowding ('rsrp_crowd')."""

    def __init__(self, cfg: UAHOConfig) -> None:
        self.cfg = cfg
        self.times: deque[float] = deque(maxlen=cfg.dwell_window_ticks)
        self.dists: deque[float] = deque(maxlen=cfg.dwell_window_ticks)
        self.d_edge_samples: deque[float] = deque(maxlen=cfg.d_edge_max_samples)
        # Buffers for smooth RRM-only mode ("rsrp_crowd") and V2 ("target_dom")
        crowd_win = cfg.e1_n_w if cfg.e1_n_w is not None else cfg.n_w
        self.crowd_win = crowd_win
        self.rsrp_times: deque[float] = deque(maxlen=crowd_win)
        self.rsrp_vals: deque[float] = deque(maxlen=crowd_win)
        self.dom_best_ids: deque[int] = deque(maxlen=crowd_win)
        self.dom_gap12: deque[float] = deque(maxlen=crowd_win)

    def reset_all(self) -> None:
        self.times.clear()
        self.dists.clear()
        self.d_edge_samples.clear()
        self.rsrp_times.clear()
        self.rsrp_vals.clear()
        self.dom_best_ids.clear()
        self.dom_gap12.clear()

    def reset_serving_buffer(self) -> None:
        self.times.clear()
        self.dists.clear()
        self.rsrp_times.clear()
        self.rsrp_vals.clear()
        self.dom_best_ids.clear()
        self.dom_gap12.clear()

    def _quantize_d(self, d3d_m: float) -> float:
        if not self.cfg.quantize_ta:
            return d3d_m
        step = self.cfg.ta_step_m
        return round(d3d_m / step) * step

    def record_a3_trigger(self, d3d_at_trigger: float, is_ping_pong: bool) -> None:
        """Record non-ping-pong A3 trigger distance for online d_edge estimation."""
        if not is_ping_pong:
            self.d_edge_samples.append(self._quantize_d(d3d_at_trigger))

    def update(
        self,
        t_s: float,
        d3d_s_m: float,
        rsrp_meas_dbm: np.ndarray | None = None,
        serving: int = 0,
        sinr_s_db: float | None = None,
        r1_risk: float | None = None,
        hom_ref_db: float = 3.0,
    ) -> Tuple[float, float]:
        """Push TA / RSRP observation and return (r_2, c_2)."""
        if self.cfg.e2_mode == "n_eff" and rsrp_meas_dbm is not None:
            # Herfindahl Cell Concentration H = 1 / N_eff = sum(p_j^2) in (0, 1]:
            # Many equal interfering cells (N_eff high -> r_2 low) => brake chaotic bouncing (higher HOM);
            # Clear dominant cell (N_eff low -> r_2 high) => safe for prompt HO.
            # Continuous confidence c_2 = 1 - r_1 (zero magic constants, zero hard if-thresholds).
            p_lin = np.power(10.0, (rsrp_meas_dbm - float(np.max(rsrp_meas_dbm))) / 10.0)
            s1 = float(np.sum(p_lin))
            s2 = float(np.sum(p_lin * p_lin))
            r_2 = max(0.0, min(1.0, s2 / max(s1 * s1, 1e-30)))
            if not self.cfg.v2_event_gate:
                return r_2, 1.0
            p_surv = (1.0 - float(r1_risk)) if r1_risk is not None else 1.0
            return r_2, max(0.0, min(1.0, p_surv))

        if self.cfg.e2_mode == "target_sinr" and rsrp_meas_dbm is not None and sinr_s_db is not None:
            # Pull Expert (E2_SINR): Estimated target-cell SINR gain from standard RSRP + serving SINR
            # P_tot + N = P_s * (1 + 1 / SINR_s); SINR_j* = P_j* / ((P_tot + N) - P_j*)
            rsrp_s = float(rsrp_meas_dbm[serving])
            masked = rsrp_meas_dbm.copy()
            masked[serving] = -1e9
            rsrp_t = float(np.max(masked))

            p_s = 10.0 ** (rsrp_s / 10.0)
            p_t = 10.0 ** (rsrp_t / 10.0)
            sinr_s_lin = 10.0 ** (float(sinr_s_db) / 10.0)
            p_tot_plus_n = p_s * (1.0 + 1.0 / max(sinr_s_lin, 1e-12))
            denom = max(p_tot_plus_n - p_t, 1e-18 * p_s)
            sinr_t_db = 10.0 * math.log10(max(p_t / denom, 1e-12))

            gain_db = sinr_t_db - float(sinr_s_db)
            href = max(hom_ref_db, 1.0)
            # Zero magic constants: centered at HOM_ref, scaled by sqrt(2) * sigma_RSRP (1.22 dB)
            r_2 = norm_cdf((gain_db - href) / (math.sqrt(2.0) * 1.22))
            return r_2, 1.0

        if self.cfg.e2_mode == "target_dom_soft" and rsrp_meas_dbm is not None:
            # Continuous-Confidence Target Dominance (zero hard if-thresholds, zero magic constants)
            masked = rsrp_meas_dbm.copy()
            masked[serving] = -1e9
            top2_idx = np.argpartition(masked, -2)[-2:]
            if masked[top2_idx[1]] >= masked[top2_idx[0]]:
                j1, j2 = int(top2_idx[1]), int(top2_idx[0])
            else:
                j1, j2 = int(top2_idx[0]), int(top2_idx[1])
            gap12 = max(0.0, float(masked[j1] - masked[j2]))
            self.dom_best_ids.append(j1)
            self.dom_gap12.append(gap12)
            n = len(self.dom_best_ids)
            pers = sum(1 for cid in self.dom_best_ids if cid == j1) / float(n)
            mean_gap = float(np.mean(self.dom_gap12))
            href = max(hom_ref_db, 1.0)
            r_2 = pers * (mean_gap / (mean_gap + href))
            p_surv = (1.0 - float(r1_risk)) if r1_risk is not None else 1.0
            edge_gap = float(rsrp_meas_dbm[serving]) - float(masked[j1])
            p_edge = norm_cdf((href - edge_gap) / 1.22)
            c_2 = min(1.0, n / float(self.crowd_win)) * max(0.0, min(1.0, p_surv)) * p_edge
            return r_2, c_2

        if self.cfg.e2_mode == "target_dom" and rsrp_meas_dbm is not None:
            # V2 Sleeping-Expert: Target Dominance & Same-Cell Persistence
            # Wakes ONLY near cell edge (serving - best_neighbor < 4 dB) when serving SINR > Q_in.
            masked = rsrp_meas_dbm.copy()
            masked[serving] = -1e9
            top2_idx = np.argpartition(masked, -2)[-2:]
            if masked[top2_idx[1]] >= masked[top2_idx[0]]:
                j1, j2 = int(top2_idx[1]), int(top2_idx[0])
            else:
                j1, j2 = int(top2_idx[0]), int(top2_idx[1])
            gap12 = max(0.0, float(masked[j1] - masked[j2]))
            self.dom_best_ids.append(j1)
            self.dom_gap12.append(gap12)
            n = len(self.dom_best_ids)
            pers = sum(1 for cid in self.dom_best_ids if cid == j1) / float(n)
            mean_gap = float(np.mean(self.dom_gap12))
            dom = 1.0 - math.exp(-mean_gap / 3.0)
            r_2 = pers * (0.35 + 0.65 * dom)

            c_2 = min(1.0, n / float(self.crowd_win))
            if self.cfg.v2_event_gate:
                sinr_safe = (sinr_s_db is None) or (sinr_s_db > self.cfg.q_in_db)
                edge_gap = float(rsrp_meas_dbm[serving]) - float(masked[j1])
                if (not sinr_safe) or (edge_gap >= 4.0):
                    return r_2, 0.0
            return r_2, c_2

        if self.cfg.e2_mode == "rsrp_crowd" and rsrp_meas_dbm is not None:
            rsrp_s = float(rsrp_meas_dbm[serving])
            self.rsrp_times.append(t_s)
            self.rsrp_vals.append(rsrp_s)
            n = len(self.rsrp_vals)
            c_2 = min(1.0, n / float(self.crowd_win))

            t_arr = np.asarray(self.rsrp_times, dtype=np.float64)
            y_arr = np.asarray(self.rsrp_vals, dtype=np.float64)
            _, _, slope_db_s, _, _ = ols_predict(t_arr, y_arr, t_pred=t_s, sd_floor=0.5)
            drop_score = norm_cdf((-slope_db_s - 1.0) / 3.0)

            neighbors = np.delete(rsrp_meas_dbm, serving)
            n_close = float(np.sum(neighbors >= (rsrp_s - 6.0)))
            crowd_score = min(1.0, n_close / 5.0)
            r_2 = 0.65 * drop_score + 0.35 * crowd_score
            return r_2, c_2

        d_s = self._quantize_d(d3d_s_m)
        self.times.append(t_s)
        self.dists.append(d_s)

        if len(self.dists) < 3 or len(self.d_edge_samples) < self.cfg.d_edge_min_samples:
            return 0.5, 0.0

        t_arr = np.asarray(self.times, dtype=np.float64)
        d_arr = np.asarray(self.dists, dtype=np.float64)
        _, _, v_out, sd_v, sd_d = ols_predict(t_arr, d_arr, t_pred=t_s, sd_floor=1e-3)

        if v_out < self.cfg.v_out_min_mps:
            return 0.5, 0.0

        edge_arr = np.asarray(self.d_edge_samples, dtype=np.float64)
        d_edge = float(np.quantile(edge_arr, self.cfg.d_edge_quantile))
        ta_quant_sd = self.cfg.ta_step_m / math.sqrt(12.0) if self.cfg.quantize_ta else 1.0
        sd_e = max(float(np.std(edge_arr, ddof=1)) if len(edge_arr) > 1 else ta_quant_sd, ta_quant_sd)

        mu_t = (d_edge - d_s) / v_out
        sd_t_sq = (sd_e * sd_e + sd_d * sd_d) / (v_out * v_out) + (mu_t * mu_t * sd_v * sd_v) / (v_out * v_out)
        sd_t = max(math.sqrt(max(sd_t_sq, 0.0)), 1e-3)

        r_2 = norm_cdf((self.cfg.t_h_s - mu_t) / sd_t)
        return r_2, 1.0


class ExpertHoldE3:
    """E3: RSRP neighbor-hold ('hold') or V2 closed-loop sojourn + anti-ping-pong stability ('stability')."""

    def __init__(self, cfg: UAHOConfig) -> None:
        self.cfg = cfg
        self.times: deque[float] = deque(maxlen=cfg.n_w)
        self.deltas: deque[float] = deque(maxlen=cfg.n_w)
        # V2 closed-loop stability state
        self.last_change_s: float = -10.0
        self.ho_times: deque[float] = deque()
        self.pp_times: deque[float] = deque()

    def reset_buffer(self) -> None:
        self.times.clear()
        self.deltas.clear()

    def reset_all(self) -> None:
        self.reset_buffer()
        self.last_change_s = -10.0
        self.ho_times.clear()
        self.pp_times.clear()

    def record_serving_change(self, t_s: float) -> None:
        self.last_change_s = float(t_s)

    def record_ho(self, t_s: float, is_ping_pong: bool) -> None:
        self.ho_times.append(float(t_s))
        if is_ping_pong:
            self.pp_times.append(float(t_s))

    def update(
        self,
        t_s: float,
        rsrp_meas_dbm: np.ndarray,
        serving: int,
        sinr_s_db: float | None = None,
        r1_risk: float | None = None,
    ) -> Tuple[float, float]:
        """Push RSRP measurements and return (r_3, c_3)."""
        if self.cfg.e3_mode == "stability_soft":
            # Continuous-Confidence Closed-Loop Stability (zero hard if-thresholds; uses only 3GPP MTS)
            cutoff = t_s - 10.0
            while self.ho_times and self.ho_times[0] < cutoff:
                self.ho_times.popleft()
            while self.pp_times and self.pp_times[0] < cutoff:
                self.pp_times.popleft()
            t_soj = max(0.0, t_s - self.last_change_s)
            mts_s = self.cfg.t_pp_ms / 1000.0
            r_3 = (t_soj / (t_soj + mts_s)) * (1.0 / (1.0 + float(len(self.pp_times))))
            if not self.cfg.v2_event_gate:
                return r_3, 1.0
            p_surv = (1.0 - float(r1_risk)) if r1_risk is not None else 1.0
            c_3 = max(0.0, min(1.0, p_surv)) * (1.0 - r_3)
            return r_3, c_3

        if self.cfg.e3_mode == "stability":
            # V2 Sleeping-Expert: Closed-Loop Anti-Ping-Pong / Stability
            # Wakes ONLY when SINR > Q_in AND (just handed over <2s OR recent PP/high HO burst).
            cutoff = t_s - 10.0
            while self.ho_times and self.ho_times[0] < cutoff:
                self.ho_times.popleft()
            while self.pp_times and self.pp_times[0] < cutoff:
                self.pp_times.popleft()
            t_soj = max(0.0, t_s - self.last_change_s)
            s_soj = 1.0 - math.exp(-t_soj / 1.5)
            burst = float(len(self.ho_times)) + 3.0 * float(len(self.pp_times))
            s_burst = math.exp(-burst / 6.0)
            r_3 = 0.5 * s_soj + 0.5 * s_burst

            if self.cfg.v2_event_gate:
                sinr_safe = (sinr_s_db is None) or (sinr_s_db > self.cfg.q_in_db)
                osc_risk = (t_soj < 2.0) or (len(self.pp_times) >= 1) or (len(self.ho_times) >= 4)
                if (not sinr_safe) or (not osc_risk):
                    return r_3, 0.0
            return r_3, 1.0

        rsrp_s = float(rsrp_meas_dbm[serving])
        # Best neighbor RSRP
        best_n = float(np.max(np.delete(rsrp_meas_dbm, serving)))
        delta = best_n - rsrp_s

        self.times.append(t_s)
        self.deltas.append(delta)

        n = len(self.deltas)
        c_3 = min(1.0, n / float(self.cfg.n_w))

        t_arr = np.asarray(self.times, dtype=np.float64)
        y_arr = np.asarray(self.deltas, dtype=np.float64)
        delta_pred, sd_delta, _, _, _ = ols_predict(
            t_arr,
            y_arr,
            t_pred=t_s + 1.0,
            sd_floor=self.cfg.sd_floor_db,
        )
        r_3 = norm_cdf(delta_pred / sd_delta)
        return r_3, c_3
