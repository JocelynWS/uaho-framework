"""Precomputed per-UE channel & L1 measurement trace for exact CRN counterfactual replay (Section 11 & 14)."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from configs.scenarios import SimConfig
from sim.antenna import antenna_gain_lin
from sim.channel import pathloss_db, p_los, shadow_fading_std_db
from sim.topology import HexTopology, build_hex_topology


@dataclass
class UETrace:
    """Full-buffer per-UE channel and measurement trace for ticks k = 0..K-1 (after 20-tick pre-roll)."""

    seed: int
    dt_ms: int
    n_ticks: int  # K (post-preroll)
    rsrp_meas_dbm: np.ndarray  # (K, 57) L1-filtered RSRP + measurement error
    rsrp_l1_dbm: np.ndarray  # (K, 57) ideal L1-filtered RSRP (no error)
    sinr_qout_db: np.ndarray  # (K, 57) 20-sample linear-mean SINR [dB]
    sinr_qin_db: np.ndarray  # (K, 57) 10-sample linear-mean SINR [dB]
    d3d_cell_m: np.ndarray  # (K, 57) true 3D distance to each cell's site (for TA)
    altitude_m: np.ndarray  # (K,) UE altitude h(t)
    v_h_mps: float
    v_z_mps: float
    init_serving: int  # argmax RSRP_meas at k = 0


def _rolling_mean_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling mean along axis 0 over `window` samples.

    Output index `i` is mean(arr[i : i + window]) for i = 0 .. N - window.
    For input length `preroll + K` with `preroll >= window - 1`, we slice the last K entries.
    """
    csum = np.cumsum(arr, axis=0, dtype=np.float64)
    padded = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), csum])
    return (padded[window:] - padded[:-window]) / float(window)


def _generate_rsrp_error(
    n_total: int,
    n_cells: int,
    mode: str,
    rho: float,
    sigma_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate RSRP measurement error [dB] of shape (n_total, n_cells)."""
    if mode == "none" or sigma_db <= 0.0:
        return np.zeros((n_total, n_cells), dtype=np.float64)
    if mode == "iid":
        return rng.normal(0.0, sigma_db, size=(n_total, n_cells))
    if mode == "block_200ms":
        block = 20  # 200 ms at 10 ms ticks
        n_blocks = math.ceil(n_total / block)
        vals = rng.normal(0.0, sigma_db, size=(n_blocks, n_cells))
        return np.repeat(vals, block, axis=0)[:n_total]
    if mode == "ar1":
        eps = np.empty((n_total, n_cells), dtype=np.float64)
        z = rng.normal(0.0, 1.0, size=(n_total, n_cells))
        eps[0] = sigma_db * z[0]
        innov = sigma_db * math.sqrt(max(0.0, 1.0 - rho * rho))
        for k in range(1, n_total):
            eps[k] = rho * eps[k - 1] + innov * z[k]
        return eps
    raise ValueError(f"Unknown rsrp_error_mode: {mode}")


def _draw_correlated_normals(
    n_draws: int,
    n_entities: int,
    inter_corr: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw N(0,1) variables of shape (n_draws, n_entities) with pairwise correlation inter_corr."""
    z_indep = rng.normal(0.0, 1.0, size=(n_draws, n_entities))
    if inter_corr <= 0.0:
        return z_indep
    z_common = rng.normal(0.0, 1.0, size=(n_draws, 1))
    return math.sqrt(inter_corr) * z_common + math.sqrt(1.0 - inter_corr) * z_indep


def generate_ue_trace(
    sim_cfg: SimConfig,
    seed: int,
    topology: HexTopology | None = None,
) -> UETrace:
    """Generate a complete precomputed channel + L1 measurement trace for one UE.

    Because full-buffer DL interference depends only on BSs and UE position,
    the trace is independent of handover decisions and enables exact CRN replay.
    """
    sc = sim_cfg.scenario
    pr = sim_cfg.protocol
    se = sim_cfg.sensitivity
    tr = sim_cfg.trajectory

    if topology is None:
        topology = build_hex_topology(sc.isd_m, sc.sector_azimuths_deg)

    rng = np.random.default_rng(seed)
    dt_s = pr.dt_ms / 1000.0
    k_main = int(round(tr.duration_s / dt_s))
    preroll = pr.preroll_ticks
    n_total = preroll + k_main

    # 1. Trajectory: random initial position, uniform heading, constant or variable speed/heading
    pos0 = topology.sample_ue_position(rng)
    heading = rng.uniform(0.0, 2.0 * math.pi)
    v_h = tr.speed_mps

    if not tr.variable_speed and tr.turn_rate_std_deg_s == 0.0:
        vx = v_h * math.cos(heading)
        vy = v_h * math.sin(heading)
        t_idx = np.arange(-preroll, k_main, dtype=np.float64)
        t_s = t_idx * dt_s
        raw_xy = np.empty((n_total, 2), dtype=np.float64)
        raw_xy[:, 0] = pos0[0] + vx * t_s
        raw_xy[:, 1] = pos0[1] + vy * t_s
        step_horiz = np.full(n_total, v_h * dt_s, dtype=np.float64)
    else:
        raw_xy = np.empty((n_total, 2), dtype=np.float64)
        step_horiz = np.empty(n_total, dtype=np.float64)
        v_min = tr.speed_min_kmh / 3.6
        v_max = tr.speed_max_kmh / 3.6
        v_cur = float(rng.uniform(v_min, v_max)) if tr.variable_speed else v_h
        v_target = float(rng.uniform(v_min, v_max)) if tr.variable_speed else v_h
        # Switch target speed every 10-15 s with bounded acceleration
        ticks_to_switch = int(rng.integers(1000, 1501))
        turn_sigma_rad = math.radians(tr.turn_rate_std_deg_s) * math.sqrt(dt_s)
        x_cur, y_cur = float(pos0[0]), float(pos0[1])
        h_cur = heading
        for i in range(n_total):
            raw_xy[i, 0] = x_cur
            raw_xy[i, 1] = y_cur
            if tr.variable_speed:
                ticks_to_switch -= 1
                if ticks_to_switch <= 0:
                    v_target = float(rng.uniform(v_min, v_max))
                    ticks_to_switch = int(rng.integers(1000, 1501))
                dv = v_target - v_cur
                max_dv = tr.max_accel_mps2 * dt_s
                v_cur += max(-max_dv, min(max_dv, dv))
            if tr.turn_rate_std_deg_s > 0.0:
                h_cur += float(rng.normal(0.0, turn_sigma_rad))
            ds = v_cur * dt_s
            step_horiz[i] = ds
            x_cur += ds * math.cos(h_cur)
            y_cur += ds * math.sin(h_cur)
        v_h = float(np.mean(step_horiz) / dt_s)

    ue_xy = topology.wrap_positions(raw_xy)

    # Altitude profile (constant or bouncing linear climb/descent if v_z != 0)
    if tr.v_z_mps == 0.0:
        alt = np.full(n_total, tr.altitude_m, dtype=np.float64)
        step_vert = np.zeros(n_total, dtype=np.float64)
    else:
        alt = np.empty(n_total, dtype=np.float64)
        step_vert = np.empty(n_total, dtype=np.float64)
        cur_h = tr.altitude_m
        vz = tr.v_z_mps
        for i in range(n_total):
            alt[i] = cur_h
            nxt = cur_h + vz * dt_s
            if nxt > tr.alt_max_m:
                nxt = tr.alt_max_m - (nxt - tr.alt_max_m)
                vz = -abs(vz)
            elif nxt < tr.alt_min_m:
                nxt = tr.alt_min_m + (tr.alt_min_m - nxt)
                vz = abs(vz)
            step_vert[i] = abs(nxt - cur_h)
            cur_h = nxt

    # 2. Geometry to nearest wrap-around image of each of the 19 sites: (n_total, 19)
    dx_site, dy_site = topology.nearest_site_vectors(ue_xy)
    d2d_site = np.hypot(dx_site, dy_site)
    dh_site = alt[:, None] - sc.h_bs_m
    d3d_site = np.maximum(np.hypot(d2d_site, dh_site), sc.min_d3d_m)
    elev_site_deg = np.rad2deg(np.arctan2(dh_site, np.maximum(d2d_site, 1e-6)))
    azim_site_deg = np.rad2deg(np.arctan2(dy_site, dx_site))

    # 3. LoS state (drawn once at t=0 for constant altitude; U < P_LoS(h(t), d2D(t)) if v_z != 0)
    n_los_entities = topology.n_sites if se.share_los_sf_per_site else topology.n_cells
    u_los = rng.random(n_los_entities)

    if tr.v_z_mps == 0.0:
        # Evaluate at k = 0 (index `preroll`) and hold fixed for all ticks
        p_los_0_site = p_los(sc.name, alt[preroll], d2d_site[preroll])  # (19,)
        if se.share_los_sf_per_site:
            is_los_site = np.broadcast_to(u_los < p_los_0_site, (n_total, 19))
            is_los_cell = is_los_site[:, topology.cell_site_idx]
        else:
            p_los_0_cell = p_los_0_site[topology.cell_site_idx]
            is_los_cell = np.broadcast_to(u_los < p_los_0_cell, (n_total, 57))
    else:
        p_los_t_site = p_los(sc.name, alt[:, None], d2d_site)  # (n_total, 19)
        if se.share_los_sf_per_site:
            is_los_cell = (u_los[None, :] < p_los_t_site)[:, topology.cell_site_idx]
        else:
            p_los_t_cell = p_los_t_site[:, topology.cell_site_idx]
            is_los_cell = u_los[None, :] < p_los_t_cell

    # 4. Path loss per cell: (n_total, 57)
    d3d_cell = d3d_site[:, topology.cell_site_idx]
    pl_cell = pathloss_db(
        sc.name,
        d3d_cell,
        alt[:, None],
        sc.fc_ghz,
        is_los_cell,
        min_d3d_m=sc.min_d3d_m,
    )

    # 5. Shadow fading: redrawn every 25 m traveled (constant between redraws)
    step_dist = np.hypot(step_horiz, step_vert)
    cum_dist = np.cumsum(step_dist) - step_dist[0]
    seg_idx = np.floor(cum_dist / se.sf_redraw_dist_m).astype(np.int64)
    n_segs = int(seg_idx[-1]) + 1

    n_sf_entities = topology.n_sites if se.share_los_sf_per_site else topology.n_cells
    z_raw = _draw_correlated_normals(n_segs, n_sf_entities, se.inter_site_sf_corr, rng)

    if se.sf_mode == "gauss_markov" and n_segs > 1:
        rho_sf = math.exp(-se.sf_redraw_dist_m / max(se.sf_d_cor_m, 1e-6))
        innov = math.sqrt(max(0.0, 1.0 - rho_sf * rho_sf))
        z_sf = np.empty_like(z_raw)
        z_sf[0] = z_raw[0]
        for s in range(1, n_segs):
            z_sf[s] = rho_sf * z_sf[s - 1] + innov * z_raw[s]
    else:
        z_sf = z_raw

    z_sf_tick = z_sf[seg_idx]  # (n_total, 19 or 57)
    if se.share_los_sf_per_site:
        z_sf_cell = z_sf_tick[:, topology.cell_site_idx]
    else:
        z_sf_cell = z_sf_tick

    sigma_sf_cell = shadow_fading_std_db(sc.name, alt[:, None], is_los_cell)
    sf_cell_db = sigma_sf_cell * z_sf_cell

    # 6. 3D BS antenna gain + two-component diffuse null-filling (Section 4 & 5)
    elev_cell_deg = elev_site_deg[:, topology.cell_site_idx]
    phi_rel_cell_deg = azim_site_deg[:, topology.cell_site_idx] - topology.cell_azimuth_deg[None, :]
    g_los_lin = antenna_gain_lin(
        elev_cell_deg,
        phi_rel_cell_deg,
        downtilt_deg=sc.downtilt_deg,
        n_v=sc.n_v,
        d_v_lambda=sc.d_v_lambda,
        smooth_no_nulls=se.smooth_antenna_no_nulls,
    )

    if se.use_diffuse_null_filling:
        h_roof = sc.h_roof_m if se.h_roof_override_m is None else se.h_roof_override_m
        d2d_cell = d2d_site[:, topology.cell_site_idx]
        e_diff_deg = -np.rad2deg(
            np.arctan2(sc.h_bs_m + alt[:, None] - 2.0 * h_roof, np.maximum(d2d_cell, 1e-6))
        )
        g_diff_lin = antenna_gain_lin(
            e_diff_deg,
            phi_rel_cell_deg,
            downtilt_deg=sc.downtilt_deg,
            n_v=sc.n_v,
            d_v_lambda=sc.d_v_lambda,
            smooth_no_nulls=se.smooth_antenna_no_nulls,
        )
        k_los_db = sc.k_los_db if se.k_los_db_override is None else se.k_los_db_override
        k_nlos_db = sc.k_nlos_db if se.k_nlos_db_override is None else se.k_nlos_db_override
        k_lin = np.where(is_los_cell, 10.0 ** (k_los_db / 10.0), 10.0 ** (k_nlos_db / 10.0))
        g_eff_lin = (k_lin / (k_lin + 1.0)) * g_los_lin + (1.0 / (k_lin + 1.0)) * g_diff_lin
    else:
        g_eff_lin = g_los_lin

    # 7. Link budget: S_c (mW), RSRP_c (mW), SINR_c (linear) (Section 6)
    s_cell_mw = (10.0 ** ((sc.p_tx_dbm - pl_cell + sf_cell_db) / 10.0)) * g_eff_lin
    rsrp_cell_mw = s_cell_mw / float(sc.n_re)

    noise_mw = 10.0 ** ((sc.noise_dbm - se.snr_offset_db) / 10.0)
    total_rx_mw = np.sum(s_cell_mw, axis=1, keepdims=True)
    interf_mw = se.interference_load * np.maximum(total_rx_mw - s_cell_mw, 0.0)
    interf_plus_noise_mw = np.maximum(interf_mw + noise_mw, 1e-30)
    sinr_cell_lin = s_cell_mw / interf_plus_noise_mw

    # 8. L1 sliding-window linear averages & RSRP error (Section 7)
    # Using causal windows ending at tick k: slice last k_main samples
    rsrp_l1_mw = _rolling_mean_2d(rsrp_cell_mw, pr.l1_rsrp_window_ticks)[-k_main:]
    rsrp_l1_dbm = 10.0 * np.log10(np.maximum(rsrp_l1_mw, 1e-30))

    eps_db = _generate_rsrp_error(
        n_total,
        topology.n_cells,
        mode=se.rsrp_error_mode,
        rho=se.rsrp_error_rho,
        sigma_db=se.rsrp_error_sigma_db,
        rng=rng,
    )[-k_main:]
    rsrp_meas_dbm = rsrp_l1_dbm + eps_db

    # Optional TS 36.331 L3 IIR filtering (applied every 200 ms L3 update interval, or per 10 ms step)
    if 0.0 < se.l3_alpha < 1.0:
        a_l3 = se.l3_alpha
        f_l3 = np.empty_like(rsrp_meas_dbm)
        f_l3[0] = rsrp_meas_dbm[0]
        # Standard L3 update period = L1 window (e.g. 200 ms = 20 ticks)
        l3_step = max(1, pr.l1_rsrp_window_ticks)
        cur_f = rsrp_meas_dbm[0].copy()
        for k in range(1, k_main):
            if k % l3_step == 0:
                cur_f = (1.0 - a_l3) * cur_f + a_l3 * rsrp_meas_dbm[k]
            f_l3[k] = cur_f
        rsrp_meas_dbm = f_l3

    sinr_qout_lin = _rolling_mean_2d(sinr_cell_lin, pr.rlm_qout_window_ticks)[-k_main:]
    sinr_qin_lin = _rolling_mean_2d(sinr_cell_lin, pr.rlm_qin_window_ticks)[-k_main:]
    sinr_qout_db = 10.0 * np.log10(np.maximum(sinr_qout_lin, 1e-30))
    sinr_qin_db = 10.0 * np.log10(np.maximum(sinr_qin_lin, 1e-30))

    init_serving = int(np.argmax(rsrp_meas_dbm[0]))

    return UETrace(
        seed=seed,
        dt_ms=pr.dt_ms,
        n_ticks=k_main,
        rsrp_meas_dbm=rsrp_meas_dbm,
        rsrp_l1_dbm=rsrp_l1_dbm,
        sinr_qout_db=sinr_qout_db,
        sinr_qin_db=sinr_qin_db,
        d3d_cell_m=d3d_cell[-k_main:],
        altitude_m=alt[-k_main:],
        v_h_mps=v_h,
        v_z_mps=tr.v_z_mps,
        init_serving=init_serving,
    )
