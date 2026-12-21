"""Pre-registered 7-variant V2 confirmatory package on BRAND-NEW UNSEEN SEEDS (420k-440k, N=60).

Strictly disjoint unseen seeds:
  UMa_h150_v60              : 420000..420059 (N=60)
  RMa_h150_v60              : 430000..430059 (N=60)
  UMa_Full3D_VarSpeed_Climb : 440000..440059 (N=60)

Variants (all anchored at prior (3 dB, 40 ms)):
  V0        : E0 only (verified identical to StaticPolicy(3.0, 40) / HD_BO(3,40))
  V1        : E0 + E1
  V2a       : E0 + E1 + E2_new (target_dom, event-gated)
  V2b       : E0 + E1 + E3_new (stability, event-gated)
  V2        : Full Sleeping-Expert V2 (E0 + E1 + E2_new + E3_new, event-gated)
  V2_nogate : Full V2 without event-gating (v2_event_gate=False)
  DH_Anc    : Direct 2D Hedge with (3 dB, 40 ms) prior

Pre-registered comparisons (200,000-flip paired sign-flip permutation, global Holm m=108 & per-pair m=18):
  V1 - V0, V2a - V1, V2b - V1, V2 - V1, V2 - V2_nogate, V2 - DH_Anc on {Out%, J(0.5)}.

Saves per-UE KPIs, awake-only calibrated u_k correlation, w_k trajectories, regime hindsight loss,
SHA-256 CRN verification, and pre-registered decision-rule outcomes.
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baselines import DirectHedge2DController, StaticPolicy
from algo.replay import compute_replay_sinr_db, replay_single_action
from algo.ua_ho_2d import UAHO2DController, _Snapshot2D
from configs.algorithm import UAHOConfig, snap_ttt_ms
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from experiments.run_final_pre1212_checks import (
    _trace_sha256,
    _ue_j_cost,
    _ue_out_pct,
    apply_holm,
    paired_sign_flip_perm_test,
)
from experiments.run_week_plan import _metrics_row
from sim.protocol import STATE_3, TickObservation, UERunResult, run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import generate_ue_trace


RESULTS_DIR = ROOT / "results"
AH_ANC = 0.625   # 3.0 dB
AT_ANC = 0.9375  # 40 ms

CFG_DH = UAHOConfig(eta=4.0, warmup_e0_s=5.0)
CFG_BASE = UAHOConfig(
    eta=4.0, beta=0.25, mu_gate=0.2, warmup_e0_s=5.0,
    e1_use_qin=True, e1_n_w=4, e2_mode="target_dom", e3_mode="stability", v2_event_gate=True,
)


class FullDiagV2Controller(UAHO2DController):
    """Logs calibrated u_h/u_t, c_k, weight trajectory w_h/w_t, p_h/p_t, and regime hindsight losses."""

    def reset(self, init_serving: int) -> None:
        super().reset(init_serving)
        self.log_t: List[float] = []
        self.log_c: List[np.ndarray] = []
        self.log_uh: List[np.ndarray] = []
        self.log_ut: List[np.ndarray] = []
        self.log_wh: List[np.ndarray] = []
        self.log_wt: List[np.ndarray] = []
        self.log_ph: List[np.ndarray] = []
        self.log_pt: List[np.ndarray] = []
        self._snap_meta: List[Tuple[float, bool]] = []
        self.hs_h: List[Tuple[float, bool, np.ndarray]] = []
        self.hs_t: List[Tuple[float, bool, np.ndarray]] = []

    def _process_ready_snapshots(self) -> None:
        cur_log_end = self._log_base_idx + len(self._rsrp_log)
        while self._pending and (cur_log_end - self._pending[0].log_start_idx) >= self.replay_steps:
            snap = self._pending.popleft()
            alt_m, is_edge = self._snap_meta.pop(0)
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
                    ttt_j = self._ttt_grid_ms[j]
                    rlf_c, hof_c, out_s, p_c, h_c = replay_single_action(
                        rsrp_win, sinr_mat, snap.serving, hom_i, ttt_j, self.cfg
                    )
                    cost_mat[i, j] = (
                        self.cfg.c_rlf * rlf_c + self.cfg.c_hof * hof_c
                        + self.cfg.c_out * out_s + self.cfg.c_p * p_c + self.cfg.c_h * h_c
                    )

            marg_h = np.min(cost_mat, axis=1)
            marg_t = np.min(cost_mat, axis=0)
            for grid, marg, u_k, bucket in (
                (self.ah_grid, marg_h, snap.u_h, self.hs_h),
                (self.at_grid, marg_t, snap.u_t, self.hs_t),
            ):
                min_j, max_j = float(np.min(marg)), float(np.max(marg))
                spread = max_j - min_j
                if not (self.cfg.enable_snapshot_filter and spread < self.cfg.min_spread_filter) and spread > 1e-6:
                    losses = np.clip((np.interp(u_k, grid, marg) - min_j) / spread, 0.0, 1.0)
                    bucket.append((alt_m, is_edge, losses))

            if self.head_h.update_from_marginal(self.ah_grid, marg_h, snap.r_k, snap.c_k, snap.u_h, snap.p_h):
                self.informative_h += 1
            if self.head_t.update_from_marginal(self.at_grid, marg_t, snap.r_k, snap.c_k, snap.u_t, snap.p_t):
                self.informative_t += 1

        keep_from = (self._pending[0].log_start_idx - self._log_base_idx) if self._pending else max(0, len(self._rsrp_log) - self.replay_steps)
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
            r_2, c_2 = self.e2.update(obs.t_s, obs.d3d_s, obs.rsrp_meas_dbm, obs.serving, sinr_s_db=sinr_e1)
            r_3, c_3 = self.e3.update(obs.t_s, obs.rsrp_meas_dbm, obs.serving, sinr_s_db=sinr_e1)
            self.loss_base_hist.append(loss_base)

            r_k = np.array([self.cfg.a_ref, r_1, r_2, r_3], dtype=np.float64)
            c_k = np.array([1.0, c_1, c_2, c_3], dtype=np.float64)
            g_hist = math.exp(-self.cfg.mu_gate * float(np.mean(self.loss_base_hist))) if (self.cfg.enable_g_hist and self.loss_base_hist) else 1.0

            _, u_h, p_h = self.head_h.predict(r_k, c_k, g_hist, obs.t_s, obs.state, self.rng)
            _, u_t, p_t = self.head_t.predict(r_k, c_k, g_hist, obs.t_s, obs.state, self.rng)

            rsrp_s = float(obs.rsrp_meas_dbm[obs.serving])
            best_n = float(np.max(np.delete(obs.rsrp_meas_dbm, obs.serving)))
            is_edge = (rsrp_s - best_n) < 3.0

            if obs.t_s >= self.cfg.warmup_e0_s:
                self.log_t.append(float(obs.t_s))
                self.log_c.append(c_k[1:].copy())
                self.log_uh.append(u_h[1:].copy())
                self.log_ut.append(u_t[1:].copy())
                self.log_wh.append(self.head_h.w.copy())
                self.log_wt.append(self.head_t.w.copy())
                self.log_ph.append(p_h.copy())
                self.log_pt.append(p_t.copy())

            if self.control_tick_count % self.cfg.snapshot_period_ticks == 0 and obs.state != STATE_3:
                self._pending.append(
                    _Snapshot2D(
                        log_start_idx=self._log_base_idx + len(self._rsrp_log) - 1,
                        serving=obs.serving, r_k=r_k, c_k=c_k, u_h=u_h, p_h=p_h, u_t=u_t, p_t=p_t,
                    )
                )
                self._snap_meta.append((float(obs.altitude_m), is_edge))

            self._process_ready_snapshots()
            self.control_tick_count += 1

        hom = self.cfg.hom_min_db + (self.cfg.hom_max_db - self.cfg.hom_min_db) * (1.0 - self.head_h.a_cmd)
        ttt = snap_ttt_ms(self.cfg.ttt_max_ms * (1.0 - self.head_t.a_cmd))
        return hom, ttt


def _worker(args: Tuple[SimConfig, int]) -> Tuple[Dict[str, UERunResult], dict, bool, bool]:
    sim_cfg, seed = args
    topo = build_hex_topology(sim_cfg.scenario.isd_m, sim_cfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(sim_cfg, seed=seed, topology=topo)
    h0 = _trace_sha256(tr)
    dt = sim_cfg.protocol.dt_ms
    nre = sim_cfg.scenario.noise_dbm - sim_cfg.scenario.re_offset_db

    res: Dict[str, UERunResult] = {}
    hash_ok = True

    # Verify V0 (E0 only) == StaticPolicy(3.0, 40)
    res_static = run_ue_protocol(tr, StaticPolicy(3.0, 40), sim_cfg.protocol)
    hash_ok = hash_ok and (_trace_sha256(tr) == h0)

    cfg_map = {
        "V0": replace(CFG_BASE, enable_e1=False, enable_e2=False, enable_e3=False),
        "V1": replace(CFG_BASE, enable_e1=True, enable_e2=False, enable_e3=False),
        "V2a": replace(CFG_BASE, enable_e1=True, enable_e2=True, enable_e3=False),
        "V2b": replace(CFG_BASE, enable_e1=True, enable_e2=False, enable_e3=True),
        "V2_nogate": replace(CFG_BASE, enable_e1=True, enable_e2=True, enable_e3=True, v2_event_gate=False),
    }

    for name, c in cfg_map.items():
        res[name] = run_ue_protocol(
            tr, UAHO2DController(c, dt_sim_ms=dt, noise_re_dbm=nre, seed=seed, a_h_ref=AH_ANC, a_t_ref=AT_ANC, use_g_hist_t=False),
            sim_cfg.protocol,
        )
        hash_ok = hash_ok and (_trace_sha256(tr) == h0)

    v0_matches_static = (
        res["V0"].outage_ticks == res_static.outage_ticks
        and res["V0"].rlf == res_static.rlf
        and res["V0"].hof_euler == res_static.hof_euler
        and res["V0"].pp == res_static.pp
        and res["V0"].ho_ok == res_static.ho_ok
    )

    diag_ctrl = FullDiagV2Controller(
        CFG_BASE, dt_sim_ms=dt, noise_re_dbm=nre, seed=seed, a_h_ref=AH_ANC, a_t_ref=AT_ANC, use_g_hist_t=False
    )
    res["V2"] = run_ue_protocol(tr, diag_ctrl, sim_cfg.protocol)
    hash_ok = hash_ok and (_trace_sha256(tr) == h0)

    res["DH_Anc"] = run_ue_protocol(
        tr, DirectHedge2DController(CFG_DH, dt_sim_ms=dt, noise_re_dbm=nre, a_h_ref=AH_ANC, a_t_ref=AT_ANC),
        sim_cfg.protocol,
    )
    hash_ok = hash_ok and (_trace_sha256(tr) == h0)

    diag = {
        "t": np.asarray(diag_ctrl.log_t, dtype=np.float64),
        "c": np.asarray(diag_ctrl.log_c, dtype=np.float64),
        "uh": np.asarray(diag_ctrl.log_uh, dtype=np.float64),
        "ut": np.asarray(diag_ctrl.log_ut, dtype=np.float64),
        "wh": np.asarray(diag_ctrl.log_wh, dtype=np.float64),
        "wt": np.asarray(diag_ctrl.log_wt, dtype=np.float64),
        "ph": np.asarray(diag_ctrl.log_ph, dtype=np.float64),
        "pt": np.asarray(diag_ctrl.log_pt, dtype=np.float64),
        "hs_h": diag_ctrl.hs_h,
        "hs_t": diag_ctrl.hs_t,
    }
    return res, diag, hash_ok, v0_matches_static


def _awake_corr_matrix(U: np.ndarray, C: np.ndarray) -> List[List[float | None]]:
    """Pairwise Pearson correlation of calibrated outputs u_i, u_j restricted to ticks where BOTH are awake."""
    mat: List[List[float | None]] = [[1.0, None, None], [None, 1.0, None], [None, None, 1.0]]
    for i in range(3):
        for j in range(i + 1, 3):
            mask = (C[:, i] > 0.0) & (C[:, j] > 0.0)
            if int(np.sum(mask)) > 10 and np.std(U[mask, i]) > 1e-9 and np.std(U[mask, j]) > 1e-9:
                r = float(np.corrcoef(U[mask, i], U[mask, j])[0, 1])
                mat[i][j] = round(r, 3)
                mat[j][i] = round(r, 3)
    return mat


def _ue_record(r: UERunResult) -> dict:
    ue_min = r.eval_duration_s / 60.0
    return {
        "seed": r.seed,
        "out_pct": round(_ue_out_pct(r), 4),
        "j_00": round(_ue_j_cost(r, 0.0), 4),
        "j_05": round(_ue_j_cost(r, 0.5), 4),
        "j_10": round(_ue_j_cost(r, 1.0), 4),
        "f_eul_m": round((r.rlf + r.hof_euler) / ue_min, 4),
        "rlf_m": round(r.rlf / ue_min, 4),
        "pp_m": round(r.pp / ue_min, 4),
        "ho_ok_m": round(r.ho_ok / ue_min, 4),
    }


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    n_report = 60

    # STRICTLY UNSEEN BRAND-NEW SEEDS (420k-440k)
    suites = [
        ("UMa_h150_v60", SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 420000),
        ("RMa_h150_v60", SimConfig(RMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 430000),
        (
            "UMa_Full3D_VarSpeed_Climb",
            SimConfig(
                UMA_AV, ProtocolConfig(), SensitivityConfig(),
                TrajectoryConfig(50.0, 60.0, 120.0, v_z_mps=5.0, alt_min_m=50.0, alt_max_m=300.0,
                                 variable_speed=True, speed_min_kmh=30.0, speed_max_kmh=160.0, turn_rate_std_deg_s=8.0),
            ),
            440000,
        ),
    ]

    pairs = [
        ("V1", "V0"),
        ("V2a", "V1"),
        ("V2b", "V1"),
        ("V2", "V1"),
        ("V2", "V2_nogate"),
        ("V2", "DH_Anc"),
    ]
    variant_order = ["V0", "V1", "V2a", "V2b", "V2", "V2_nogate", "DH_Anc"]

    report: dict = {
        "unseen_seeds": {"UMa_h150_v60": "420000..420059", "RMa_h150_v60": "430000..430059", "UMa_Full3D_VarSpeed_Climb": "440000..440059"},
        "n_ues": n_report,
        "crn_sha256_verified": {"total_ues": 0, "all_match": True},
        "v0_equals_hdbo_static_all": True,
        "cells": {},
        "global_holm_m108": {},
        "per_pair_holm_m18": {},
        "decision_rules": {},
    }

    global_m108: Dict[str, dict] = {}
    per_pair_m18: Dict[str, Dict[str, dict]] = {f"{a}-{b}": {} for a, b in pairs}

    for load in (0.50, 0.75, 1.00):
        lk = f"load_{int(load * 100)}pct"
        report["cells"][lk] = {}
        print(f"\n==================== V2 REVIEWER PACKAGE (N=60, UNSEEN 420k-440k) | LOAD = {int(load*100)}% ====================", flush=True)

        for label, base_cfg, sbase in suites:
            cfg = SimConfig(base_cfg.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base_cfg.trajectory)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(_worker, [(cfg, sbase + i) for i in range(n_report)]))

            report["crn_sha256_verified"]["total_ues"] += n_report
            report["crn_sha256_verified"]["all_match"] = report["crn_sha256_verified"]["all_match"] and all(ok for _, _, ok, _ in out)
            report["v0_equals_hdbo_static_all"] = report["v0_equals_hdbo_static_all"] and all(m for _, _, _, m in out)

            buckets = {k: [r[k] for r, _, _, _ in out] for k in variant_order}
            rows = {k: _metrics_row(buckets[k]) for k in variant_order}
            per_ue = {k: [_ue_record(x) for x in buckets[k]] for k in variant_order}

            # V2 Diagnostics
            T = np.concatenate([d["t"] for _, d, _, _ in out if len(d["t"]) > 0])
            C = np.vstack([d["c"] for _, d, _, _ in out if len(d["c"]) > 0])
            UH = np.vstack([d["uh"] for _, d, _, _ in out if len(d["uh"]) > 0])
            UT = np.vstack([d["ut"] for _, d, _, _ in out if len(d["ut"]) > 0])
            WH = np.vstack([d["wh"] for _, d, _, _ in out if len(d["wh"]) > 0])
            WT = np.vstack([d["wt"] for _, d, _, _ in out if len(d["wt"]) > 0])
            PH = np.vstack([d["ph"] for _, d, _, _ in out if len(d["ph"]) > 0])
            PT = np.vstack([d["pt"] for _, d, _, _ in out if len(d["pt"]) > 0])

            awake_pct = [round(float(100.0 * np.mean(C[:, i] > 0.0)), 1) for i in range(3)]
            corr_uh = _awake_corr_matrix(UH, C)
            corr_ut = _awake_corr_matrix(UT, C)

            # Weight trajectory w_k(t) in 3 time tertiles: early, mid, late
            t_max = float(np.max(T))
            t1, t2 = 5.0 + (t_max - 5.0) / 3.0, 5.0 + 2.0 * (t_max - 5.0) / 3.0
            w_traj_h = {
                "early": [round(float(v), 3) for v in np.mean(WH[T < t1], axis=0)],
                "mid": [round(float(v), 3) for v in np.mean(WH[(T >= t1) & (T < t2)], axis=0)],
                "late": [round(float(v), 3) for v in np.mean(WH[T >= t2], axis=0)],
            }
            w_traj_t = {
                "early": [round(float(v), 3) for v in np.mean(WT[T < t1], axis=0)],
                "mid": [round(float(v), 3) for v in np.mean(WT[(T >= t1) & (T < t2)], axis=0)],
                "late": [round(float(v), 3) for v in np.mean(WT[T >= t2], axis=0)],
            }

            hs_h = [item for _, d, _, _ in out for item in d["hs_h"]]
            hs_t = [item for _, d, _, _ in out for item in d["hs_t"]]

            def _ml(items, pred):
                sub = [L for alt, edge, L in items if pred(alt, edge)]
                return [round(float(v), 4) for v in np.mean(np.vstack(sub), axis=0)] if sub else None

            hs_blk = {
                "all_H": _ml(hs_h, lambda a, e: True),
                "edge_H": _ml(hs_h, lambda a, e: e),
                "interior_H": _ml(hs_h, lambda a, e: not e),
                "all_T": _ml(hs_t, lambda a, e: True),
            }
            if "Full3D" in label:
                hs_blk["low_alt_H"] = _ml(hs_h, lambda a, e: a < 100.0)
                hs_blk["mid_alt_H"] = _ml(hs_h, lambda a, e: 100.0 <= a < 200.0)
                hs_blk["high_alt_H"] = _ml(hs_h, lambda a, e: a >= 200.0)

            for a_n, b_n in pairs:
                pk = f"{a_n}-{b_n}"
                so = paired_sign_flip_perm_test([_ue_out_pct(x) for x in buckets[a_n]], [_ue_out_pct(x) for x in buckets[b_n]], n_perm=200_000, seed=0)
                sj = paired_sign_flip_perm_test([_ue_j_cost(x, 0.5) for x in buckets[a_n]], [_ue_j_cost(x, 0.5) for x in buckets[b_n]], n_perm=200_000, seed=1)
                global_m108[f"{lk}|{label}|Out%|{pk}"] = dict(so)
                global_m108[f"{lk}|{label}|J05|{pk}"] = dict(sj)
                per_pair_m18[pk][f"{lk}|{label}|Out%"] = dict(so)
                per_pair_m18[pk][f"{lk}|{label}|J05"] = dict(sj)

            report["cells"][lk][label] = {
                "rows": rows,
                "per_ue": per_ue,
                "v2_diagnostics": {
                    "awake_pct_E1_E2_E3": awake_pct,
                    "corr_calibrated_uH_awake": corr_uh,
                    "corr_calibrated_uT_awake": corr_ut,
                    "pH_mean": [round(float(v), 3) for v in np.mean(PH, axis=0)],
                    "pT_mean": [round(float(v), 3) for v in np.mean(PT, axis=0)],
                    "wH_trajectory": w_traj_h,
                    "wT_trajectory": w_traj_t,
                    "hindsight_loss": hs_blk,
                },
            }

            print(f"\n--- {label} @ {int(load*100)}% | awake%={awake_pct} | corr_uH(12,13,23)=({corr_uh[0][1]},{corr_uh[0][2]},{corr_uh[1][2]}) ---", flush=True)
            for k in variant_order:
                r = rows[k]
                print(f"  {k:<10} Out={r['out_pct']:5.2f}% F_Eul={r['f_eul_m']:5.2f} RLF={r['rlf_m']:4.2f} PP/m={r['pp_m']:4.2f} HO/m={r['ho_m']:5.2f} J={r['j_cost']:6.2f}", flush=True)

    apply_holm(global_m108)
    for pk in per_pair_m18:
        apply_holm(per_pair_m18[pk])

    report["global_holm_m108"] = global_m108
    report["per_pair_holm_m18"] = per_pair_m18

    # Evaluate pre-registered decision rules (using strict global Holm m=108 AND per-pair m=18)
    def _count_sig_neg(fam: Dict[str, dict], pair_key: str, metric: str) -> int:
        return sum(
            1 for k, st in fam.items()
            if k.endswith(f"|{metric}|{pair_key}") and st["sig_holm"] and st["diff"] < 0
        )

    def _count_sig_neg_m18(pair_key: str, metric: str) -> int:
        return sum(
            1 for k, st in per_pair_m18[pair_key].items()
            if k.endswith(f"|{metric}") and st["sig_holm"] and st["diff"] < 0
        )

    min_awake_e2 = min(report["cells"][lk][sc]["v2_diagnostics"]["awake_pct_E1_E2_E3"][1] for lk in report["cells"] for sc in report["cells"][lk])
    min_awake_e3 = min(report["cells"][lk][sc]["v2_diagnostics"]["awake_pct_E1_E2_E3"][2] for lk in report["cells"] for sc in report["cells"][lk])

    e2_j_m108 = _count_sig_neg(global_m108, "V2a-V1", "J05")
    e3_j_m108 = _count_sig_neg(global_m108, "V2b-V1", "J05")
    gate_j_m108 = _count_sig_neg(global_m108, "V2-V2_nogate", "J05")
    gate_out_m108 = _count_sig_neg(global_m108, "V2-V2_nogate", "Out%")

    report["decision_rules"] = {
        "V1-V0_sig_cells_m108": {"Out%": _count_sig_neg(global_m108, "V1-V0", "Out%"), "J05": _count_sig_neg(global_m108, "V1-V0", "J05")},
        "V2a-V1_E2_sig_cells_m108": {"Out%": _count_sig_neg(global_m108, "V2a-V1", "Out%"), "J05": e2_j_m108, "min_awake_pct": min_awake_e2, "keep_E2": (e2_j_m108 >= 4 and min_awake_e2 >= 10.0)},
        "V2b-V1_E3_sig_cells_m108": {"Out%": _count_sig_neg(global_m108, "V2b-V1", "Out%"), "J05": e3_j_m108, "min_awake_pct": min_awake_e3, "keep_E3": (e3_j_m108 >= 4 and min_awake_e3 >= 10.0)},
        "V2-V1_sig_cells_m108": {"Out%": _count_sig_neg(global_m108, "V2-V1", "Out%"), "J05": _count_sig_neg(global_m108, "V2-V1", "J05")},
        "V2-V2_nogate_sig_cells_m108": {"Out%": gate_out_m108, "J05": gate_j_m108, "keep_event_gate": (gate_j_m108 >= 4 or gate_out_m108 >= 4)},
        "V2-DH_Anc_sig_cells_m108": {"Out%": _count_sig_neg(global_m108, "V2-DH_Anc", "Out%"), "J05": _count_sig_neg(global_m108, "V2-DH_Anc", "J05")},
        "per_pair_m18_summary": {
            pk: {"Out%": _count_sig_neg_m18(pk, "Out%"), "J05": _count_sig_neg_m18(pk, "J05")}
            for pk in per_pair_m18
        },
    }

    print(f"\nCRN SHA-256: {report['crn_sha256_verified']} | V0 == HD_BO(3,40) all: {report['v0_equals_hdbo_static_all']}", flush=True)
    print("\n=== DECISION RULES SUMMARY (Global Holm m=108) ===", flush=True)
    print(json.dumps(report["decision_rules"], indent=2), flush=True)

    out_file = RESULTS_DIR / "v2_reviewer_pkg_n60.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete 7-variant reviewer package to {out_file}", flush=True)


if __name__ == "__main__":
    main()
