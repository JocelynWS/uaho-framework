"""Final pre-12/12 verification suite:
1. Exact CRN bit-for-bit SHA-256 hash verification of UETrace (channel + trajectory) before/after every policy.
2. Exact paired sign-flip permutation test (n_perm = 200,000; Phipson-Smyth (k+1)/(n_perm+1), min p = 5e-6)
   re-verifying the frozen primary confirmatory family (seeds 300000-320059, N=60, global Holm m=18).
3. Leave-One-Expert-Out (LOEO) + E2-TA5s vs E2-Crowd on BRAND-NEW declared seeds (360000/370000/380000, N=60)
   across 50%, 75%, 100% PRB load x {UMa, RMa, Full3D}, with 200k-flip permutation tests & explicit Holm families.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baselines import DirectHedge2DController
from algo.ua_ho_2d import UAHO2DController
from configs.algorithm import UAHOConfig
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from experiments.run_week_plan import _metrics_row
from sim.protocol import UERunResult, run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import UETrace, generate_ue_trace


RESULTS_DIR = ROOT / "results"
AH_ANC = 0.625   # 3.0 dB
AT_ANC = 0.9375  # 40 ms

CFG_DH = UAHOConfig(eta=4.0, warmup_e0_s=5.0)
CFG_TA = UAHOConfig(
    eta=4.0,
    beta=0.25,
    mu_gate=0.2,
    warmup_e0_s=5.0,
    e1_use_qin=True,
    e1_n_w=4,
    e2_mode="ta",
    dwell_window_ticks=25,
)


def _trace_sha256(tr: UETrace) -> str:
    """Bit-for-bit SHA-256 digest of all channel & trajectory arrays in UETrace."""
    h = hashlib.sha256()
    for arr in (tr.rsrp_meas_dbm, tr.rsrp_l1_dbm, tr.sinr_qout_db, tr.sinr_qin_db, tr.d3d_cell_m, tr.altitude_m):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _ue_out_pct(r: UERunResult) -> float:
    return (100.0 * r.outage_ticks / r.eval_ticks) if r.eval_ticks > 0 else 0.0


def _ue_j_cost(r: UERunResult, c_h: float = 0.5) -> float:
    ue_min = r.eval_duration_s / 60.0
    if ue_min <= 0.0:
        return 0.0
    outage_s = (r.outage_ticks / r.eval_ticks) * r.eval_duration_s if r.eval_ticks > 0 else 0.0
    return (10.0 * r.rlf + 2.0 * r.hof_euler + 10.0 * outage_s + 3.0 * r.pp + c_h * r.ho_ok) / ue_min


def paired_sign_flip_perm_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_perm: int = 200_000,
    n_boot_ci: int = 4000,
    seed: int = 0,
) -> dict:
    """Two-sided paired sign-flip permutation test on N UE-level paired differences.

    Uses Phipson-Smyth (k + 1) / (n_perm + 1) so p_raw is strictly bounded below by 1 / (n_perm + 1)
    (= 5e-6 for n_perm = 200,000), eliminating false 0.0000 resolution artifacts.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    obs = float(np.mean(diffs))
    abs_obs = abs(obs)

    rng = np.random.default_rng(seed)
    chunk = 50_000
    exceed = 0
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        perm_means = (signs @ diffs) / float(n)
        exceed += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        done += m

    p_raw = (exceed + 1) / float(n_perm + 1)

    # Paired bootstrap 95% CI for effect size
    rng_ci = np.random.default_rng(seed + 1)
    idx = rng_ci.integers(0, n, size=(n_boot_ci, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_lo = float(np.quantile(boot_means, 0.025))
    ci_hi = float(np.quantile(boot_means, 0.975))

    return {
        "diff": round(obs, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "exceed_count": exceed,
        "n_perm": n_perm,
        "p_raw": p_raw,
        "p_raw_str": "< 1e-5" if p_raw < 1e-5 else f"{p_raw:.5f}",
    }


def apply_holm(tests: Dict[str, dict]) -> Dict[str, dict]:
    """Holm-Bonferroni step-down with exact floating-point precision (no premature rounding)."""
    keys = sorted(tests.keys(), key=lambda k: tests[k]["p_raw"])
    m = len(keys)
    running_max = 0.0
    for rank, k in enumerate(keys):
        adj = min(1.0, tests[k]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        tests[k]["holm_m"] = m
        tests[k]["p_holm"] = running_max
        tests[k]["p_holm_str"] = "< 1e-4" if running_max < 1e-4 else f"{running_max:.5f}"
        tests[k]["sig_holm"] = running_max < 0.05
    return tests


def _primary_perm_worker(args: Tuple[SimConfig, int]) -> Tuple[Dict[str, UERunResult], bool]:
    sim_cfg, seed = args
    topo = build_hex_topology(sim_cfg.scenario.isd_m, sim_cfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(sim_cfg, seed=seed, topology=topo)
    h0 = _trace_sha256(tr)
    dt = sim_cfg.protocol.dt_ms
    nre = sim_cfg.scenario.noise_dbm - sim_cfg.scenario.re_offset_db

    res_dh = run_ue_protocol(
        tr, DirectHedge2DController(CFG_DH, dt_sim_ms=dt, noise_re_dbm=nre, a_h_ref=AH_ANC, a_t_ref=AT_ANC),
        sim_cfg.protocol,
    )
    h1 = _trace_sha256(tr)
    res_ua = run_ue_protocol(
        tr, UAHO2DController(CFG_TA, dt_sim_ms=dt, noise_re_dbm=nre, seed=seed, a_h_ref=AH_ANC, a_t_ref=AT_ANC, use_g_hist_t=False),
        sim_cfg.protocol,
    )
    h2 = _trace_sha256(tr)
    hash_ok = (h0 == h1 == h2)
    return {"DH_2D_Anc(3,40)": res_dh, "UA_2D_Anc(3,40)": res_ua}, hash_ok


def _loeo_worker(args: Tuple[SimConfig, int]) -> Tuple[Dict[str, UERunResult], bool]:
    sim_cfg, seed = args
    topo = build_hex_topology(sim_cfg.scenario.isd_m, sim_cfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(sim_cfg, seed=seed, topology=topo)
    h0 = _trace_sha256(tr)
    dt = sim_cfg.protocol.dt_ms
    nre = sim_cfg.scenario.noise_dbm - sim_cfg.scenario.re_offset_db

    configs = {
        "Full(E1+E2TA+E3)": CFG_TA,
        "No_E1": replace(CFG_TA, enable_e1=False),
        "No_E2": replace(CFG_TA, enable_e2=False),
        "No_E3": replace(CFG_TA, enable_e3=False),
        "E2_Crowd": replace(CFG_TA, e2_mode="rsrp_crowd"),
    }
    out: Dict[str, UERunResult] = {}
    hash_ok = True

    out["DH_2D_Anc(3,40)"] = run_ue_protocol(
        tr, DirectHedge2DController(CFG_DH, dt_sim_ms=dt, noise_re_dbm=nre, a_h_ref=AH_ANC, a_t_ref=AT_ANC),
        sim_cfg.protocol,
    )
    if _trace_sha256(tr) != h0:
        hash_ok = False

    for name, c in configs.items():
        out[name] = run_ue_protocol(
            tr,
            UAHO2DController(c, dt_sim_ms=dt, noise_re_dbm=nre, seed=seed, a_h_ref=AH_ANC, a_t_ref=AT_ANC, use_g_hist_t=False),
            sim_cfg.protocol,
        )
        if _trace_sha256(tr) != h0:
            hash_ok = False

    return out, hash_ok


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    n_report = 60

    def _make_suites(s_uma: int, s_rma: int, s_f3d: int):
        return [
            ("UMa_h150_v60", SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), s_uma),
            ("RMa_h150_v60", SimConfig(RMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), s_rma),
            (
                "UMa_Full3D_VarSpeed_Climb",
                SimConfig(
                    UMA_AV, ProtocolConfig(), SensitivityConfig(),
                    TrajectoryConfig(50.0, 60.0, 120.0, v_z_mps=5.0, alt_min_m=50.0, alt_max_m=300.0,
                                     variable_speed=True, speed_min_kmh=30.0, speed_max_kmh=160.0, turn_rate_std_deg_s=8.0),
                ),
                s_f3d,
            ),
        ]

    report: dict = {
        "crn_sha256_verified": {"primary_total_ues": 0, "primary_all_match": True, "loeo_total_ues": 0, "loeo_all_match": True},
        "primary_perm_200k_seeds_300k": {},
        "loeo_seeds_360k": {"cells": {}, "global_holm_m36": {}},
    }

    # --- PART A: Exact 200k sign-flip permutation + SHA-256 CRN check on frozen seeds 300k-320k ---
    print("==================== PART A: EXACT 200k SIGN-FLIP PERMUTATION + CRN SHA-256 (seeds 300k-320k) ====================", flush=True)
    primary_tests_m18: Dict[str, dict] = {}
    primary_tests_ch0_m9: Dict[str, dict] = {}
    primary_tests_ch1_m9: Dict[str, dict] = {}
    for load in (0.50, 0.75, 1.00):
        lk = f"load_{int(load * 100)}pct"
        for label, base_cfg, sbase in _make_suites(300000, 310000, 320000):
            cfg = SimConfig(base_cfg.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base_cfg.trajectory)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_primary_perm_worker, [(cfg, sbase + i) for i in range(n_report)]))
            all_ok = all(ok for _, ok in res)
            report["crn_sha256_verified"]["primary_total_ues"] += n_report
            report["crn_sha256_verified"]["primary_all_match"] = report["crn_sha256_verified"]["primary_all_match"] and all_ok

            ua = [r["UA_2D_Anc(3,40)"] for r, _ in res]
            dh = [r["DH_2D_Anc(3,40)"] for r, _ in res]

            st_out = paired_sign_flip_perm_test([_ue_out_pct(x) for x in ua], [_ue_out_pct(x) for x in dh], n_perm=200_000, seed=0)
            st_j05 = paired_sign_flip_perm_test([_ue_j_cost(x, 0.5) for x in ua], [_ue_j_cost(x, 0.5) for x in dh], n_perm=200_000, seed=1)
            st_j00 = paired_sign_flip_perm_test([_ue_j_cost(x, 0.0) for x in ua], [_ue_j_cost(x, 0.0) for x in dh], n_perm=200_000, seed=2)
            st_j10 = paired_sign_flip_perm_test([_ue_j_cost(x, 1.0) for x in ua], [_ue_j_cost(x, 1.0) for x in dh], n_perm=200_000, seed=3)

            primary_tests_m18[f"{lk}|{label}|Out%"] = st_out
            primary_tests_m18[f"{lk}|{label}|J_cH0.5"] = st_j05
            primary_tests_ch0_m9[f"{lk}|{label}|J_cH0.0"] = st_j00
            primary_tests_ch1_m9[f"{lk}|{label}|J_cH1.0"] = st_j10

    apply_holm(primary_tests_m18)
    apply_holm(primary_tests_ch0_m9)
    apply_holm(primary_tests_ch1_m9)
    report["primary_perm_200k_seeds_300k"] = {
        "holm_m18_Out_and_J05": primary_tests_m18,
        "holm_m9_J_cH0.0": primary_tests_ch0_m9,
        "holm_m9_J_cH1.0": primary_tests_ch1_m9,
    }

    print(f"CRN SHA-256 check (primary): {report['crn_sha256_verified']['primary_total_ues']} UE runs, all_match={report['crn_sha256_verified']['primary_all_match']}", flush=True)
    for k, st in primary_tests_m18.items():
        print(f"  [m=18] {k:<44} diff={st['diff']:+7.3f} [{st['ci_lo']:+7.3f}, {st['ci_hi']:+7.3f}] p_raw={st['p_raw_str']:<8} p_holm={st['p_holm_str']:<8} {'★' if st['sig_holm'] else 'ns'}", flush=True)

    # --- PART B: Leave-One-Expert-Out (LOEO) + E2_TA5s vs E2_Crowd on BRAND-NEW seeds 360k-380k ---
    print("\n==================== PART B: LEAVE-ONE-EXPERT-OUT (N=60, NEW seeds 360k-380k) ====================", flush=True)
    loeo_pairs = [
        ("Full(E1+E2TA+E3)", "No_E1"),
        ("Full(E1+E2TA+E3)", "No_E2"),
        ("Full(E1+E2TA+E3)", "No_E3"),
        ("Full(E1+E2TA+E3)", "E2_Crowd"),
    ]
    global_loeo_out: Dict[str, dict] = {}
    global_loeo_j: Dict[str, dict] = {}

    for load in (0.50, 0.75, 1.00):
        lk = f"load_{int(load * 100)}pct"
        report["loeo_seeds_360k"]["cells"][lk] = {}
        for label, base_cfg, sbase in _make_suites(360000, 370000, 380000):
            cfg = SimConfig(base_cfg.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base_cfg.trajectory)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_loeo_worker, [(cfg, sbase + i) for i in range(n_report)]))
            all_ok = all(ok for _, ok in res)
            report["crn_sha256_verified"]["loeo_total_ues"] += n_report
            report["crn_sha256_verified"]["loeo_all_match"] = report["crn_sha256_verified"]["loeo_all_match"] and all_ok

            names = list(res[0][0].keys())
            buckets = {k: [r[k] for r, _ in res] for k in names}
            rows = {k: _metrics_row(v) for k, v in buckets.items()}

            fam_out = {}
            fam_j = {}
            for a_n, b_n in loeo_pairs:
                comp = f"{a_n} - {b_n}"
                so = paired_sign_flip_perm_test([_ue_out_pct(x) for x in buckets[a_n]], [_ue_out_pct(x) for x in buckets[b_n]], n_perm=200_000, seed=10)
                sj = paired_sign_flip_perm_test([_ue_j_cost(x, 0.5) for x in buckets[a_n]], [_ue_j_cost(x, 0.5) for x in buckets[b_n]], n_perm=200_000, seed=11)
                fam_out[comp] = so
                fam_j[comp] = sj
                global_loeo_out[f"{lk}|{label}|{comp}"] = dict(so)
                global_loeo_j[f"{lk}|{label}|{comp}"] = dict(sj)

            apply_holm(fam_out)
            apply_holm(fam_j)
            report["loeo_seeds_360k"]["cells"][lk][label] = {"rows": rows, "holm_m4_Out%": fam_out, "holm_m4_J": fam_j}

            print(f"\n--- LOEO | {label} @ {int(load * 100)}% (seeds {sbase}..{sbase + n_report - 1}) ---", flush=True)
            for k in names:
                r = rows[k]
                print(f"  {k:<18} Out={r['out_pct']:5.2f}% F_Eul={r['f_eul_m']:5.2f} RLF={r['rlf_m']:4.2f} PP/m={r['pp_m']:4.2f} HO/m={r['ho_m']:5.2f} J={r['j_cost']:6.2f}", flush=True)
            for comp in fam_out:
                so, sj = fam_out[comp], fam_j[comp]
                print(
                    f"    {comp:<28}: dOut={so['diff']:+6.3f}% (pH4={so['p_holm_str']:<7}{'★' if so['sig_holm'] else ''}) "
                    f"| dJ={sj['diff']:+6.2f} (pH4={sj['p_holm_str']:<7}{'★' if sj['sig_holm'] else ''})",
                    flush=True,
                )

    apply_holm(global_loeo_out)
    apply_holm(global_loeo_j)
    report["loeo_seeds_360k"]["global_holm_m36"] = {"Out%": global_loeo_out, "J_cH0.5": global_loeo_j}

    print(f"\nCRN SHA-256 check (LOEO): {report['crn_sha256_verified']['loeo_total_ues']} UE runs, all_match={report['crn_sha256_verified']['loeo_all_match']}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "final_pre1212_checks_n60.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved final pre-12/12 checks to {out_file}", flush=True)


if __name__ == "__main__":
    main()
