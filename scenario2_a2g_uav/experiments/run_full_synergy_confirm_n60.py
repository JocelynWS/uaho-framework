"""Pre-registered 6-variant confirmatory run for 4-Expert Synergy (E0 + E1 + E2_TTT + E3)
on BRAND-NEW STRICTLY UNSEEN SEEDS (510k-530k, N=60 per scenario):
  UMa    : 510000..510059 (N=60)
  RMa    : 520000..520059 (N=60)
  Full3D : 530000..530059 (N=60)

Variants (all anchored at (3.0 dB, 40 ms); S1/Sa/Sb/Full share identical FSSW97 + slice_t=True learner):
  V0   : E0 only (verified == StaticPolicy(3.0, 40) 540/540)
  V1   : Original frozen UAHO2DController (E0 + E1)
  S1   : SynergyE2TTTController (E0 + E1)
  Sa   : SynergyE2TTTController (E0 + E1 + E2_TTT)
  Sb   : SynergyE2TTTController (E0 + E1 + E3)
  Full : SynergyE2TTTController (E0 + E1 + E2_TTT + E3)

Pre-registered primary family (Global Holm m = 108 = 6 pairs x 9 cells x 2 primary metrics {Out%, J(0.5)}):
  S1-V0 (E1), Sa-S1 (E2 alone), Sb-S1 (E3 alone), Full-Sb (E2 on E1+E3), Full-Sa (E3 on E1+E2), Full-V1 (total vs frozen V1).
Secondary metrics (descriptive + 10,000-resample paired bootstrap 95% CI, plus sensitivity J(0.0), J(1.0), J_noPP):
  PP/m, HO/m, RLF/m, F_Eul/m, J(0.0), J(1.0), J_noPP.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baselines import StaticPolicy
from algo.synergy import SynergyE2TTTController
from algo.ua_ho_2d import UAHO2DController
from configs.algorithm import UAHOConfig
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from experiments.run_final_pre1212_checks import (
    _trace_sha256,
    _ue_j_cost,
    _ue_out_pct,
    apply_holm,
    paired_sign_flip_perm_test,
)
from experiments.run_v2_reviewer_pkg_n60 import _ue_record
from experiments.run_week_plan import _metrics_row
from sim.protocol import run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import generate_ue_trace

RESULTS_DIR = ROOT / "results"
CFG = UAHOConfig(eta=4.0, beta=0.25, mu_gate=0.2, warmup_e0_s=5.0, e1_use_qin=True, e1_n_w=4)
CFG_V1 = replace(CFG, enable_e2=False, enable_e3=False)
VARIANTS = ["V0", "V1", "S1", "Sa", "Sb", "Full"]
PAIRS = [("S1", "V0"), ("Sa", "S1"), ("Sb", "S1"), ("Full", "Sb"), ("Full", "Sa"), ("Full", "V1")]


def _worker(args: Tuple[SimConfig, int]):
    scfg, seed = args
    topo = build_hex_topology(scfg.scenario.isd_m, scfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(scfg, seed=seed, topology=topo)
    h0 = _trace_sha256(tr)
    dt = scfg.protocol.dt_ms
    nre = scfg.scenario.noise_dbm - scfg.scenario.re_offset_db
    res = {}
    res["static"] = run_ue_protocol(tr, StaticPolicy(3.0, 40), scfg.protocol)
    res["V0"] = run_ue_protocol(tr, SynergyE2TTTController(CFG, dt, nre, seed, use_e1=False, use_e2=False, use_e3=False, slice_t=True), scfg.protocol)
    res["V1"] = run_ue_protocol(tr, UAHO2DController(CFG_V1, dt_sim_ms=dt, noise_re_dbm=nre, seed=seed, a_h_ref=0.625, a_t_ref=0.9375), scfg.protocol)
    res["S1"] = run_ue_protocol(tr, SynergyE2TTTController(CFG, dt, nre, seed, use_e1=True, use_e2=False, use_e3=False, slice_t=True), scfg.protocol)
    res["Sa"] = run_ue_protocol(tr, SynergyE2TTTController(CFG, dt, nre, seed, use_e1=True, use_e2=True, use_e3=False, slice_t=True), scfg.protocol)
    res["Sb"] = run_ue_protocol(tr, SynergyE2TTTController(CFG, dt, nre, seed, use_e1=True, use_e2=False, use_e3=True, slice_t=True), scfg.protocol)
    res["Full"] = run_ue_protocol(tr, SynergyE2TTTController(CFG, dt, nre, seed, use_e1=True, use_e2=True, use_e3=True, slice_t=True), scfg.protocol)
    hash_ok = _trace_sha256(tr) == h0
    v0_ok = (
        res["V0"].outage_ticks == res["static"].outage_ticks
        and res["V0"].rlf == res["static"].rlf
        and res["V0"].hof_euler == res["static"].hof_euler
        and res["V0"].pp == res["static"].pp
        and res["V0"].ho_ok == res["static"].ho_ok
    )
    return res, hash_ok, v0_ok


def _boot_ci(a, b, n=10000, seed=0):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    n = 60
    suites = [
        ("UMa", SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 510000),
        ("RMa", SimConfig(RMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 520000),
        (
            "Full3D",
            SimConfig(
                UMA_AV, ProtocolConfig(), SensitivityConfig(),
                TrajectoryConfig(50.0, 60.0, 120.0, v_z_mps=5.0, alt_min_m=50.0, alt_max_m=300.0,
                                 variable_speed=True, speed_min_kmh=30.0, speed_max_kmh=160.0, turn_rate_std_deg_s=8.0),
            ),
            530000,
        ),
    ]
    report: dict = {
        "seeds": {"UMa": "510000..510059", "RMa": "520000..520059", "Full3D": "530000..530059"},
        "n_ues": n,
        "crn_sha256_all_match": True,
        "v0_equals_static_all": True,
        "cells": {},
        "global_holm_m108": {},
        "secondary_boot_ci": {},
    }
    glob: Dict[str, dict] = {}

    for load in (0.50, 0.75, 1.00):
        lk = f"load_{int(load * 100)}pct"
        report["cells"][lk] = {}
        for label, base, seed0 in suites:
            scfg = SimConfig(base.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base.trajectory)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(_worker, [(scfg, seed0 + i) for i in range(n)]))
            report["crn_sha256_all_match"] &= all(h for _, h, _ in out)
            report["v0_equals_static_all"] &= all(v for _, _, v in out)
            bk = {k: [r[k] for r, _, _ in out] for k in VARIANTS}
            rows = {k: _metrics_row(bk[k]) for k in VARIANTS}
            per_ue = {k: [_ue_record(x) for x in bk[k]] for k in VARIANTS}
            report["cells"][lk][label] = {"rows": rows, "per_ue": per_ue}

            for a, b in PAIRS:
                pk = f"{a}-{b}"
                so = paired_sign_flip_perm_test([_ue_out_pct(x) for x in bk[a]], [_ue_out_pct(x) for x in bk[b]], n_perm=200_000, seed=0)
                sj = paired_sign_flip_perm_test([_ue_j_cost(x, 0.5) for x in bk[a]], [_ue_j_cost(x, 0.5) for x in bk[b]], n_perm=200_000, seed=1)
                glob[f"{lk}|{label}|Out%|{pk}"] = dict(so)
                glob[f"{lk}|{label}|J05|{pk}"] = dict(sj)
                sec = {}
                for met in ("pp_m", "ho_ok_m", "rlf_m", "f_eul_m", "j_00", "j_10"):
                    d, lo, hi = _boot_ci([u[met] for u in per_ue[a]], [u[met] for u in per_ue[b]])
                    sec[met] = {"diff": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}
                d, lo, hi = _boot_ci(
                    [u["j_05"] - 3.0 * u["pp_m"] for u in per_ue[a]],
                    [u["j_05"] - 3.0 * u["pp_m"] for u in per_ue[b]],
                )
                sec["j_noPP"] = {"diff": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}
                report["secondary_boot_ci"][f"{lk}|{label}|{pk}"] = sec

            print(f"\n--- {label} @ {int(load*100)}% ---", flush=True)
            for k in VARIANTS:
                r = rows[k]
                print(
                    f"  {k:<4} Out={r['out_pct']:5.2f}% FEul={r['f_eul_m']:5.2f} RLF={r['rlf_m']:4.2f} PP/m={r['pp_m']:4.2f} HO/m={r['ho_m']:5.2f} J={r['j_cost']:6.2f}",
                    flush=True,
                )

    apply_holm(glob)
    report["global_holm_m108"] = glob
    summ = {}
    for a, b in PAIRS:
        pk = f"{a}-{b}"
        for met in ("Out%", "J05"):
            better = sum(1 for k, s in glob.items() if k.endswith(f"|{met}|{pk}") and s["sig_holm"] and s["diff"] < 0)
            worse = sum(1 for k, s in glob.items() if k.endswith(f"|{met}|{pk}") and s["sig_holm"] and s["diff"] > 0)
            summ[f"{pk}|{met}"] = {"better_sig": better, "worse_sig": worse}
    report["summary"] = summ

    print("\n=== SUMMARY (Global Holm m=108; significant better / worse out of 9 cells) ===", flush=True)
    print(json.dumps(summ, indent=2), flush=True)
    print(f"CRN ok: {report['crn_sha256_all_match']} | V0==static: {report['v0_equals_static_all']}", flush=True)
    out_file = RESULTS_DIR / "full_synergy_confirm_n60.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
