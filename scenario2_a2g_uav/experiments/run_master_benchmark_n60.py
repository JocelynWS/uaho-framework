"""Full 13-method benchmark on strictly unseen seeds 510k-530k (N=60 per scenario, 9 cells).

Reuses exact CRN per-UE results of V0 (=HD_BO(3,40)), V1, S1, Sa, Sb, Full from
`results/full_synergy_confirm_n60.json` and evaluates all remaining baseline algorithms
on the exact same 540 UE traces:
  1. A3_2dB          : Standard 3GPP Static(2.0 dB, 160 ms)
  2. Set1(3,480)     : Conservative 3GPP Set 1 (3.0 dB, 480 ms)
  3. Set5(-1,40)     : Aggressive 3GPP Set 5 (-1.0 dB, 40 ms)
  4. Static(4,40)    : Low-load oracle static (4.0 dB, 40 ms)
  5. Static(2,40)    : High-load oracle static (2.0 dB, 40 ms)
  6. HD_BO(3,40)     : GP Bayesian Optimization static anchor (== V0, verified 540/540)
  7. RF_OOD          : Offline Random Forest (trained on UMa h=50m, seeds 150000..150009)
  8. GBT_OOD         : Offline HistGradientBoosting (trained on UMa h=50m, seeds 150000..150009)
  9. PPO_OOD         : Offline PPO Actor-Critic (trained on UMa h=50m, seeds 150000..150009)
 10. DH_2D_Free      : Direct 2D Hedge (unanchored prior 2 dB, 160 ms)
 11. DH_2D_Anc(3,40) : Direct 2D Hedge (anchored at 3 dB, 40 ms)
 12. UA_V1(E0+E1)    : Frozen original UAHO2DController (E0 + E1)
 13. UA_Full(4-Exp)  : SynergyE2TTTController (E0 + E1 + E2_TTT + E3)
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baselines import (
    DirectHedge2DController,
    StaticPolicy,
    baseline_set1_policy,
    baseline_set5_policy,
)
from algo.bo_ppo_baselines import LinearSoftmaxPPO, PPOController
from algo.ml_baselines import OfflineMLController, collect_hindsight_dataset, fit_ml_model
from configs.algorithm import UAHOConfig
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from experiments.run_final_pre1212_checks import (
    _trace_sha256,
    apply_holm,
    paired_sign_flip_perm_test,
)
from experiments.run_v2_reviewer_pkg_n60 import _ue_record
from experiments.run_week_plan import _metrics_row
from sim.protocol import run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import generate_ue_trace

RESULTS_DIR = ROOT / "results"
CFG_DH = UAHOConfig(eta=4.0, warmup_e0_s=5.0)
EXTRA_NAMES = [
    "A3_2dB",
    "Set1(3,480)",
    "Set5(-1,40)",
    "Static(4,40)",
    "Static(2,40)",
    "RF_OOD",
    "GBT_OOD",
    "PPO_OOD",
    "DH_2D_Free",
    "DH_2D_Anc(3,40)",
]


def _worker(args: Tuple[SimConfig, int, object, object, object]):
    scfg, seed, rf_ood, gbt_ood, ppo_ood = args
    topo = build_hex_topology(scfg.scenario.isd_m, scfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(scfg, seed=seed, topology=topo)
    h0 = _trace_sha256(tr)
    dt = scfg.protocol.dt_ms
    nre = scfg.scenario.noise_dbm - scfg.scenario.re_offset_db
    res = {
        "A3_2dB": run_ue_protocol(tr, StaticPolicy(2.0, 160), scfg.protocol),
        "Set1(3,480)": run_ue_protocol(tr, baseline_set1_policy(), scfg.protocol),
        "Set5(-1,40)": run_ue_protocol(tr, baseline_set5_policy(), scfg.protocol),
        "Static(4,40)": run_ue_protocol(tr, StaticPolicy(4.0, 40), scfg.protocol),
        "Static(2,40)": run_ue_protocol(tr, StaticPolicy(2.0, 40), scfg.protocol),
        "RF_OOD": run_ue_protocol(tr, OfflineMLController(rf_ood, UAHOConfig(), dt_sim_ms=dt), scfg.protocol),
        "GBT_OOD": run_ue_protocol(tr, OfflineMLController(gbt_ood, UAHOConfig(), dt_sim_ms=dt), scfg.protocol),
        "PPO_OOD": run_ue_protocol(tr, PPOController(ppo_ood, UAHOConfig(), dt_sim_ms=dt), scfg.protocol),
        "DH_2D_Free": run_ue_protocol(tr, DirectHedge2DController(CFG_DH, dt_sim_ms=dt, noise_re_dbm=nre, a_h_ref=0.75, a_t_ref=0.75), scfg.protocol),
        "DH_2D_Anc(3,40)": run_ue_protocol(tr, DirectHedge2DController(CFG_DH, dt_sim_ms=dt, noise_re_dbm=nre, a_h_ref=0.625, a_t_ref=0.9375), scfg.protocol),
    }
    return res, (_trace_sha256(tr) == h0)


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    n = 60

    # Load exact 510k-530k Synergy confirmatory results
    syn = json.load(open(RESULTS_DIR / "full_synergy_confirm_n60.json", encoding="utf-8"))

    # Train OOD offline ML/RL baselines on separate UMa h=50m training traces (seeds 150000..150009)
    print("Training OOD baselines (RF_OOD, GBT_OOD, PPO_OOD) on UMa h=50m seeds 150000..150009...", flush=True)
    cfg_ood = SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(50.0, 60.0, 90.0))
    topo_uma = build_hex_topology(UMA_AV.isd_m, UMA_AV.sector_azimuths_deg)
    ood_tr = [generate_ue_trace(cfg_ood, seed=150000 + i, topology=topo_uma) for i in range(10)]
    x_ood, y_ood = collect_hindsight_dataset(
        ood_tr, UAHOConfig(), cfg_ood.protocol, noise_re_dbm=UMA_AV.noise_dbm - UMA_AV.re_offset_db
    )
    rf_ood = fit_ml_model(x_ood, y_ood, model_type="rf", seed=0)
    gbt_ood = fit_ml_model(x_ood, y_ood, model_type="gbt", seed=0)
    ppo_ood = LinearSoftmaxPPO(n_features=11, n_actions=11, hidden=32, seed=0)
    ppo_ood.train_on_traces(ood_tr, UAHOConfig(), cfg_ood.protocol, n_epochs=6, seed=0)
    print("Done training OOD baselines.", flush=True)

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

    compare_baselines = ["A3_2dB", "HD_BO(3,40)", "RF_OOD", "GBT_OOD", "PPO_OOD", "DH_2D_Anc(3,40)", "UA_V1(E0+E1)"]
    holm_vs_all: Dict[str, dict] = {}
    master: dict = {
        "seeds": syn["seeds"],
        "n_ues": n,
        "crn_sha256_all_match": True,
        "cells": {},
        "holm_full_vs_baselines_m126": {},
        "summary_full_vs_baselines": {},
    }

    for load in (0.50, 0.75, 1.00):
        lk = f"load_{int(load * 100)}pct"
        master["cells"][lk] = {}
        for label, base, seed0 in suites:
            scfg = SimConfig(base.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base.trajectory)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(_worker, [(scfg, seed0 + i, rf_ood, gbt_ood, ppo_ood) for i in range(n)]))
            master["crn_sha256_all_match"] &= all(h for _, h in out)

            extra_bk = {k: [r[k] for r, _ in out] for k in EXTRA_NAMES}
            extra_rows = {k: _metrics_row(extra_bk[k]) for k in EXTRA_NAMES}
            extra_pu = {k: [_ue_record(x) for x in extra_bk[k]] for k in EXTRA_NAMES}

            syn_cell = syn["cells"][lk][label]
            rows = {
                "A3_2dB": extra_rows["A3_2dB"],
                "Set1(3,480)": extra_rows["Set1(3,480)"],
                "Set5(-1,40)": extra_rows["Set5(-1,40)"],
                "Static(4,40)": extra_rows["Static(4,40)"],
                "Static(2,40)": extra_rows["Static(2,40)"],
                "HD_BO(3,40)": syn_cell["rows"]["V0"],
                "RF_OOD": extra_rows["RF_OOD"],
                "GBT_OOD": extra_rows["GBT_OOD"],
                "PPO_OOD": extra_rows["PPO_OOD"],
                "DH_2D_Free": extra_rows["DH_2D_Free"],
                "DH_2D_Anc(3,40)": extra_rows["DH_2D_Anc(3,40)"],
                "UA_V1(E0+E1)": syn_cell["rows"]["V1"],
                "UA_Full(4-Exp)": syn_cell["rows"]["Full"],
            }
            pu_map = {
                "A3_2dB": extra_pu["A3_2dB"],
                "HD_BO(3,40)": syn_cell["per_ue"]["V0"],
                "RF_OOD": extra_pu["RF_OOD"],
                "GBT_OOD": extra_pu["GBT_OOD"],
                "PPO_OOD": extra_pu["PPO_OOD"],
                "DH_2D_Anc(3,40)": extra_pu["DH_2D_Anc(3,40)"],
                "UA_V1(E0+E1)": syn_cell["per_ue"]["V1"],
                "UA_Full(4-Exp)": syn_cell["per_ue"]["Full"],
            }
            master["cells"][lk][label] = {"rows": rows}

            full_o = [u["out_pct"] for u in pu_map["UA_Full(4-Exp)"]]
            full_j = [u["j_05"] for u in pu_map["UA_Full(4-Exp)"]]
            for bname in compare_baselines:
                bo = [u["out_pct"] for u in pu_map[bname]]
                bj = [u["j_05"] for u in pu_map[bname]]
                holm_vs_all[f"{lk}|{label}|Out%|Full-{bname}"] = dict(
                    paired_sign_flip_perm_test(full_o, bo, n_perm=200_000, seed=0)
                )
                holm_vs_all[f"{lk}|{label}|J05|Full-{bname}"] = dict(
                    paired_sign_flip_perm_test(full_j, bj, n_perm=200_000, seed=1)
                )

            print(f"\n=== {int(load*100)}% | {label} (Unseen 510k-530k, N=60) ===", flush=True)
            for name, r in rows.items():
                print(
                    f"  {name:<16} Out={r['out_pct']:5.2f}% RLF={r['rlf_m']:4.2f} FEul={r['f_eul_m']:5.2f} "
                    f"PP/m={r['pp_m']:5.2f} HO/m={r['ho_m']:6.2f} J={r['j_cost']:6.2f}",
                    flush=True,
                )

    apply_holm(holm_vs_all)
    master["holm_full_vs_baselines_m126"] = holm_vs_all
    summ = {}
    for bname in compare_baselines:
        for met in ("Out%", "J05"):
            better = sum(1 for k, s in holm_vs_all.items() if k.endswith(f"|{met}|Full-{bname}") and s["sig_holm"] and s["diff"] < 0)
            worse = sum(1 for k, s in holm_vs_all.items() if k.endswith(f"|{met}|Full-{bname}") and s["sig_holm"] and s["diff"] > 0)
            summ[f"Full-{bname}|{met}"] = {"better_sig": better, "worse_sig": worse}
    master["summary_full_vs_baselines"] = summ

    print("\n=== SUMMARY: UA_Full(4-Exp) vs ALL BASELINES (Global Holm m=126; better / worse of 9 cells) ===", flush=True)
    print(json.dumps(summ, indent=2), flush=True)
    out_file = RESULTS_DIR / "master_synergy_vs_all_n60.json"
    out_file.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
