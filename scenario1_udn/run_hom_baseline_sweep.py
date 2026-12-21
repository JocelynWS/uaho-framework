"""Compare UA-HO and Fuzzy Logic against fixed-HOM baselines (3, 5, 7, 8, 9 dB)
across 5 independent 300-UE, 1500-step, 80-small-cell UDN traces.

Optimized: loads & parses each seed CSV ONCE per worker (5 parallel workers),
then runs the exact UEState.update logic for all 7 algorithms simultaneously.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from core.algorithms import BaselineAlgo, UAHOAlgo
from core.fuzzy_algo import FuzzyHOAlgo
from evaluation.evaluator import UEState

_env_data = os.environ.get("UAHO_DATA_DIR")
if _env_data:
    DATA_DIR = Path(_env_data)
elif (ROOT / "data").exists():
    DATA_DIR = ROOT / "data"
else:
    DATA_DIR = ROOT.parent.parent / "data"
TRACES = [
    "300_UE_Tidy_20260820_110403.csv",
    "300_UE_Tidy_20260820_122949.csv",
    "300_UE_Tidy_20260820_191958.csv",
    "300_UE_Tidy_20260820_213845.csv",
    "300_UE_Tidy_20260820_232849.csv",
]

METHODS = [
    ("Baseline 3 dB", 3.0),
    ("Baseline 5 dB", 5.0),
    ("Baseline 7 dB", 7.0),
    ("Baseline 8 dB", 8.0),
    ("Baseline 9 dB", 9.0),
    ("Fuzzy Logic", None),
    ("UA-HO", None),
]


def _make_baseline(hom_db: float):
    class FixedHOMBaseline(BaselineAlgo):
        def __init__(self):
            super().__init__(hom=hom_db)
    return FixedHOMBaseline


def _worker_seed(args):
    seed_idx, trace_name = args
    t0 = time.perf_counter()
    trace_path = DATA_DIR / trace_name
    df = pd.read_csv(trace_path)

    # Pre-initialize UEState dicts for all 7 algorithms on this single pass
    algo_classes = {}
    for m_name, h_val in METHODS:
        if m_name == "UA-HO":
            algo_classes[m_name] = UAHOAlgo
        elif m_name == "Fuzzy Logic":
            algo_classes[m_name] = FuzzyHOAlgo
        else:
            algo_classes[m_name] = _make_baseline(h_val)

    ues_by_method = {m_name: {} for m_name, _ in METHODS}
    ue_ids_col = df["ue_id"].to_numpy()
    times_col = df["time"].to_numpy()
    serv_ids_col = df["serving_id"].to_numpy()
    serv_rsrps_col = df["serving_rsrp"].to_numpy()
    speeds_col = df["speed"].to_numpy()
    n_ids_col = df["neighbor_ids"].tolist()
    n_rsrps_col = df["neighbor_rsrps"].tolist()

    # Exact same row dict interface as evaluator.UEState.update
    for idx in range(len(df)):
        uid = int(ue_ids_col[idx])
        row = {
            "ue_id": uid,
            "time": times_col[idx],
            "serving_id": serv_ids_col[idx],
            "serving_rsrp": serv_rsrps_col[idx],
            "speed": speeds_col[idx],
            "neighbor_ids": n_ids_col[idx],
            "neighbor_rsrps": n_rsrps_col[idx],
        }
        for m_name, _ in METHODS:
            umap = ues_by_method[m_name]
            if uid not in umap:
                umap[uid] = UEState(uid, algo_classes[m_name])
            umap[uid].update(row)

    max_time = float(np.max(times_col))
    total_time_min = max_time / 60.0 if max_time > 0 else 1.0
    out_rows = []
    for m_name, _ in METHODS:
        ues = ues_by_method[m_name]
        num_ues = max(1, len(ues))
        total_ho = sum(u.ho_count for u in ues.values())
        total_rlf = sum(u.rlf_count for u in ues.values())
        total_pp = sum(u.ping_pong_count for u in ues.values())
        denom = num_ues * total_time_min
        out_rows.append({
            "Seed": seed_idx,
            "Trace": trace_name,
            "Method": m_name,
            "HO_Rate": total_ho / denom,
            "PP_Rate": total_pp / denom,
            "RLF_Rate": total_rlf / denom,
            "PP_Pct": (total_pp / total_ho * 100.0) if total_ho > 0 else 0.0,
            "RLF_Pct": (total_rlf / (total_ho + total_rlf) * 100.0) if (total_ho + total_rlf) > 0 else 0.0,
        })
    print(f"Seed {seed_idx}/5 ({trace_name}) done in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_rows


def main():
    print(f"Running 5 parallel seed workers (7 methods each = 35 evaluations)...", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        nested = list(ex.map(_worker_seed, [(i + 1, tr) for i, tr in enumerate(TRACES)]))
    rows = [r for sub in nested for r in sub]

    df = pd.DataFrame(rows)
    out_res = ROOT / "results"
    out_fig = out_res / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_res / "hom_baseline_sweep_raw_5seeds.csv", index=False)

    order = [m[0] for m in METHODS]
    summ = (
        df.groupby("Method")[["HO_Rate", "PP_Rate", "RLF_Rate", "PP_Pct"]]
        .agg(["mean", "std"])
        .reindex(order)
    )
    flat = pd.DataFrame({
        "Method": order,
        "HO_mean": summ[("HO_Rate", "mean")].values,
        "HO_std": summ[("HO_Rate", "std")].values,
        "PP_mean": summ[("PP_Rate", "mean")].values,
        "PP_std": summ[("PP_Rate", "std")].values,
        "RLF_mean": summ[("RLF_Rate", "mean")].values,
        "RLF_std": summ[("RLF_Rate", "std")].values,
        "PP_pct_mean": summ[("PP_Pct", "mean")].values,
    })
    flat.to_csv(out_res / "hom_baseline_sweep_5seeds.csv", index=False)

    print("\n=== SUMMARY (5 seeds x 300 UEs x 1500 steps, 80 small cells) ===", flush=True)
    for _, r in flat.iterrows():
        print(
            f"  {r['Method']:<15} | HO = {r['HO_mean']:6.3f} ± {r['HO_std']:.3f} "
            f"| PP = {r['PP_mean']:5.3f} ± {r['PP_std']:.3f} ({r['PP_pct_mean']:5.2f}%) "
            f"| RLF = {r['RLF_mean']:.4f} ± {r['RLF_std']:.4f}",
            flush=True,
        )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    cols = ["#ADB5BD", "#868E96", "#6C757D", "#495057", "#343A40", "#FD7E14", "#0B5ED7"]
    specs = [
        ("HO_mean", "HO_std", "Handover Rate (HO/UE/min)", "(a) Handover Rate"),
        ("PP_mean", "PP_std", "Ping-Pong Rate (PP/UE/min)", "(b) Ping-Pong Rate"),
        ("RLF_mean", "RLF_std", "RLF Rate (RLF/UE/min)", "(c) Radio Link Failure Rate"),
    ]
    x = np.arange(len(order))
    for ax, (mc, sc, ylab, title) in zip(axes, specs):
        vals = flat[mc].values
        errs = flat[sc].values
        bars = ax.bar(x, vals, yerr=errs, capsize=3, color=cols, edgecolor="#222", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("Baseline ", "Base\n") for m in order], fontsize=8.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fmt = "{:.4f}" if "RLF" in mc else "{:.2f}"
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.02 * vals.max(), fmt.format(v), ha="center", va="bottom", fontsize=8.0)

    fig.suptitle("Scenario 1 (5G UDN, 80 Small Cells, 300 UEs, 5 Seeds): UA-HO vs. Fixed-HOM Baselines (3–9 dB) & Fuzzy Logic", fontweight="bold")
    fig.tight_layout()
    fig_path = out_fig / "hom_baseline_sweep_5seeds.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_res / 'hom_baseline_sweep_5seeds.csv'} and {fig_path}", flush=True)


if __name__ == "__main__":
    main()
