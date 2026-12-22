"""Self-contained 5-seed CRN benchmark for Scenario 1 (Terrestrial 5G UDN).

Evaluates UA-HO (unmodified core/algorithms.py) against fixed-HOM 3GPP baselines
(3, 5, 7, 9, 10 dB) and Fuzzy Logic (Chen 2021) on 5 independent 1000x1000 m
(~80 small cells/km^2), co-channel reuse-1 (INTERF_SUPPRESSION_DB = 0 dB),
3GPP TR 38.901 UMi (50 m LOS correlation, -130 dBm sensitivity) UDN simulations.
"""
from __future__ import annotations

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
from core.rf_algo import RFHOAlgo, train_rf_model
from evaluation.evaluator import UEState
from simulation.simulation import CellularNetworkReceivedPower

SEEDS = [101, 202, 303, 404, 505]
NUM_UES_BENCH = 100
NUM_STEPS_BENCH = 600  # 600 * 0.2s = 120s per UE -> 60,000 UE-steps/seed (300k total)


def _make_fixed_baseline(hom_db: float):
    class FixedHOMBaseline(BaselineAlgo):
        def __init__(self):
            super().__init__(hom=hom_db)
    return FixedHOMBaseline


METHODS = [
    ("Baseline 3 dB", _make_fixed_baseline(3.0)),
    ("Baseline 7 dB", _make_fixed_baseline(7.0)),
    ("Baseline 10 dB", _make_fixed_baseline(10.0)),
    ("Fuzzy Logic (Chen 2021)", FuzzyHOAlgo),
    ("Random Forest (Offline)", RFHOAlgo),
    ("UA-HO (Proposed)", UAHOAlgo),
]


def _worker_seed(args):
    seed_idx, seed_val, rf_model = args
    t0 = time.perf_counter()
    RFHOAlgo._SHARED_MODEL = rf_model

    sim = CellularNetworkReceivedPower(
        num_ues=NUM_UES_BENCH,
        rect_len_m=1000.0,
        rect_wid_m=1000.0,
        grid_spacing_m=100.0,
        add_small_cell=True,
        sc_n_target=80,
        sc_radius_m=120.0,
        sc_ptx_dbm=23.0,
        sc_delta=0.3,
        headless=True,
        fast_mode=True,
        seed=seed_val,
    )
    for step in range(NUM_STEPS_BENCH):
        sim.update(step)
    rows = sim.tidy_rows
    plt.close("all")

    ues_by_method = {m_name: {} for m_name, _ in METHODS}
    max_time = max(r["time"] for r in rows)
    total_time_min = max_time / 60.0 if max_time > 0 else 1.0

    for row in rows:
        uid = int(row["ue_id"])
        for m_name, algo_cls in METHODS:
            umap = ues_by_method[m_name]
            if uid not in umap:
                umap[uid] = UEState(uid, algo_cls)
            umap[uid].update(row)

    out_rows = []
    for m_name, _ in METHODS:
        ues = ues_by_method[m_name]
        num_ues = max(1, len(ues))
        total_ho = sum(u.ho_count for u in ues.values())
        total_rlf = sum(u.rlf_count for u in ues.values())
        total_pp = sum(u.ping_pong_count for u in ues.values())
        all_homs = [h for u in ues.values() for h in u.history_HOM]
        denom = num_ues * total_time_min
        out_rows.append({
            "Seed_Idx": seed_idx,
            "Seed": seed_val,
            "Method": m_name,
            "HO_Rate": total_ho / denom,
            "PP_Rate": total_pp / denom,
            "RLF_Rate": total_rlf / denom,
            "PP_Pct": (total_pp / total_ho * 100.0) if total_ho > 0 else 0.0,
            "HOM_Mean": float(np.mean(all_homs)) if all_homs else 0.0,
            "HOM_Std": float(np.std(all_homs)) if all_homs else 0.0,
        })
    print(f"Seed {seed_idx}/5 (seed={seed_val}) done in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_rows


def main():
    t_start = time.perf_counter()
    print(
        f"Running 5-seed CRN 5G UDN benchmark "
        f"(1000x1000m, ~80 BS/km^2, {NUM_UES_BENCH} UEs x {NUM_STEPS_BENCH} steps, "
        f"INTERF_SUPP={config.INTERF_SUPPRESSION_DB} dB, N={config.N_DBM} dBm, T310={config.RLF_TIMER*0.2:.1f}s)...",
        flush=True,
    )

    rf_model = train_rf_model(train_seed=999)
    all_rows = []
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
        for seed_rows in ex.map(_worker_seed, [(i, s, rf_model) for i, s in enumerate(SEEDS, 1)]):
            all_rows.extend(seed_rows)

    raw_df = pd.DataFrame(all_rows)
    res_dir = ROOT / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(res_dir / "udn_benchmark_raw_5seeds.csv", index=False)

    order = [m[0] for m in METHODS]
    summary_rows = []
    for m in order:
        sub = raw_df[raw_df["Method"] == m]
        summary_rows.append({
            "Method": m,
            "HO_mean": sub["HO_Rate"].mean(),
            "HO_std": sub["HO_Rate"].std(ddof=1),
            "PP_mean": sub["PP_Rate"].mean(),
            "PP_std": sub["PP_Rate"].std(ddof=1),
            "RLF_mean": sub["RLF_Rate"].mean(),
            "RLF_std": sub["RLF_Rate"].std(ddof=1),
            "PP_pct_mean": sub["PP_Pct"].mean(),
            "HOM_mean": sub["HOM_Mean"].mean(),
            "HOM_std": sub["HOM_Std"].mean(),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(res_dir / "udn_benchmark_5seeds.csv", index=False)

    print(f"\n=== 5-SEED SUMMARY ({time.perf_counter()-t_start:.1f}s) ===")
    for _, r in sum_df.iterrows():
        print(
            f"{r['Method']:25s} | HO={r['HO_mean']:5.2f}±{r['HO_std']:.2f} "
            f"| PP={r['PP_mean']:4.2f}±{r['PP_std']:.2f} ({r['PP_pct_mean']:4.2f}%) "
            f"| RLF={r['RLF_mean']:.4f}±{r['RLF_std']:.4f} "
            f"| HOM={r['HOM_mean']:.2f}±{r['HOM_std']:.2f}"
        )

    # Plot 4-panel publication figure (3 bar charts + Pareto HO vs RLF)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), dpi=300)
    labels = ["3 dB", "7 dB", "10 dB", "Fuzzy", "RF", "UA-HO"]
    colors = ["#95a5a6", "#5499c7", "#1f618d", "#e67e22", "#8e44ad", "#d62728"]
    x = np.arange(len(labels))

    panels = [
        ("HO_mean", "HO_std", "(a) Handover Rate", "HO Rate (1/min)", "{:.2f}"),
        ("PP_mean", "PP_std", "(b) Ping-Pong Rate", "Ping-Pong Rate (1/min)", "{:.2f}"),
        ("RLF_mean", "RLF_std", "(c) Radio Link Failure Rate", "RLF Rate (1/min)", "{:.4f}"),
    ]
    for ax, (mc, sc, title, ylabel, fmt) in zip(axes[:3], panels):
        means = sum_df[mc].to_numpy()
        stds = sum_df[sc].to_numpy()
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=colors, edgecolor="black", linewidth=0.8)
        bars[-1].set_hatch("//")
        bars[-1].set_linewidth(1.4)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_ylim(0, np.max(means + stds) * 1.20)
        for idx_b, (b, mval, sval) in enumerate(zip(bars, means, stds)):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                mval + sval + np.max(means) * 0.025,
                fmt.format(mval),
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold" if idx_b == len(labels) - 1 else "normal",
            )

    # Panel (d): Pareto Trade-off (HO Rate vs RLF Rate)
    ax_p = axes[3]
    static_df = sum_df.iloc[:3]
    ax_p.plot(
        static_df["HO_mean"], static_df["RLF_mean"],
        "-o", color="#2980b9", linewidth=1.8, markersize=7, label="Fixed HOM (3, 7, 10 dB)", zorder=3
    )
    for idx_s, row in static_df.iterrows():
        ax_p.annotate(
            labels[idx_s],
            (row["HO_mean"], row["RLF_mean"]),
            textcoords="offset points",
            xytext=(5, 6),
            fontsize=8.5,
        )
    fuzzy_row = sum_df.iloc[3]
    ax_p.scatter(
        [fuzzy_row["HO_mean"]], [fuzzy_row["RLF_mean"]],
        marker="s", s=70, color="#e67e22", edgecolor="black", label="Fuzzy (Chen 2021)", zorder=4
    )
    rf_row = sum_df.iloc[4]
    ax_p.scatter(
        [rf_row["HO_mean"]], [rf_row["RLF_mean"]],
        marker="^", s=85, color="#8e44ad", edgecolor="black", label="Random Forest", zorder=4
    )
    uaho_row = sum_df.iloc[5]
    ax_p.scatter(
        [uaho_row["HO_mean"]], [uaho_row["RLF_mean"]],
        marker="*", s=220, color="#d62728", edgecolor="black", linewidth=0.9, label="UA-HO (Proposed)", zorder=5
    )
    ax_p.annotate(
        "UA-HO",
        (uaho_row["HO_mean"], uaho_row["RLF_mean"]),
        textcoords="offset points",
        xytext=(-12, -15),
        fontsize=9,
        fontweight="bold",
        color="#d62728",
    )
    ax_p.set_title("(d) HO vs. RLF Trade-off (Lower-Left Better)", fontweight="bold")
    ax_p.set_xlabel("HO Rate (1/min)")
    ax_p.set_ylabel("RLF Rate (1/min)")
    ax_p.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Scenario 1 (5G UDN, 1000x1000 m, ~80 BS/km^2, Co-Channel 0 dB, 5 Seeds): UA-HO vs. Fixed HOM (3-10 dB) & Fuzzy",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_fig = fig_dir / "udn_benchmark_5seeds.png"
    plt.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {out_fig}", flush=True)


if __name__ == "__main__":
    main()
