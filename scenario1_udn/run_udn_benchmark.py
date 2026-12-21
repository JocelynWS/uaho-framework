"""Benchmark UA-HO against 5 diverse 3GPP & literature handover baselines
across 5 independent 300-UE, 1500-step, 80-small-cell 5G UDN traces.

Compared methods:
  1. 3GPP Nominal A3       (HOM = 3 dB, TTT = 400 ms)
  2. 3GPP Conservative A3  (HOM = 5 dB, TTT = 400 ms)
  3. 3GPP Long-TTT A3      (HOM = 3 dB, TTT = 800 ms)
  4. Velocity-Adaptive HOM (HOM in [2, 6] dB based on UE speed)
  5. Fuzzy Logic           (Chen 2021, SINR + delta-SINR fuzzy controller)
  6. UA-HO (Proposed)      (Uncertainty-Aware Multi-Expert Hedge, original)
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


class VelocityAdaptiveAlgo:
    """Standard speed-adaptive HOM baseline (HOM in [2.0, 6.0] dB):
    higher margin at pedestrian/low speeds to curb ping-pong, lower margin at
    higher vehicular speeds to avoid late handovers.
    """
    def __init__(self, hom_min: float = 2.0, hom_max: float = 6.0, v_ref: float = 15.0):
        self.hom_min = hom_min
        self.hom_max = hom_max
        self.v_ref = v_ref

    def get_hom(self, current_sinr, current_rsrp, neigh_rsrps, speed, **kwargs):
        ratio = min(max(float(speed) / self.v_ref, 0.0), 1.0)
        return float(self.hom_max - (self.hom_max - self.hom_min) * ratio)


def _make_fixed_baseline(hom_db: float):
    class FixedHOMBaseline(BaselineAlgo):
        def __init__(self):
            super().__init__(hom=hom_db)
    return FixedHOMBaseline


# (Display name, algo factory, ttt_steps override)
METHODS = [
    ("3GPP A3 (3 dB, 400 ms)", _make_fixed_baseline(3.0), 2),
    ("3GPP A3 (5 dB, 400 ms)", _make_fixed_baseline(5.0), 2),
    ("3GPP Long-TTT (3 dB, 800 ms)", _make_fixed_baseline(3.0), 4),
    ("Velocity-Adaptive (2-6 dB)", VelocityAdaptiveAlgo, 2),
    ("Fuzzy Logic (Chen 2021)", FuzzyHOAlgo, 2),
    ("UA-HO (Proposed)", UAHOAlgo, 2),
]


def _worker_seed(args):
    seed_idx, trace_name = args
    t0 = time.perf_counter()
    df = pd.read_csv(DATA_DIR / trace_name)

    ues_by_method = {m_name: {} for m_name, _, _ in METHODS}
    ue_ids_col = df["ue_id"].to_numpy()
    times_col = df["time"].to_numpy()
    serv_ids_col = df["serving_id"].to_numpy()
    serv_rsrps_col = df["serving_rsrp"].to_numpy()
    speeds_col = df["speed"].to_numpy()
    n_ids_col = df["neighbor_ids"].tolist()
    n_rsrps_col = df["neighbor_rsrps"].tolist()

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
        for m_name, algo_cls, ttt_steps in METHODS:
            config.TTT_STEPS = ttt_steps
            umap = ues_by_method[m_name]
            if uid not in umap:
                umap[uid] = UEState(uid, algo_cls)
            umap[uid].update(row)
    config.TTT_STEPS = 2

    max_time = float(np.max(times_col))
    total_time_min = max_time / 60.0 if max_time > 0 else 1.0
    out_rows = []
    for m_name, _, _ in METHODS:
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
    t_start = time.perf_counter()
    print(f"Running 5-seed multi-baseline benchmark (N_DBM={config.N_DBM}, T310={config.RLF_TIMER*0.2:.1f}s)...", flush=True)

    all_rows = []
    with ProcessPoolExecutor(max_workers=len(TRACES)) as ex:
        for seed_rows in ex.map(_worker_seed, list(enumerate(TRACES, 1))):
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
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(res_dir / "udn_benchmark_5seeds.csv", index=False)

    print(f"\n=== 5-SEED SUMMARY ({time.perf_counter()-t_start:.1f}s) ===")
    for _, r in sum_df.iterrows():
        print(
            f"{r['Method']:30s} | HO={r['HO_mean']:5.2f}±{r['HO_std']:.2f} "
            f"| PP={r['PP_mean']:4.2f}±{r['PP_std']:.2f} ({r['PP_pct_mean']:5.2f}%) "
            f"| RLF={r['RLF_mean']:.4f}±{r['RLF_std']:.4f}"
        )

    # Plot 3-panel publication figure
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=300)
    labels = [
        "3GPP A3\n(3 dB, 400ms)",
        "3GPP A3\n(5 dB, 400ms)",
        "3GPP Long-TTT\n(3 dB, 800ms)",
        "Velocity-Adapt\n(2-6 dB)",
        "Fuzzy Logic\n(Chen 2021)",
        "UA-HO\n(Proposed)",
    ]
    colors = ["#7f8c8d", "#5dade2", "#48c9b0", "#af7ac5", "#e67e22", "#1f77b4"]
    x = np.arange(len(labels))

    panels = [
        ("HO_mean", "HO_std", "(a) Handover Rate", "HO Rate (1/min)", "{:.2f}"),
        ("PP_mean", "PP_std", "(b) Ping-Pong Rate", "Ping-Pong Rate (1/min)", "{:.2f}"),
        ("RLF_mean", "RLF_std", "(c) Radio Link Failure Rate", "RLF Rate (1/min)", "{:.4f}"),
    ]
    for ax, (mc, sc, title, ylabel, fmt) in zip(axes, panels):
        means = sum_df[mc].to_numpy()
        stds = sum_df[sc].to_numpy()
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
        bars[-1].set_hatch("//")
        bars[-1].set_linewidth(1.5)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, np.max(means + stds) * 1.18)
        for idx_b, (b, mval, sval) in enumerate(zip(bars, means, stds)):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                mval + sval + np.max(means) * 0.025,
                fmt.format(mval),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if idx_b == len(labels) - 1 else "normal",
            )

    fig.suptitle(
        "Scenario 1 (5G UDN, 80 Small Cells, 300 UEs, 5 Seeds): UA-HO vs. 3GPP & Adaptive Baselines",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_fig = fig_dir / "udn_benchmark_5seeds.png"
    plt.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {out_fig}", flush=True)


if __name__ == "__main__":
    main()
