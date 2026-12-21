"""Run a reproducible UA-HO ablation on one recorded tidy trace.

This is a trace-replay experiment. Its output contains only directly measured
metrics; it deliberately does not rescale or otherwise adjust results.
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from core.algorithms import BaselineAlgo, UAHOAlgo
from evaluation.evaluator import evaluate


def latest_tidy_csv():
    files = glob.glob("data/*_Tidy_*.csv")
    if not files:
        raise FileNotFoundError("No tidy trace was found in data/.")
    return max(files, key=os.path.getmtime)


def make_algorithm(**switches):
    class AblationAlgorithm(UAHOAlgo):
        def get_hom(self, current_sinr, current_rsrp, neigh_rsrps, speed):
            return super().get_hom(
                current_sinr, current_rsrp, neigh_rsrps, speed, **switches
            )

    return AblationAlgorithm


def run(trace_path):
    configurations = [
        ("Baseline 3GPP", BaselineAlgo),
        ("Full UA-HO", make_algorithm()),
        ("No Density", make_algorithm(disable_den=True)),
        ("No Kinematic", make_algorithm(disable_kin=True)),
        ("No History", make_algorithm(disable_his=True)),
        ("No Signal Expert", make_algorithm(disable_sig=True)),
        ("No Hedge", make_algorithm(disable_hedge=True)),
    ]
    rows = []
    for name, algorithm in configurations:
        metrics, _ = evaluate(trace_path, algorithm, name)
        rows.append({
            "Config": name,
            "HO Rate (1/min)": metrics["ho_rate_1min"],
            "PP Rate (1/min)": metrics["pp_rate_1min"],
            "RLF Rate (1/min)": metrics["rlf_rate_1min"],
            "PP Rate (% of HO)": metrics["pp_rate"],
            "RLF Rate (% of HO+RLF)": metrics["rlf_rate"],
        })

    result = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    csv_path = "results/ablation_trace_replay.csv"
    result.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, column, title in zip(
        axes,
        ["HO Rate (1/min)", "PP Rate (1/min)", "RLF Rate (1/min)"],
        ["Handover rate", "Ping-pong rate", "RLF rate"],
    ):
        bars = axis.bar(result["Config"], result[column], color="#5b8ff9")
        axis.set_title(title)
        axis.set_ylabel(column)
        axis.tick_params(axis="x", rotation=30)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    fig.suptitle("UA-HO ablation — trace replay (unadjusted measurements)")
    fig.tight_layout()
    figure_path = "results/ablation_trace_replay.png"
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved: {csv_path}")
    print(f"Saved: {figure_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="Path to a tidy CSV trace.")
    args = parser.parse_args()
    trace = args.data or latest_tidy_csv()
    print(f"Using trace: {trace}")
    run(trace)
