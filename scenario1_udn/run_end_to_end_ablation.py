"""End-to-end, same-seed UA-HO ablation runner.

Unlike trace replay, every policy controls handover inside the radio simulator,
so a counterfactual serving cell always has a physically computed RSRP/SINR.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.algorithms import UAHOAlgo
from simulation.simulation import CellularNetworkReceivedPower


def make_algorithm(**switches):
    class AblationAlgorithm(UAHOAlgo):
        def get_hom(self, current_sinr, current_rsrp, neigh_rsrps, speed):
            return super().get_hom(
                current_sinr, current_rsrp, neigh_rsrps, speed, **switches
            )

    return AblationAlgorithm


def run_one(name, algorithm_class, seed, args):
    sim = CellularNetworkReceivedPower(
        num_ues=args.ues,
        rect_len_m=1000.0,
        rect_wid_m=1000.0,
        grid_spacing_m=100.0,
        add_small_cell=True,
        sc_n_target=args.small_cells,
        sc_radius_m=120.0,
        sc_delta=0.3,
        fast_mode=True,
        show_link_lines=False,
        seed=seed,
        handover_algo_class=algorithm_class,
    )
    sim.steps = args.steps
    sim.run_animation(save_data=False)
    plt.close(sim.fig)

    duration_min = (args.steps + 1) * sim.time_per_step / 60.0
    denominator = args.ues * duration_min
    return {
        "Config": name,
        "Seed": seed,
        "HO Rate (1/min)": sum(sim.ue_ho_count) / denominator,
        "PP Rate (1/min)": sum(sim.ue_pp_count) / denominator,
        "RLF Rate (1/min)": sum(sim.ue_rlf_count_total) / denominator,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ues", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--small-cells", type=int, default=80)
    args = parser.parse_args()

    configurations = [
        ("Baseline 3GPP", None),
        ("Full UA-HO", make_algorithm()),
        ("No Density", make_algorithm(disable_den=True)),
        ("No Kinematic", make_algorithm(disable_kin=True)),
        ("No History", make_algorithm(disable_his=True)),
        ("No Signal Expert", make_algorithm(disable_sig=True)),
        ("No Hedge", make_algorithm(disable_hedge=True)),
    ]
    rows = []
    for seed in range(1, args.seeds + 1):
        for name, algorithm_class in configurations:
            print(f"Running {name}, seed {seed}/{args.seeds}")
            rows.append(run_one(name, algorithm_class, seed, args))

    raw = pd.DataFrame(rows)
    summary = raw.groupby("Config", sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().fillna(0.0)
    raw.to_csv("results/end_to_end_ablation_raw.csv", index=False)
    summary.to_csv("results/end_to_end_ablation_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
