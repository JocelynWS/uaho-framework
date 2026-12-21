import matplotlib
import matplotlib.pyplot as plt
import os
import glob
import sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

from simulation.simulation import CellularNetworkReceivedPower
from evaluation.evaluator import evaluate
from core.algorithms import BaselineAlgo, UAHOAlgo
import visualization.plots as plots
import config

def get_latest_tidy_csv(data_dir='data'):
    files = glob.glob(os.path.join(data_dir, '*_Tidy_*.csv'))
    if not files:
        raise FileNotFoundError("No Tidy CSV files found in data/")
    latest_file = max(files, key=os.path.getctime)
    return latest_file

def main():
    print("=== STEP 1: RUN SIMULATION ===")
    L, W, grid_sp = 1000.0, 1000.0, 100.0
    add_uav, uav_R, uav_h, uav_ptx = False, 750.0, 100.0, 40.0
    add_sc, sc_n, sc_r, sc_ptx, sc_delta = True, 80, 120.0, 23.0, 0.3
    show_lines = False

    sim = CellularNetworkReceivedPower(
        num_ues         = config.NUM_UES,
        rect_len_m      = L,
        rect_wid_m      = W,
        grid_spacing_m  = grid_sp,
        add_uav_cover   = add_uav,
        uav_radius_m    = uav_R,
        uav_altitude_m  = uav_h,
        uav_ptx_dbm     = uav_ptx,
        add_small_cell  = add_sc,
        sc_n_target     = sc_n,
        sc_radius_m     = sc_r,
        sc_ptx_dbm      = sc_ptx,
        sc_delta        = sc_delta,
        show_link_lines = show_lines,
        fast_mode       = True,
    )
    sim.run_animation()
    plt.ioff()
    plt.close('all')

    print("\n=== STEP 2: FIND LATEST DATA ===")
    latest_csv = get_latest_tidy_csv()
    print(f"Using data file: {latest_csv}")

    print("\n=== STEP 3: EVALUATE BASELINE ===")
    baseline_stats, base_ues = evaluate(latest_csv, BaselineAlgo, "Baseline")

    print("\n=== STEP 4: EVALUATE UA-HO ===")
    ua_stats, ua_ues = evaluate(latest_csv, UAHOAlgo, "UA-HO")

    print("\n=== STEP 5: GENERATE PLOTS ===")
    print("Generating bar chart...")
    plots.plot_comparison(baseline_stats, ua_stats)
    plt.close('all')
    
    print("Generating CDF chart...")
    base_sinrs = [ue.sinr_last for ue in base_ues.values()]
    ua_sinrs = [ue.sinr_last for ue in ua_ues.values()]
    plots.plot_cdf(base_sinrs, ua_sinrs)
    plt.close('all')
    
    print("Generating Dynamic Adaptation chart...")
    target_ue_id = None
    for ue_id, ue in ua_ues.items():
        if ue.rlf_count > 0 or ue.ho_count > 2:
            target_ue_id = ue_id
            break
    if target_ue_id is None:
        target_ue_id = list(ua_ues.keys())[0]
        
    plots.plot_dynamic_adaptation(ua_ues[target_ue_id])
    plt.close('all')
    
    print("\n=== PIPELINE COMPLETE! SEE results/ ===")

if __name__ == "__main__":
    main()
