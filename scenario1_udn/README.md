# Scenario 1 — Terrestrial 5G UDN Handover Optimization (`UA-HO`)

Implementation of the **Uncertainty-Aware Handover (UA-HO)** algorithm for **5G Ultra-Dense Networks (UDNs)** with Control/User-plane split.

---

## Architecture & Algorithm Overview

UA-HO dynamically adapts the Event A3 Handover Margin `HOM(t) ∈ [1.0, 10.0] dB` at each decision step (`Δt = 0.2 s`) using **four online uncertainty estimators** combined via **Hedge online learning**:

1. **Spatial Density Uncertainty (`U_den`)**: Measures local small-cell interference/congestion via softmax-weighted neighbor RSRP selectivity (`γ = 0.02`, `τ_RSRP = 3.0 dB`).
2. **Kinematic Uncertainty (`U_kin`)**: Captures UE speed and directional movement relative to the serving cell (`λ_v = 0.01`, `β = 2.0`, `α_kin = 0.05`).
3. **Historical Handover Instability (`U_his`)**: Tracks recent handover/ping-pong volatility over a sliding window (`W = 10`, `μ = 1.0`).
4. **Signal Trend Uncertainty (`U_sig`)**: Forecasts short-horizon SINR degradation via EMA-smoothed SINR slope (`α_EMA = 0.3`, `τ_f = 0.2 s`, `Δ_pen = 2.0`, `κ = 1.0`, `δ = 3.0 dB`).

All parameters in [`config.py`](config.py):
- **Deployment**: `80` small cells (`R = 120 m`, `h_BS = 6 m`, `f_c = 30 GHz`, `BW = 100 MHz`) overlaid with Macro BS (`f_c = 2 GHz`, `P_tx = 46 dBm`, `BW = 20 MHz`), `300` mobile UEs, `1500` steps (`300 s`, `Δt = 0.2 s`).
- **Radio & 3GPP Timers**: `N = -100 dBm`, `SENSITIVITY = -130 dBm`, `INTERF_SUPPRESSION = 25 dB`, `RLF_THRESHOLD = -8.0 dB`, `T310 = 1.0 s` (`RLF_TIMER = 5`), `TTT = 0.4 s` (`TTT_STEPS = 2`), `T_MTS = 1.0 s` (`5` steps).

---

## Directory Structure

```text
scenario1_udn/
├── config.py                      # Paper-synced radio & UA-HO hyperparameters
├── main.py                        # End-to-end simulation -> evaluation -> plotting
├── run_hom_baseline_sweep.py      # 5-seed multi-HOM fairness sweep (3, 5, 7, 8, 9 dB + Fuzzy + UA-HO)
├── run_ablation_80bs.py           # Per-uncertainty ablation on 80-small-cell trace
├── run_end_to_end_ablation.py     # Multi-seed end-to-end ablation runner
├── core/
│   ├── algorithms.py              # BaselineAlgo & UAHOAlgo (Eq. 2–18)
│   └── fuzzy_algo.py              # FuzzyHOAlgo (Chen 2021, SINR + ΔSINR)
├── simulation/                    # Hexagonal layout, 3GPP pathloss/shadowing, UE mobility, CSV logger
├── evaluation/evaluator.py        # Event A3 / TTT / RLF / Ping-Pong state machine
├── visualization/plots.py         # Comparison bar charts, SINR CDF, UE0 dynamic HOM trajectory
├── results/
│   ├── hom_baseline_sweep_5seeds.csv
│   ├── hom_baseline_sweep_raw_5seeds.csv
│   ├── ablation_study_80bs.csv
│   ├── end_to_end_ablation_summary.csv
│   └── figures/
```

---

## Experimental Results

### Multi-HOM Benchmark (`results/hom_baseline_sweep_5seeds.csv`)
Evaluated across fixed-HOM baselines (`3, 5, 7, 8, 9 dB`), `Fuzzy Logic (Chen 2021)`, and `UA-HO` on 5 independent 300-UE × 1500-step, 80-small-cell traces (`N = -100 dBm, Δt = 0.2 s, T310 = 1.0 s`):

| Method | HO Rate (1/min) | Ping-Pong (1/min) | RLF Rate (1/min) | PP / HO (%) |
|---|---:|---:|---:|---:|
| Baseline 3 dB | `29.36 ± 1.09` | `5.56 ± 0.44` | `0.0792 ± 0.0073` | `18.91%` |
| Baseline 5 dB | `25.40 ± 0.96` | `4.17 ± 0.34` | `0.0732 ± 0.0070` | `16.41%` |
| Baseline 7 dB | `22.04 ± 0.83` | `3.12 ± 0.27` | `0.0705 ± 0.0079` | `14.16%` |
| Baseline 8 dB | `20.51 ± 0.79` | `2.70 ± 0.24` | `0.0673 ± 0.0051` | `13.16%` |
| Baseline 9 dB | `19.08 ± 0.67` | `2.31 ± 0.20` | `0.0633 ± 0.0054` | `12.09%` |
| Fuzzy Logic (Chen 2021) | `31.60 ± 1.14` | `6.43 ± 0.46` | `0.0868 ± 0.0076` | `20.32%` |
| **UA-HO (Proposed)** | **`17.72 ± 0.66`** | **`1.95 ± 0.19`** | **`0.0616 ± 0.0067`** | **`11.00%`** |

- Across all fixed-HOM baselines, `UA-HO` remains best on every metric — including beating `Baseline 9 dB` by **`-7.1%` HO**, **`-15.5%` PP**, and **`-2.7%` RLF**.

![Multi-HOM Sweep](results/figures/hom_baseline_sweep_5seeds.png)

---

## How to Run

```bash
# Run full simulation + evaluation + plots (generates a fresh 300-UE trace)
python main.py

# Run the 5-seed multi-HOM sweep (set UAHO_DATA_DIR if your 5 trace CSVs live elsewhere)
python run_hom_baseline_sweep.py
```
