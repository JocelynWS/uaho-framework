# Scenario 1 — Terrestrial 5G UDN Handover Optimization (`UA-HO`)

Implementation of the **Uncertainty-Aware Handover (UA-HO)** algorithm for **5G Ultra-Dense Networks (UDNs)** with Control/User-plane split.

---

## Architecture & Algorithm Overview

UA-HO dynamically adapts the Event A3 Handover Margin `HOM(t) ∈ [1.0, 7.0] dB` at each decision step (`Δt = 0.2 s`) using **online physical uncertainty estimators** combined via **Hedge online learning**:

1. **Spatial Density Uncertainty (`U_den`)**: Measures local small-cell co-channel interference density via softmax-weighted neighbor RSRP selectivity (`γ = 0.15`, `τ_RSRP = 6.0 dB`).
2. **Kinematic Uncertainty (`U_kin`)**: Captures UE speed and directional RSRP disparity drift (`λ_v = 0.25`, `β = 6.0`, `α_kin = 0.50`).
3. **Historical Tracking Uncertainty (`U_his` / `G_hist`)**: Tracks short-horizon SINR prediction credibility over a sliding window (`W = 10`, `μ = 0.02`, `α_EMA = 0.3`, `τ_f = 0.2 s`).

All parameters in [`config.py`](config.py):
- **Deployment**: `1000 × 1000 m` urban grid (`~80` small cells/km², `R = 120 m`, `h_BS = 6 m`, `f_c = 30 GHz`, `BW = 100 MHz`) overlaid with Macro BS (`f_c = 2 GHz`, `P_tx = 46 dBm`, `BW = 20 MHz`), 3GPP TR 38.901 UMi LOS correlation (`50 m`), AR(1) shadow fading (`d_cor = 20 m`), co-channel reuse-1 (`INTERF_SUPPRESSION_DB = 0.0 dB`).
- **Radio & 3GPP Timers**: `N = -100 dBm`, `SENSITIVITY = -130 dBm`, `RLF_THRESHOLD = -8.0 dB`, `T310 = 1.0 s` (`RLF_TIMER = 5`), `TTT = 0.4 s` (`TTT_STEPS = 2`), `T_MTS = 1.0 s` (`5` steps).

---

## Directory Structure

```text
scenario1_udn/
├── config.py                      # Paper-synced radio & UA-HO hyperparameters
├── main.py                        # End-to-end simulation -> evaluation -> plotting
├── run_udn_benchmark.py           # Self-contained 5-seed UDN benchmark (1, 3, 7, 10 dB + Fuzzy + Q-Learning + UA-HO)
├── run_udn_to_rma_transition.py   # Self-contained 5-seed 3GPP TR 38.901 UDN -> RMa highway transition benchmark
├── run_ablation_80bs.py           # Per-uncertainty ablation on 80-small-cell trace
├── run_end_to_end_ablation.py     # Multi-seed end-to-end ablation runner
├── core/
│   ├── algorithms.py              # BaselineAlgo & UAHOAlgo (Eq. 2–18)
│   ├── fuzzy_algo.py              # FuzzyHOAlgo (Chen 2021, SINR + ΔSINR)
│   └── ql_algo.py                 # QLearningHOAlgo (online tabular Q-Learning RL)
├── simulation/                    # Hexagonal layout, 3GPP pathloss/shadowing, UE mobility, CSV logger
├── evaluation/evaluator.py        # Event A3 / TTT / RLF / Ping-Pong state machine
├── visualization/plots.py         # Comparison bar charts, SINR CDF, UE0 dynamic HOM trajectory
├── results/
│   ├── udn_benchmark_5seeds.csv
│   ├── udn_benchmark_raw_5seeds.csv
│   ├── ablation_study_80bs.csv
│   ├── end_to_end_ablation_summary.csv
│   └── figures/
```

---

## Experimental Results

### Multi-Baseline CRN Benchmark (`results/udn_benchmark_5seeds.csv`)
Evaluated across **fixed-HOM 3GPP baselines (`1, 3, 7, 10 dB`)**, `Fuzzy Logic (Chen 2021)`, `Q-Learning (RL)` (online tabular RL over `(SINR, speed)`), and `UA-HO` (unmodified `core/algorithms.py`) on 5 independent `1000 × 1000 m` (`~80 BS/km²`, `100` UEs × `600` steps/seed, co-channel `0 dB`, `50 m` UMi LOS correlation, `N = -100 dBm, Δt = 0.2 s, T310 = 1.0 s`). Composite mobility cost: `J = 2·RLF/m + 0.5·PP/m + 0.1·HO/m` (lower is better):

| Method | `Cost J` ↓ | HO Rate (1/min) ↓ | Ping-Pong (1/min) ↓ | RLF Rate (1/min) ↓ | PP / HO (%) | Mean `HOM` (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1 dB | `2.26` | `13.45 ± 0.43` | `1.66 ± 0.15` | `0.0431 ± 0.0126` | `12.33%` | `1.00` |
| Baseline 3 dB | `1.35` | `10.12 ± 0.27` | `0.49 ± 0.07` | `0.0461 ± 0.0130` | `4.88%` | `3.00` |
| Baseline 7 dB | `0.93` | `7.07 ± 0.24` | `0.08 ± 0.02` | `0.0902 ± 0.0150` | `1.14%` | `7.00` |
| Baseline 10 dB | `1.12` | `5.72 ± 0.21` | `0.05 ± 0.01` | `0.2604 ± 0.0263` | `0.82%` | `10.00` |
| Fuzzy Logic (Chen 2021) | `1.71` | `11.63 ± 0.34` | `0.92 ± 0.11` | `0.0431 ± 0.0131` | `7.88%` | `1.95 ± 0.21` |
| Q-Learning (RL) | `1.19` | `9.07 ± 0.32` | `0.30 ± 0.02` | `0.0641 ± 0.0139` | `3.31%` | `4.11 ± 2.04` |
| **UA-HO (Proposed)** | **`0.90`** | **`7.43 ± 0.24`** | **`0.09 ± 0.01`** | **`0.0541 ± 0.0152`** | **`1.25%`** | **`6.16 ± 0.60`** |

- Fixed `HOM` from `1 dB → 10 dB` forms a textbook U-curve on `Cost J` (`2.26 → 1.35 → 0.93 → 1.12`): `1 dB` hits the irreducible physical RLF floor (`0.0431/m`) at the expense of `18×` Ping-Pong (`1.66/m`), whereas `10 dB` drives RLF up `6×` (`0.2604/m`).
- **`UA-HO`** ranks **#1 overall (`J = 0.90`)** across all 7 methods, strictly dominating `Q-Learning (RL)` on **every single metric** (`-24.4%` Cost J, `-18.1%` HO, `-70.0%` PP, `-15.6%` RLF) and breaking strictly below the static HO–RLF Pareto frontier.

![Multi-Baseline UDN Benchmark](results/figures/udn_benchmark_5seeds.png)

### Cross-Environment Generalization: 3GPP TR 38.901 UDN (UMi) → Rural Macro (RMa) (`results/udn_to_rma_5seeds.csv`)
To prove `UA-HO` generalizes beyond pure UDN without any parameter retuning (zero-shot), we simulate vehicles driving along a **`6.0 km` corridor** (`5` seeds, `80` UEs × `1000` steps/seed):
- **Zone 1 (`x ∈ [0, 1.2 km]`, UMi UDN)**: `50` small cells (`h_BS = 10 m, P_tx = 24 dBm`), speed `20–40 km/h`, `σ_SF = 4.0 / 7.82 dB`, `d_cor = 10 / 13 m`.
- **Zone 2 (`x ∈ [1.2, 2.0 km]`, Transition)**: `10` tapering small cells, vehicle accelerates `40 → 90 km/h`.
- **Zone 3 (`x ∈ [2.0, 6.0 km]`, RMa Highway)**: Sparse Rural Macro BSs (`ISD = 1732 m`, `h_BS = 35 m, P_tx = 46 dBm`), speed `90–120 km/h`, 3GPP TR 38.901 RMa pathloss & LOS (`Pr_LOS = exp(-(d-10)/1000)`), `σ_SF = 4.0 / 8.0 dB`, `d_cor = 37 / 120 m`.

| Method | `Cost J` ↓ | HO Rate (1/min) ↓ | Ping-Pong (1/min) ↓ | RLF Rate (1/min) ↓ | `HOM` (UDN → RMa) |
|---|---:|---:|---:|---:|---:|
| Baseline 1 dB | `2.44` | `12.36 ± 0.51` | `2.02 ± 0.10` | `0.0961 ± 0.0265` | `1.00 → 1.00` |
| Baseline 3 dB | `1.34` | `8.82 ± 0.40` | `0.52 ± 0.02` | `0.1014 ± 0.0242` | `3.00 → 3.00` |
| Baseline 7 dB | `1.28` | `5.53 ± 0.36` | `0.06 ± 0.02` | `0.3521 ± 0.0758` | `7.00 → 7.00` |
| Baseline 10 dB | `2.66` | `3.88 ± 0.23` | `0.02 ± 0.01` | `1.1314 ± 0.1108` | `10.00 → 10.00` |
| Fuzzy Logic (Chen 2021) | `1.85` | `10.77 ± 0.49` | `1.18 ± 0.03` | `0.0938 ± 0.0200` | `1.91 → 1.93` |
| Q-Learning (RL) | `1.24` | `7.46 ± 0.32` | `0.28 ± 0.05` | `0.1779 ± 0.0296` | `3.87 → 4.13` |
| **UA-HO (Zero-Shot)** | **`1.00`** | **`5.96 ± 0.35`** | **`0.08 ± 0.03`** | **`0.1847 ± 0.0412`** | **`5.98 → 6.40`** |

![UDN-to-RMa Transition Benchmark](results/figures/udn_to_rma_5seeds.png)

---

## How to Run

```bash
# Run the self-contained 5-seed CRN UDN benchmark
python run_udn_benchmark.py

# Run the self-contained 5-seed 3GPP TR 38.901 UDN -> RMa transition benchmark
python run_udn_to_rma_transition.py

# Run full simulation + evaluation + plots
python main.py
```
