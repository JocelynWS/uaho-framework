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
├── run_udn_benchmark.py           # 5-seed benchmark (3GPP A3 3/5 dB, Long-TTT, Velocity, Fuzzy, UA-HO)
├── run_ablation_80bs.py           # Per-uncertainty ablation on 80-small-cell trace
├── run_end_to_end_ablation.py     # Multi-seed end-to-end ablation runner
├── core/
│   ├── algorithms.py              # BaselineAlgo & UAHOAlgo (Eq. 2–18)
│   └── fuzzy_algo.py              # FuzzyHOAlgo (Chen 2021, SINR + ΔSINR)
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
Evaluated across **fixed-HOM 3GPP baselines (`3, 5, 7, 9, 10 dB`)**, `Fuzzy Logic (Chen 2021)`, and `UA-HO` (unmodified `core/algorithms.py`) on 5 independent `1000 × 1000 m` (`~80 BS/km²`, `100` UEs × `600` steps/seed, co-channel `0 dB`, `50 m` UMi LOS correlation, `N = -100 dBm, Δt = 0.2 s, T310 = 1.0 s`). Composite mobility cost: `J = 2·RLF/m + 0.5·PP/m + 0.1·HO/m` (lower is better):

| Method | `Cost J` ↓ | HO Rate (1/min) ↓ | Ping-Pong (1/min) ↓ | RLF Rate (1/min) ↓ | PP / HO (%) | Mean `HOM` (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 3 dB | `1.35` | `10.12 ± 0.27` | `0.49 ± 0.07` | `0.0461 ± 0.0130` | `4.88%` | `3.00` |
| Baseline 5 dB | `1.03` | `8.31 ± 0.22` | `0.18 ± 0.05` | `0.0521 ± 0.0144` | `2.12%` | `5.00` |
| Baseline 7 dB | `0.93` | `7.07 ± 0.24` | `0.08 ± 0.02` | `0.0902 ± 0.0150` | `1.14%` | `7.00` |
| Baseline 9 dB | `0.98` | `6.19 ± 0.23` | `0.06 ± 0.02` | `0.1643 ± 0.0246` | `0.89%` | `9.00` |
| Baseline 10 dB | `1.12` | `5.72 ± 0.21` | `0.05 ± 0.01` | `0.2604 ± 0.0263` | `0.82%` | `10.00` |
| Fuzzy Logic (Chen 2021) | `1.71` | `11.63 ± 0.34` | `0.92 ± 0.11` | `0.0431 ± 0.0131` | `7.88%` | `1.95 ± 0.21` |
| **UA-HO (Proposed)** | **`0.90`** | **`7.43 ± 0.24`** | **`0.09 ± 0.01`** | **`0.0541 ± 0.0152`** | **`1.25%`** | **`6.16 ± 0.60`** |

- Raising fixed `HOM` from `3 dB → 10 dB` exhibits the classic UDN trade-off: HO/PP decrease, but **RLF surges `5.6×` (`0.0461 → 0.2604/m`)**. Conversely, `Fuzzy Logic (Chen 2021)` operates at `~1.95 dB` (`[0, 2] dB` design), incurring `10×` higher Ping-Pong (`0.92/m`) and the highest total cost (`J = 1.71`).
- **`UA-HO`** ranks **#1 overall (`J = 0.90`)** and breaks strictly below the static HO–RLF Pareto frontier (`-31.6%` lower RLF than the interpolated static frontier at `HO = 7.43/m`), cutting **RLF by `-40.0%` vs `7 dB`, `-67.1%` vs `9 dB`, `-79.2%` vs `10 dB`**, while simultaneously reducing **HO by `-26.6%` / PP by `-81.6%` vs `3 dB`** and **HO by `-10.6%` / PP by `-50.0%` vs `5 dB`**.

![Multi-Baseline UDN Benchmark](results/figures/udn_benchmark_5seeds.png)

---

## How to Run

```bash
# Run full simulation + evaluation + plots
python main.py

# Run the self-contained 5-seed CRN benchmark (generates traces, CSVs & 4-panel figure)
python run_udn_benchmark.py
```
