# Scenario 1 — Terrestrial 5G UDN Handover Optimization (`UA-HO`)

Implementation of the **Uncertainty-Aware Handover (UA-HO)** algorithm for **5G Ultra-Dense Networks (UDNs)** with Control/User-plane split.

---

## Architecture & Algorithm Overview

UA-HO dynamically adapts the Event A3 Handover Margin `HOM(t) ∈ [1.0, 7.0] dB` at each decision step (`Δt = 0.2 s`) using **online physical uncertainty estimators** combined via **Hedge online learning**:

1. **Spatial Density Uncertainty (`U_den`)**: Measures local small-cell co-channel interference density via softmax-weighted neighbor RSRP selectivity (`γ = 0.15`, `τ_RSRP = 6.0 dB`).
2. **Kinematic Uncertainty (`U_kin`)**: Captures UE speed and directional RSRP disparity drift (`λ_v = 0.25`, `β = 6.0`, `α_kin = 0.50`).
3. **Historical Tracking Uncertainty (`U_his` / `G_hist`)**: Tracks short-horizon SINR prediction credibility over a sliding window (`W = 10`, `μ = 0.02`, `α_EMA = 0.3`, `τ_f = 0.2 s`).

All parameters in [`config.py`](config.py):

### Scenario 1A — Urban 5G UDN Setup (`run_udn_benchmark.py`)

| Parameter | Value / Model | Standard / Notes |
|---|---|---|
| Simulation Area & Road Grid | `1000 m × 1000 m`, `100 m` Manhattan grid spacing | Dense urban hotspot (`~80 BS/km²`) |
| Small-Cell Layer (U-Plane) | `~80` small cells, `R = 120 m`, `h_BS = 6 m`, `P_tx = 23 dBm`, `f_c = 30 GHz`, `BW = 100 MHz` | PPP + hotspot clustering |
| Macro Layer (C-Plane) | Hexagonal Macro BS, `h_BS = 25 m`, `P_tx = 46 dBm`, `f_c = 2.0 GHz`, `BW = 20 MHz` | C/U-plane split anchor |
| Path Loss & LOS State | 3GPP TR 38.901 UMi-Street Canyon (`50 m` LOS spatial correlation) | Eliminates unphysical step-wise LOS flips |
| Shadow Fading | AR(1) spatially correlated (`σ = 3 / 5 dB` LOS/NLOS, `d_cor = 20 m`, turn penalty `5 m`) | Gudmundson autocorrelation |
| Interference & Noise | Co-channel reuse-1 (`INTERF_SUPPRESSION_DB = 0.0 dB`), `N = -100 dBm`, `SENSITIVITY = -130 dBm` | Full co-channel interference |
| UE Mobility | `100` UEs/seed, mixed speeds (`30%`: `3–10 km/h`, `50%`: `30–60 km/h`, `20%`: `60–90 km/h`), stop-and-go | `600` steps × `Δt = 0.2 s` (`120 s`/UE) |
| 3GPP Handover & RLF Timers | `TTT = 0.4 s` (`2` steps), `T310 = 1.0 s` (`5` steps, `RLF_THRESHOLD = -8.0 dB`), `T_MTS = 1.0 s` (`5` steps) | Exact Event A3 + Ping-Pong state machine |
| Benchmark Protocol | `5` independent CRN seeds (`[101, 202, 303, 404, 505]`, `300,000` UE-steps total) | Identical channel traces across all 7 methods |

### Scenario 1B — Heterogeneous Urban UDN → Rural Macro (RMa) Corridor (`run_udn_to_rma_transition.py`)

Designed to verify **zero-shot cross-environment generalization**: the exact same frozen `UA-HO` (`core/algorithms.py` + `config.py`, **zero retuning**) is evaluated as `80` vehicles drive continuously along a `6.0 km` highway corridor (`5` seeds `[701..705]`, `1000` steps × `0.2 s` = `200 s`/UE, `400,000` UE-steps total):

| Corridor Zone | Distance `x` | Base Stations | UE Speed | 3GPP TR 38.901 Propagation Model |
|---|---|---|---|---|
| **Zone 1: Dense Urban UDN** | `0 → 1200 m` | `50` Small Cells (`h_BS = 10 m, P_tx = 24 dBm`) + Macro overlay | `20–40 km/h` (`5.5–11.1 m/s`) | **UMi-Street Canyon**: `Pr_LOS(d)`, dual-slope `d_BP`, `σ_SF = 4.0 / 7.82 dB`, `d_cor = 10 / 13 m` |
| **Zone 2: Suburban Transition** | `1200 → 2000 m` | `10` tapering Small Cells + Macro overlay | Linear ramp `40 → 90 km/h` | Smooth handoff from Small-Cell tier to Macro tier |
| **Zone 3: Rural Macro Highway** | `2000 → 6000 m` | Sparse Rural Macros (`ISD = 1732 m`, `h_BS = 35 m, P_tx = 46 dBm`, flanking hex neighbors) | `90–120 km/h` (`25.0–33.3 m/s`) | **RMa (`h=5 m, W=20 m`)**: `Pr_LOS = exp(-(d-10)/1000)`, dual-slope `d_BP`, `σ_SF = 4.0 / 8.0 dB`, `d_cor = 37 / 120 m` |

- **Carrier**: Unified co-channel `2.0 GHz` HetNet (`GTX + GRX = 4 dBi`, `N = -100 dBm`, `SENSITIVITY = -130 dBm`) enabling seamless intra-frequency Small-Cell ↔ Rural-Macro handovers.
- **Why this tests generalization**: Low fixed `HOM` (`1–3 dB`, `Fuzzy`) explodes Ping-Pong in Zone 1 (UDN), whereas high fixed `HOM` (`7–10 dB`) triggers severe high-speed RLF in Zone 3 (RMa). `UA-HO` adapts online across the transition (`HOM: 5.98 dB → 6.40 dB`) with zero retuning.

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
