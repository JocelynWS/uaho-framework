# Scenario 2 — 3GPP Air-to-Ground UAV Handover Optimization (`UA-HO-A2G`)

Clean, modular, fully verified implementation of a **3GPP Air-to-Ground (A2G) 3D Cellular Mobility Simulator** and the **4-Expert Synergy Online Handover Controller (`SynergyE2TTTController`)** for UAV mobility in downtilted terrestrial networks.

---

## System & Algorithm Overview

### 1. 3GPP A2G 3D Cellular Simulator (`sim/`, `configs/scenarios.py`)

Full physical-layer + RRC mobility simulator adhering strictly to **3GPP TR 36.777 (Aerial Vehicles)**, **TR 36.873 (3D Channel/Antenna)**, and **TR 36.839 (Mobility/RLM/HOF)**:

| Component | Detailed Specification |
|---|---|
| **Cellular Topology** | `19`-site × `3`-sector (`57` directional cells) hexagonal deployment with exact 6-copy wrap-around (`ISD · R(k·60°) · (4, √3)`, `133` unique image coordinates) eliminating boundary effects. |
| **Propagation Regimes (3)** | • **`UMa-AV`** (Urban Macro Aerial): `ISD = 500 m`, `h_BS = 25 m`, `f_c = 2.0 GHz`, `10°` electrical downtilt, `h_roof = 20 m`, `P_tx = 46 dBm`.<br>• **`RMa-AV`** (Rural Macro Aerial): `ISD = 1732 m`, `h_BS = 35 m`, `f_c = 700 MHz`, `6°` electrical downtilt, `h_roof = 0 m`, `P_tx = 46 dBm`.<br>• **`Full3D`** (3D Altitude-Varying): Continuous 3D UAV climb/cruise/descend (`50 m ↔ 300 m`) traversing multiple vertical sidelobes & nulls. |
| **Traffic Load Regimes (3)** | **`50%`, `75%`, and `100%`** fractional interference load → **`3 × 3 = 9` evaluation cells** spanning moderate to extreme LoS co-channel interference. |
| **3D Antenna & Null-Filling** | TR 36.873 Table 7.1-1 3D element (`SLA_V = 30 dB`, `A_m = 30 dB`) + `8×1` vertical ULA electrical downtilt (`d_V = 0.8λ`) + two-component diffuse null-filling (`K = 20 dB` LoS / `10 dB` NLoS). |
| **Channel & Measurement** | TR 36.777 height-dependent LoS probability & pathloss (LoS drawn once per site at `t=0`, shared across 3 sectors); spatially correlated shadowing redrawn every `25 m`; `10 ms` L1 tick with `20`-tick pre-roll; `200 ms` L1 RSRP averaging + AR(1) measurement error (`ρ = 0.95`, `σ = 1.22 dB`). |
| **Mobility & Protocol (TR 36.839)** | UAV speed `60 km/h` (`16.67 m/s`); `200 ms` `Q_out = -8 dB` / `100 ms` `Q_in = -6 dB` RLM windows; `T310 = 1.0 s`; Event A3 (`HOM`, `TTT`); 3-state HOF (Euler *et al.* primary + Benzaghta parallel log); Ping-Pong (`T_MTS = 1.0 s`). |
| **Statistical Rigor** | Unseen confirmatory seeds **`510k–530k`** (`N = 60` UEs/cell, `540/540` exact SHA-256 CRN matches across all 13 methods); `200,000`-permutation paired tests with Global Holm-Bonferroni correction (`m = 126`). |

### 2. 4-Expert Synergy Online Controller (`algo/synergy.py`, `configs/algorithm.py`)
Controls `(HOM, TTT)` dynamically on a `40 ms` tick via a 2D action `(a_HOM, TTT)` with **PAV monotonic calibration**, **Sleeping Fixed-Share Hedge (`FSSW97`)**, and **`D = 3.0 s` delayed counterfactual slice replay**:

| Expert | Role & Mechanism | Primary Target Metric |
|---|---|---|
| **E0** | 3GPP Anchor baseline (`HOM = 3 dB, TTT = 40 ms`) | Safe nominal fallback |
| **E1** | SINR Trend OLS (`sinr_ols`) — detects impending sidelobe/null SINR drops early | **RLF & Outage** |
| **E2_TTT** | Herfindahl Sidelobe Ambiguity (`E2_TTT`) — widens `TTT` when multiple cells have comparable RSRP under healthy SINR | **Unnecessary HO/m** |
| **E3** | Anti-Bounce Hysteresis Guard — temporarily raises `HOM` after recent handovers to block immediate return | **Ping-Pong/m** |

---

## Confirmatory Results (Unseen Seeds `510k–530k`, `N = 60` UEs/cell)

All results are stored in `results/master_synergy_vs_all_n60.json` and `results/full_synergy_confirm_n60.json` (`540/540` SHA-256 CRN matches, `200,000`-permutation paired tests with Global Holm correction `m = 126`).

### 1. 13-Method Master Benchmark (9-Cell Mean)

Objective: `J(0.5) = 10 · Out% + 2 · HOF/m + 2 · RLF/m + 0.5 · PP/m + 0.1 · HO/m` (lower is better).

| Method | Category | `J(0.5)` ↓ | Outage (%) ↓ | HOF (1/min) ↓ | PP (1/min) ↓ | HO (1/min) |
|---|---|---:|---:|---:|---:|---:|
| `A3_2dB` (`2 dB, 160 ms`) | 3GPP Standard | `88.77` | `7.62%` | `14.18` | `0.61` | `26.92` |
| `Set1(3, 480)` | Benzaghta Static | `133.94` | `15.32%` | `13.04` | `0.03` | `13.74` |
| `Set5(-1, 40)` | Benzaghta Static | `514.92` | `4.13%` | `40.67` | `108.65` | `206.29` |
| `Static(4, 40)` | Static Grid | `89.45` | `7.34%` | `13.73` | `0.42` | `23.60` |
| `Static(2, 40)` | Static Grid | `87.80` | `4.78%` | `13.75` | `4.71` | `41.94` |
| `HD_BO(3, 40)` | Bayesian Opt. | `80.62` | `5.82%` | `13.43` | `1.17` | `30.27` |
| `RF_OOD` | Random Forest | `84.78` | `6.80%` | `14.58` | `0.93` | `29.80` |
| `GBT_OOD` | Gradient Boosted Trees | `114.96` | `5.87%` | `15.75` | `9.74` | `48.55` |
| `PPO_OOD` | Deep RL (PPO) | `91.37` | `8.01%` | `14.27` | `0.58` | `25.82` |
| `DH_2D_Free` | Online Direct Hedge | `81.90` | `6.11%` | `14.14` | `1.28` | `30.31` |
| `DH_2D_Anc(3, 40)` | Anchored Direct Hedge | `80.74` | `5.95%` | `13.96` | `1.12` | `29.66` |
| `UA_V1(E0+E1)` | 2-Expert UA-HO | `75.27` | `5.19%` | `14.07` | `1.20` | `30.85` |
| **UA-HO-A2G (`UA_Full`)** | **4-Expert Synergy** | **`72.29`** | **`5.12%`** | `14.22` | **`0.54`** | `30.31` |

- **Rank #1 in 8/9 cells** on `J(0.5)` (`-18.6%` vs `A3_2dB`, `-10.3%` vs `HD_BO(3,40)`).
- **9/9 cells statistically significant after Global Holm (`m = 126`)** against all primary external benchmarks (`A3_2dB`, `HD_BO`, `RF_OOD`, `GBT_OOD`, `PPO_OOD`, `DH_2D_Anc`).

### 2. Per-Expert Ablation & Division of Labor (`results/full_synergy_confirm_n60.json`)

| Variant | Active Experts | 9-Cell Mean `J(0.5)` ↓ | Outage (%) ↓ | PP (1/min) ↓ | HO (1/min) |
|---|---|---:|---:|---:|---:|
| `V0` | `E0` only | `80.62` | `5.82%` | `1.17` | `30.27` |
| `S1` | `E0 + E1` | `74.12` | `5.06%` | `1.18` | `31.25` |
| `Sa` | `E0 + E1 + E2_TTT` | `73.40` | `5.10%` | `1.04` | `30.38` |
| `Sb` | `E0 + E1 + E3` | `73.27` | `5.13%` | `0.62` | `31.14` |
| **`Full`** | **`E0 + E1 + E2_TTT + E3`** | **`72.29`** | **`5.12%`** | **`0.54`** | **`30.31`** |

- **E1**: Verified on `J(0.5)` (`9/9` cells pass Holm) and `Out%` (`5/9` cells pass Holm), cutting RLF by `-50.2%` relative to `V0`.
- **E2_TTT**: Cuts `HO/m` in `9/9` cells (`8/9` on top of `E3`) via 95% CI, offsetting E1's `+0.98 HO/m` side-effect.
- **E3**: Cuts `PP/m` in `9/9` cells via 95% CI (`-54.3%` vs `S1`).

![Expert Ablation & Shapley Attribution](results/figures/fig2_expert_ablation_shapley_n60.png)

---

## Quick Start & Reproducibility

```bash
# 1. Run all 20 verification unit tests
pytest tests/ -v

# 2. Reproduce the N=60 confirmatory ablation (seeds 510k–530k)
python experiments/run_full_synergy_confirm_n60.py

# 3. Reproduce the 13-method master benchmark (seeds 510k–530k)
python experiments/run_master_benchmark_n60.py

# 4. Regenerate all 4 publication figures (300 DPI)
python experiments/plot_a2g_results.py
```

### Compiling the LaTeX Report
`docs/` contains [`ua_ho_a2g_report.tex`](docs/ua_ho_a2g_report.tex), [`refs_a2g.tex`](docs/refs_a2g.tex), and all 4 figures in `docs/figs/`:
```bash
cd docs
pdflatex ua_ho_a2g_report.tex
pdflatex ua_ho_a2g_report.tex
```
