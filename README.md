# UA-HO Framework: Uncertainty-Aware Multi-Expert Online Learning for Handover Optimization

Self-contained repository for the **Uncertainty-Aware Handover (UA-HO)** framework evaluated across **three progressive, physically grounded 3GPP wireless mobility scenarios**:

1. **Scenario 1A (`scenario1_udn/`)**: Terrestrial **5G Ultra-Dense Network (UDN)** with C/U-plane split (`1000 × 1000 m`, `~80 BS/km²`, co-channel reuse-1 `0 dB`, 3GPP TR 38.901 UMi).
2. **Scenario 1B (`scenario1_udn/`)**: **Heterogeneous Urban UDN → Rural Macro (RMa) Highway Corridor** (`6.0 km` non-stationary transition from dense `UMi` city traffic at `20–40 km/h` to sparse `RMa` highway at `90–120 km/h`, `ISD = 1732 m`, **zero-shot** evaluation with frozen UDN parameters).
3. **Scenario 2 (`scenario2_a2g_uav/`)**: **3GPP Air-to-Ground (A2G) 3D UAV Mobility** (`19`-site / `57`-sector wrap-around cellular network, `3GPP TR 36.777 / TR 36.873 / TR 36.839`, 4-Expert `SynergyE2TTTController` across `9` load × propagation cells).

---

## Scenario Overview & Design Matrix

| Dimension | Scenario 1A: 5G UDN | Scenario 1B: UDN → RMa Corridor | Scenario 2: 3GPP A2G UAV |
|---|---|---|---|
| **3GPP Standards** | TR 38.901 (UMi), TS 38.331 | TR 38.901 (UMi + RMa) | TR 36.777, TR 36.873, TR 36.839 |
| **Deployment / Topology** | `1000 × 1000 m` grid (`~80` small cells/km² + Macro overlay) | `6.0 km` corridor: `50` UMi SCs (`0–1.2 km`) → `10` SCs (`1.2–2 km`) → RMa Macros (`ISD = 1732 m`) | `19`-site × `3`-sector (`57` cells) hex grid with 6-copy wrap-around (`133` images) |
| **Carrier & Tx Power** | SC: `30 GHz, 23 dBm, h=6 m`<br>Macro: `2 GHz, 46 dBm, h=25 m` | Co-channel `2.0 GHz` HetNet<br>SC: `24 dBm, h=10 m`; RMa: `46 dBm, h=35 m` | `UMa-AV`: `2 GHz, 10°` downtilt, `ISD=500 m`<br>`RMa-AV`: `700 MHz, 6°` downtilt, `ISD=1732 m` |
| **Channel & Interference** | Co-channel `0 dB`, `50 m` LOS corr., AR(1) SF (`d_cor = 20 m`) | UMi (`σ=4/7.82 dB, d_cor=10/13 m`) → RMa (`σ=4/8 dB, d_cor=37/120 m`) | 3D `8×1` downtilted array (`d_V=0.8λ`), diffuse null-filling (`K=20/10 dB`), `50/75/100%` load |
| **UE Mobility** | Grid stop-and-go (`3–10 / 30–60 / 60–90 km/h`) | Smooth ramp: `20–40 km/h` (UDN) → `90–120 km/h` (RMa highway) | 3D UAV flight (`60 km/h`, `50–300 m` alt., `Full3D` climb/cruise/descend) |
| **Evaluation Scale** | `5` CRN seeds (`100` UEs × `600` steps = `300k` UE-steps) | `5` CRN seeds (`80` UEs × `1000` steps = `400k` UE-steps, **zero-shot**) | `9` cells × `N=60` UEs (`510k–530k`, `540/540` SHA-256 CRN, 200k perm. Holm `m=126`) |
| **Key Challenge** | Frequent small-cell HO vs co-channel RLF | Non-stationary density + `3×` speed shift (fixed HOM fails at both ends) | Sidelobe nulls, severe LoS interference, tight Outage/HOF vs Ping-Pong trade-off |

---

## Repository Structure

```text
UAHO framework/
├── README.md                          # Project overview & summary results
├── requirements.txt                   # Python dependencies (pip install -r requirements.txt)
├── LICENSE                            # MIT License
├── .gitignore
│
├── scenario1_udn/                     # Scenario 1: Terrestrial 5G UDN + UDN->RMa Transition (UA-HO)
│   ├── README.md                      # Detailed Scenario 1 setup, algorithm & results
│   ├── config.py                      # Radio & UA-HO parameters
│   ├── main.py                        # End-to-end 80-small-cell simulation + evaluation + plots
│   ├── run_udn_benchmark.py           # Self-contained 5-seed CRN UDN benchmark (1, 3, 7, 10 dB + Fuzzy + Q-Learning + UA-HO)
│   ├── run_udn_to_rma_transition.py   # Self-contained 5-seed 3GPP TR 38.901 UDN -> Rural Macro (RMa) transition benchmark
│   ├── run_ablation_80bs.py           # Uncertainty factor ablation script
│   ├── run_end_to_end_ablation.py     # Full end-to-end ablation runner
│   ├── core/                          # BaselineAlgo, UAHOAlgo, FuzzyHOAlgo (Chen 2021), QLearningHOAlgo (RL)
│   ├── simulation/                    # 5G UDN C/U-plane split simulator & mobility engine
│   ├── evaluation/                    # Event A3 / TTT / RLF / Ping-Pong state machine
│   ├── visualization/                 # Metric comparison, SINR CDF & HOM adaptation plots
│   └── results/                       # Verified CSV results + publication figures
│
└── scenario2_a2g_uav/                 # Scenario 2: 3GPP Air-to-Ground UAV (UA-HO-A2G)
    ├── README.md                      # Detailed Scenario 2 setup, 4-expert design & results
    ├── pyproject.toml
    ├── configs/                       # 3GPP TR 36.777/36.873/36.839 & frozen UAHOConfig
    ├── sim/                           # 19-site/57-sector wrap-around 3D channel, antenna & protocol
    ├── algo/                          # SynergyE2TTTController (E0+E1+E2_TTT+E3) + 11 baselines
    ├── experiments/                   # Confirmatory N=60 benchmarks (510k–530k) + plotting script
    ├── tests/                         # 20 unit tests (topology, channel/antenna, protocol, ML, UA-HO)
    ├── results/                       # Verified N=60 JSON outputs (540/540 SHA-256 CRN) + 300-DPI figures
    └── docs/                          # Self-contained LaTeX report (ua_ho_a2g_report.tex + refs_a2g.tex + figs/)
```

---

## Summary of Results

### Scenario 1 — Terrestrial 5G UDN (`scenario1_udn/`)

Details and full breakdown in [`scenario1_udn/README.md`](scenario1_udn/README.md).

Self-contained 5-seed CRN benchmark (`scenario1_udn/results/udn_benchmark_5seeds.csv`, `1000 × 1000 m`, `~80 BS/km²`, `100` UEs × `600` steps/seed, co-channel reuse-1 `0 dB`, 3GPP TR 38.901 UMi `50 m` LOS correlation, `N = -100 dBm, Δt = 0.2 s, T310 = 1.0 s`). Mobility cost `J = 2·RLF/m + 0.5·PP/m + 0.1·HO/m` (same event weights as Scenario 2, lower is better):

| Method | `Cost J` ↓ | HO Rate (1/min) ↓ | Ping-Pong (1/min) ↓ | RLF Rate (1/min) ↓ | PP Ratio (%) | Mean `HOM` (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1 dB | `2.26` | `13.45 ± 0.43` | `1.66 ± 0.15` | `0.0431 ± 0.0126` | `12.33%` | `1.00` |
| Baseline 3 dB | `1.35` | `10.12 ± 0.27` | `0.49 ± 0.07` | `0.0461 ± 0.0130` | `4.88%` | `3.00` |
| Baseline 7 dB | `0.93` | `7.07 ± 0.24` | `0.08 ± 0.02` | `0.0902 ± 0.0150` | `1.14%` | `7.00` |
| Baseline 10 dB | `1.12` | `5.72 ± 0.21` | `0.05 ± 0.01` | `0.2604 ± 0.0263` | `0.82%` | `10.00` |
| Fuzzy Logic (Chen 2021) | `1.71` | `11.63 ± 0.34` | `0.92 ± 0.11` | `0.0431 ± 0.0131` | `7.88%` | `1.95 ± 0.21` |
| Q-Learning (RL) | `1.19` | `9.07 ± 0.32` | `0.30 ± 0.02` | `0.0641 ± 0.0139` | `3.31%` | `4.11 ± 2.04` |
| **UA-HO (Proposed)** | **`0.90`** | **`7.43 ± 0.24`** | **`0.09 ± 0.01`** | **`0.0541 ± 0.0152`** | **`1.25%`** | **`6.16 ± 0.60`** |

- **Rank #1 overall on `Cost J` (`0.90`)** across all 7 methods (`-60.2%` vs `1 dB`, `-33.3%` vs `3 dB`, `-3.2%` vs `7 dB`, `-19.6%` vs `10 dB`, `-24.4%` vs `Q-Learning`, `-47.4%` vs `Fuzzy`), strictly dominating `Q-Learning (RL)` on **every metric** (`-18.1%` HO, `-70.0%` PP, `-15.6%` RLF) while breaking below the full `1–10 dB` static U-curve (`2.26 → 1.35 → 0.93 → 1.12`).

![Scenario 1 Multi-Baseline Benchmark](scenario1_udn/results/figures/udn_benchmark_5seeds.png)

#### 1B. Zero-Shot Cross-Environment Generalization: Urban UDN → Rural Macro (RMa) Highway (`scenario1_udn/results/udn_to_rma_5seeds.csv`)

To verify that `UA-HO` is not overfitted to UDN, we evaluate the **exact same frozen `UA-HO` (zero retuning)** on a `6.0 km` 3GPP TR 38.901 heterogeneous corridor (`5` seeds, `80` UEs × `1000` steps/seed): Dense Urban UDN (`x ∈ [0, 1.2 km]`, `50` small cells, `20–40 km/h`, `UMi`) → Suburban Transition (`1.2–2.0 km`) → Rural Macro Highway (`2.0–6.0 km`, `ISD = 1732 m`, `90–120 km/h`, `RMa`):

| Method | `Cost J` ↓ | HO Rate (1/min) ↓ | Ping-Pong (1/min) ↓ | RLF Rate (1/min) ↓ | `HOM` (UDN → RMa) |
|---|---:|---:|---:|---:|---:|
| Baseline 1 dB | `2.44` | `12.36 ± 0.51` | `2.02 ± 0.10` | `0.0961 ± 0.0265` | `1.00 → 1.00` |
| Baseline 3 dB | `1.34` | `8.82 ± 0.40` | `0.52 ± 0.02` | `0.1014 ± 0.0242` | `3.00 → 3.00` |
| Baseline 7 dB | `1.28` | `5.53 ± 0.36` | `0.06 ± 0.02` | `0.3521 ± 0.0758` | `7.00 → 7.00` |
| Baseline 10 dB | `2.66` | `3.88 ± 0.23` | `0.02 ± 0.01` | `1.1314 ± 0.1108` | `10.00 → 10.00` |
| Fuzzy Logic (Chen 2021) | `1.85` | `10.77 ± 0.49` | `1.18 ± 0.03` | `0.0938 ± 0.0200` | `1.91 → 1.93` |
| Q-Learning (RL) | `1.24` | `7.46 ± 0.32` | `0.28 ± 0.05` | `0.1779 ± 0.0296` | `3.87 → 4.13` |
| **UA-HO (Zero-Shot)** | **`1.00`** | **`5.96 ± 0.35`** | **`0.08 ± 0.03`** | **`0.1847 ± 0.0412`** | **`5.98 → 6.40`** |

- **Rank #1 overall (`Cost J = 1.00`)** with an even wider margin (`-19.4%` vs `Q-Learning`, `-21.9%` vs `7 dB`, `-25.4%` vs `3 dB`, `-45.9%` vs `Fuzzy`, `-62.4%` vs `10 dB`), cutting RLF by `-47.5%` vs `7 dB` and `-83.7%` vs `10 dB` while automatically shifting `HOM` from `5.98 dB` (UDN) to `6.40 dB` (RMa).

![Scenario 1B UDN-to-RMa Transition](scenario1_udn/results/figures/udn_to_rma_5seeds.png)

---

### Scenario 2 — 3GPP Air-to-Ground UAV (`scenario2_a2g_uav/`)

Details and full breakdown in [`scenario2_a2g_uav/README.md`](scenario2_a2g_uav/README.md).

Confirmatory benchmark on **unseen seeds `510k–530k`** (`N = 60` UEs/cell, 9 cells = `{50%, 75%, 100% load} × {UMa-AV, RMa-AV, Full3D}`, `540/540` SHA-256 CRN verified, 200k paired permutation tests with Global Holm correction `m = 126`):

| Method | 9-Cell Mean `J(0.5)` ↓ | Outage (%) ↓ | HOF (1/min) ↓ | Ping-Pong (1/min) ↓ | HO (1/min) |
|---|---:|---:|---:|---:|---:|
| 3GPP `A3_2dB` (`2 dB, 160 ms`) | `88.77` | `7.62%` | `14.18` | `0.61` | `26.92` |
| `Set1(3, 480)` (Benzaghta) | `133.94` | `15.32%` | `13.04` | `0.03` | `13.74` |
| `Set5(-1, 40)` (Benzaghta) | `514.92` | `4.13%` | `40.67` | `108.65` | `206.29` |
| `Static(4, 40)` | `89.45` | `7.34%` | `13.73` | `0.42` | `23.60` |
| `Static(2, 40)` | `87.80` | `4.78%` | `13.75` | `4.71` | `41.94` |
| `HD_BO(3, 40)` (Bayesian Opt.) | `80.62` | `5.82%` | `13.43` | `1.17` | `30.27` |
| `RF_OOD` (Random Forest) | `84.78` | `6.80%` | `14.58` | `0.93` | `29.80` |
| `GBT_OOD` (Gradient Boosted Trees) | `114.96` | `5.87%` | `15.75` | `9.74` | `48.55` |
| `PPO_OOD` (Deep RL) | `91.37` | `8.01%` | `14.27` | `0.58` | `25.82` |
| `DH_2D_Free` (Direct Hedge) | `81.90` | `6.11%` | `14.14` | `1.28` | `30.31` |
| `DH_2D_Anc(3, 40)` (Anchored Hedge) | `80.74` | `5.95%` | `13.96` | `1.12` | `29.66` |
| `UA_V1(E0+E1)` (2-Expert) | `75.27` | `5.19%` | `14.07` | `1.20` | `30.85` |
| **UA-HO-A2G (`UA_Full`, 4-Expert)** | **`72.29`** | **`5.12%`** | `14.22` | **`0.54`** | `30.31` |

- Wins **#1 on `J(0.5)` in 8/9 cells** (`-18.6%` vs `A3_2dB`, `-10.3%` vs `HD_BO(3,40)`), and achieves **`9/9` Global Holm significance** against all primary external baselines (`A3_2dB`, `HD_BO`, `RF_OOD`, `GBT_OOD`, `PPO_OOD`, `DH_2D_Anc`).
- Verified multi-expert division of labor: **E1** (SINR trend OLS) cuts RLF by `-50.2%` & Outage by `-13.0%`; **E2_TTT** (Herfindahl sidelobe ambiguity) reduces `HO/m` in `9/9` cells (offsetting E1's HO overhead); **E3** (Anti-Bounce) cuts Ping-Pong in `9/9` cells (`-54.3%` vs `S1`).

![Scenario 2 Master Comparison](scenario2_a2g_uav/results/figures/fig1_master_comparison_n60.png)

---

## Quick Start

```bash
pip install -r requirements.txt
```

### Scenario 1 (Terrestrial 5G UDN & UDN → RMa Transition)
```bash
cd scenario1_udn
python run_udn_benchmark.py           # Self-contained 5-seed CRN UDN benchmark
python run_udn_to_rma_transition.py   # Self-contained 5-seed 3GPP TR 38.901 UDN -> RMa benchmark
python main.py                        # Full interactive/headless UDN simulation
```

### Scenario 2 (3GPP Air-to-Ground UAV)
```bash
cd scenario2_a2g_uav
pytest tests/ -v
python experiments/run_full_synergy_confirm_n60.py
python experiments/run_master_benchmark_n60.py
python experiments/plot_a2g_results.py
```

### Compiling the Scenario 2 LaTeX Report
The `scenario2_a2g_uav/docs/` folder is **100% self-contained** (`ua_ho_a2g_report.tex`, `refs_a2g.tex`, and `figs/`). Compile locally with `pdflatex ua_ho_a2g_report.tex` (twice) or upload `docs/` directly to Overleaf.
