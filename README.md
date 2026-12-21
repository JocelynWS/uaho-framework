# UA-HO Framework: Uncertainty-Aware Multi-Expert Online Learning for Handover Optimization

Self-contained repository for the **Uncertainty-Aware Handover (UA-HO)** framework across two complementary wireless mobility scenarios:

1. **Scenario 1 (`scenario1_udn/`)**: Terrestrial 5G Ultra-Dense Network (UDN) with C/U-plane split (`80` small cells, `300` UEs).
2. **Scenario 2 (`scenario2_a2g_uav/`)**: 3GPP Air-to-Ground (A2G) UAV mobility (`19`-site / `57`-sector wrap-around 3D cellular network, `3GPP TR 36.777 / TR 36.873 / TR 36.839`, 4-Expert `SynergyE2TTTController`).

---

## Repository Structure

```text
UAHO framework/
├── README.md                          # Project overview & summary results
├── .gitignore
│
├── scenario1_udn/                     # Scenario 1: Terrestrial 5G UDN (UA-HO)
│   ├── README.md                      # Detailed Scenario 1 setup, algorithm & results
│   ├── config.py                      # Radio & UA-HO parameters synced with paper Table I & II
│   ├── main.py                        # End-to-end 80-small-cell simulation + evaluation + plots
│   ├── run_udn_benchmark.py           # 5-seed multi-baseline benchmark (3GPP, Velocity, Fuzzy, UA-HO)
│   ├── run_ablation_80bs.py           # Uncertainty factor ablation script
│   ├── run_end_to_end_ablation.py     # Full end-to-end ablation runner
│   ├── core/                          # BaselineAlgo, UAHOAlgo (Eq. 2–18), FuzzyHOAlgo (Chen 2021)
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

5-seed multi-baseline benchmark (`scenario1_udn/results/udn_benchmark_5seeds.csv`, 80 small cells, 300 UEs, `N = -100 dBm, Δt = 0.2 s, T310 = 1.0 s`):

| Method | HO Rate (1/min) | Ping-Pong (1/min) | RLF Rate (1/min) ↓ | PP Ratio (%) |
|---|---:|---:|---:|---:|
| 3GPP A3 (`3 dB, 400 ms`) | `29.36 ± 1.09` | `5.56 ± 0.44` | `0.0792 ± 0.0073` | `18.91%` |
| 3GPP A3 (`5 dB, 400 ms`) | `25.40 ± 0.96` | `4.17 ± 0.34` | `0.0732 ± 0.0070` | `16.41%` |
| 3GPP Long-TTT (`3 dB, 800 ms`) | `9.97 ± 0.11` | `0.18 ± 0.02` | `0.4903 ± 0.0428` | `1.77%` |
| Velocity-Adaptive (`2–6 dB`) | `29.29 ± 1.24` | `5.83 ± 0.48` | `0.0849 ± 0.0058` | `19.88%` |
| Fuzzy Logic (Chen 2021) | `31.60 ± 1.14` | `6.43 ± 0.46` | `0.0868 ± 0.0076` | `20.32%` |
| **UA-HO (Proposed)** | **`17.72 ± 0.66`** | **`1.95 ± 0.19`** | **`0.0616 ± 0.0067`** | **`11.00%`** |

- Achieves the **lowest RLF of all 6 methods** (`-22.2%` vs 3GPP nominal, `-15.8%` vs 3GPP `5 dB`, `-87.4%` vs 3GPP Long-TTT which suffers an `8×` RLF spike) while cutting HO by `-39.6%` and PP by `-64.9%` vs 3GPP nominal.

![Scenario 1 Multi-Baseline Benchmark](scenario1_udn/results/figures/udn_benchmark_5seeds.png)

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

### Scenario 1 (Terrestrial 5G UDN)
```bash
cd scenario1_udn
python main.py
python run_udn_benchmark.py   # 5-seed multi-baseline benchmark (set UAHO_DATA_DIR if stored elsewhere)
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
