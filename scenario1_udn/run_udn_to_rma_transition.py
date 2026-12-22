"""3GPP TR 38.901 Heterogeneous UDN (UMi) -> Rural Macro (RMa) Transition Benchmark.

Evaluates UA-HO (100% unmodified core/algorithms.py and zero-shot frozen UDN
parameters from config.py) against Baseline 1/3/7/10 dB, Fuzzy Logic (Chen 2021),
and Online Q-Learning (RL) across 5 independent seeds (80 UEs x 1000 steps/seed).

Corridor (6.0 km total):
  - Zone 1 (Urban UDN, x in [0, 1200 m]): 50 small cells (h_BS=10 m, P_tx=24 dBm),
    UE speed 20-40 km/h, 3GPP TR 38.901 UMi-Street Canyon channel.
  - Zone 2 (Suburban Transition, x in [1200, 2000 m]): 10 tapering small cells,
    UE accelerates 40 -> 90 km/h.
  - Zone 3 (Rural Macro Highway, x in [2000, 6000 m]): sparse RMa Macro BSs
    (ISD=1732 m, h_BS=35 m, P_tx=46 dBm), UE speed 90-120 km/h, 3GPP TR 38.901 RMa.
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from core.algorithms import BaselineAlgo, UAHOAlgo
from core.fuzzy_algo import FuzzyHOAlgo
from core.ql_algo import QLearningHOAlgo
import evaluation.evaluator as ev

C_LIGHT = 3.0e8
FC_GHZ = 2.0
H_UT = 1.5
H_SC = 10.0
H_RMA = 35.0
PTX_SC = 24.0
PTX_RMA = 46.0
GTX_GRX = 4.0
DT = 0.2
SEEDS = [701, 702, 703, 704, 705]


def _pl_umi(d2d: float, d3d: float, los: bool) -> float:
    d3 = max(10.0, d3d)
    d_bp = 4.0 * (H_SC - 1.0) * (H_UT - 1.0) * (FC_GHZ * 1e9) / C_LIGHT
    if d2d <= d_bp:
        pl_los = 32.4 + 21.0 * math.log10(d3) + 20.0 * math.log10(FC_GHZ)
    else:
        pl_los = (
            32.4 + 40.0 * math.log10(d3) + 20.0 * math.log10(FC_GHZ)
            - 9.5 * math.log10(d_bp ** 2 + (H_SC - H_UT) ** 2)
        )
    if los:
        return pl_los
    pl_nlos = 22.4 + 35.3 * math.log10(d3) + 21.3 * math.log10(FC_GHZ) - 0.3 * (H_UT - 1.5)
    return max(pl_los, pl_nlos)


def _pl_rma(d2d: float, d3d: float, los: bool) -> float:
    """3GPP TR 38.901 Table 7.4.1-1 RMa pathloss (h=5 m, W=20 m)."""
    d3 = max(10.0, d3d)
    h_bldg, w_st = 5.0, 20.0
    d_bp = 2.0 * math.pi * H_RMA * H_UT * (FC_GHZ * 1e9) / C_LIGHT

    def pl1(dist: float) -> float:
        return (
            20.0 * math.log10(40.0 * math.pi * dist * FC_GHZ / 3.0)
            + min(0.03 * (h_bldg ** 1.72), 10.0) * math.log10(dist)
            - min(0.044 * (h_bldg ** 1.72), 14.77)
            + 0.002 * math.log10(h_bldg) * dist
        )

    if d2d <= d_bp:
        pl_los = pl1(d3)
    else:
        pl_los = pl1(d_bp) + 40.0 * math.log10(d3 / d_bp)
    if los:
        return pl_los
    pl_nlos = (
        161.04 - 7.1 * math.log10(w_st) + 7.5 * math.log10(h_bldg)
        - (24.37 - 3.7 * ((h_bldg / H_RMA) ** 2)) * math.log10(H_RMA)
        + (43.42 - 3.1 * math.log10(H_RMA)) * (math.log10(d3) - 3.0)
        + 20.0 * math.log10(FC_GHZ)
        - (3.2 * (math.log10(11.75 * H_UT) ** 2) - 4.97)
    )
    return max(pl_los, pl_nlos)


def _build_topology(rng: np.random.Generator):
    bs_pos, bs_h, bs_ptx, bs_is_sc = [], [], [], []
    # Macro RMa layer (ISD = 1732 m)
    for k, mx in enumerate([400.0, 2132.0, 3864.0, 5596.0]):
        my = 160.0 if (k % 2 == 0) else -160.0
        bs_pos.append((mx, my))
        bs_h.append(H_RMA)
        bs_ptx.append(PTX_RMA)
        bs_is_sc.append(False)
    for mx in [1266.0, 2998.0, 4730.0]:
        for my in [1500.0, -1500.0]:
            bs_pos.append((mx, my))
            bs_h.append(H_RMA)
            bs_ptx.append(PTX_RMA)
            bs_is_sc.append(False)
    # Dense Urban UDN Small Cells (x in [0, 1200 m])
    for _ in range(50):
        bs_pos.append((float(rng.uniform(0.0, 1200.0)), float(rng.uniform(-250.0, 250.0))))
        bs_h.append(H_SC)
        bs_ptx.append(PTX_SC)
        bs_is_sc.append(True)
    # Suburban Transition Small Cells (x in [1200, 2000 m])
    for _ in range(10):
        bs_pos.append((float(rng.uniform(1200.0, 2000.0)), float(rng.uniform(-250.0, 250.0))))
        bs_h.append(H_SC)
        bs_ptx.append(PTX_SC)
        bs_is_sc.append(True)
    return np.array(bs_pos), np.array(bs_h), np.array(bs_ptx), np.array(bs_is_sc)


def generate_corridor_trace(seed: int, n_ues: int = 80, n_steps: int = 1000):
    rng = np.random.default_rng(seed)
    bs_pos, bs_h, bs_ptx, bs_is_sc = _build_topology(rng)
    n_bs = len(bs_pos)

    ux = rng.uniform(50.0, 350.0, size=n_ues)
    uy = rng.uniform(-80.0, 80.0, size=n_ues)
    v_urban = rng.uniform(5.5, 11.1, size=n_ues)   # 20-40 km/h
    v_rural = rng.uniform(25.0, 33.3, size=n_ues)  # 90-120 km/h

    sf_val = np.zeros((n_ues, n_bs), dtype=np.float64)
    los_cache: dict[tuple[int, int, int], bool] = {}

    rows = []
    for step in range(n_steps):
        t = round(step * DT, 1)
        alpha = np.clip((ux - 1200.0) / 800.0, 0.0, 1.0)
        spd = (1.0 - alpha) * v_urban + alpha * v_rural
        dx = spd * DT
        ux = ux + dx
        uy = np.clip(uy + rng.normal(0.0, 0.3, size=n_ues), -120.0, 120.0)

        for u in range(n_ues):
            x, y = float(ux[u]), float(uy[u])
            d2d = np.hypot(x - bs_pos[:, 0], y - bs_pos[:, 1])
            d3d = np.hypot(d2d, bs_h - H_UT)

            rsrps, ids = [], []
            for b in range(n_bs):
                is_sc = bool(bs_is_sc[b])
                if is_sc and d2d[b] > 800.0:
                    continue
                grid_m = 50.0 if is_sc else 120.0
                lkey = (u, b, int(round(x / grid_m)))
                if lkey not in los_cache:
                    if is_sc:
                        p_los = 1.0 if d2d[b] <= 18.0 else min(
                            1.0, (18.0 / d2d[b]) * (1.0 - math.exp(-d2d[b] / 36.0)) + math.exp(-d2d[b] / 36.0)
                        )
                    else:
                        p_los = 1.0 if d2d[b] <= 10.0 else math.exp(-(d2d[b] - 10.0) / 1000.0)
                    los_cache[lkey] = bool(rng.random() < p_los)
                los = los_cache[lkey]

                pl = _pl_umi(d2d[b], d3d[b], los) if is_sc else _pl_rma(d2d[b], d3d[b], los)
                sigma = 4.0 if los else (7.82 if is_sc else 8.0)
                d_cor = (10.0 if los else 13.0) if is_sc else (37.0 if los else 120.0)
                if step == 0:
                    sf_val[u, b] = float(np.clip(rng.normal(0.0, sigma), -3 * sigma, 3 * sigma))
                else:
                    rho = math.exp(-dx[u] / d_cor)
                    sf_val[u, b] = float(np.clip(
                        rho * sf_val[u, b] + math.sqrt(max(0.0, 1.0 - rho * rho)) * rng.normal(0.0, sigma),
                        -3 * sigma, 3 * sigma,
                    ))
                prx = float(bs_ptx[b] + GTX_GRX - pl - sf_val[u, b])
                if prx >= config.SENSITIVITY:
                    ids.append(b)
                    rsrps.append(round(prx, 2))

            if not ids:
                continue
            best_i = int(np.argmax(rsrps))
            serv_id = ids[best_i]
            serv_rsrp = rsrps[best_i]
            n_ids = [ids[k] for k in range(len(ids)) if k != best_i]
            n_rs = [rsrps[k] for k in range(len(rsrps)) if k != best_i]
            zone = "UDN" if x < 1200.0 else ("Trans" if x < 2000.0 else "RMa")
            rows.append({
                "ue_id": u, "time": t, "x": x, "zone": zone,
                "serving_id": serv_id, "serving_rsrp": serv_rsrp,
                "speed": float(spd[u]),
                "neighbor_ids": str(n_ids), "neighbor_rsrps": str(n_rs),
            })
    return rows


def _make_b(h: float):
    class B(BaselineAlgo):
        def __init__(self):
            super().__init__(hom=h)
    return B


METHODS = [
    ("Baseline 1 dB", _make_b(1.0)),
    ("Baseline 3 dB", _make_b(3.0)),
    ("Baseline 7 dB", _make_b(7.0)),
    ("Baseline 10 dB", _make_b(10.0)),
    ("Fuzzy Logic (Chen 2021)", FuzzyHOAlgo),
    ("Q-Learning (RL)", QLearningHOAlgo),
    ("UA-HO (Proposed)", UAHOAlgo),
]


def _worker(args):
    idx, sval = args
    t0 = time.perf_counter()
    n_mw = 10 ** (config.N_DBM / 10.0)

    def cochannel_sinr(target_id, target_rsrp, other_ids, other_rsrps):
        interf_mw = sum(10 ** (r / 10.0) for r in other_rsrps)
        prx_mw = 10 ** (target_rsrp / 10.0)
        sinr_lin = prx_mw / (interf_mw + n_mw)
        return -30.0 if sinr_lin <= 0 else min(max(10.0 * math.log10(sinr_lin), -30.0), 40.0)

    ev.calc_sinr = cochannel_sinr
    rows = generate_corridor_trace(seed=sval, n_ues=80, n_steps=1000)
    ues_by_m = {m: {} for m, _ in METHODS}
    zone_stats = {m: {"UDN": [0, 0, 0, []], "Trans": [0, 0, 0, []], "RMa": [0, 0, 0, []]} for m, _ in METHODS}
    max_t = max(r["time"] for r in rows)

    for r in rows:
        uid, z = r["ue_id"], r["zone"]
        for m, cls in METHODS:
            um = ues_by_m[m]
            if uid not in um:
                um[uid] = ev.UEState(uid, cls)
            uobj = um[uid]
            h0, p0, r0 = uobj.ho_count, uobj.ping_pong_count, uobj.rlf_count
            uobj.update(r)
            zs = zone_stats[m][z]
            zs[0] += (uobj.ho_count - h0)
            zs[1] += (uobj.ping_pong_count - p0)
            zs[2] += (uobj.rlf_count - r0)
            if uobj.history_HOM:
                zs[3].append(uobj.history_HOM[-1])

    out = []
    for m, _ in METHODS:
        um = ues_by_m[m]
        denom = max(1, len(um)) * (max_t / 60.0)
        ho = sum(u.ho_count for u in um.values()) / denom
        pp = sum(u.ping_pong_count for u in um.values()) / denom
        rlf = sum(u.rlf_count for u in um.values()) / denom
        out.append({
            "Seed": sval, "Method": m, "HO": ho, "PP": pp, "RLF": rlf,
            "J": 2.0 * rlf + 0.5 * pp + 0.1 * ho,
            "HOM_UDN": float(np.mean(zone_stats[m]["UDN"][3])) if zone_stats[m]["UDN"][3] else 0.0,
            "HOM_RMa": float(np.mean(zone_stats[m]["RMa"][3])) if zone_stats[m]["RMa"][3] else 0.0,
            "RLF_UDN": zone_stats[m]["UDN"][2], "RLF_RMa": zone_stats[m]["RMa"][2],
            "HO_UDN": zone_stats[m]["UDN"][0], "HO_RMa": zone_stats[m]["RMa"][0],
        })
    print(f"Corridor Seed {idx}/5 (seed={sval}) done in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def plot_udn_to_rma(df: pd.DataFrame, out_fig: Path):
    order = [m[0] for m in METHODS]
    srows = []
    for m in order:
        s = df[df["Method"] == m]
        srows.append({
            "Method": m,
            "J_mean": s["J"].mean(), "J_std": s["J"].std(ddof=1),
            "HO_mean": s["HO"].mean(), "HO_std": s["HO"].std(ddof=1),
            "PP_mean": s["PP"].mean(), "PP_std": s["PP"].std(ddof=1),
            "RLF_mean": s["RLF"].mean(), "RLF_std": s["RLF"].std(ddof=1),
        })
    sdf = pd.DataFrame(srows)

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.8), dpi=300)
    labels = ["1 dB", "3 dB", "7 dB", "10 dB", "Fuzzy", "Q-Learn", "UA-HO"]
    colors = ["#bdc3c7", "#95a5a6", "#5499c7", "#1f618d", "#e67e22", "#8e44ad", "#d62728"]
    x = np.arange(len(labels))

    panels = [
        ("J_mean", "J_std", "(a) Composite Mobility Cost J (Lower Better)", "Cost J", "{:.2f}"),
        ("PP_mean", "PP_std", "(b) Ping-Pong Rate", "Ping-Pong Rate (1/min)", "{:.2f}"),
        ("RLF_mean", "RLF_std", "(c) Radio Link Failure Rate", "RLF Rate (1/min)", "{:.2f}"),
    ]
    for ax, (mc, sc, title, ylabel, fmt) in zip(axes[:3], panels):
        means = sdf[mc].to_numpy()
        stds = sdf[sc].to_numpy()
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=colors, edgecolor="black", linewidth=0.8)
        bars[-1].set_hatch("//")
        bars[-1].set_linewidth(1.4)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_ylim(0, np.max(means + stds) * 1.20)
        for i, (mval, sval) in enumerate(zip(means, stds)):
            ax.text(
                i, mval + sval + np.max(means) * 0.025, fmt.format(mval),
                ha="center", va="bottom", fontsize=8.0,
                fontweight="bold" if i == len(labels) - 1 else "normal",
            )

    ax_p = axes[3]
    st = sdf.iloc[:4]
    ax_p.plot(
        st["HO_mean"], st["RLF_mean"], "-o",
        color="#2980b9", linewidth=1.8, markersize=7, label="Fixed HOM (1, 3, 7, 10 dB)", zorder=3,
    )
    for i, r in st.iterrows():
        ax_p.annotate(labels[i], (r["HO_mean"], r["RLF_mean"]), textcoords="offset points", xytext=(5, 5), fontsize=8.5)
    fz, ql, ua = sdf.iloc[4], sdf.iloc[5], sdf.iloc[6]
    ax_p.scatter([fz["HO_mean"]], [fz["RLF_mean"]], marker="s", s=70, color="#e67e22", edgecolor="black", label="Fuzzy (Chen 2021)", zorder=4)
    ax_p.scatter([ql["HO_mean"]], [ql["RLF_mean"]], marker="^", s=85, color="#8e44ad", edgecolor="black", label="Q-Learning (RL)", zorder=4)
    ax_p.scatter([ua["HO_mean"]], [ua["RLF_mean"]], marker="*", s=220, color="#d62728", edgecolor="black", linewidth=0.9, label="UA-HO (Zero-Shot)", zorder=5)
    ax_p.annotate("UA-HO", (ua["HO_mean"], ua["RLF_mean"]), textcoords="offset points", xytext=(-10, -15), fontsize=9, fontweight="bold", color="#d62728")
    ax_p.set_title("(d) HO vs. RLF Trade-off (Lower-Left Better)", fontweight="bold")
    ax_p.set_xlabel("HO Rate (1/min)")
    ax_p.set_ylabel("RLF Rate (1/min)")
    ax_p.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Scenario 1B — 3GPP TR 38.901 Heterogeneous UDN (UMi) -> Rural Macro (RMa, ISD=1732 m, 90-120 km/h, 5 Seeds)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_fig, dpi=300)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    all_rows = []
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
        for res in ex.map(_worker, list(enumerate(SEEDS, 1))):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    res_dir = ROOT / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / "udn_to_rma_5seeds.csv", index=False)
    plot_udn_to_rma(df, fig_dir / "udn_to_rma_5seeds.png")
    print(f"Saved UDN->RMa 5-seed CSV & figure in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
