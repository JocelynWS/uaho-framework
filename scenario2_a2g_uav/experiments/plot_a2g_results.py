"""Generate 4 publication-grade result figures for UA-HO-A2G (unseen seeds 510k-530k).

Outputs (saved in ua_ho_a2g/results/figures/):
  1. fig1_master_comparison_n60.png      : 12-algorithm comparison (Mean J + 9-cell envelope)
  2. fig2_expert_ablation_shapley_n60.png: 5-variant ablation + multi-metric Shapley attribution
  3. fig3_expert_activity_and_weights.png: Expert active duty cycle & Head H/T mixing weights
  4. fig4_hom_ttt_dynamics.png           : HOM/TTT regime adaptation + TTT distribution + live UE trace
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.synergy import SynergyE2TTTController
from configs.algorithm import UAHOConfig
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from sim.protocol import run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import generate_ue_trace

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CFG = UAHOConfig(eta=4.0, beta=0.25, mu_gate=0.2, warmup_e0_s=5.0, e1_use_qin=True, e1_n_w=4)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


class TelemetrySynergy(SynergyE2TTTController):
    """Exact SynergyE2TTTController with read-only post-warmup telemetry logging."""

    def reset(self, init_serving: int) -> None:
        super().reset(init_serving)
        self.t_log = []
        self.sinr_log = []
        self.hom_log = []
        self.ttt_log = []
        self.r_log = []   # (r1, r2, r3)
        self.c_log = []   # (c1, c2_t, c3)
        self.ph_log = []  # (4,)
        self.pt_log = []  # (4,)
        self.ho_times = []

    def on_serving_change(self, tick: int, old_s: int, new_s: int, reason: str) -> None:
        super().on_serving_change(tick, old_s, new_s, reason)
        if reason == "ho_complete":
            self.ho_times.append(tick * (self.dt_sim_ms / 1000.0))

    def step(self, obs):
        is_ctrl = (obs.tick % self.control_stride == 0)
        if not is_ctrl:
            return super().step(obs)

        # Peek current internal signals cleanly by intercepting head_h / head_t predict outputs
        orig_ph = self.head_h.predict
        orig_pt = self.head_t.predict
        cap = {}

        def _wrap_h(r_k, c_k, g_hist, t_s, state, rng):
            out = orig_ph(r_k, c_k, g_hist, t_s, state, rng)
            cap["r_k"] = r_k.copy()
            cap["c_h"] = c_k.copy()
            cap["p_h"] = out[2].copy()
            return out

        def _wrap_t(r_k, c_k, g_hist, t_s, state, rng):
            out = orig_pt(r_k, c_k, g_hist, t_s, state, rng)
            cap["c_t"] = c_k.copy()
            cap["p_t"] = out[2].copy()
            return out

        self.head_h.predict = _wrap_h
        self.head_t.predict = _wrap_t
        try:
            hom, ttt = super().step(obs)
        finally:
            self.head_h.predict = orig_ph
            self.head_t.predict = orig_pt

        if obs.t_s >= 5.0 and "r_k" in cap:
            r_k = cap["r_k"]
            c_t = cap["c_t"]
            self.t_log.append(obs.t_s)
            self.sinr_log.append(obs.sinr_qin_s)
            self.hom_log.append(hom)
            self.ttt_log.append(ttt)
            self.r_log.append((float(r_k[1]), float(r_k[2]), float(r_k[3])))
            # Raw activation indicators: r1, c2_t = (1-r1)*(1-r2), c3 = c_t[3]/4.0
            c2_t_raw = (1.0 - float(r_k[1])) * (1.0 - float(r_k[2]))
            c3_raw = float(c_t[3]) / 4.0
            self.c_log.append((float(r_k[1]), c2_t_raw, c3_raw))
            self.ph_log.append(cap["p_h"])
            self.pt_log.append(cap["p_t"])
        return hom, ttt


def _run_telemetry_ue(args):
    scfg, seed, keep_trace = args
    topo = build_hex_topology(scfg.scenario.isd_m, scfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(scfg, seed=seed, topology=topo)
    dt = scfg.protocol.dt_ms
    nre = scfg.scenario.noise_dbm - scfg.scenario.re_offset_db
    ctrl = TelemetrySynergy(CFG, dt, nre, seed, use_e1=True, use_e2=True, use_e3=True, slice_t=True)
    run_ue_protocol(tr, ctrl, scfg.protocol)
    out = {
        "hom": np.asarray(ctrl.hom_log, dtype=np.float32),
        "ttt": np.asarray(ctrl.ttt_log, dtype=np.float32),
        "c": np.asarray(ctrl.c_log, dtype=np.float32),
        "ph": np.asarray(ctrl.ph_log, dtype=np.float32),
        "pt": np.asarray(ctrl.pt_log, dtype=np.float32),
    }
    if keep_trace:
        out["t"] = np.asarray(ctrl.t_log, dtype=np.float32)
        out["sinr"] = np.asarray(ctrl.sinr_log, dtype=np.float32)
        out["ho_times"] = np.asarray(ctrl.ho_times, dtype=np.float32)
    return out


def plot_fig1_master():
    d = json.load(open(RESULTS_DIR / "master_synergy_vs_all_n60.json", encoding="utf-8"))
    cell_keys = [(lk, sk) for lk in ["load_50pct", "load_75pct", "load_100pct"] for sk in ["RMa", "UMa", "Full3D"]]
    cell_labels = [f"{lk.split('_')[1].replace('pct','%')}\n{sk}" for lk, sk in cell_keys]

    # 11 external + UA-HO-A2G (exclude Set5=514.92 from bar chart scale, note in annotation)
    methods_bar = [
        ("UA_Full(4-Exp)", "UA-HO-A2G\n(Ours)", "#0B5ED7"),
        ("HD_BO(3,40)", "HD_BO\n(3,40)", "#495057"),
        ("DH_2D_Anc(3,40)", "DH_2D_Anc\n(3,40)", "#20C997"),
        ("DH_2D_Free", "DH_2D_Free", "#63E6BE"),
        ("RF_OOD", "RF_OOD", "#FD7E14"),
        ("Static(2,40)", "Static\n(2,40)", "#6C757D"),
        ("A3_2dB", "A3_2dB\n(2,160)", "#ADB5BD"),
        ("Static(4,40)", "Static\n(4,40)", "#868E96"),
        ("PPO_OOD", "PPO_OOD", "#FFA94D"),
        ("GBT_OOD", "GBT_OOD", "#E8590C"),
        ("Set1(3,480)", "Set1\n(3,480)", "#CED4DA"),
    ]
    means = [
        np.mean([d["cells"][lk][sk]["rows"][m]["j_cost"] for lk, sk in cell_keys])
        for m, _, _ in methods_bar
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): 9-cell Mean J(0.5)
    y_pos = np.arange(len(methods_bar))
    colors = [c for _, _, c in methods_bar]
    bars = ax1.barh(y_pos, means, color=colors, edgecolor="#222222", linewidth=0.6, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl.replace("\n", " ") for _, lbl, _ in methods_bar], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("9-Cell Mean Composite Mobility Cost $J(0.5)$  (lower is better)")
    ax1.set_title("(a) Overall Mean $J(0.5)$ Across 12 Algorithms")
    ax1.set_xlim(0, 152)
    for bar, val in zip(bars, means):
        weight = "bold" if val < 73 else "normal"
        ax1.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.8, fontweight=weight)
    ax1.text(
        0.98, 0.96,
        "Note: Set5(-1,40) = 514.92\n(omitted to preserve scale)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3CD", edgecolor="#D39E00", alpha=0.92),
    )

    # Panel (b): 9-cell lower-envelope tracking
    x = np.arange(len(cell_keys))
    curves = [
        ("UA_Full(4-Exp)", "UA-HO-A2G (Ours)", "#0B5ED7", "o", 2.5, "-"),
        ("HD_BO(3,40)", "HD_BO(3,40)", "#343A40", "s", 1.7, "--"),
        ("DH_2D_Anc(3,40)", "DH_2D_Anc(3,40)", "#12B886", "^", 1.6, "-."),
        ("RF_OOD", "RF_OOD (50m trained)", "#FD7E14", "D", 1.5, ":"),
        ("Static(2,40)", "Static(2,40)", "#D63384", "v", 1.5, "--"),
        ("Static(4,40)", "Static(4,40)", "#6F42C1", "P", 1.5, ":"),
    ]
    for m, lbl, col, mk, lw, ls in curves:
        vals = [d["cells"][lk][sk]["rows"][m]["j_cost"] for lk, sk in cell_keys]
        ax2.plot(x, vals, label=lbl, color=col, marker=mk, linewidth=lw, linestyle=ls, markersize=5.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cell_labels, fontsize=8.5)
    ax2.set_ylabel("Cell-Mean Mobility Cost $J(0.5)$")
    ax2.set_title("(b) Lower-Envelope Tracking Across 9 Scenario–Load Cells")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
    ax2.axvline(2.5, color="#888888", linestyle=":", linewidth=0.9)
    ax2.axvline(5.5, color="#888888", linestyle=":", linewidth=0.9)

    fig.tight_layout()
    out = FIG_DIR / "fig1_master_comparison_n60.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_ablation_shapley():
    d = json.load(open(RESULTS_DIR / "full_synergy_confirm_n60.json", encoding="utf-8"))
    cell_keys = [(lk, sk) for lk in ["load_50pct", "load_75pct", "load_100pct"] for sk in ["RMa", "UMa", "Full3D"]]
    variants = ["V0", "S1", "Sa", "Sb", "Full"]
    v_labels = ["V0\n(E0 only)", "S1\n(E0+E1)", "Sa\n(+E2_TTT)", "Sb\n(+E3)", "Full\n(4-Expert)"]
    means = {
        v: {
            m: float(np.mean([d["cells"][lk][sk]["rows"][v][m] for lk, sk in cell_keys]))
            for m in ("j_cost", "out_pct", "rlf_m", "ho_m", "pp_m")
        }
        for v in variants
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Ablation ladder (J on left axis, Out% on right axis)
    x = np.arange(len(variants))
    j_vals = [means[v]["j_cost"] for v in variants]
    o_vals = [means[v]["out_pct"] for v in variants]
    bar_cols = ["#ADB5BD", "#4DABF7", "#38D9A9", "#FFA94D", "#0B5ED7"]
    bars = ax1.bar(x, j_vals, width=0.55, color=bar_cols, edgecolor="#222222", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(v_labels, fontsize=9)
    ax1.set_ylabel("9-Cell Mean $J(0.5)$", color="#0B5ED7", fontweight="bold")
    ax1.set_ylim(68, 83.5)
    ax1.set_title("(a) Per-Expert Ablation Ladder (Identical Learner)")
    for b, val in zip(bars, j_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, o_vals, color="#C92A2A", marker="o", linewidth=2.0, markersize=6, label="Mean Out%")
    ax1_r.set_ylabel("9-Cell Mean Outage (%)", color="#C92A2A", fontweight="bold")
    ax1_r.set_ylim(3.9, 6.3)
    ax1_r.grid(False)
    for xi, ov in zip(x, o_vals):
        if xi == 0:
            ax1_r.text(xi, ov - 0.08, f"{ov:.2f}%", ha="center", va="top", fontsize=8.3, color="#C92A2A", fontweight="bold")
        else:
            ax1_r.text(xi, ov + 0.07, f"{ov:.2f}%", ha="center", va="bottom", fontsize=8.3, color="#C92A2A", fontweight="bold")

    # Panel (b): Multi-metric Shapley decomposition
    def _shap(m):
        e1 = means["S1"][m] - means["V0"][m]
        e2 = 0.5 * ((means["Sa"][m] - means["S1"][m]) + (means["Full"][m] - means["Sb"][m]))
        e3 = 0.5 * ((means["Sb"][m] - means["S1"][m]) + (means["Full"][m] - means["Sa"][m]))
        return e1, e2, e3

    metrics = [
        ("j_cost", r"$\Delta J(0.5)$" + "\n(points)", 1.0),
        ("out_pct", r"$\Delta \mathrm{Out}\%$" + "\n(pp)", 1.0),
        ("rlf_m", r"$\Delta \mathrm{RLF/m}$" + "\n(events/m)", 1.0),
        ("ho_m", r"$\Delta \mathrm{HO/m}$" + "\n(events/m)", 1.0),
        ("pp_m", r"$\Delta \mathrm{PP/m}$" + "\n(events/m)", 1.0),
    ]
    # Normalize each metric to percentage of its max abs component? Better: 4 clean subplots or grouped normalized?
    # Actually J is -6.5 while RLF is -0.41 -> use a 2x2 mini-grid inside right half, OR normalize to % of V0!
    # % change relative to V0 puts ALL 5 metrics on a single intuitive percentage scale!
    pct_e1, pct_e2, pct_e3, m_labels = [], [], [], []
    for key, lbl, _ in metrics:
        e1, e2, e3 = _shap(key)
        base = means["V0"][key]
        pct_e1.append(100.0 * e1 / base)
        pct_e2.append(100.0 * e2 / base)
        pct_e3.append(100.0 * e3 / base)
        m_labels.append(lbl)

    xm = np.arange(len(metrics))
    w = 0.25
    b1 = ax2.bar(xm - w, pct_e1, width=w, label="E1 (SINR OLS)", color="#1971C2", edgecolor="#222")
    b2 = ax2.bar(xm,     pct_e2, width=w, label="E2_TTT (Herfindahl)", color="#20C997", edgecolor="#222")
    b3 = ax2.bar(xm + w, pct_e3, width=w, label="E3 (Anti-Bounce)", color="#F76707", edgecolor="#222")
    ax2.axhline(0, color="#222222", linewidth=0.9)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_labels, fontsize=9)
    ax2.set_ylabel("Shapley Contribution Relative to V0 (%)  (negative = reduction)")
    ax2.set_title("(b) Multi-Metric Shapley Attribution (Division of Labor)")
    ax2.set_ylim(-60, 14)
    ax2.legend(loc="lower right", fontsize=8.8, frameon=True)

    for bars_g in (b1, b2, b3):
        for b in bars_g:
            h = b.get_height()
            if abs(h) >= 1.5:
                va = "bottom" if h >= 0 else "top"
                dy = 0.8 if h >= 0 else -1.0
                ax2.text(b.get_x() + b.get_width() / 2, h + dy, f"{h:+.1f}%", ha="center", va=va, fontsize=7.8)

    fig.tight_layout()
    out = FIG_DIR / "fig2_expert_ablation_shapley_n60.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def collect_telemetry(n_ues: int = 10):
    suites = [
        ("RMa", SimConfig(RMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 520000),
        ("UMa", SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 510000),
        (
            "Full3D",
            SimConfig(
                UMA_AV, ProtocolConfig(), SensitivityConfig(),
                TrajectoryConfig(50.0, 60.0, 120.0, v_z_mps=5.0, alt_min_m=50.0, alt_max_m=300.0,
                                 variable_speed=True, speed_min_kmh=30.0, speed_max_kmh=160.0, turn_rate_std_deg_s=8.0),
            ),
            530000,
        ),
    ]
    workers = max(1, (os.cpu_count() or 2) - 1)
    all_tasks = []
    task_meta = []
    for load in (0.50, 0.75, 1.00):
        for label, base, seed0 in suites:
            cname = f"{int(load*100)}% {label}"
            scfg = SimConfig(base.scenario, ProtocolConfig(), SensitivityConfig(interference_load=load), base.trajectory)
            for i in range(n_ues):
                all_tasks.append((scfg, seed0 + i, (cname == "100% Full3D" and i == 2)))
                task_meta.append((cname, i))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        all_res = list(ex.map(_run_telemetry_ue, all_tasks))
    grouped = {}
    sample_trace = None
    for (cname, i), r in zip(task_meta, all_res):
        grouped.setdefault(cname, []).append(r)
        if cname == "100% Full3D" and i == 2:
            sample_trace = r
    cell_data = {
        cname: {
            "hom": np.concatenate([r["hom"] for r in res]),
            "ttt": np.concatenate([r["ttt"] for r in res]),
            "c": np.concatenate([r["c"] for r in res], axis=0),
            "ph": np.concatenate([r["ph"] for r in res], axis=0),
            "pt": np.concatenate([r["pt"] for r in res], axis=0),
        }
        for cname, res in grouped.items()
    }
    return cell_data, sample_trace


def plot_fig3_activity_weights(cell_data):
    cell_names = [
        "50% RMa", "50% UMa", "50% Full3D",
        "75% RMa", "75% UMa", "75% Full3D",
        "100% RMa", "100% UMa", "100% Full3D",
    ]
    short_labels = [c.replace(" ", "\n") for c in cell_names]

    # Duty cycles (% of post-warmup control ticks where each specialist is meaningfully awake)
    e1_urg = [100.0 * np.mean(cell_data[c]["c"][:, 0] > 0.30) for c in cell_names]
    e2_act = [100.0 * np.mean(cell_data[c]["c"][:, 1] > 0.30) for c in cell_names]
    e3_act = [100.0 * np.mean(cell_data[c]["c"][:, 2] > 0.00) for c in cell_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Specialist active duty cycle across all 9 cells
    x = np.arange(len(cell_names))
    w = 0.26
    ax1.bar(x - w, e1_urg, width=w, label="E1 Urgent ($r_1 > 0.30$)", color="#1971C2", edgecolor="#222")
    ax1.bar(x,     e2_act, width=w, label="E2_TTT Active ($c_{2,T} > 0.30$)", color="#20C997", edgecolor="#222")
    ax1.bar(x + w, e3_act, width=w, label="E3 Awake ($c_3 > 0$, Anti-Bounce)", color="#F76707", edgecolor="#222")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Active Duty Cycle (% of 200 ms Control Ticks)")
    ax1.set_title("(a) Specialist Activation Duty Cycle Across 9 Cells")
    ax1.set_ylim(0, 100)
    ax1.axvline(2.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.axvline(5.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True)
    # Annotate E3 average duty cycle
    ax1.text(
        0.02, 0.94,
        f"Mean E3 awake: {np.mean(e3_act):.1f}% of ticks\n(sleeps {100-np.mean(e3_act):.1f}% $\\rightarrow$ motivates FSSW97)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF4E6", edgecolor="#F76707", alpha=0.92),
    )

    # Panel (b): Effective mixing weights p_H and p_T on 3 representative cells
    rep_cells = ["50% RMa", "75% UMa", "100% Full3D"]
    bar_x = []
    bar_lbls = []
    ph_means = []
    for idx, c in enumerate(rep_cells):
        bar_x.extend([idx * 2.6, idx * 2.6 + 0.85])
        bar_lbls.extend([f"{c}\nHead H", f"{c}\nHead T"])
        ph_means.append(np.mean(cell_data[c]["ph"], axis=0) * 100.0)
        ph_means.append(np.mean(cell_data[c]["pt"], axis=0) * 100.0)
    ph_arr = np.asarray(ph_means)  # (6, 4)

    exp_names = ["E0 (Anchor)", "E1 (SINR OLS)", "E2_TTT (TTT only)", "E3 (Anti-Bounce)"]
    exp_cols = ["#ADB5BD", "#1971C2", "#20C997", "#F76707"]
    bottom = np.zeros(len(bar_x))
    for k in range(4):
        ax2.bar(bar_x, ph_arr[:, k], width=0.68, bottom=bottom, label=exp_names[k], color=exp_cols[k], edgecolor="#222", linewidth=0.5)
        for xi, val, bot in zip(bar_x, ph_arr[:, k], bottom):
            if val >= 7.0:
                ax2.text(xi, bot + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=8.0, color="white" if k in (1, 3) else "#111")
        bottom += ph_arr[:, k]

    ax2.set_xticks(bar_x)
    ax2.set_xticklabels(bar_lbls, fontsize=8.2)
    ax2.set_ylabel("Mean Effective Mixing Weight $p_{d,k}$ (%)")
    ax2.set_title("(b) Effective Weight Allocation: Head H vs. Head T")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.3, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig3_expert_activity_and_weights.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_hom_ttt_dynamics(cell_data, sample_trace):
    cell_names = [
        "50% RMa", "50% UMa", "50% Full3D",
        "75% RMa", "75% UMa", "75% Full3D",
        "100% RMa", "100% UMa", "100% Full3D",
    ]
    short_labels = [c.replace(" ", "\n") for c in cell_names]

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.35, 1.0], hspace=0.34, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel (a): HOM & TTT mean + IQR across 9 cells
    x = np.arange(len(cell_names))
    h_mean = [np.mean(cell_data[c]["hom"]) for c in cell_names]
    h_p25 = [np.percentile(cell_data[c]["hom"], 25) for c in cell_names]
    h_p75 = [np.percentile(cell_data[c]["hom"], 75) for c in cell_names]
    t_mean = [np.mean(cell_data[c]["ttt"]) for c in cell_names]
    t_p25 = [np.percentile(cell_data[c]["ttt"], 25) for c in cell_names]
    t_p75 = [np.percentile(cell_data[c]["ttt"], 75) for c in cell_names]

    ax1.fill_between(x, h_p25, h_p75, color="#0B5ED7", alpha=0.18, label="HOM IQR (25–75%)")
    ax1.plot(x, h_mean, color="#0B5ED7", marker="o", linewidth=2.2, label="HOM Mean (dB)")
    ax1.axhline(3.0, color="#0B5ED7", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.3)
    ax1.set_ylabel("HOM (dB)", color="#0B5ED7", fontweight="bold")
    ax1.set_ylim(1.0, 5.2)
    ax1.set_title("(a) Online Self-Adaptation of HOM and TTT Across 9 Cells")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.fill_between(x, t_p25, t_p75, color="#E8590C", alpha=0.15, label="TTT IQR (25–75%)")
    ax1_r.plot(x, t_mean, color="#E8590C", marker="s", linewidth=2.0, linestyle="--", label="TTT Mean (ms)")
    ax1_r.set_ylabel("TTT (ms)", color="#E8590C", fontweight="bold")
    ax1_r.set_ylim(0, 380)
    ax1_r.grid(False)

    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, loc="upper right", fontsize=8.0, frameon=True)

    # Panel (b): Discrete TTT ladder distribution (50% RMa vs 100% Full3D)
    ladder = [40, 64, 80, 100, 128, 160, 256, 320, 480, 512]
    p_low = [100.0 * np.mean(cell_data["50% RMa"]["ttt"] == v) for v in ladder]
    p_high = [100.0 * np.mean(cell_data["100% Full3D"]["ttt"] == v) for v in ladder]
    xl = np.arange(len(ladder))
    ax2.bar(xl - 0.19, p_low, width=0.38, label="50% RMa (Low Load)", color="#20C997", edgecolor="#222")
    ax2.bar(xl + 0.19, p_high, width=0.38, label="100% Full3D (Extreme)", color="#0B5ED7", edgecolor="#222")
    ax2.set_xticks(xl)
    ax2.set_xticklabels([str(v) for v in ladder], fontsize=8.2, rotation=25)
    ax2.set_xlabel("3GPP Discrete TTT Level (ms)")
    ax2.set_ylabel("Share of Control Ticks (%)")
    ax2.set_title("(b) Discrete TTT Distribution Shift")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel (c): Live 35-second UE trajectory trace (100% Full3D)
    t = sample_trace["t"]
    mask = (t >= 20.0) & (t <= 55.0)
    tw = t[mask]
    hw = sample_trace["hom"][mask]
    ttw = sample_trace["ttt"][mask]
    sw = sample_trace["sinr"][mask]
    cw = sample_trace["c"][mask]  # (r1, c2_t, c3)

    # Shade active specialist regimes
    for idx in range(len(tw) - 1):
        if cw[idx, 2] > 0.0:
            ax3.axvspan(tw[idx], tw[idx + 1], color="#F76707", alpha=0.22, lw=0)
        elif cw[idx, 0] > 0.55:
            ax3.axvspan(tw[idx], tw[idx + 1], color="#FA5252", alpha=0.14, lw=0)
        elif cw[idx, 1] > 0.45:
            ax3.axvspan(tw[idx], tw[idx + 1], color="#20C997", alpha=0.12, lw=0)

    ax3.plot(tw, hw, color="#0B5ED7", linewidth=2.0, label="HOM(t) [dB]")
    ax3.axhline(3.0, color="#0B5ED7", linestyle=":", linewidth=0.9, alpha=0.6)
    ax3.set_xlabel("Simulation Time $t$ (s) — Representative 100% Full3D UE")
    ax3.set_ylabel("HOM(t) [dB]", color="#0B5ED7", fontweight="bold")
    ax3.set_ylim(0.0, 7.8)
    ax3.set_xlim(tw[0], tw[-1])
    ax3.set_title("(c) Real-Time Control Trajectory: HOM(t), TTT(t), and Specialist Triggers (Red: E1 Collapse | Teal: E2_TTT Crowding | Orange: E3 Anti-Bounce)")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.step(tw, ttw, where="post", color="#E8590C", linewidth=1.6, linestyle="--", label="TTT(t) [ms]")
    ax3_r.set_ylabel("TTT(t) [ms]", color="#E8590C", fontweight="bold")
    ax3_r.set_ylim(0, 560)
    ax3_r.grid(False)

    # Mark HO completion events
    hos = sample_trace["ho_times"]
    hos_w = hos[(hos >= tw[0]) & (hos <= tw[-1])]
    if len(hos_w) > 0:
        ax3.scatter(hos_w, np.full_like(hos_w, 0.35), marker="^", color="#222222", s=34, zorder=5, label="HO Complete")

    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=3, fontsize=8.5, frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig4_hom_ttt_dynamics.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    print("Plotting Fig 1 (Master 12-method comparison)...", flush=True)
    plot_fig1_master()
    print("Plotting Fig 2 (Ablation & Multi-Metric Shapley)...", flush=True)
    plot_fig2_ablation_shapley()
    print("Collecting parallel telemetry (N=10 UEs/cell, 9 cells, single pool) for Fig 3 & Fig 4...", flush=True)
    cell_data, sample_trace = collect_telemetry(n_ues=10)
    print("Plotting Fig 3 (Expert Duty Cycle & Mixing Weights)...", flush=True)
    plot_fig3_activity_weights(cell_data)
    print("Plotting Fig 4 (HOM/TTT Dynamics & Live UE Trace)...", flush=True)
    plot_fig4_hom_ttt_dynamics(cell_data, sample_trace)
    print("All 4 figures generated successfully.", flush=True)


if __name__ == "__main__":
    main()
