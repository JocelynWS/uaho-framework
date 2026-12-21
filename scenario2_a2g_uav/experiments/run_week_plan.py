"""Week-plan decisive experiments at fixed N=60 (seeds 200000/210000/220000):
  1a. Causal null test: 3D antenna (with nulls) vs smooth null-free antenna (same peak & mean sidelobe power).
  1b. Measurement filter sweep: L1 window in {50, 100, 200} ms and L3 alpha in {1.0, 0.5, 0.25}.
  2.  Fair 2D benchmark: Direct_Hedge_2D_Free & Direct_Hedge_2D_Anc(3,40) vs UA_HO_2D_Free & UA_HO_2D_Anc_TA
      and HD_BO(3,40) / A3_2dB with paired 95% CI + Holm-Bonferroni multiple-comparison adjustment.
  3.  Weight-free 3-panel Pareto plots: (Out% vs PP/m), (F_Eul/m vs PP/m), (F_Bnz/m vs PP/m).
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.baselines import DirectHedge2DController, StaticPolicy
from algo.ua_ho_2d import UAHO2DController
from configs.algorithm import UAHOConfig
from configs.scenarios import RMA_AV, UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from sim.metrics import aggregate_results
from sim.protocol import UERunResult, run_ue_protocol
from sim.topology import build_hex_topology
from sim.trace import generate_ue_trace


RESULTS_DIR = ROOT / "results"


def _paired_bootstrap_test(
    res_a: Sequence[UERunResult],
    res_b: Sequence[UERunResult],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired per-UE bootstrap 95% CI and two-sided p-value for metric_fn(A) - metric_fn(B)."""
    pt = float(metric_fn(res_a) - metric_fn(res_b))
    n = len(res_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float(metric_fn([res_a[int(i)] for i in idx]) - metric_fn([res_b[int(i)] for i in idx]))
    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    # Two-sided bootstrap p-value (fraction crossing 0)
    p_pos = float(np.mean(diffs >= 0.0))
    p_neg = float(np.mean(diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff": round(pt, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "p_raw": round(p_two, 4)}


def _holm_bonferroni(tests: dict[str, dict]) -> dict[str, dict]:
    """Apply Holm-Bonferroni step-down adjustment across a family of tests."""
    keys = sorted(tests.keys(), key=lambda k: tests[k]["p_raw"])
    m = len(keys)
    running_max = 0.0
    for rank, k in enumerate(keys):
        adj = min(1.0, tests[k]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        tests[k]["p_holm"] = round(running_max, 4)
        tests[k]["sig_holm"] = running_max < 0.05
    return tests


def _causal_worker(args: Tuple[SimConfig, int]) -> dict[str, UERunResult]:
    sim_cfg, seed = args
    topo = build_hex_topology(sim_cfg.scenario.isd_m, sim_cfg.scenario.sector_azimuths_deg)
    tr = generate_ue_trace(sim_cfg, seed=seed, topology=topo)
    return {
        "A3_2dB": run_ue_protocol(tr, StaticPolicy(2.0, 160), sim_cfg.protocol),
        "HD_BO(3,40)": run_ue_protocol(tr, StaticPolicy(3.0, 40), sim_cfg.protocol),
    }


def _fair2d_worker(args: Tuple[SimConfig, int]) -> dict[str, UERunResult]:
    sim_cfg, seed = args
    sc = sim_cfg.scenario
    topo = build_hex_topology(sc.isd_m, sc.sector_azimuths_deg)
    tr = generate_ue_trace(sim_cfg, seed=seed, topology=topo)
    noise_re = sc.noise_dbm - sc.re_offset_db
    dt = sim_cfg.protocol.dt_ms

    cfg_dh = UAHOConfig(eta=4.0, warmup_e0_s=5.0)
    cfg_ta = UAHOConfig(
        eta=4.0, beta=0.25, mu_gate=0.2, warmup_e0_s=5.0,
        e1_use_qin=True, e1_n_w=4, e2_mode="ta", dwell_window_ticks=25,
    )

    ctrls = {
        "A3_2dB": StaticPolicy(2.0, 160),
        "HD_BO(3,40)": StaticPolicy(3.0, 40),
        "DH_2D_Free": DirectHedge2DController(cfg_dh, dt_sim_ms=dt, noise_re_dbm=noise_re, a_h_ref=0.75, a_t_ref=0.75),
        "DH_2D_Anc(3,40)": DirectHedge2DController(cfg_dh, dt_sim_ms=dt, noise_re_dbm=noise_re, a_h_ref=0.625, a_t_ref=0.9375),
        "UA_2D_Free": UAHO2DController(cfg_ta, dt_sim_ms=dt, noise_re_dbm=noise_re, seed=seed, use_g_hist_t=False),
        "UA_2D_Anc(3,40)": UAHO2DController(
            cfg_ta, dt_sim_ms=dt, noise_re_dbm=noise_re, seed=seed,
            a_h_ref=0.625, a_t_ref=0.9375, use_g_hist_t=False,
        ),
    }
    return {k: run_ue_protocol(tr, c, sim_cfg.protocol) for k, c in ctrls.items()}


def _metrics_row(rl: Sequence[UERunResult]) -> dict:
    m = aggregate_results(rl)
    ue_min = m.total_ue_s / 60.0
    hof_s2_cmd_m = sum(r.hof_s2_t310_cmd for r in rl) / ue_min
    hof_b_m = sum(r.hof_benzaghta for r in rl) / ue_min
    f_eul = (m.rlf + m.hof_euler) / ue_min
    f_bnz = (m.rlf + m.hof_benzaghta) / ue_min
    return {
        "j_cost": round(m.j_cost_per_min, 2),
        "out_pct": round(m.outage_pct, 2),
        "f_eul_m": round(f_eul, 2),
        "f_bnz_m": round(f_bnz, 2),
        "pp_m": round(m.r_pp_per_min, 2),
        "pp_pct": round(m.pp_pct, 2),
        "ho_m": round(m.r_ho_per_min, 2),
        "rlf_m": round(m.r_rlf_per_min, 2),
        "hof_eul_m": round(m.r_hof_per_min, 2),
        "hof_s2_cmd_m": round(hof_s2_cmd_m, 2),
        "hof_bnz_m": round(hof_b_m, 2),
        "sinr_db": round(m.mean_sinr_db, 2),
    }


def _plot_weightfree_pareto(label: str, rows: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=140)
    styles = {
        "A3_2dB": ("s", "#333333", 9),
        "HD_BO(3,40)": ("^", "#d62728", 10),
        "DH_2D_Free": ("o", "#ff7f0e", 9),
        "DH_2D_Anc(3,40)": ("D", "#9467bd", 9),
        "UA_2D_Free": ("*", "#1f77b4", 14),
        "UA_2D_Anc(3,40)": ("*", "#2ca02c", 14),
    }
    specs = [
        ("out_pct", "Outage (%) — lower is better"),
        ("f_eul_m", "F_Euler = (RLF + HOF_Euler) / (UE·min)"),
        ("f_bnz_m", "F_Benzaghta = (RLF + HOF_B) / (UE·min)"),
    ]
    for ax, (y_key, y_label) in zip(axes, specs):
        for name, (mk, col, ms) in styles.items():
            if name not in rows:
                continue
            r = rows[name]
            ax.plot(r["pp_m"], r[y_key], marker=mk, color=col, markersize=ms, linestyle="None", label=name)
            ax.annotate(name, (r["pp_m"], r[y_key]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        ax.set_xlabel("PP / (UE·min) — lower is better")
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_title(f"{label}: Out% vs PP/min")
    axes[1].set_title(f"{label}: F_Euler/min vs PP/min")
    axes[2].set_title(f"{label}: F_Benzaghta/min vs PP/min")
    axes[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    n_report = 60
    out_all: dict = {"causal_null": {}, "causal_l1_l3": {}, "fair_2d": {}}

    suites = [
        ("UMa_h150_v60", SimConfig(UMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 200000),
        ("RMa_h150_v60", SimConfig(RMA_AV, ProtocolConfig(), SensitivityConfig(), TrajectoryConfig(150.0, 60.0, 90.0)), 210000),
        (
            "UMa_Full3D_VarSpeed_Climb",
            SimConfig(
                UMA_AV, ProtocolConfig(), SensitivityConfig(),
                TrajectoryConfig(50.0, 60.0, 120.0, v_z_mps=5.0, alt_min_m=50.0, alt_max_m=300.0,
                                 variable_speed=True, speed_min_kmh=30.0, speed_max_kmh=160.0, turn_rate_std_deg_s=8.0),
            ),
            220000,
        ),
    ]

    # === PART 1A: Causal Antenna Null Experiment ===
    print("=== PART 1A: Causal Null Test (3D Null Antenna vs Smooth Null-Free Antenna, N=60) ===", flush=True)
    for label, cfg, sbase in suites:
        cfg_smooth = SimConfig(
            cfg.scenario, cfg.protocol,
            SensitivityConfig(smooth_antenna_no_nulls=True),
            cfg.trajectory,
        )
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res_null = list(ex.map(_causal_worker, [(cfg, sbase + i) for i in range(n_report)]))
            res_smooth = list(ex.map(_causal_worker, [(cfg_smooth, sbase + i) for i in range(n_report)]))

        out_all["causal_null"][label] = {}
        for pol in ("A3_2dB", "HD_BO(3,40)"):
            r_n = _metrics_row([r[pol] for r in res_null])
            r_s = _metrics_row([r[pol] for r in res_smooth])
            out_all["causal_null"][label][pol] = {"with_nulls": r_n, "smooth_no_nulls": r_s}
            print(
                f"  {label:<25} {pol:<11} | WITH_NULL: S2_cmd={r_n['hof_s2_cmd_m']:5.2f} F_Eul={r_n['f_eul_m']:5.2f} "
                f"F_Bnz={r_n['f_bnz_m']:5.2f} Out={r_n['out_pct']:5.2f}% SINR={r_n['sinr_db']:6.2f} "
                f"| NO_NULL: S2_cmd={r_s['hof_s2_cmd_m']:5.2f} F_Eul={r_s['f_eul_m']:5.2f} "
                f"F_Bnz={r_s['f_bnz_m']:5.2f} Out={r_s['out_pct']:5.2f}% SINR={r_s['sinr_db']:6.2f}",
                flush=True,
            )

    # === PART 1B: L1 Window & L3 Filter Sweep on UMa 150 m ===
    print("\n=== PART 1B: L1 Window & L3 Filter Sweep (UMa_h150_v60, N=60) ===", flush=True)
    l1_l3_configs = [
        ("L1=50ms_aL3=1.0", 5, 1.0),
        ("L1=100ms_aL3=1.0", 10, 1.0),
        ("L1=200ms_aL3=1.0(base)", 20, 1.0),
        ("L1=200ms_aL3=0.5(fc4)", 20, 0.5),
        ("L1=200ms_aL3=0.25(fc8)", 20, 0.25),
    ]
    for tag, l1_ticks, a_l3 in l1_l3_configs:
        cfg_f = SimConfig(
            UMA_AV,
            ProtocolConfig(l1_rsrp_window_ticks=l1_ticks),
            SensitivityConfig(l3_alpha=a_l3),
            TrajectoryConfig(150.0, 60.0, 90.0),
        )
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res_f = list(ex.map(_causal_worker, [(cfg_f, 200000 + i) for i in range(n_report)]))
        r_a3 = _metrics_row([r["A3_2dB"] for r in res_f])
        r_bo = _metrics_row([r["HD_BO(3,40)"] for r in res_f])
        out_all["causal_l1_l3"][tag] = {"A3_2dB": r_a3, "HD_BO(3,40)": r_bo}
        print(
            f"  {tag:<23} | A3_2dB: S2_cmd={r_a3['hof_s2_cmd_m']:5.2f} F_Eul={r_a3['f_eul_m']:5.2f} "
            f"F_Bnz={r_a3['f_bnz_m']:4.2f} PP/m={r_a3['pp_m']:4.2f} Out={r_a3['out_pct']:5.2f}% "
            f"| HD_BO: S2_cmd={r_bo['hof_s2_cmd_m']:5.2f} F_Eul={r_bo['f_eul_m']:5.2f} Out={r_bo['out_pct']:5.2f}%",
            flush=True,
        )

    # === PART 2 & 3: Fair 2D Benchmark (Direct_Hedge_2D_Anc vs UA_HO_2D_Anc) + Holm-Bonferroni + Weight-Free Pareto ===
    print("\n=== PART 2: Fair 2D Benchmark (Direct_Hedge_2D_Anc vs UA_HO_2D_Anc, N=60) ===", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for label, cfg, sbase in suites:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res_2d = list(ex.map(_fair2d_worker, [(cfg, sbase + i) for i in range(n_report)]))

        names = list(res_2d[0].keys())
        buckets = {k: [r[k] for r in res_2d] for k in names}
        rows = {k: _metrics_row(v) for k, v in buckets.items()}

        print(f"\n--- {label} (N={n_report}) ---", flush=True)
        print(f"{'Policy':<17} {'Out%':>6} {'F_Eul/m':>7} {'F_Bnz/m':>7} {'PP/m':>5} {'HO/m':>6} {'RLF/m':>6} {'J_cost':>7}", flush=True)
        print("-" * 72, flush=True)
        for k in names:
            r = rows[k]
            print(
                f"{k:<17} {r['out_pct']:5.2f}% {r['f_eul_m']:7.2f} {r['f_bnz_m']:7.2f} "
                f"{r['pp_m']:5.2f} {r['ho_m']:6.2f} {r['rlf_m']:6.2f} {r['j_cost']:7.2f}",
                flush=True,
            )

        # Primary comparisons with Holm-Bonferroni correction across 3 metrics (Out%, F_Eul/m, J_cost)
        pairs = [
            ("UA_2D_Free", "DH_2D_Free"),
            ("UA_2D_Anc(3,40)", "DH_2D_Anc(3,40)"),
            ("UA_2D_Anc(3,40)", "HD_BO(3,40)"),
            ("UA_2D_Free", "HD_BO(3,40)"),
            ("UA_2D_Free", "A3_2dB"),
        ]
        metric_fns = {
            "Out%": lambda rl: aggregate_results(rl).outage_pct,
            "F_Eul/m": lambda rl: (aggregate_results(rl).rlf + aggregate_results(rl).hof_euler) / (aggregate_results(rl).total_ue_s / 60.0),
            "J_cost": lambda rl: aggregate_results(rl).j_cost_per_min,
        }
        ci_block = {}
        for m_name, m_fn in metric_fns.items():
            fam = {}
            for a_n, b_n in pairs:
                fam[f"{a_n} - {b_n}"] = _paired_bootstrap_test(buckets[a_n], buckets[b_n], m_fn, n_boot=2000, seed=0)
            fam = _holm_bonferroni(fam)
            ci_block[m_name] = fam
            print(f"  Holm-Bonferroni 95% CI [{m_name}]:", flush=True)
            for comp, st in fam.items():
                mark = "★(Holm)" if st["sig_holm"] else "ns"
                print(
                    f"    {comp:<34}: {st['diff']:+7.3f} [{st['ci_lo']:+7.3f}, {st['ci_hi']:+7.3f}] "
                    f"p={st['p_raw']:.4f} p_holm={st['p_holm']:.4f} {mark}",
                    flush=True,
                )

        plot_path = RESULTS_DIR / f"pareto_weightfree_{label.lower()}.png"
        _plot_weightfree_pareto(label, rows, plot_path)
        print(f"  Saved weight-free Pareto: {plot_path}", flush=True)
        out_all["fair_2d"][label] = {"rows": rows, "holm_tests": ci_block}

    out_file = RESULTS_DIR / "week_plan_n60.json"
    out_file.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved full week-plan results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
