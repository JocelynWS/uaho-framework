"""Mobility KPI aggregation, Benzaghta/Euler metrics, and per-UE bootstrap CI (Section 9 & 11)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np

from sim.protocol import UERunResult


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregated mobility metrics over a set of UE runs (Section 9)."""

    n_ues: int
    total_ue_s: float
    ho_ok: int
    hof_euler: int
    hof_benzaghta: int
    rlf: int
    rlf_with_candidate: int
    rlf_no_candidate: int
    pp: int
    r_ho_per_s: float
    r_ho_per_min: float
    r_rlf_per_s: float
    r_rlf_per_min: float
    r_hof_per_min: float
    r_pp_per_min: float
    hof_pct: float  # HOF / (HO_ok + HOF) * 100
    hof_benzaghta_pct: float
    pp_pct: float  # PP / HO_ok * 100
    rlf_pct: float  # RLF / (HO_ok + HOF) * 100
    outage_pct: float
    mean_sinr_db: float
    j_9_1: float  # 0.9 * PP% + 0.1 * RLF%
    j_1_9: float  # 0.1 * PP% + 0.9 * RLF%
    j_cost_per_min: float  # (5*(HOF+RLF) + 2*PP + 1*HO_ok) / (UE*min)


def aggregate_results(
    results: Sequence[UERunResult],
    c_rlf: float = 10.0,
    c_hof: float = 2.0,
    c_out: float = 10.0,
    c_p: float = 3.0,
    c_h: float = 0.5,
) -> AggregateMetrics:
    """Compute Section 9 KPIs from a list of UERunResult objects."""
    n_ues = len(results)
    if n_ues == 0:
        raise ValueError("Cannot aggregate empty results list.")

    total_ue_s = sum(r.eval_duration_s for r in results)
    total_ue_min = total_ue_s / 60.0

    ho_ok = sum(r.ho_ok for r in results)
    hof_e = sum(r.hof_euler for r in results)
    hof_b = sum(r.hof_benzaghta for r in results)
    rlf = sum(r.rlf for r in results)
    rlf_wc = sum(r.rlf_with_candidate for r in results)
    rlf_nc = sum(r.rlf_no_candidate for r in results)
    pp = sum(r.pp for r in results)
    outage_ticks = sum(r.outage_ticks for r in results)
    eval_ticks = sum(r.eval_ticks for r in results)
    sinr_sum = sum(r.sinr_sum_db for r in results)

    ho_attempts = ho_ok + hof_e
    r_ho_s = ho_attempts / total_ue_s if total_ue_s > 0 else 0.0
    r_rlf_s = rlf / total_ue_s if total_ue_s > 0 else 0.0

    hof_pct = (100.0 * hof_e / ho_attempts) if ho_attempts > 0 else 0.0
    hof_b_pct = (100.0 * hof_b / (ho_ok + hof_b)) if (ho_ok + hof_b) > 0 else 0.0
    pp_pct = (100.0 * pp / ho_ok) if ho_ok > 0 else 0.0
    rlf_pct = (100.0 * rlf / ho_attempts) if ho_attempts > 0 else 0.0
    outage_pct = (100.0 * outage_ticks / eval_ticks) if eval_ticks > 0 else 0.0
    outage_s = (outage_ticks / eval_ticks) * total_ue_s if eval_ticks > 0 else 0.0
    mean_sinr = (sinr_sum / eval_ticks) if eval_ticks > 0 else 0.0

    j_9_1 = 0.9 * pp_pct + 0.1 * rlf_pct
    j_1_9 = 0.1 * pp_pct + 0.9 * rlf_pct
    j_cost_per_min = (
        (c_rlf * rlf + c_hof * hof_e + c_out * outage_s + c_p * pp + c_h * ho_ok) / total_ue_min
        if total_ue_min > 0
        else 0.0
    )

    return AggregateMetrics(
        n_ues=n_ues,
        total_ue_s=total_ue_s,
        ho_ok=ho_ok,
        hof_euler=hof_e,
        hof_benzaghta=hof_b,
        rlf=rlf,
        rlf_with_candidate=rlf_wc,
        rlf_no_candidate=rlf_nc,
        pp=pp,
        r_ho_per_s=r_ho_s,
        r_ho_per_min=r_ho_s * 60.0,
        r_rlf_per_s=r_rlf_s,
        r_rlf_per_min=r_rlf_s * 60.0,
        r_hof_per_min=(hof_e / total_ue_min) if total_ue_min > 0 else 0.0,
        r_pp_per_min=(pp / total_ue_min) if total_ue_min > 0 else 0.0,
        hof_pct=hof_pct,
        hof_benzaghta_pct=hof_b_pct,
        pp_pct=pp_pct,
        rlf_pct=rlf_pct,
        outage_pct=outage_pct,
        mean_sinr_db=mean_sinr,
        j_9_1=j_9_1,
        j_1_9=j_1_9,
        j_cost_per_min=j_cost_per_min,
    )


def bootstrap_ci(
    results: Sequence[UERunResult],
    metric_attr: str = "j_cost_per_min",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Per-UE nonparametric bootstrap confidence interval for any AggregateMetrics attribute.

    Returns:
        (point_estimate, ci_low, ci_high)
    """
    point = float(getattr(aggregate_results(results), metric_attr))
    n = len(results)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        sub = [results[int(i)] for i in idx]
        samples[b] = float(getattr(aggregate_results(sub), metric_attr))
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return point, lo, hi


def paired_bootstrap_diff_ci(
    results_a: Sequence[UERunResult],
    results_b: Sequence[UERunResult],
    metric_attr: str = "j_cost_per_min",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired per-UE bootstrap CI for metric(A) - metric(B) using common random numbers."""
    if len(results_a) != len(results_b):
        raise ValueError("Paired bootstrap requires equal-length result lists.")
    point = float(getattr(aggregate_results(results_a), metric_attr)) - float(
        getattr(aggregate_results(results_b), metric_attr)
    )
    n = len(results_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        sub_a = [results_a[int(i)] for i in idx]
        sub_b = [results_b[int(i)] for i in idx]
        diffs[b] = float(getattr(aggregate_results(sub_a), metric_attr)) - float(
            getattr(aggregate_results(sub_b), metric_attr)
        )
    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return point, lo, hi
