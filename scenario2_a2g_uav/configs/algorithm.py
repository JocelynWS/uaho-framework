"""UA-HO-A2G algorithm parameters and ablation flags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


# TS 36.331 discrete TimeToTrigger values (ms) within [0, 640] ms
STANDARD_TTT_MS: Tuple[int, ...] = (
    0,
    40,
    64,
    80,
    100,
    128,
    160,
    256,
    320,
    480,
    512,
    640,
)

# Grid for static best baseline (Section 10 of simulator spec)
STATIC_GRID_HOM_DB: Tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
STATIC_GRID_TTT_MS: Tuple[int, ...] = (40, 64, 80, 100, 128, 160, 256, 320, 480)


def snap_ttt_ms(raw_ms: float) -> int:
    """Snap a continuous TTT value (ms) to the nearest TS 36.331 standard value."""
    return min(STANDARD_TTT_MS, key=lambda v: abs(v - raw_ms))


def action_to_hom_ttt(
    a: float,
    hom_min_db: float = 0.0,
    hom_max_db: float = 8.0,
    ttt_max_ms: float = 640.0,
    fix_ttt: bool = False,
    fixed_ttt_ms: int = 160,
) -> Tuple[float, int]:
    """Map control variable a in [0, 1] to (HOM [dB], TTT [ms]).

    Eq. (1): HOM(a) = 8 - 8*a
    Eq. (2): TTT(a) = snap(640 * (1 - a))
    Baseline 3GPP (2 dB, 160 ms) corresponds to a_ref = 0.75.
    """
    a_clamped = max(0.0, min(1.0, float(a)))
    hom = hom_min_db + (hom_max_db - hom_min_db) * (1.0 - a_clamped)
    ttt = fixed_ttt_ms if fix_ttt else snap_ttt_ms(ttt_max_ms * (1.0 - a_clamped))
    return hom, ttt


@dataclass(frozen=True)
class UAHOConfig:
    """Default hyperparameters and ablation switches for UA-HO-A2G (Section 10)."""

    # Timing
    control_period_ms: int = 200  # Δ_c = 200 ms
    replay_grid_ms: int = 40  # Δ_m = 40 ms
    hindsight_delay_s: float = 3.0  # D = 3 s
    snapshot_period_ticks: int = 5  # Every 5 control ticks = 1 s
    t_h_s: float = 0.25  # TTT_ref + T_prep + T_exec = 160 + 50 + 40 ms
    warmup_e0_s: float = 30.0  # Use E0 only during first 30 s

    # Action mapping
    hom_min_db: float = 0.0
    hom_max_db: float = 8.0
    ttt_max_ms: float = 640.0
    a_ref: float = 0.75
    fix_ttt: bool = False
    fixed_ttt_ms: int = 160

    # Protocol thresholds (aligned with simulator)
    q_out_db: float = -8.0
    q_in_db: float = -6.0
    t310_ms: int = 1000
    t_pp_ms: int = 1000
    t_prep_ms: int = 50
    t_exec_ms: int = 40

    # Cost weights J = c_rlf*RLF + c_hof*HOF + c_out*outage_s + c_p*P + c_h*H
    # c_out = 10/s aligns 1 s of outage (SINR < Q_out) with 1 RLF (T310 = 1 s),
    # preventing high-HOM (8 dB) reward-hacking that suppresses HOF at the expense of outage.
    c_rlf: float = 10.0
    c_hof: float = 2.0
    c_out: float = 10.0
    c_f: float = 10.0  # Severity scale s = min(1, spread / c_f)
    c_p: float = 3.0
    c_h: float = 0.5

    # Online learning (Hedge + Fixed Share + Calibration)
    eta: float = 2.0
    alpha: float = 0.02
    beta: float = 0.1
    n_calib_bins: int = 8
    replay_grid_points: int = 21  # a in {0.00, 0.05, ..., 1.00}
    min_spread_filter: float = 1.0
    optimal_set_tol: float = 0.5

    # Expert parameters
    n_w: int = 5  # OLS window in control ticks (5 * 200ms = 1s)
    e1_n_w: int | None = None  # Optional override for E1 OLS window (e.g. 4 ticks = 0.8s)
    e1_use_qin: bool = False  # Use faster 100ms SINR_Qin for E1 trend detection
    e2_mode: str = "ta"  # "ta" (TA dwell), "rsrp_crowd" (RSRP drop+crowding), or "target_dom" (V2 target dominance)
    e3_mode: str = "hold"  # "hold" (V1 RSRP hold) or "stability" (V2 closed-loop sojourn + anti-PP)
    v2_event_gate: bool = True  # Sleeping-expert event-gating for V2 E2/E3 (False = V2_nogate ablation)
    dwell_window_ticks: int = 10  # 2 s default (or 25 = 5 s for smoother TA slope)
    v_out_min_mps: float = 1.0
    d_edge_min_samples: int = 5
    d_edge_max_samples: int = 50
    d_edge_quantile: float = 0.90
    ta_step_m: float = 78.12  # LTE Timing Advance quantization (~78.12 m)
    quantize_ta: bool = True
    sd_floor_db: float = 1.0
    mu_gate: float = 1.0  # µ = 1 per dB for G_hist
    g_hist_window_ticks: int = 10

    # Ablation switches (all True for full UA-HO-A2G)
    enable_e1: bool = True
    enable_e2: bool = True
    enable_e3: bool = True
    enable_calibration: bool = True
    enable_g_hist: bool = True
    enable_fixed_share: bool = True
    enable_snapshot_filter: bool = True
    enable_state2_latch: bool = True
    use_cost_loss: bool = True  # Use exact interpolated (J(u_k)-min J)/spread for Hedge
    kernel_calib: bool = True  # Share PAV calibration updates with adjacent bins

    # Sanity check mode: replace u_1..u_3 with U(0,1) noise (must fall back to E0)
    random_experts_sanity: bool = False
