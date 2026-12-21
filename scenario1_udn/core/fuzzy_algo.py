"""
Fuzzy Logic Handover Algorithm — chen2021 (IEEE WCNC 2021)

Reference:
  "A Fuzzy-Logic-Based Handover Algorithm for 5G Networks"
  chen2021 / Halan.Hanover.chen2021.pdf

Inputs:
  SINR     : current SINR of serving BS (dB)
              Sets: BAD (-inf..-3), MODEST (-4..5), GOOD (3..+inf)
  delta_SINR: change of SINR during past step (dB / step)
              Sets: PLUNGE (-inf..-3.5), FALL (-4..0), NONFALL (-3.5..+inf)

Output:
  HOM (dB) : Handover Margin
              Sets: LOW (~0 dB), HIGH (~2 dB)

Rule Base (9 rules — Table I from paper):
  1  GOOD    NONFALL -> HIGH
  2  GOOD    FALL    -> HIGH
  3  GOOD    PLUNGE  -> HIGH
  4  MODEST  NONFALL -> HIGH
  5  MODEST  FALL    -> HIGH
  6  MODEST  PLUNGE  -> LOW
  7  BAD     NONFALL -> HIGH
  8  BAD     FALL    -> LOW
  9  BAD     PLUNGE  -> LOW

Inference: Mamdani min-AND, max-aggregation, centroid defuzzification.
"""

import math
import numpy as np
import config


# ---------------------------------------------------------------------------
# Membership functions (from paper Fig. 4 & Fig. 5)
# ---------------------------------------------------------------------------

def _trapezoid(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal MF: rises a->b, flat b->c, falls c->d."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def _triangle(x: float, a: float, b: float, c: float) -> float:
    """Triangular MF: rises a->b, falls b->c."""
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


# ---- SINR membership functions (Fig. 4a) -----------------------------------
# BAD:    trapezoidal (-inf, -inf, -4, -3)
# MODEST: triangular  (-4, -3, 5)
# GOOD:   trapezoidal (3, 6.5, +inf, +inf)

def mu_sinr_bad(sinr: float) -> float:
    return _trapezoid(sinr, -100.0, -100.0, -4.0, -3.0)


def mu_sinr_modest(sinr: float) -> float:
    return _triangle(sinr, -4.0, -3.0, 5.0)


def mu_sinr_good(sinr: float) -> float:
    return _trapezoid(sinr, 3.0, 6.5, 100.0, 100.0)


# ---- delta-SINR membership functions (Fig. 4b) -----------------------------
# PLUNGE:  trapezoidal (-inf, -inf, -4, -3.5)
# FALL:    triangular  (-4, -3.5, 0)
# NONFALL: trapezoidal (-3.5, 0, +inf, +inf)
# Special: FALL=0, NONFALL=1 when delta=0 (per paper note)

def mu_dsinr_plunge(ds: float) -> float:
    return _trapezoid(ds, -100.0, -100.0, -4.0, -3.5)


def mu_dsinr_fall(ds: float) -> float:
    if ds == 0.0:
        return 0.0
    return _triangle(ds, -4.0, -3.5, 0.0)


def mu_dsinr_nonfall(ds: float) -> float:
    if ds == 0.0:
        return 1.0
    return _trapezoid(ds, -3.5, 0.0, 100.0, 100.0)


# ---- HOM output membership functions (Fig. 5) ------------------------------
# LOW:  triangular (-1, 0, 1)   centroid ~ 0 dB
# HIGH: triangular ( 1, 2, 3)   centroid ~ 2 dB

_HOM_GRID = np.linspace(-1.0, 3.5, 500)
_MU_LOW_BASE  = np.array([_triangle(x, -1.0,  0.0, 1.0) for x in _HOM_GRID])
_MU_HIGH_BASE = np.array([_triangle(x,  1.0,  2.0, 3.0) for x in _HOM_GRID])


def _centroid_defuzz(alpha_low: float, alpha_high: float) -> float:
    """Mamdani aggregation (max) + centroid defuzzification."""
    agg = np.maximum(
        np.minimum(alpha_low,  _MU_LOW_BASE),
        np.minimum(alpha_high, _MU_HIGH_BASE),
    )
    denom = float(agg.sum())
    if denom < 1e-9:
        return 2.0   # fallback: HIGH centroid
    return float(np.dot(agg, _HOM_GRID) / denom)


# ---------------------------------------------------------------------------
# Main algorithm class
# ---------------------------------------------------------------------------

class FuzzyHOAlgo:
    """
    Fuzzy Logic Handover Margin controller based on chen2021 (IEEE WCNC 2021).

    Interface matches UAHOAlgo.get_hom() for drop-in use in the evaluator.
    Only SINR and delta-SINR are used; other args are accepted but ignored.
    """

    def __init__(self):
        self._prev_sinr: float | None = None

    def get_hom(
        self,
        current_sinr,
        current_rsrp=None,
        neigh_rsrps=None,
        speed=None,
        **_kwargs,      # absorb ablation disable_* switches safely
    ) -> float:
        sinr = float(current_sinr) if np.isfinite(float(current_sinr)) else -30.0

        # delta-SINR (change from last step)
        dsinr = 0.0 if self._prev_sinr is None else (sinr - self._prev_sinr)
        self._prev_sinr = sinr

        # Fuzzification
        m_bad    = mu_sinr_bad(sinr)
        m_modest = mu_sinr_modest(sinr)
        m_good   = mu_sinr_good(sinr)

        m_plunge  = mu_dsinr_plunge(dsinr)
        m_fall    = mu_dsinr_fall(dsinr)
        m_nonfall = mu_dsinr_nonfall(dsinr)

        # Inference: min-AND, collect max activation per output set
        alpha_high = max(
            min(m_good,   m_nonfall),   # R1
            min(m_good,   m_fall),      # R2
            min(m_good,   m_plunge),    # R3
            min(m_modest, m_nonfall),   # R4
            min(m_modest, m_fall),      # R5
            min(m_bad,    m_nonfall),   # R7
        )
        alpha_low = max(
            min(m_modest, m_plunge),    # R6
            min(m_bad,    m_fall),      # R8
            min(m_bad,    m_plunge),    # R9
        )

        # Defuzzification
        hom_raw = _centroid_defuzz(alpha_low, alpha_high)
        return float(np.clip(hom_raw, config.UAHO_HOM_MIN, config.UAHO_HOM_MAX))
