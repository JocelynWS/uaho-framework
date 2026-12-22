"""Random Forest Handover Margin baseline for Scenario 1 (5G UDN).

Offline-trained RandomForestRegressor (scikit-learn) mapping observable local
radio state [current_sinr, current_rsrp, rsrp_gap, n_neighbors, speed] to an
adaptive HOM in [1.0, 7.0] dB. Trained once on a strictly separate offline seed
(seed=999) with zero data leakage into evaluation seeds [101..505].
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
import config
from evaluation.evaluator import calc_sinr


def _extract_features(current_sinr: float, current_rsrp: float, neigh_rsrps, speed: float) -> list[float]:
    sinr = float(current_sinr) if np.isfinite(float(current_sinr)) else -30.0
    rsrp = float(current_rsrp) if np.isfinite(float(current_rsrp)) else -130.0
    if neigh_rsrps:
        best_n = float(max(neigh_rsrps))
        gap = best_n - rsrp
        n_nb = float(len(neigh_rsrps))
    else:
        gap = -20.0
        n_nb = 0.0
    return [sinr, rsrp, gap, n_nb, float(speed)]


def train_rf_model(train_seed: int = 999) -> RandomForestRegressor:
    """Train offline RF regressor on an independent 1000x1000m UDN trace."""
    from simulation.simulation import CellularNetworkReceivedPower
    import matplotlib.pyplot as plt

    sim = CellularNetworkReceivedPower(
        num_ues=60,
        rect_len_m=1000.0,
        rect_wid_m=1000.0,
        grid_spacing_m=100.0,
        add_small_cell=True,
        sc_n_target=80,
        sc_radius_m=120.0,
        sc_ptx_dbm=23.0,
        sc_delta=0.3,
        headless=True,
        fast_mode=True,
        seed=train_seed,
    )
    for step in range(300):
        sim.update(step)
    rows = sim.tidy_rows
    plt.close("all")

    # Group by UE to build short-horizon (1.0s = 5-step) offline targets
    by_ue: dict[int, list[dict]] = {}
    for r in rows:
        by_ue.setdefault(int(r["ue_id"]), []).append(r)

    X, y = [], []
    for u_rows in by_ue.values():
        n_r = len(u_rows)
        sinrs = []
        parsed = []
        for r in u_rows:
            sid = int(r["serving_id"])
            srsrp = float(r["serving_rsrp"])
            raw_ids = str(r["neighbor_ids"]).replace("[", "").replace("]", "").strip()
            raw_rs = str(r["neighbor_rsrps"]).replace("[", "").replace("]", "").strip()
            nids = [int(x) for x in raw_ids.split(",")] if raw_ids else []
            nrs = [float(x) for x in raw_rs.split(",")] if raw_rs else []
            sinr = calc_sinr(sid, srsrp, nids, nrs) if sid >= 0 else -30.0
            sinrs.append(sinr)
            parsed.append((sinr, srsrp, nrs, float(r["speed"])))

        for i in range(n_r - 5):
            sinr, srsrp, nrs, spd = parsed[i]
            fut_min_sinr = min(sinrs[i + 1 : i + 6])
            # Standard offline heuristic target: low HOM if SINR drops near RLF,
            # moderate HOM during fast mobility, higher HOM when link is stable.
            if fut_min_sinr < -5.0:
                target_hom = 2.0
            elif spd > 12.0:
                target_hom = 3.5
            elif len(nrs) >= 8:
                target_hom = 4.5
            else:
                target_hom = 5.5
            X.append(_extract_features(sinr, srsrp, nrs, spd))
            y.append(target_hom)

    model = RandomForestRegressor(
        n_estimators=40,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=1,
    )
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32))
    return model


class RFHOAlgo:
    """Inference wrapper for the offline-trained Random Forest HO controller."""

    _SHARED_MODEL: RandomForestRegressor | None = None

    def __init__(self, model: RandomForestRegressor | None = None):
        if model is not None:
            self.model = model
        else:
            if RFHOAlgo._SHARED_MODEL is None:
                RFHOAlgo._SHARED_MODEL = train_rf_model()
            self.model = RFHOAlgo._SHARED_MODEL
        self._trees = [est.tree_ for est in self.model.estimators_]

    def get_hom(
        self,
        current_sinr,
        current_rsrp=None,
        neigh_rsrps=None,
        speed=0.0,
        **_kwargs,
    ) -> float:
        feat = np.asarray(
            [_extract_features(current_sinr, current_rsrp, neigh_rsrps, speed)],
            dtype=np.float32,
        )
        pred = float(np.mean([t.predict(feat)[0, 0] for t in self._trees]))
        return float(np.clip(pred, config.UAHO_HOM_MIN, config.UAHO_HOM_MAX))
