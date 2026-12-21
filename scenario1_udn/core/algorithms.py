"""
UA-HO Algorithm - 100% Faithful Implementation of the Camera-Ready Paper
Equations (2) through (18) and Hyperparameters from Table I.
"""

import math
import numpy as np
import config


class BaselineAlgo:
    """Standard 3GPP Baseline with fixed Handover Margin."""
    def __init__(self, hom=None):
        self.hom = float(hom) if hom is not None else float(config.HOM)

    def get_hom(self, current_sinr, current_rsrp, neigh_rsrps, speed, **kwargs):
        return self.hom


class UAHOAlgo:
    """
    Uncertainty-Aware Handover (UA-HO) Online Learning Algorithm
    As specified in Section III of the Camera-Ready Paper.
    
    Structure:
      - Sub-Branch 1: G_hist historical damping gate (one-sided tracking loss, Eq. 5-7)
      - Sub-Branch 2: Orthogonal physical uncertainty ensemble U(t) (Eq. 8)
          * Density expert U_density (Eq. 9-10)
          * Kinematic expert U_kinematic (Eq. 11-15)
      - Hedge online distribution p_k(t) with physical risk scaling w(t) (Eq. 16-18)
      - Multiplicative gating synthesis: W_effective(t) = 1 - U(t) * G_hist(t) (Eq. 4)
      - Dynamic HOM clamping: HOM(t) = HOM_min + (HOM_max - HOM_min) * W_effective(t) (Eq. 3)
    """

    def __init__(self):
        # Hyperparameters loaded directly from config (Table I)
        self.hom_min = float(config.UAHO_HOM_MIN)
        self.hom_max = float(config.UAHO_HOM_MAX)
        self.gamma = float(config.UAHO_GAMMA)
        self.tau_rsrp = float(config.UAHO_TAU_RSRP)
        self.lambda_v = float(config.UAHO_LAMBDA_V)
        self.beta = float(config.UAHO_BETA)
        self.alpha_ema = float(config.UAHO_ALPHA_EMA)
        self.alpha_kin = float(config.UAHO_ALPHA_KIN)
        self.tau_f = float(config.UAHO_TAU_F)
        self.mu = float(config.UAHO_MU)
        self.delta_pen = float(config.UAHO_DELTA_PEN)
        self.kappa = float(config.UAHO_KAPPA)
        self.delta = float(config.UAHO_DELTA)
        self.eta = float(config.UAHO_ETA)
        self.window_w = int(config.UAHO_W)

        # Internal State Variables
        # Hedge distribution over [density, kinematic] experts
        self.p = np.array([0.5, 0.5], dtype=float)

        # Kinematic smoothing S_smooth(t)
        self.S_smooth = None

        # SINR trend extrapolation (Eq. 5)
        self.prev_sinr = None
        self.sinr_slope = 0.0

        # Sub-Branch 1: Historical tracking loss buffer
        self.loss_base_history = []

        # Delayed feedback queue for Hedge update: holds past predictions
        # [(target_step, sinr_base_future, pred_den, pred_kin, u_den, u_kin)]
        self.pred_queue = []
        self.step = 0

        # Diagnostic variables for logging / evaluation
        self.U_den = 0.0
        self.U_kin = 0.0
        self.U_his = 0.0
        self.G_hist = 1.0
        self.U_t = 0.0
        self.W_effective = 1.0
        self.U_sig = 0.0  # Kept for compatibility with evaluator

    def get_hom(
        self,
        current_sinr,
        current_rsrp,
        neigh_rsrps,
        speed,
        *,
        disable_den=False,
        disable_kin=False,
        disable_his=False,
        disable_sig=False,
        disable_hedge=False,
    ):
        """
        Evaluate and return dynamic Handover Margin HOM(t).
        Supports ablation flags (disable_den, disable_kin, disable_his, disable_hedge).
        """
        current_sinr = float(current_sinr)
        current_rsrp = float(current_rsrp)
        speed = max(0.0, float(speed))
        if not np.isfinite(current_sinr):
            current_sinr = -30.0
        if not np.isfinite(current_rsrp):
            current_rsrp = -150.0

        dt = 0.2  # Discrete measurement period (200 ms, matching Eq. 5 & Table I)
        self.step += 1

        # =====================================================================
        # 1. DELAYED FEEDBACK EVALUATION & HEDGE UPDATE (Eq. 6, 16, 17, 18)
        # =====================================================================
        # Check if past prediction made tau_f steps ago has matured
        steps_tau_f = max(1, int(round(self.tau_f / dt)))
        while self.pred_queue and (self.step - self.pred_queue[0]["step"] >= steps_tau_f):
            past = self.pred_queue.pop(0)

            # Eq. (6): loss_base(t) = max(0, SINR_base,future(t - tau_f) - SINR_actual(t))
            loss_base = max(0.0, past["sinr_base_future"] - current_sinr)
            self.loss_base_history.append(loss_base)
            if len(self.loss_base_history) > self.window_w:
                self.loss_base_history.pop(0)

            # Calibrated Hedge Update if not disabled
            if not disable_hedge:
                indicator = 1.0 if loss_base > self.delta else 0.0
                
                # Eq. (16): Expert losses
                loss_den = abs(past["pred_den"] - current_sinr) + self.kappa * ((past["u_den"] - indicator) ** 2)
                loss_kin = abs(past["pred_kin"] - current_sinr) + self.kappa * ((past["u_kin"] - indicator) ** 2)
                expert_losses = np.array([loss_den, loss_kin], dtype=float)

                # Eq. (18): w(t) = 1 + max(U_density, U_kinematic)
                w_t = 1.0 + max(past["u_den"], past["u_kin"])

                # Eq. (17): Hedge exponential update
                exponent = -self.eta * expert_losses * w_t
                max_exp = np.max(exponent)
                unnorm_p = self.p * np.exp(exponent - max_exp)
                sum_p = np.sum(unnorm_p)
                if sum_p > 0 and np.isfinite(sum_p):
                    self.p = unnorm_p / sum_p
                else:
                    self.p = np.array([0.5, 0.5])

        # =====================================================================
        # 2. SUB-BRANCH 1: HISTORICAL TRACKING & DAMPING GATE G_hist (Eq. 5, 7)
        # =====================================================================
        # Eq. (5): Linear trend extrapolation of smoothed short-term SINR
        if self.prev_sinr is not None and dt > 0:
            instant_slope = (current_sinr - self.prev_sinr) / dt
            self.sinr_slope = self.alpha_ema * instant_slope + (1.0 - self.alpha_ema) * self.sinr_slope
        self.prev_sinr = current_sinr
        sinr_base_future = current_sinr + self.sinr_slope * self.tau_f

        # Eq. (7): Historical tracking uncertainty & credibility gain
        if len(self.loss_base_history) > 0:
            avg_loss = float(np.mean(self.loss_base_history))
            self.U_his = 1.0 - math.exp(-self.mu * avg_loss)
        else:
            self.U_his = 0.0

        if disable_his:
            self.G_hist = 1.0  # Ablation: G_hist disabled = 1.0
        else:
            self.G_hist = 1.0 - self.U_his

        # =====================================================================
        # 3. SUB-BRANCH 2: ORTHOGONAL PHYSICAL UNCERTAINTY ENSEMBLE U(t)
        # =====================================================================
        # a) Spatial Density Expert (Eq. 9, 10)
        n_neighbors = len(neigh_rsrps)
        if n_neighbors > 0 and np.isfinite(current_rsrp):
            rsrp_max = max(neigh_rsrps)
            n_eff = sum(math.exp(-abs(r - rsrp_max) / self.tau_rsrp) for r in neigh_rsrps)
            self.U_den = 1.0 - math.exp(-self.gamma * max(0.0, n_eff - 1.0))
        else:
            self.U_den = 0.0

        # b) Kinematic Expert (Eq. 11, 12, 13, 14, 15)
        # Mean disparity S(t)
        if n_neighbors > 0 and np.isfinite(current_rsrp):
            S_t = float(np.mean([r - current_rsrp for r in neigh_rsrps]))
        else:
            S_t = 0.0

        # Smoothed drift D(t)
        if self.S_smooth is None:
            self.S_smooth = S_t
            D_t = 0.0
        else:
            prev_s = self.S_smooth
            self.S_smooth = self.alpha_kin * S_t + (1.0 - self.alpha_kin) * prev_s
            D_t = self.S_smooth - prev_s

        # Speed uncertainty U_v(t) (Eq. 13)
        U_v = 1.0 - math.exp(-self.lambda_v * speed)
        # Disparity drift uncertainty U_D(t) (Eq. 14)
        U_D = 1.0 - math.exp(-self.beta * max(0.0, D_t))
        # Conjunctive combination (Eq. 15)
        self.U_kin = U_v * U_D

        # Handle Ablation overrides for active experts
        active_den = not disable_den
        active_kin = not disable_kin

        if active_den and active_kin:
            if disable_hedge:
                weights = np.array([0.5, 0.5])
            else:
                weights = self.p / np.sum(self.p)
            self.U_t = float(weights[0] * self.U_den + weights[1] * self.U_kin)
        elif active_den and not active_kin:
            self.U_t = float(self.U_den)
        elif not active_den and active_kin:
            self.U_t = float(self.U_kin)
        else:
            self.U_t = 0.0

        # Store point predictions for delayed feedback
        pred_den = sinr_base_future - self.delta_pen * self.U_den
        pred_kin = sinr_base_future - self.delta_pen * self.U_kin
        self.pred_queue.append({
            "step": self.step,
            "sinr_base_future": sinr_base_future,
            "pred_den": pred_den,
            "pred_kin": pred_kin,
            "u_den": self.U_den,
            "u_kin": self.U_kin,
        })

        # =====================================================================
        # 4. HOM SYNTHESIS (Eq. 3, 4)
        # =====================================================================
        # Eq. (4): W_effective(t) = 1 - U(t) * G_hist(t)
        self.W_effective = 1.0 - (self.U_t * self.G_hist)
        self.W_effective = max(0.0, min(1.0, self.W_effective))

        # Eq. (3): HOM(t) = HOM_min + (HOM_max - HOM_min) * W_effective(t)
        hom = self.hom_min + (self.hom_max - self.hom_min) * self.W_effective

        return float(hom)
