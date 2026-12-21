"""HD-BO (Gaussian Process Bayesian Optimization) and PPO (Proximal Policy Optimization) baselines.

- HD-BO: Optimizes static (HOM, TTT) on dedicated training traces using GP + Expected Improvement
  (Benzaghta-style search space HOM in [-1, 3] dB, TTT in [40, 480] ms, or HOM >= 0 dB).
- PPO: Pure-NumPy clipped-surrogate Actor-Critic policy over discrete 21-point action grid a in [0, 1]
  using standard RRM features (same inputs as UA-HO/RF), trained on separate training traces.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Sequence, Tuple
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from algo.baselines import StaticPolicy
from algo.ml_baselines import _extract_rrm_features
from configs.algorithm import STANDARD_TTT_MS, UAHOConfig, action_to_hom_ttt, snap_ttt_ms
from configs.scenarios import ProtocolConfig
from sim.metrics import aggregate_results
from sim.protocol import STATE_2, TickObservation, run_ue_protocol
from sim.trace import UETrace


def fit_hd_bo_policy(
    train_traces: Sequence[UETrace],
    proto_cfg: ProtocolConfig,
    hom_bounds: Tuple[float, float] = (0.0, 4.0),
    ttt_bounds: Tuple[float, float] = (40.0, 480.0),
    n_init: int = 8,
    n_iter: int = 16,
    c_p: float = 3.0,
    seed: int = 0,
) -> Tuple[StaticPolicy, dict]:
    """Bayesian Optimization (GP + Expected Improvement) over (HOM, TTT) on training traces."""
    rng = np.random.default_rng(seed)

    def eval_pair(hom_db: float, ttt_ms: int) -> float:
        pol = StaticPolicy(hom_db=hom_db, ttt_ms=ttt_ms)
        res = [run_ue_protocol(tr, pol, proto_cfg) for tr in train_traces]
        return aggregate_results(res, c_p=c_p).j_cost_per_min

    # Normalized search space [0, 1]^2
    def to_params(u: np.ndarray) -> Tuple[float, int]:
        hom = hom_bounds[0] + float(u[0]) * (hom_bounds[1] - hom_bounds[0])
        ttt_raw = ttt_bounds[0] + float(u[1]) * (ttt_bounds[1] - ttt_bounds[0])
        return round(hom, 2), snap_ttt_ms(ttt_raw)

    x_obs: list[np.ndarray] = []
    y_obs: list[float] = []
    cache: dict[Tuple[float, int], float] = {}

    # Latin-hypercube-like initial points + 3GPP baseline
    init_pts = [
        np.array([(2.0 - hom_bounds[0]) / max(hom_bounds[1] - hom_bounds[0], 1e-6),
                  (160.0 - ttt_bounds[0]) / max(ttt_bounds[1] - ttt_bounds[0], 1e-6)])
    ]
    for _ in range(n_init - 1):
        init_pts.append(rng.random(2))

    for u in init_pts:
        u_c = np.clip(u, 0.0, 1.0)
        h, t = to_params(u_c)
        if (h, t) not in cache:
            cache[(h, t)] = eval_pair(h, t)
        x_obs.append(u_c)
        y_obs.append(cache[(h, t)])

    # Dense candidate pool for EI maximization
    cand_grid = np.array(
        [
            [u0, u1]
            for u0 in np.linspace(0.0, 1.0, 17)
            for u1 in np.linspace(0.0, 1.0, 17)
        ],
        dtype=np.float64,
    )

    kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-2)
    for _ in range(n_iter):
        x_arr = np.asarray(x_obs, dtype=np.float64)
        y_arr = np.asarray(y_obs, dtype=np.float64)
        y_mean = float(np.mean(y_arr))
        y_std = max(float(np.std(y_arr)), 1e-3)
        y_norm = (y_arr - y_mean) / y_std

        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=seed)
        gp.fit(x_arr, y_norm)
        mu, sigma = gp.predict(cand_grid, return_std=True)
        sigma = np.maximum(sigma, 1e-6)
        best_y = float(np.min(y_norm))
        imp = best_y - mu - 0.01
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)

        # Pick highest EI point not yet evaluated (or slightly jittered)
        order = np.argsort(-ei)
        chosen_u = cand_grid[order[0]]
        for idx in order:
            h_c, t_c = to_params(cand_grid[idx])
            if (h_c, t_c) not in cache:
                chosen_u = cand_grid[idx]
                break

        h_new, t_new = to_params(chosen_u)
        if (h_new, t_new) not in cache:
            cache[(h_new, t_new)] = eval_pair(h_new, t_new)
        x_obs.append(chosen_u)
        y_obs.append(cache[(h_new, t_new)])

    best_pair = min(cache.items(), key=lambda kv: kv[1])
    best_hom, best_ttt = best_pair[0]
    info = {
        "best_hom_db": best_hom,
        "best_ttt_ms": best_ttt,
        "train_j_cost": best_pair[1],
        "n_evals": len(cache),
    }
    return StaticPolicy(hom_db=best_hom, ttt_ms=best_ttt, name=f"HD_BO({best_hom:g}dB,{best_ttt}ms)"), info


class LinearSoftmaxPPO:
    """Lightweight clipped-surrogate PPO policy over discrete action grid a (pure NumPy).

    Uses standardized 11-dim RRM features + 1-hidden-layer tanh MLP (hidden=32) for actor & critic.
    """

    def __init__(self, n_features: int = 11, n_actions: int = 11, hidden: int = 32, seed: int = 0) -> None:
        self.n_features = n_features
        self.n_actions = n_actions
        self.hidden = hidden
        self.a_grid = np.linspace(0.0, 1.0, n_actions)
        rng = np.random.default_rng(seed)

        scale1 = math.sqrt(2.0 / (n_features + hidden))
        self.w1 = rng.normal(0.0, scale1, size=(n_features, hidden))
        self.b1 = np.zeros(hidden, dtype=np.float64)
        self.w_pi = rng.normal(0.0, 0.05, size=(hidden, n_actions))
        self.b_pi = np.zeros(n_actions, dtype=np.float64)
        # Mildly initialize logits around a_ref = 0.75
        ref_idx = int(np.argmin(np.abs(self.a_grid - 0.75)))
        self.b_pi[ref_idx] = 0.5

        self.w_v = rng.normal(0.0, 0.05, size=(hidden,))
        self.b_v = 0.0

        self.feat_mean = np.zeros(n_features, dtype=np.float64)
        self.feat_std = np.ones(n_features, dtype=np.float64)

    def _norm_x(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.feat_mean) / self.feat_std, -5.0, 5.0)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (probs, values, h_act) for batch x of shape (B, F)."""
        xn = self._norm_x(x)
        h = np.tanh(xn @ self.w1 + self.b1)
        logits = h @ self.w_pi + self.b_pi
        logits -= np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        vals = h @ self.w_v + self.b_v
        return probs, vals, h

    def select_action(self, feat: np.ndarray, deterministic: bool = True, rng: np.random.Generator | None = None) -> Tuple[int, float, float]:
        probs, vals, _ = self.forward(feat.reshape(1, -1))
        p = probs[0]
        v = float(vals[0])
        if deterministic or rng is None:
            idx = int(np.argmax(p))
        else:
            idx = int(rng.choice(self.n_actions, p=p))
        return idx, float(math.log(max(p[idx], 1e-12))), v

    def train_on_traces(
        self,
        train_traces: Sequence[UETrace],
        cfg: UAHOConfig,
        proto_cfg: ProtocolConfig,
        n_epochs: int = 8,
        lr: float = 3e-3,
        clip_eps: float = 0.2,
        gamma: float = 0.95,
        lam: float = 0.90,
        c_p: float = 3.0,
        seed: int = 0,
    ) -> None:
        """Train PPO via episodic rollouts on training traces with clipped surrogate objective."""
        rng = np.random.default_rng(seed)
        dt_ms = proto_cfg.dt_ms
        ctrl_stride = max(1, int(round(cfg.control_period_ms / dt_ms)))
        dt_ctrl_s = cfg.control_period_ms / 1000.0

        # Pass 1: collect feature normalization stats from training traces
        stat_feats = []
        for tr in train_traces:
            s_buf: deque[float] = deque(maxlen=cfg.n_w)
            t_buf: deque[float] = deque(maxlen=cfg.n_w)
            dl_buf: deque[float] = deque(maxlen=cfg.n_w)
            d_buf: deque[float] = deque(maxlen=cfg.n_w)
            for k in range(0, tr.n_ticks, ctrl_stride * 5):
                rsrp_k = tr.rsrp_meas_dbm[k]
                s_cur = int(np.argmax(rsrp_k))
                best_n = float(np.max(np.delete(rsrp_k, s_cur)))
                s_buf.append(float(tr.sinr_qout_db[k, s_cur]))
                t_buf.append(k * (dt_ms / 1000.0))
                dl_buf.append(best_n - float(rsrp_k[s_cur]))
                d_buf.append(round(float(tr.d3d_cell_m[k, s_cur]) / cfg.ta_step_m) * cfg.ta_step_m)
                if len(s_buf) >= 2:
                    stat_feats.append(_extract_rrm_features(list(s_buf), list(t_buf), list(dl_buf), list(d_buf), rsrp_k, s_cur))
        if stat_feats:
            sf = np.asarray(stat_feats, dtype=np.float64)
            self.feat_mean = np.mean(sf, axis=0)
            self.feat_std = np.maximum(np.std(sf, axis=0), 1e-3)

        # Online rollout wrapper to capture (s, a, logp, v, r) at every 200 ms control tick
        for _ in range(n_epochs):
            batch_x, batch_a, batch_old_lp, batch_adv, batch_ret = [], [], [], [], []
            for tr in train_traces:
                ep_x, ep_a, ep_lp, ep_v, ep_r = self._rollout_episode(tr, cfg, proto_cfg, c_p, rng)
                if len(ep_r) < 4:
                    continue
                # GAE advantages
                adv = np.zeros(len(ep_r), dtype=np.float64)
                gae = 0.0
                for t in reversed(range(len(ep_r))):
                    v_next = ep_v[t + 1] if (t + 1) < len(ep_v) else 0.0
                    delta = ep_r[t] + gamma * v_next - ep_v[t]
                    gae = delta + gamma * lam * gae
                    adv[t] = gae
                ret = adv + np.asarray(ep_v, dtype=np.float64)
                batch_x.extend(ep_x)
                batch_a.extend(ep_a)
                batch_old_lp.extend(ep_lp)
                batch_adv.extend(adv.tolist())
                batch_ret.extend(ret.tolist())

            if not batch_x:
                continue

            x_arr = np.asarray(batch_x, dtype=np.float64)
            a_arr = np.asarray(batch_a, dtype=np.int64)
            old_lp_arr = np.asarray(batch_old_lp, dtype=np.float64)
            adv_arr = np.asarray(batch_adv, dtype=np.float64)
            ret_arr = np.asarray(batch_ret, dtype=np.float64)
            adv_arr = (adv_arr - np.mean(adv_arr)) / (np.std(adv_arr) + 1e-8)

            # 4 PPO inner gradient updates with clipped surrogate objective
            xn = self._norm_x(x_arr)
            n_b = len(x_arr)
            for _ in range(4):
                probs, vals, h = self.forward(x_arr)
                p_a = np.maximum(probs[np.arange(n_b), a_arr], 1e-12)
                logp = np.log(p_a)
                ratio = np.exp(np.clip(logp - old_lp_arr, -10.0, 10.0))

                # Mask gradient when clipped and moving further in advantage direction
                unclipped = (
                    ((adv_arr >= 0.0) & (ratio <= 1.0 + clip_eps))
                    | ((adv_arr < 0.0) & (ratio >= 1.0 - clip_eps))
                )
                eff_adv = np.where(unclipped, ratio * adv_arr, 0.0)

                # Policy gradient w.r.t. logits: d(-L_pi)/d(logits) = eff_adv * (one_hot - probs)
                one_hot = np.zeros_like(probs)
                one_hot[np.arange(n_b), a_arr] = 1.0
                d_logits = (eff_adv[:, None] * (one_hot - probs)) / float(n_b)
                # Small entropy bonus (0.01)
                ent_grad = -0.01 * probs * (np.log(np.maximum(probs, 1e-12)) + 1.0) / float(n_b)
                d_logits = d_logits - ent_grad

                # Value gradient (MSE loss)
                v_err = (ret_arr - vals) / float(n_b)

                grad_w_pi = h.T @ d_logits
                grad_b_pi = np.sum(d_logits, axis=0)
                grad_w_v = 0.5 * (h.T @ v_err)
                grad_b_v = 0.5 * float(np.sum(v_err))

                d_h = d_logits @ self.w_pi.T + 0.5 * np.outer(v_err, self.w_v)
                d_pre = d_h * (1.0 - h * h)
                grad_w1 = xn.T @ d_pre
                grad_b1 = np.sum(d_pre, axis=0)

                # Gradient ascent on objective (clip norm for stability)
                for param, grad in (
                    (self.w_pi, grad_w_pi),
                    (self.b_pi, grad_b_pi),
                    (self.w_v, grad_w_v),
                    (self.b_v, grad_b_v),
                    (self.w1, grad_w1),
                    (self.b1, grad_b1),
                ):
                    if isinstance(param, np.ndarray):
                        gnorm = float(np.linalg.norm(grad))
                        if gnorm > 1.0:
                            grad = grad / gnorm
                        param += lr * grad
                self.b_v += lr * max(-1.0, min(1.0, grad_b_v))

    def _rollout_episode(
        self,
        trace: UETrace,
        cfg: UAHOConfig,
        proto_cfg: ProtocolConfig,
        c_p: float,
        rng: np.random.Generator,
    ):
        ep_x: list[np.ndarray] = []
        ep_a: list[int] = []
        ep_lp: list[float] = []
        ep_v: list[float] = []
        ep_r: list[float] = []

        ctrl = _PPORolloutWrapper(self, cfg, proto_cfg, c_p, rng, ep_x, ep_a, ep_lp, ep_v, ep_r)
        run_ue_protocol(trace, ctrl, proto_cfg)
        if len(ep_x) > len(ep_r):
            ep_r.append(-ctrl.step_cost)
        return ep_x, ep_a, ep_lp, ep_v, ep_r


class _PPORolloutWrapper:
    """Internal rollout controller for PPO training."""

    def __init__(self, policy: LinearSoftmaxPPO, cfg: UAHOConfig, proto_cfg: ProtocolConfig, c_p: float, rng, ep_x, ep_a, ep_lp, ep_v, ep_r) -> None:
        self.policy = policy
        self.cfg = cfg
        self.proto_cfg = proto_cfg
        self.c_p = c_p
        self.rng = rng
        self.ep_x = ep_x
        self.ep_a = ep_a
        self.ep_lp = ep_lp
        self.ep_v = ep_v
        self.ep_r = ep_r
        self.ctrl_stride = max(1, int(round(cfg.control_period_ms / proto_cfg.dt_ms)))
        self.dt_s = proto_cfg.dt_ms / 1000.0
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        self.sinr_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.t_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.delta_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.d_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.a_cmd = self.cfg.a_ref
        self.a_latch = self.cfg.a_ref
        self.step_cost = 0.0

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        if reason == "rlf":
            self.step_cost += self.cfg.c_rlf
        elif reason.startswith("hof"):
            self.step_cost += self.cfg.c_hof
        self.sinr_buf.clear()
        self.t_buf.clear()
        self.delta_buf.clear()
        self.d_buf.clear()

    def on_ho_complete(self, tick: int, old_serving: int, new_serving: int, d3d_at_trigger: float, is_ping_pong: bool) -> None:
        self.step_cost += self.cfg.c_h + (self.c_p if is_ping_pong else 0.0)

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        if obs.sinr_qout_s < self.proto_cfg.q_out_db:
            self.step_cost += self.cfg.c_out * self.dt_s

        if obs.tick % self.ctrl_stride == 0:
            if len(self.ep_x) > len(self.ep_r):
                self.ep_r.append(-self.step_cost)
                self.step_cost = 0.0

            rsrp_s = float(obs.rsrp_meas_dbm[obs.serving])
            best_n = float(np.max(np.delete(obs.rsrp_meas_dbm, obs.serving)))
            d_q = round(obs.d3d_s / self.cfg.ta_step_m) * self.cfg.ta_step_m
            self.sinr_buf.append(obs.sinr_qout_s)
            self.t_buf.append(obs.t_s)
            self.delta_buf.append(best_n - rsrp_s)
            self.d_buf.append(d_q)

            if len(self.sinr_buf) >= 2:
                feat = _extract_rrm_features(
                    list(self.sinr_buf), list(self.t_buf), list(self.delta_buf), list(self.d_buf),
                    obs.rsrp_meas_dbm, obs.serving,
                )
                a_idx, lp, val = self.policy.select_action(feat, deterministic=False, rng=self.rng)
                self.ep_x.append(feat)
                self.ep_a.append(a_idx)
                self.ep_lp.append(lp)
                self.ep_v.append(val)
                a_raw = float(self.policy.a_grid[a_idx])
            else:
                a_raw = self.cfg.a_ref

            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_cmd = max(a_raw, self.a_latch)
                self.a_latch = self.a_cmd
            else:
                self.a_cmd = a_raw
                self.a_latch = a_raw

        return action_to_hom_ttt(self.a_cmd)


class PPOController:
    """Inference controller using a trained LinearSoftmaxPPO model."""

    def __init__(self, policy: LinearSoftmaxPPO, cfg: UAHOConfig | None = None, dt_sim_ms: int = 10, name: str = "PPO") -> None:
        self.policy = policy
        self.cfg = cfg if cfg is not None else UAHOConfig()
        self.dt_sim_ms = dt_sim_ms
        self.name = name
        self.ctrl_stride = max(1, int(round(self.cfg.control_period_ms / dt_sim_ms)))
        self.reset(0)

    def reset(self, init_serving: int) -> None:
        self.sinr_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.t_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.delta_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.d_buf: deque[float] = deque(maxlen=self.cfg.n_w)
        self.a_cmd = self.cfg.a_ref
        self.a_latch = self.cfg.a_ref

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None:
        self.sinr_buf.clear()
        self.t_buf.clear()
        self.delta_buf.clear()
        self.d_buf.clear()

    def on_ho_complete(self, tick: int, old_serving: int, new_serving: int, d3d_at_trigger: float, is_ping_pong: bool) -> None:
        pass

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        if obs.tick % self.ctrl_stride == 0:
            rsrp_s = float(obs.rsrp_meas_dbm[obs.serving])
            best_n = float(np.max(np.delete(obs.rsrp_meas_dbm, obs.serving)))
            d_q = round(obs.d3d_s / self.cfg.ta_step_m) * self.cfg.ta_step_m
            self.sinr_buf.append(obs.sinr_qout_s)
            self.t_buf.append(obs.t_s)
            self.delta_buf.append(best_n - rsrp_s)
            self.d_buf.append(d_q)

            if len(self.sinr_buf) >= 2:
                feat = _extract_rrm_features(
                    list(self.sinr_buf), list(self.t_buf), list(self.delta_buf), list(self.d_buf),
                    obs.rsrp_meas_dbm, obs.serving,
                )
                a_idx, _, _ = self.policy.select_action(feat, deterministic=True)
                a_raw = float(self.policy.a_grid[a_idx])
            else:
                a_raw = self.cfg.a_ref

            if self.cfg.enable_state2_latch and obs.state == STATE_2:
                self.a_cmd = max(a_raw, self.a_latch)
                self.a_latch = self.a_cmd
            else:
                self.a_cmd = a_raw
                self.a_latch = a_raw

        return action_to_hom_ttt(self.a_cmd)
