"""Online Tabular Q-Learning Handover Margin controller for Scenario 1 (5G UDN).

Classic reinforcement learning baseline for 5G UDN handover optimization:
  - Discrete state: (SINR_bin, speed_bin)
      SINR_bin  in {0: <-5 dB, 1: [-5, 0) dB, 2: [0, 8) dB, 3: >=8 dB}
      speed_bin in {0: <5 m/s, 1: [5, 12) m/s, 2: >=12 m/s}
  - Discrete actions: HOM in {2.0, 4.0, 6.0, 8.0} dB
  - Online TD(0) update with decaying epsilon-greedy exploration and reward
    penalizing SINR drops near RLF_THRESHOLD and sudden serving-cell switches.
"""
from __future__ import annotations

import numpy as np
import config


class QLearningHOAlgo:
    """Online tabular Q-Learning handover margin controller."""

    ACTIONS = (2.0, 4.0, 6.0, 8.0)

    def __init__(
        self,
        alpha: float = 0.10,
        gamma: float = 0.90,
        epsilon_start: float = 0.25,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = np.random.default_rng(seed)

        # Q-table: 4 SINR bins x 3 speed bins x 4 actions
        self.q_table = np.zeros((4, 3, len(self.ACTIONS)), dtype=np.float64)
        self._prev_state: tuple[int, int] | None = None
        self._prev_action: int | None = None
        self._prev_rsrp: float | None = None

    @staticmethod
    def _discretize(sinr: float, speed: float) -> tuple[int, int]:
        if sinr < -5.0:
            s_bin = 0
        elif sinr < 0.0:
            s_bin = 1
        elif sinr < 8.0:
            s_bin = 2
        else:
            s_bin = 3

        if speed < 5.0:
            v_bin = 0
        elif speed < 12.0:
            v_bin = 1
        else:
            v_bin = 2
        return (s_bin, v_bin)

    def get_hom(
        self,
        current_sinr,
        current_rsrp=None,
        neigh_rsrps=None,
        speed=0.0,
        **_kwargs,
    ) -> float:
        sinr = float(current_sinr) if np.isfinite(float(current_sinr)) else -30.0
        rsrp = float(current_rsrp) if (current_rsrp is not None and np.isfinite(float(current_rsrp))) else -130.0
        spd = float(speed)
        state = self._discretize(sinr, spd)

        # Online TD(0) update from previous transition
        if self._prev_state is not None and self._prev_action is not None:
            # Reward: penalize low SINR (RLF risk) and abrupt RSRP jumps (HO churn)
            rlf_pen = -5.0 if sinr < config.RLF_THRESHOLD else (-1.0 if sinr < -4.0 else 0.0)
            churn_pen = -0.3 if (self._prev_rsrp is not None and abs(rsrp - self._prev_rsrp) > 8.0) else 0.0
            reward = 0.2 * np.clip(sinr / 10.0, -1.0, 1.0) + rlf_pen + churn_pen

            ps0, ps1 = self._prev_state
            pa = self._prev_action
            best_next = float(np.max(self.q_table[state[0], state[1]]))
            td_target = reward + self.gamma * best_next
            self.q_table[ps0, ps1, pa] += self.alpha * (td_target - self.q_table[ps0, ps1, pa])

        # Epsilon-greedy action selection
        if self.rng.random() < self.epsilon:
            action_idx = int(self.rng.integers(0, len(self.ACTIONS)))
        else:
            q_vals = self.q_table[state[0], state[1]]
            action_idx = int(np.argmax(q_vals))

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self._prev_state = state
        self._prev_action = action_idx
        self._prev_rsrp = rsrp

        hom = self.ACTIONS[action_idx]
        return float(np.clip(hom, config.UAHO_HOM_MIN, config.UAHO_HOM_MAX))
