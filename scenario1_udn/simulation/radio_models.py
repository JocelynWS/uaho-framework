import math
import numpy as np
import config


# Direction index → unit velocity vector (East=0, North=1, West=2, South=3)
_DIR_VEC = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (-1.0, 0.0), 3: (0.0, -1.0)}
C_LIGHT = 3.0e8  # m/s


class RadioModel:
    def __init__(self, sim):
        self.sim = sim


    def calculate_distance_idx(self, ue_x: float, ue_y: float, bs_idx: int) -> float:
        """3-D distance UE → BS (including height difference)."""
        bs_x, bs_y = self.sim.bs_positions[bs_idx]
        d2 = float(np.hypot(ue_x - bs_x, ue_y - bs_y))
        dz = float(self.sim.bs_heights[bs_idx] - self.sim.h_ut)
        return max(float(np.hypot(d2, dz)), 1.0)


    def _los_prob_umi(self, d2d: float) -> float:
        """
        3GPP TR 38.901 UMi-Street Canyon LOS probability.
        P_LOS(d2D) = min(18/d2D,1)×(1−e^(−d2D/36)) + e^(−d2D/36)
        """
        if d2d <= 18.0:
            return 1.0
        p = (18.0 / d2d) * (1.0 - math.exp(-d2d / 36.0)) + math.exp(-d2d / 36.0)
        return float(np.clip(p, 0.0, 1.0))


    def calculate_path_loss_idx(
        self, ue_x: float, ue_y: float, bs_idx: int
    ) -> tuple[float, bool]:
        """
        Path loss (dB) + LOS flag for a given UE–BS pair.
        - UAV BS      : always LOS, PLE_UAV_LOS
        - Small Cell  : 3GPP TR 38.901 UMi (Urban Micro)
        - Macro BS    : LOS/NLOS by 3GPP UMi probability, ground PLEs

        The LOS draw is cached per (UE, BS) keyed by the UE position so that
        every caller within the same step (serving selection, neighbor logging,
        SINR computation) sees the SAME LOS/path loss. Without this cache the
        same link could be evaluated as NLOS for serving selection but LOS when
        logged as a neighbor, producing inconsistent RSRP/SINR in the CSV.
        """
        key = (int(round(ue_x / 50.0)), int(round(ue_y / 50.0)), bs_idx)
        hit = self.sim.path_los_cache.get(key)
        if hit is not None:
            return hit

        bs_x, bs_y = self.sim.bs_positions[bs_idx]
        d2d = float(np.hypot(ue_x - bs_x, ue_y - bs_y))
        d3  = max(1.0, self.calculate_distance_idx(ue_x, ue_y, bs_idx))
        
        is_sc = self.sim.bs_is_small_cell[bs_idx]
        fc_ghz = config.FC_SC if is_sc else config.FC_MACRO

        if self.sim.bs_is_uav[bs_idx]:
            n   = self.sim.ple_uav_los
            los = True
            pl_fspl = 32.4 + 20.0 * np.log10(fc_ghz)
            pl = pl_fspl + 10.0 * n * np.log10(d3)
        elif is_sc:
            p_los = self._los_prob_umi(d2d)
            los      = bool(np.random.rand() < p_los)
            pl_los = 32.4 + 21.0 * np.log10(d3) + 20.0 * np.log10(fc_ghz)
            if los:
                pl = pl_los
            else:
                pl_nlos = 22.4 + 35.3 * np.log10(d3) + 21.3 * np.log10(fc_ghz)
                pl = max(pl_los, pl_nlos)
        else:  
            p_los = self._los_prob_umi(d2d)
            los   = bool(np.random.rand() < p_los)
            n     = config.PLE_GROUND_LOS if los else config.PLE_GROUND_NLOS
            pl_fspl = 32.4 + 20.0 * np.log10(fc_ghz)
            pl = pl_fspl + 10.0 * n * np.log10(d3)

        res = (float(pl), los)
        self.sim.path_los_cache[key] = res
        return res


    def shadow_fading(
        self, ue_idx: int, bs_idx: int, los: bool, ue_pos: tuple[float, float]
    ) -> float:
        """First-order auto-regressive shadow fading with decorrelation distance."""
        if self.sim.bs_is_uav[bs_idx]:
            sigma = self.sim.sf_sigma_uav
        elif self.sim.bs_is_small_cell[bs_idx]:
            sigma = config.SF_SIGMA_SC['LOS'] if los else config.SF_SIGMA_SC['NLOS']
        else:
            sigma = self.sim.sf_sigma['LOS'] if los else self.sim.sf_sigma['NLOS']

        key   = (ue_idx, bs_idx)
        state = self.sim.sf_cache.get(key)

        if state is None:
            val = float(np.clip(np.random.normal(0.0, sigma), -3 * sigma, 3 * sigma))
            self.sim.sf_cache[key] = {'x': ue_pos[0], 'y': ue_pos[1],
                                      'val': val, 'los': bool(los)}
            return val

        oldx, oldy = state['x'], state['y']
        oldval     = state['val']
        dx   = abs(ue_pos[0] - oldx)
        dy   = abs(ue_pos[1] - oldy)
        delta = dx + dy

        turns = int(self.sim.ue_turns_in_step[ue_idx]) if hasattr(self.sim, 'ue_turns_in_step') else 0
        if turns > 0:
            delta += float(turns) * float(self.sim.sf_turn_penalty_m)

        rho    = 0.0 if self.sim.sf_decorr <= 0 else float(np.exp(-delta / self.sim.sf_decorr))
        innov  = float(np.random.normal(0.0, sigma))
        newval = rho * oldval + math.sqrt(max(0.0, 1.0 - rho ** 2)) * innov
        newval = float(np.clip(newval, -3 * sigma, 3 * sigma))
        self.sim.sf_cache[key] = {'x': ue_pos[0], 'y': ue_pos[1],
                                  'val': newval, 'los': bool(los)}
        return newval


    def calculate_received_power_idx(self, bs_idx: int, path_loss_db: float) -> float:
        ptx = float(self.sim.bs_ptx[bs_idx])
        return ptx + self.sim.gtx + self.sim.grx - float(path_loss_db)

    def get_control_plane_bs(
        self, ue_x: float, ue_y: float, ue_idx: int
    ) -> tuple[int | None, float | None]:
        """
        Select best Macro BS for C-Plane (management).
        No sensitivity filter — Macro is the anchor and rarely drops.
        Returns (bs_idx, macro_sinr_db) or (None, None).
        """
        macro_candidates = [
            i for i in range(len(self.sim.bs_positions))
            if not self.sim.bs_is_uav[i] and not self.sim.bs_is_small_cell[i]
        ]
        if not macro_candidates:
            return None, None

        best_bs, best_prx = None, -np.inf
        for i in macro_candidates:
            pl, los_i = self.calculate_path_loss_idx(ue_x, ue_y, i)
            sf        = self.shadow_fading(ue_idx, i, los_i, (ue_x, ue_y))
            prx       = self.calculate_received_power_idx(i, pl + sf)
            if prx > best_prx:
                best_prx = prx
                best_bs  = i

        self.sim.ue_ctrl_bs[ue_idx] = best_bs

        if best_bs is not None:
            sinr = self.calculate_sinr(ue_idx, best_bs, best_prx)
            return best_bs, sinr
        return None, None


    def get_data_plane_bs(
        self,
        ue_x: float,
        ue_y: float,
        ue_idx: int,
        in_outage: bool = False,
    ) -> tuple[int | None, float | None]:
        """
        Select best Small Cell (or UAV) BS for U-Plane (user data).
        Applies sensitivity filter:
          - Normal     : PRX >= SENSITIVITY
          - In outage  : PRX >= SENSITIVITY + ENTRY_MARGIN_DB  (hysteresis)
        Returns (bs_idx, sc_sinr_db) or (None, None) if data outage.
        """
        threshold = config.SENSITIVITY + (config.ENTRY_MARGIN_DB if in_outage else 0.0)

        data_candidates = [
            i for i in range(len(self.sim.bs_positions))
            if self.sim.bs_is_uav[i] or self.sim.bs_is_small_cell[i]
        ]
        if not data_candidates:
            return None, None

        if self.sim.max_bs_range is not None:
            ranged = [
                i for i in data_candidates
                if np.hypot(ue_x - self.sim.bs_positions[i][0],
                            ue_y - self.sim.bs_positions[i][1]) <= self.sim.max_bs_range
            ]
            if ranged:
                data_candidates = ranged

        cand = []
        for i in data_candidates:
            pl, los_i = self.calculate_path_loss_idx(ue_x, ue_y, i)
            sf        = self.shadow_fading(ue_idx, i, los_i, (ue_x, ue_y))
            prx       = self.calculate_received_power_idx(i, pl + sf)
            if prx >= threshold:
                d3 = self.calculate_distance_idx(ue_x, ue_y, i)
                cand.append((i, float(prx), float(d3)))

        if not cand:
            self.sim.ue_data_bs[ue_idx] = None
            return None, None

        cand.sort(key=lambda x: x[1], reverse=True)

        current_data = self.sim.ue_data_bs[ue_idx]
        if current_data is not None:
            cur = next((t for t in cand if t[0] == current_data), None)
            if cur is not None:
                cur_prx = float(cur[1])
                for bs_idx, bs_prx, _ in cand:
                    if bs_idx == current_data:
                        continue
                    if bs_prx > cur_prx + float(self.sim.hom):
                        self.sim.ue_data_bs[ue_idx] = bs_idx
                        sinr = self.calculate_sinr(ue_idx, bs_idx, bs_prx)
                        return bs_idx, sinr
                self.sim.ue_data_bs[ue_idx] = current_data
                sinr = self.calculate_sinr(ue_idx, current_data, cur_prx)
                return current_data, sinr

        best_bs, best_prx, _ = cand[0]
        self.sim.ue_data_bs[ue_idx] = best_bs
        sinr = self.calculate_sinr(ue_idx, best_bs, best_prx)
        return best_bs, sinr


    def get_serving_bs(
        self, ue_x: float, ue_y: float, ue_idx: int
    ) -> tuple[int | None, float | None, float | None]:
        """
        Legacy single-layer BS selection used when add_small_cell=False.
        Applies sensitivity threshold (outage possible).
        """
        dist_list = []
        for i, (bs_x, bs_y) in enumerate(self.sim.bs_positions):
            if self.sim.max_bs_range is not None:
                d2 = float(np.hypot(ue_x - bs_x, ue_y - bs_y))
                if d2 > self.sim.max_bs_range:
                    continue
            d3 = self.calculate_distance_idx(ue_x, ue_y, i)
            dist_list.append((i, d3))

        if not dist_list:
            for i in range(len(self.sim.bs_positions)):
                d3 = self.calculate_distance_idx(ue_x, ue_y, i)
                dist_list.append((i, d3))
            if not dist_list:
                self.sim.ue_serving_bs[ue_idx] = None
                return None, None, None

        dist_list.sort(key=lambda x: x[1])
        candidate_indices = [i for i, _ in dist_list[:max(1, int(self.sim.max_candidate_bs))]]

        current_bs = self.sim.ue_serving_bs[ue_idx]
        if current_bs is not None and current_bs not in candidate_indices:
            candidate_indices.append(current_bs)

        in_outage = (current_bs is None)
        threshold = config.SENSITIVITY + (config.ENTRY_MARGIN_DB if in_outage else 0.0)

        cand = []
        for i in candidate_indices:
            pl_base, los_i = self.calculate_path_loss_idx(ue_x, ue_y, i)
            sf_db  = self.shadow_fading(ue_idx, i, los_i, (ue_x, ue_y))
            pl     = pl_base + sf_db
            prx    = self.calculate_received_power_idx(i, pl)
            if prx >= threshold:
                d3 = self.calculate_distance_idx(ue_x, ue_y, i)
                cand.append((i, float(prx), float(d3)))

        if not cand:
            self.sim.ue_serving_bs[ue_idx] = None
            return None, None, None

        cand.sort(key=lambda x: x[1], reverse=True)

        if current_bs is None:
            best_bs, best_prx, best_d = cand[0]
            self.sim.ue_serving_bs[ue_idx] = best_bs
            self.sim.ue_ttt_target[ue_idx] = None
            self.sim.ue_ttt_counter[ue_idx] = 0
            return best_bs, best_prx, best_d

        cur = next((t for t in cand if t[0] == current_bs), None)
        if cur is None:
            best_bs, best_prx, best_d = cand[0]
            self.sim.ue_serving_bs[ue_idx] = best_bs
            self.sim.ue_ttt_target[ue_idx] = None
            self.sim.ue_ttt_counter[ue_idx] = 0
            return best_bs, best_prx, best_d

        cur_prx, cur_d = float(cur[1]), float(cur[2])
        target_bs = None

        hom_val = float(self.sim.hom)
        algorithm = self.sim.ue_handover_algos[ue_idx]
        if algorithm is not None:
            # Evaluate UA-HO from the actual currently-serving link and the
            # same contemporaneous candidate measurements used by Event A3.
            # This keeps a counterfactual serving BS measurable after a HO.
            current_sinr = self.calculate_sinr(ue_idx, current_bs, cur_prx)
            neighbor_rsrps = [
                float(bs_prx) for bs_idx, bs_prx, _ in cand
                if bs_idx != current_bs
            ]
            speed = float(
                self.sim.ue_speeds_ms[ue_idx] * self.sim.ue_speed_factor[ue_idx]
            )
            hom_val = float(
                algorithm.get_hom(current_sinr, cur_prx, neighbor_rsrps, speed)
            )
            self.sim.ua_ho_metrics[ue_idx] = {
                'hom': hom_val,
                'u_den': float(getattr(algorithm, 'U_den', 0.0)),
                'u_kin': float(getattr(algorithm, 'U_kin', 0.0)),
                'u_his': float(getattr(algorithm, 'U_his', 0.0)),
                'u_sig': float(getattr(algorithm, 'U_sig', 0.0)),
            }

        for bs_idx, bs_prx, bs_d in cand:
            if bs_idx == current_bs:
                continue

            if float(bs_prx) > cur_prx + hom_val:
                target_bs = bs_idx
                break

        if target_bs is not None:
            if self.sim.ue_ttt_target[ue_idx] == target_bs:
                self.sim.ue_ttt_counter[ue_idx] += 1
                if self.sim.ue_ttt_counter[ue_idx] >= config.TTT_STEPS:
                    self.sim.previous_serving_bs[ue_idx] = current_bs
                    self.sim.ue_serving_bs[ue_idx]       = target_bs
                    self.sim.ue_ttt_target[ue_idx]       = None
                    self.sim.ue_ttt_counter[ue_idx]      = 0
                    t_cand = next((t for t in cand if t[0] == target_bs))
                    return target_bs, float(t_cand[1]), float(t_cand[2])
            else:
                self.sim.ue_ttt_target[ue_idx]  = target_bs
                self.sim.ue_ttt_counter[ue_idx]  = 1
        else:
            self.sim.ue_ttt_target[ue_idx]  = None
            self.sim.ue_ttt_counter[ue_idx]  = 0

        return current_bs, cur_prx, cur_d


    def calculate_sinr(
        self, ue_idx: int, serving_bs_idx: int, prx_dbm: float
    ) -> float:
        """
        SINR (dB) at UE from serving BS, considering interference from all
        BS within MAX_BS_RANGE that are above sensitivity.
        """
        N_mw   = 10 ** (config.N_DBM / 10.0)
        interf = 0.0
        ue_x, ue_y = self.sim.ue_positions[ue_idx]
        
        serving_is_sc = self.sim.bs_is_small_cell[serving_bs_idx]

        for i, (bs_x, bs_y) in enumerate(self.sim.bs_positions):
            if i == serving_bs_idx:
                continue
            
            # Only consider same-tier interferers
            if self.sim.bs_is_small_cell[i] != serving_is_sc:
                continue
                
            # Only consider BS within range (performance optimisation for UDN)
            d2 = np.hypot(ue_x - bs_x, ue_y - bs_y)
            if self.sim.max_bs_range is not None and d2 > self.sim.max_bs_range:
                continue
                
            # Apply guard distance for small cells (Restored to simulate realistic 3D distance/downtilt)
            if serving_is_sc:
                if d2 < config.SMALL_CELL_RADIUS * (1.0 + getattr(config, 'SC_DELTA', 0.5)):
                    continue

            pl, los_i = self.calculate_path_loss_idx(ue_x, ue_y, i)
            sf_i      = self.shadow_fading(ue_idx, i, los_i, (ue_x, ue_y))
            prx_i     = self.calculate_received_power_idx(i, pl + sf_i)
            if prx_i >= config.SENSITIVITY:
                eff_prx_i = prx_i - getattr(config, 'INTERF_SUPPRESSION_DB', 0.0)
                interf += 10 ** (eff_prx_i / 10.0)

        prx_mw    = 10 ** (prx_dbm / 10.0)
        sinr_lin  = prx_mw / (interf + N_mw)
        sinr_db   = 10.0 * math.log10(sinr_lin) if sinr_lin > 0 else -np.inf
        return float(min(sinr_db, 40.0))


    def calculate_throughput(self, sinr_db: float, bw_mhz: float) -> float:
        """
        Shannon capacity (Mbps).
        C = BW × log2(1 + SINR_linear)
        """
        sinr_lin = 10 ** (sinr_db / 10.0)
        return float(bw_mhz * math.log2(1.0 + sinr_lin))


    def calculate_doppler(
        self, ue_idx: int, bs_idx: int | None
    ) -> float:
        """
        Doppler frequency shift (Hz) for UE relative to serving BS.

        f_D = (v · cos θ · f_c) / c

        where θ is the angle between UE velocity vector and the UE→BS direction.
        Positive f_D: UE approaching BS (blue-shift).
        Negative f_D: UE moving away from BS (red-shift).
        Returns 0.0 if no serving BS or UE is stopped.
        """
        if bs_idx is None:
            return 0.0

        ue_x, ue_y = self.sim.ue_positions[ue_idx]
        bs_x, bs_y = self.sim.bs_positions[bs_idx]

        dx = bs_x - ue_x
        dy = bs_y - ue_y
        dist2d = math.hypot(dx, dy)

        if dist2d < 1e-3:
            return 0.0

        ux = dx / dist2d
        uy = dy / dist2d

        speed_ms = self.sim.ue_speeds_ms[ue_idx] * self.sim.ue_speed_factor[ue_idx]
        if speed_ms < 1e-3:
            return 0.0

        dir_idx = self.sim.ue_dir[ue_idx]
        # 0:E, 1:N, 2:W, 3:S
        if   dir_idx == 0: vx, vy = 1.0, 0.0
        elif dir_idx == 1: vx, vy = 0.0, 1.0
        elif dir_idx == 2: vx, vy = -1.0, 0.0
        else:              vx, vy = 0.0, -1.0

        cos_theta = vx * ux + vy * uy  

        # Carrier frequency
        is_sc = self.sim.bs_is_small_cell[bs_idx]
        fc_hz = (config.FC_SC if is_sc else config.FC_MACRO) * 1e9

        f_d   = (speed_ms * cos_theta * fc_hz) / C_LIGHT
        return float(f_d)
