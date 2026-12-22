import math
import os
import numpy as np
import pandas as pd
from datetime import datetime


_DIR_VEC = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (-1.0, 0.0), 3: (0.0, -1.0)}

NEIGHBOUR_RSRP_THRESHOLD = -130.0


class SimulationLogger:
    def __init__(self, sim):
        self.sim = sim

    def setup_log(self):
        self.sim.data_log = {'Step': []}
        for i in range(self.sim.num_ues):
            for key in [
                'x', 'y', 'direction', 'speed',
                'state',           # connected | data_outage | rlf
                'ctrl_bs',         # Macro anchor BS index
                'data_bs',         # Small-cell / UAV data BS index (-1 = outage)
                'bs_type',         # macro | small_cell | uav | none
                'current_prx',     # Received power (dBm) from data BS
                'sinr',            # SINR (dB)
                'throughput_mbps', # Shannon throughput (Mbps)
                'doppler_hz',      # Doppler frequency shift (Hz)
                'handover',        # 1 if data BS changed this step
                'outage',          # 1 if data_outage or rlf
                'rlf',             # 1 if RLF event fired this step
            ]:
                self.sim.data_log[f'ue{i}_{key}'] = []

        self.sim.tidy_rows: list[dict] = []

    def log_step(self, frame):
        self.sim.data_log['Step'].append(frame)

    def log_ue_data(
        self,
        ue_idx: int,
        x: float,
        y: float,
        bs: int | None,
        prx_inst: float | None,
        sinr: float | None,
        handover_flag: int,
        throughput: float = 0.0,
        doppler_hz: float = 0.0,
        state: str = 'connected',
        ctrl_bs: int | None = None,
        rlf_fired: int = 0,
    ):
        sim = self.sim

        if bs is None:
            bs_type = 'none'
        elif sim.bs_is_uav[bs]:
            bs_type = 'uav'
        elif sim.bs_is_small_cell[bs]:
            bs_type = 'small_cell'
        else:
            bs_type = 'macro'

        sim.data_log[f'ue{ue_idx}_x'].append(x)
        sim.data_log[f'ue{ue_idx}_y'].append(y)
        sim.data_log[f'ue{ue_idx}_direction'].append(int(sim.ue_dir[ue_idx]))
        sim.data_log[f'ue{ue_idx}_speed'].append(
            float(sim.ue_speeds[ue_idx] * sim.ue_speed_factor[ue_idx])
        )
        sim.data_log[f'ue{ue_idx}_state'].append(state)
        sim.data_log[f'ue{ue_idx}_ctrl_bs'].append(ctrl_bs if ctrl_bs is not None else -1)
        sim.data_log[f'ue{ue_idx}_data_bs'].append(bs if bs is not None else -1)
        sim.data_log[f'ue{ue_idx}_bs_type'].append(bs_type)
        sim.data_log[f'ue{ue_idx}_current_prx'].append(prx_inst)
        sim.data_log[f'ue{ue_idx}_sinr'].append(sinr)
        sim.data_log[f'ue{ue_idx}_throughput_mbps'].append(round(throughput, 2))
        sim.data_log[f'ue{ue_idx}_doppler_hz'].append(round(doppler_hz, 2))
        sim.data_log[f'ue{ue_idx}_handover'].append(handover_flag)
        sim.data_log[f'ue{ue_idx}_outage'].append(1 if state in ('data_outage', 'rlf') else 0)
        sim.data_log[f'ue{ue_idx}_rlf'].append(rlf_fired)

        step = sim.data_log['Step'][-1] if sim.data_log['Step'] else 0

        dir_idx  = int(sim.ue_dir[ue_idx])
        vx_u, vy_u = _DIR_VEC.get(dir_idx, (0.0, 0.0))
        speed_ms = float(sim.ue_speeds_ms[ue_idx] * sim.ue_speed_factor[ue_idx])
        vx = round(vx_u * speed_ms, 3)
        vy = round(vy_u * speed_ms, 3)

        neighbours = self._get_neighbours(ue_idx, x, y, bs, NEIGHBOUR_RSRP_THRESHOLD)
        neighbor_ids = [nb[0] for nb in neighbours]
        neighbor_rss = [round(nb[1], 2) for nb in neighbours]
        neighbor_dop = [round(nb[2], 2) for nb in neighbours]

        row: dict = {
            'ue_id':          ue_idx,
            'x':              round(x, 2),
            'y':              round(y, 2),
            'vx':             vx,
            'vy':             vy,
            'speed':          round(speed_ms, 3),
            'serving_id':     bs if bs is not None else -1,
            'serving_rsrp':   round(prx_inst, 2) if prx_inst is not None else -150.0,
            'serving_sinr':   round(sinr, 2)     if sinr    is not None else -30.0,
            'doppler':        round(doppler_hz, 2),
            'neighbor_ids':   str(neighbor_ids),  
            'neighbor_rsrps': str(neighbor_rss),  
            'neighbor_dopplers': str(neighbor_dop), 
            'n_neighbors':    len(neighbours),
            'time':           round(step * sim.time_per_step, 1),
            # Extra info for general data logging
            'state':          state,
            'bs_type':        bs_type,
            'throughput':     round(throughput, 2),
            'handover':       handover_flag,
            'outage':         1 if state in ('data_outage', 'rlf') else 0,
            'rlf':            rlf_fired,
        }

        ua_metrics = getattr(sim, 'ua_ho_metrics', {}).get(ue_idx, {
            'hom': 3.0, 'u_den': 0.0, 'u_kin': 0.0, 'u_his': 0.0, 'u_sig': 0.0
        })
        row.update(ua_metrics)

        sim.tidy_rows.append(row)


    def _get_neighbours(
        self,
        ue_idx: int,
        x: float,
        y: float,
        serving_bs: int | None,
        rsrp_threshold: float,
    ) -> list[tuple[int, float, float]]:
        """Return all neighbour BSs with received power >= threshold (excluding serving BS).
        
        NOTE: Shadow fading IS applied here so that neighbor_rsrps in the CSV
        reflect the same channel as the simulation's SINR computation.
        """
        sim = self.sim
        cands = []
        for i, (bx, by) in enumerate(sim.bs_positions):
            if i == serving_bs:
                continue
            d2 = math.hypot(x - bx, y - by)
            if sim.max_bs_range is not None and d2 > sim.max_bs_range:
                continue
            try:
                pl, los = sim.radio_model.calculate_path_loss_idx(x, y, i)
                # Apply shadow fading — consistent with serving BS SINR calculation
                sf  = sim.radio_model.shadow_fading(ue_idx, i, los, (x, y))
                prx = sim.radio_model.calculate_received_power_idx(i, pl + sf)
                if prx >= rsrp_threshold:
                    dop = sim.radio_model.calculate_doppler(ue_idx, i)
                    cands.append((i, float(prx), float(dop)))
            except Exception:
                pass
        cands.sort(key=lambda t: t[1], reverse=True)
        return cands

    def save_data_to_csv(self):
        os.makedirs('data', exist_ok=True)
        max_len = max((len(v) for v in self.sim.data_log.values()), default=0)
        for k in self.sim.data_log:
            while len(self.sim.data_log[k]) < max_len:
                self.sim.data_log[k].append(None)

        df = pd.DataFrame(self.sim.data_log)
        for col in df.columns:
            if any(tag in col for tag in ['prx', 'sinr', 'throughput', 'doppler',
                                           '_x', '_y', 'speed']):
                df[col] = pd.to_numeric(df[col], errors='coerce').round(2)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename  = f'{self.sim.num_ues}_UE_Data_{timestamp}.csv'
        filepath  = os.path.join('data', filename)
        df.to_csv(filepath, index=False, sep=',', decimal='.',
                  encoding='utf-8-sig', float_format='%.2f')
        print(f'[CSV-wide]  Saved: {filepath}')

        self.save_tidy_csv(timestamp)

    def save_tidy_csv(self, timestamp: str | None = None):
        """Save CSV in tidy/long format: 1 row = 1 UE per timestep."""
        os.makedirs('data', exist_ok=True)
        if not self.sim.tidy_rows:
            return

        if timestamp is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        df = pd.DataFrame(self.sim.tidy_rows)

        ordered_cols = [
            'ue_id', 'x', 'y', 'vx', 'vy', 'speed',
            'serving_id', 'serving_rsrp', 'serving_sinr', 'doppler',
            'neighbor_ids', 'neighbor_rsrps', 'neighbor_dopplers', 'n_neighbors', 'time',
            'hom', 'u_den', 'u_kin', 'u_his', 'u_sig'
        ]
        
        # If ua_metrics column doesn't exist (running baseline), fill 0 to prevent errors
        for col in ['hom', 'u_den', 'u_kin', 'u_his', 'u_sig']:
            if col not in df.columns:
                df[col] = 0.0
                
        df = df[ordered_cols]

        filename = f'{self.sim.num_ues}_UE_Tidy_{timestamp}.csv'
        filepath = os.path.join('data', filename)
        df.to_csv(filepath, index=False, sep=',', decimal='.',
                  encoding='utf-8-sig', float_format='%.2f')
        print(f'[CSV-tidy]  Saved: {filepath}  ({len(df)} rows)')
