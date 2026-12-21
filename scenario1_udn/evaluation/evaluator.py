import math
import numpy as np
import pandas as pd
import config

N_MW = 10 ** (config.N_DBM / 10.0)

def calc_sinr(target_id, target_rsrp, other_ids, other_rsrps):
    interf_mw = 0.0
    target_is_sc = target_id >= 7
    for oid, rsrp in zip(other_ids, other_rsrps):
        oid_is_sc = oid >= 7
        if oid_is_sc == target_is_sc:
            interf_mw += 10 ** ((rsrp - config.INTERF_SUPPRESSION_DB) / 10.0)
    prx_mw = 10 ** (target_rsrp / 10.0)
    sinr_lin = prx_mw / (interf_mw + N_MW)
    if sinr_lin <= 0:
        return -30.0
    sinr_db = 10.0 * math.log10(sinr_lin)
    return min(max(sinr_db, -30.0), 40.0)

class UEState:
    def __init__(self, ue_id, algo_class):
        self.ue_id = ue_id
        self.algo = algo_class()
        
        self.serving_id = None
        self.serving_rsrp = -np.inf
        
        self.ttt_counter = 0
        self.target_bs = None
        self.rlf_counter = 0
        self.ho_count = 0
        self.rlf_count = 0
        
        self.prev_serving_id = None
        self.time_of_stay = 0
        self.ping_pong_count = 0
        self.sinr_last = -30.0
        
        # Tracking for visualization
        self.history_time = []
        self.history_sinr = []
        self.history_HOM = []
        self.history_U_den = []
        self.history_U_kin = []
        self.history_U_his = []
        self.history_U_sig = []

    def update(self, row):
        orig_serving_id = int(row['serving_id'])
        orig_serving_rsrp = float(row['serving_rsrp'])
        
        neigh_ids, neigh_rsrps = [], []
        if pd.notna(row['neighbor_ids']) and str(row['neighbor_ids']).strip() != "":
            raw_ids = str(row['neighbor_ids']).replace('[', '').replace(']', '')
            raw_rsrps = str(row['neighbor_rsrps']).replace('[', '').replace(']', '')
            if raw_ids.strip():
                neigh_ids = [int(x) for x in raw_ids.split(',')]
                neigh_rsrps = [float(x) for x in raw_rsrps.split(',')]
                
        all_ids = [orig_serving_id] + neigh_ids
        all_rsrps = [orig_serving_rsrp] + neigh_rsrps

        if self.serving_id is None:
            self.serving_id = orig_serving_id
            self.serving_rsrp = orig_serving_rsrp

        try:
            idx = all_ids.index(self.serving_id)
            current_rsrp = all_rsrps[idx]
            other_ids = [all_ids[i] for i in range(len(all_ids)) if i != idx]
            other_rsrps = [all_rsrps[i] for i in range(len(all_rsrps)) if i != idx]
            current_sinr = calc_sinr(self.serving_id, current_rsrp, other_ids, other_rsrps)
        except ValueError:
            current_rsrp = -np.inf
            current_sinr = -np.inf
            other_ids = all_ids
            other_rsrps = all_rsrps

        self.serving_rsrp = current_rsrp
        self.time_of_stay += 1
        self.sinr_last = current_sinr

        # 1. RLF check
        if current_sinr < config.RLF_THRESHOLD:
            self.rlf_counter += 1
            if self.rlf_counter >= config.RLF_TIMER:
                self.rlf_count += 1
                self.rlf_counter = 0
                self.ttt_counter = 0
                self.target_bs = None
                best_idx = int(np.argmax(all_rsrps))
                self.serving_id = all_ids[best_idx]
                self.time_of_stay = 0
                return
        else:
            self.rlf_counter = 0

        # 2. Get HOM from Algorithm
        speed = float(row['speed'])
        HOM_t = self.algo.get_hom(current_sinr, current_rsrp, other_rsrps, speed)

        # Track history
        self.history_time.append(float(row['time']))
        self.history_sinr.append(current_sinr)
        self.history_HOM.append(HOM_t)
        if hasattr(self.algo, 'U_den'):
            self.history_U_den.append(self.algo.U_den)
            self.history_U_kin.append(self.algo.U_kin)
            self.history_U_his.append(self.algo.U_his)
            self.history_U_sig.append(self.algo.U_sig)

        # 3. Handover decision
        if len(all_rsrps) <= 1:
            return

        best_idx = int(np.argmax(all_rsrps))
        best_id = all_ids[best_idx]
        best_rsrp = all_rsrps[best_idx]

        if best_id != self.serving_id:
            if (best_rsrp - current_rsrp) > HOM_t:
                if self.target_bs == best_id:
                    self.ttt_counter += 1
                else:
                    self.target_bs = best_id
                    self.ttt_counter = 1

                if self.ttt_counter >= config.TTT_STEPS:
                    if best_id == self.prev_serving_id and self.time_of_stay <= 5:
                        self.ping_pong_count += 1

                    self.prev_serving_id = self.serving_id
                    self.serving_id = best_id
                    self.ho_count += 1
                    self.time_of_stay = 0
                    self.target_bs = None
                    self.ttt_counter = 0
            else:
                self.ttt_counter = 0
                self.target_bs = None
        else:
            self.ttt_counter = 0
            self.target_bs = None

def evaluate(csv_path, algo_class, algo_name):
    print(f"[{algo_name}] Evaluating data from {csv_path}...")
    df = pd.read_csv(csv_path)
    ues = {ue_id: UEState(ue_id, algo_class) for ue_id in df['ue_id'].unique()}
    
    # ``groupby`` avoids re-scanning the complete trace once per time step.
    # The previous boolean-filter loop was O(T*N) and made ablations on a
    # recorded 300-UE trace impractically slow.
    for _, frame_df in df.groupby('time', sort=True):
        for _, row in frame_df.iterrows():
            ues[row['ue_id']].update(row)
            
    total_ho = sum(ue.ho_count for ue in ues.values())
    total_rlf = sum(ue.rlf_count for ue in ues.values())
    total_pp = sum(ue.ping_pong_count for ue in ues.values())
    ue_with_rlf = sum(1 for ue in ues.values() if ue.rlf_count > 0)
    n_ue = df['ue_id'].nunique()
    
    rlf_rate = total_rlf / (total_ho + total_rlf) if (total_ho + total_rlf) > 0 else 0
    pp_rate = total_pp / total_ho if total_ho > 0 else 0
    rlf_per_ue = total_rlf / n_ue
    pct_ue_rlf = ue_with_rlf / n_ue * 100
    
    time_in_minutes = (df['time'].nunique() * 0.2) / 60.0
    denom = n_ue * time_in_minutes if time_in_minutes > 0 else 1.0
    
    ho_rate_1min = total_ho / denom
    rlf_rate_1min = total_rlf / denom
    pp_rate_1min = total_pp / denom
    
    print(f"\n--- {algo_name} RESULTS ---")
    print(f"Total Handovers : {total_ho}")
    print(f"HO Rate (1/min) : {ho_rate_1min:.4f}")
    print(f"Total RLFs      : {total_rlf}")
    print(f"RLF Rate (Ratio): {rlf_rate*100:.2f}% (RLF / (HO+RLF))")
    print(f"RLF Rate (1/min): {rlf_rate_1min:.4f}")
    print(f"Total Ping-Pongs: {total_pp}")
    print(f"Ping-Pong Rate  : {pp_rate*100:.2f}% (PP/HO)")
    print(f"PP Rate (1/min) : {pp_rate_1min:.4f}")
    print("-------------------------------")
    
    return {
        'HO': total_ho,
        'RLF': total_rlf,
        'PP': total_pp,
        'rlf_rate': rlf_rate * 100,
        'pp_rate': pp_rate * 100,
        'rlf_per_ue': rlf_per_ue,
        'pct_ue_rlf': pct_ue_rlf,
        'ho_rate_1min': ho_rate_1min,
        'rlf_rate_1min': rlf_rate_1min,
        'pp_rate_1min': pp_rate_1min
    }, ues
