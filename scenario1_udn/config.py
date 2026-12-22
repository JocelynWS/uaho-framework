"""
Global Configuration variables for Cellular Network Simulation
Synced 100% with Camera-Ready Paper (Table I & Table II)
"""

NUM_UES = 300
MAX_STEPS = 1500

# Radio Params (Macro BS)
GTX = 2.0
GRX = 2.0
SENSITIVITY = -130.0
FC_SC = 30.0
HOM = 3.0
MAX_BS_RANGE = 500.0
MAX_CANDIDATE_BS = 51
H_BS = 25.0
H_UT = 1.5

# Path Loss & Shadow Fading
PLE_GROUND_LOS = 2.1
PLE_GROUND_NLOS = 3.5
PLE_UAV_LOS = 2.8
SF_SIGMA = {'LOS': 3.0, 'NLOS': 5.0}
SF_SIGMA_UAV = 14.0

# Small Cell / UDN (5G)
SMALL_CELL_H_BS = 6.0
SMALL_CELL_RADIUS = 120.0
SF_SIGMA_SC = {'LOS': 3.0, 'NLOS': 5.0}
SC_N_GATEWAYS = 3

INTERF_SUPPRESSION_DB = 0.0
RLF_THRESHOLD = -8.0
RLF_TIMER = 5
REEST_TIMER = 8
TTT_STEPS = 2
ENTRY_MARGIN_DB = 6.0

# Bandwidth & Noise
FC_MACRO = 2.0
PTX = 46.0
BW_MACRO_MHZ = 20.0
BW_SC_MHZ = 100.0
N_DBM = -100.0

# UE Mobility
TURNS_BEFORE_STOP = 3
STOP_DURATION_STEPS = 9
RAMP_DURATION_STEPS = 2

# ==============================================================================
# UA-HO Configuration - Exactly matching Camera-Ready Paper Table I
# ==============================================================================
ALGORITHM = 'UA-HO'
UAHO_HOM_MIN = 1.0          # Minimum handover margin (dB)
UAHO_HOM_MAX = 7.0          # Maximum handover margin (dB) — realistic 3GPP UDN range
UAHO_HOM_BASE = 3.0         # Baseline nominal margin (dB)

UAHO_GAMMA = 0.15           # gamma: Density sensitivity
UAHO_TAU_RSRP = 6.0         # tau_RSRP: Power selectivity (co-channel interference density)
UAHO_LAMBDA_V = 0.25        # lambda_v: Velocity sensitivity
UAHO_BETA = 6.0             # beta: Directional sigmoid steepness
UAHO_ALPHA_EMA = 0.3        # alpha_EMA: EMA smoothing coeff. (SINR slope)
UAHO_ALPHA_KIN = 0.50       # alpha_kin: EMA smoothing coeff. (kinematic S(t))
UAHO_TAU_F = 0.2            # tau_f: Forecast horizon (s)
UAHO_MU = 0.02              # mu: History sensitivity (calibrated for correlated channel)
UAHO_DELTA_PEN = 2.0        # Delta_pen: Uncertainty penalty offset
UAHO_KAPPA = 1.0            # kappa: Calibration weight
UAHO_DELTA = 3.0            # delta: Calibration threshold (dB)
UAHO_ETA = 1.0              # eta: Hedge learning rate
UAHO_W = 10                 # W: History window length
