"""3GPP TR 36.777 / TR 36.873 / TR 36.839 scenario and simulation configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


ScenarioName = Literal["UMa-AV", "RMa-AV"]
RsrpErrorMode = Literal["ar1", "iid", "block_200ms", "none"]
SfMode = Literal["independent_25m", "gauss_markov"]


@dataclass(frozen=True)
class ScenarioConfig:
    """Radio and deployment parameters from TR 36.777 Table A.1-1 and Annex B."""

    name: ScenarioName
    isd_m: float
    h_bs_m: float
    fc_ghz: float
    downtilt_deg: float
    h_roof_m: float
    bw_hz: float = 10e6
    p_tx_dbm: float = 46.0
    n_re: int = 600
    ue_gain_dbi: float = 0.0
    ue_nf_db: float = 9.0
    n_v: int = 8
    d_v_lambda: float = 0.8
    sector_azimuths_deg: Tuple[float, float, float] = (30.0, 150.0, 270.0)
    min_d3d_m: float = 10.0
    k_los_db: float = 20.0
    k_nlos_db: float = 10.0

    @property
    def noise_dbm(self) -> float:
        """Thermal noise + NF in dBm: -174 + 10*log10(BW) + NF."""
        import math

        return -174.0 + 10.0 * math.log10(self.bw_hz) + self.ue_nf_db

    @property
    def re_offset_db(self) -> float:
        """10*log10(N_RE), ~27.78 dB for 600 REs (10 MHz)."""
        import math

        return 10.0 * math.log10(self.n_re)


UMA_AV = ScenarioConfig(
    name="UMa-AV",
    isd_m=500.0,
    h_bs_m=25.0,
    fc_ghz=2.0,
    downtilt_deg=10.0,
    h_roof_m=20.0,
)

RMA_AV = ScenarioConfig(
    name="RMa-AV",
    isd_m=1732.0,
    h_bs_m=35.0,
    fc_ghz=0.7,
    downtilt_deg=6.0,
    h_roof_m=0.0,
)

SCENARIOS: dict[ScenarioName, ScenarioConfig] = {
    "UMa-AV": UMA_AV,
    "RMa-AV": RMA_AV,
}

# Standard experiment matrix (Section 3 & 11)
DEFAULT_ALTITUDES_M: Tuple[float, ...] = (50.0, 100.0, 150.0, 300.0)
DEFAULT_SPEEDS_KMH: Tuple[float, ...] = (30.0, 60.0, 160.0)

# Duration T = 5 * ISD / v rounded per spec Section 11
DEFAULT_DURATIONS_S: dict[ScenarioName, dict[float, float]] = {
    "UMa-AV": {30.0: 300.0, 60.0: 150.0, 160.0: 60.0},
    "RMa-AV": {30.0: 1039.0, 60.0: 520.0, 160.0: 195.0},
}


def get_default_duration_s(scenario: ScenarioName, speed_kmh: float) -> float:
    """Return spec duration T = 5 * ISD / v (or rounded lookup)."""
    if speed_kmh in DEFAULT_DURATIONS_S[scenario]:
        return DEFAULT_DURATIONS_S[scenario][speed_kmh]
    isd = SCENARIOS[scenario].isd_m
    v_mps = speed_kmh / 3.6
    return round(5.0 * isd / v_mps)


@dataclass(frozen=True)
class ProtocolConfig:
    """RLM, Event A3, HOF (TR 36.839), and recovery parameters (Section 8)."""

    dt_ms: int = 10
    preroll_ticks: int = 20
    l1_rsrp_window_ticks: int = 20  # 200 ms
    rlm_qout_window_ticks: int = 20  # 200 ms
    rlm_qin_window_ticks: int = 10  # 100 ms
    q_out_db: float = -8.0
    q_in_db: float = -6.0
    t310_ms: int = 1000
    t_prep_ms: int = 50
    t_exec_ms: int = 40
    mts_ms: int = 1000
    t_rec_ms: int = 0  # Sensitivity: {0, 500, 2000}
    warmup_s: float = 2.0  # Discard first 2 s (sensitivity: 5 s)


@dataclass(frozen=True)
class SensitivityConfig:
    """Configurable design choices for Section 13 sensitivity analysis."""

    rsrp_error_mode: RsrpErrorMode = "ar1"
    rsrp_error_rho: float = 0.95
    rsrp_error_sigma_db: float = 1.22
    sf_mode: SfMode = "independent_25m"
    sf_redraw_dist_m: float = 25.0
    sf_d_cor_m: float = 50.0  # Used only when sf_mode == "gauss_markov"
    inter_site_sf_corr: float = 0.0  # Baseline 0.0; sensitivity 0.5
    share_los_sf_per_site: bool = True  # Baseline True; sensitivity False
    use_diffuse_null_filling: bool = True  # Baseline True; sensitivity False
    k_los_db_override: float | None = None
    k_nlos_db_override: float | None = None
    h_roof_override_m: float | None = None
    snr_offset_db: float = 0.0  # Polarization sensitivity: ±3 dB
    smooth_antenna_no_nulls: bool = False  # Causal test 1a: replace AF nulls with mean sidelobe power
    l3_alpha: float = 1.0  # Causal test 1b: TS 36.331 L3 IIR filter coeff (1.0=fc0, 0.5=fc4, 0.25=fc8)
    interference_load: float = 1.0  # Clean causal test: PRB load factor in {1.0, 0.5, 0.25}


@dataclass(frozen=True)
class TrajectoryConfig:
    """UE mobility parameters (constant-velocity or variable-speed / turning / climb-descent)."""

    altitude_m: float = 100.0
    speed_kmh: float = 60.0
    duration_s: float = 150.0
    v_z_mps: float = 0.0  # Non-zero enables altitude-changing flight
    alt_min_m: float = 50.0
    alt_max_m: float = 300.0
    variable_speed: bool = False  # Smooth acceleration/deceleration between speed_min & speed_max
    speed_min_kmh: float = 30.0
    speed_max_kmh: float = 160.0
    max_accel_mps2: float = 3.0
    turn_rate_std_deg_s: float = 0.0  # Smooth random heading turns (deg/s)

    @property
    def speed_mps(self) -> float:
        return self.speed_kmh / 3.6


@dataclass(frozen=True)
class SimConfig:
    """Top-level simulation configuration."""

    scenario: ScenarioConfig = field(default_factory=lambda: UMA_AV)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
