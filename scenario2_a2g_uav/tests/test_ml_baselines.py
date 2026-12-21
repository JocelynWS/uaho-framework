"""Unit tests for spread static baselines and offline ML (RF / GBT) controllers."""

from algo.baselines import build_spread_static_baselines
from algo.ml_baselines import OfflineMLController, collect_hindsight_dataset, fit_ml_model
from configs.algorithm import UAHOConfig
from configs.scenarios import UMA_AV, ProtocolConfig, SensitivityConfig, SimConfig, TrajectoryConfig
from sim.protocol import run_ue_protocol
from sim.trace import generate_ue_trace


def test_spread_static_baselines() -> None:
    policies = build_spread_static_baselines()
    assert set(policies.keys()) == {
        "A3_2dB_160ms",
        "A3_3dB_160ms",
        "A3_5dB_160ms",
        "A3_8dB_160ms",
        "Set1_3dB_480ms",
        "Set5_-1dB_40ms",
    }
    assert policies["A3_5dB_160ms"].hom_db == 5.0
    assert policies["A3_8dB_160ms"].hom_db == 8.0


def test_rf_and_gbt_end_to_end() -> None:
    sim_cfg = SimConfig(
        scenario=UMA_AV,
        protocol=ProtocolConfig(),
        sensitivity=SensitivityConfig(),
        trajectory=TrajectoryConfig(altitude_m=150.0, speed_kmh=60.0, duration_s=20.0),
    )
    train_traces = [generate_ue_trace(sim_cfg, seed=10 + i) for i in range(2)]
    x_tr, y_tr = collect_hindsight_dataset(train_traces, UAHOConfig(), sim_cfg.protocol)
    assert x_tr.shape[0] == y_tr.shape[0] and x_tr.shape[0] > 5

    test_trace = generate_ue_trace(sim_cfg, seed=99)
    for m_type in ("rf", "gbt"):
        model = fit_ml_model(x_tr, y_tr, model_type=m_type, seed=0)  # type: ignore[arg-type]
        ctrl = OfflineMLController(model, UAHOConfig(), dt_sim_ms=10, name=m_type.upper())
        res = run_ue_protocol(test_trace, ctrl, sim_cfg.protocol)
        assert res.eval_ticks > 0


def test_hd_bo_and_ppo_end_to_end() -> None:
    from algo.bo_ppo_baselines import LinearSoftmaxPPO, PPOController, fit_hd_bo_policy

    sim_cfg = SimConfig(
        scenario=UMA_AV,
        protocol=ProtocolConfig(),
        sensitivity=SensitivityConfig(),
        trajectory=TrajectoryConfig(altitude_m=150.0, speed_kmh=60.0, duration_s=15.0),
    )
    train_traces = [generate_ue_trace(sim_cfg, seed=30 + i) for i in range(2)]
    test_trace = generate_ue_trace(sim_cfg, seed=99)

    bo_pol, bo_info = fit_hd_bo_policy(train_traces, sim_cfg.protocol, n_init=3, n_iter=3, seed=0)
    res_bo = run_ue_protocol(test_trace, bo_pol, sim_cfg.protocol)
    assert res_bo.eval_ticks > 0 and bo_info["n_evals"] >= 3

    ppo = LinearSoftmaxPPO(n_features=11, n_actions=11, hidden=16, seed=0)
    ppo.train_on_traces(train_traces, UAHOConfig(), sim_cfg.protocol, n_epochs=2, seed=0)
    res_ppo = run_ue_protocol(test_trace, PPOController(ppo, UAHOConfig(), dt_sim_ms=10), sim_cfg.protocol)
    assert res_ppo.eval_ticks > 0
