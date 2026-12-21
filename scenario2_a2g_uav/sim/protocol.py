"""10 ms discrete-time RLM, Event A3, TR 36.839 HOF (Euler & Benzaghta), PP, and recovery (Section 8 & 14)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Tuple
import numpy as np

from configs.scenarios import ProtocolConfig
from sim.trace import UETrace


STATE_1 = 1  # Normal (A3 not satisfied)
STATE_2 = 2  # A3 TTT running or HO preparation (waiting for HO command)
STATE_3 = 3  # HO execution (40 ms until HO complete)


@dataclass(frozen=True)
class TickObservation:
    """Algorithm-visible RRM measurements and protocol state at tick k (Section 10)."""

    tick: int
    t_s: float
    rsrp_meas_dbm: np.ndarray  # (57,)
    sinr_qout_s: float
    sinr_qin_s: float
    d3d_s: float  # True 3D distance to serving site (controller quantizes to TA)
    altitude_m: float
    v_h_mps: float
    v_z_mps: float
    serving: int
    state: int
    t310_running: bool


class HandoverController(Protocol):
    """Interface between simulator protocol engine and any handover policy."""

    def reset(self, init_serving: int) -> None: ...

    def step(self, obs: TickObservation) -> Tuple[float, int]:
        """Return (HOM [dB], TTT [ms]) at the current 10 ms tick."""
        ...

    def on_serving_change(self, tick: int, old_serving: int, new_serving: int, reason: str) -> None: ...

    def on_ho_complete(
        self,
        tick: int,
        old_serving: int,
        new_serving: int,
        d3d_at_trigger: float,
        is_ping_pong: bool,
    ) -> None: ...


@dataclass
class UERunResult:
    """Per-UE mobility counters collected after the warmup window."""

    seed: int
    eval_duration_s: float
    ho_ok: int = 0
    hof_euler: int = 0
    hof_s2_rlf: int = 0
    hof_s2_t310_cmd: int = 0
    hof_s3_pdcch: int = 0
    hof_benzaghta: int = 0
    rlf: int = 0
    rlf_with_candidate: int = 0
    rlf_no_candidate: int = 0
    pp: int = 0
    outage_ticks: int = 0
    outage_cand_ticks: int = 0
    outage_nocand_ticks: int = 0
    # Null-hypothesis diagnostics at A3 trigger (when TTT expires and UE sends MR)
    a3_triggers: int = 0
    a3_trig_sinr_sum_db: float = 0.0
    a3_trig_sinr_below_qout: int = 0
    a3_trig_t310_already_running: int = 0
    eval_ticks: int = 0
    sinr_sum_db: float = 0.0
    sinr_samples_db: list[float] = field(default_factory=list)
    # Optional controller diagnostics (e.g. informative snapshot ratio)
    extra: dict[str, float] = field(default_factory=dict)


def run_ue_protocol(
    trace: UETrace,
    controller: HandoverController,
    proto_cfg: ProtocolConfig,
    enable_state2_latch: bool = True,
    record_sinr_samples: bool = False,
) -> UERunResult:
    """Run the exact 10 ms RLM / Event A3 / HOF / PP state machine on a precomputed UETrace."""
    dt_ms = proto_cfg.dt_ms
    dt_s = dt_ms / 1000.0
    n_ticks = trace.n_ticks
    n_cells = trace.rsrp_meas_dbm.shape[1]

    warmup_ticks = int(round(proto_cfg.warmup_s / dt_s))
    t310_limit = max(1, int(round(proto_cfg.t310_ms / dt_ms)))
    prep_limit = max(1, int(round(proto_cfg.t_prep_ms / dt_ms)))
    exec_limit = max(1, int(round(proto_cfg.t_exec_ms / dt_ms)))
    mts_ticks = max(1, int(round(proto_cfg.mts_ms / dt_ms)))
    rec_ticks = max(0, int(round(proto_cfg.t_rec_ms / dt_ms)))

    q_out = proto_cfg.q_out_db
    q_in = proto_cfg.q_in_db

    serving = trace.init_serving
    controller.reset(serving)

    state = STATE_1
    t310_running = False
    t310_elapsed = 0

    a3_timers = np.zeros(n_cells, dtype=np.int32)
    in_prep = False
    prep_elapsed = 0
    exec_elapsed = 0
    target_cell = -1
    d3d_at_trigger = 0.0

    rec_remaining = 0

    last_ho_tick: int | None = None
    last_ho_source: int | None = None

    hom_latch = 2.0
    ttt_latch = 160

    res = UERunResult(
        seed=trace.seed,
        eval_duration_s=max(0.0, (n_ticks - warmup_ticks) * dt_s),
    )

    def do_recover(tick_now: int, reason: str) -> None:
        nonlocal serving, state, t310_running, t310_elapsed
        nonlocal in_prep, prep_elapsed, exec_elapsed, target_cell
        nonlocal last_ho_tick, last_ho_source, rec_remaining

        a3_timers.fill(0)
        t310_running = False
        t310_elapsed = 0
        in_prep = False
        prep_elapsed = 0
        exec_elapsed = 0
        target_cell = -1
        state = STATE_1
        last_ho_tick = None
        last_ho_source = None

        if rec_ticks > 0:
            rec_remaining = rec_ticks
        else:
            old_s = serving
            serving = int(np.argmax(trace.rsrp_meas_dbm[tick_now]))
            if serving != old_s:
                controller.on_serving_change(tick_now, old_s, serving, reason)

    for k in range(n_ticks):
        in_eval = k >= warmup_ticks
        rsrp_k = trace.rsrp_meas_dbm[k]
        sinr_qout_k = trace.sinr_qout_db[k]
        sinr_qin_k = trace.sinr_qin_db[k]

        # Handle non-zero recovery delay if configured (sensitivity T_rec > 0)
        if rec_remaining > 0:
            if in_eval:
                res.eval_ticks += 1
                res.outage_ticks += 1
                res.sinr_sum_db += float(sinr_qout_k[serving])
                if record_sinr_samples:
                    res.sinr_samples_db.append(float(sinr_qout_k[serving]))
            rec_remaining -= 1
            if rec_remaining == 0:
                old_s = serving
                serving = int(np.argmax(rsrp_k))
                if serving != old_s:
                    controller.on_serving_change(k, old_s, serving, "recover")
            continue

        sinr_qout_s = float(sinr_qout_k[serving])
        sinr_qin_s = float(sinr_qin_k[serving])

        if in_eval:
            res.eval_ticks += 1
            res.sinr_sum_db += sinr_qout_s
            if sinr_qout_s < q_out:
                res.outage_ticks += 1
                if float(np.max(sinr_qout_k)) >= q_out:
                    res.outage_cand_ticks += 1
                else:
                    res.outage_nocand_ticks += 1
            if record_sinr_samples:
                res.sinr_samples_db.append(sinr_qout_s)

        # Query controller for (HOM, TTT)
        obs = TickObservation(
            tick=k,
            t_s=k * dt_s,
            rsrp_meas_dbm=rsrp_k,
            sinr_qout_s=sinr_qout_s,
            sinr_qin_s=sinr_qin_s,
            d3d_s=float(trace.d3d_cell_m[k, serving]),
            altitude_m=float(trace.altitude_m[k]),
            v_h_mps=trace.v_h_mps,
            v_z_mps=trace.v_z_mps,
            serving=serving,
            state=state,
            t310_running=t310_running,
        )
        hom_cmd, ttt_cmd = controller.step(obs)

        # State 2 latch: HOM and TTT may only decrease while A3/prep is active
        if enable_state2_latch and state == STATE_2:
            hom_eff = min(hom_cmd, hom_latch)
            ttt_eff = min(ttt_cmd, ttt_latch)
            hom_latch = hom_eff
            ttt_latch = ttt_eff
        else:
            hom_eff = hom_cmd
            ttt_eff = ttt_cmd
            hom_latch = hom_cmd
            ttt_latch = ttt_cmd

        # 1. RLM update (active in State 1 and State 2)
        if state != STATE_3:
            if not t310_running:
                if sinr_qout_s < q_out:
                    t310_running = True
                    t310_elapsed = 1
            else:
                if sinr_qin_s > q_in:
                    t310_running = False
                    t310_elapsed = 0
                else:
                    t310_elapsed += 1

            if t310_running and t310_elapsed >= t310_limit:
                if in_eval:
                    if state == STATE_2:
                        res.hof_euler += 1
                        res.hof_s2_rlf += 1
                    else:
                        res.rlf += 1
                        # Check if any neighbor candidate has SINR_Qout >= Q_out
                        cand_sinr = sinr_qout_k.copy()
                        cand_sinr[serving] = -1e9
                        if float(np.max(cand_sinr)) >= q_out:
                            res.rlf_with_candidate += 1
                        else:
                            res.rlf_no_candidate += 1
                do_recover(k, "hof" if state == STATE_2 else "rlf")
                continue

        # 2. Handover State Machine (State 1 / State 2 / State 3)
        if state == STATE_3:
            exec_elapsed += 1
            sinr_qout_target = float(sinr_qout_k[target_cell])
            if sinr_qout_target < q_out:
                if in_eval:
                    res.hof_euler += 1
                    res.hof_s3_pdcch += 1
                    # Parallel Benzaghta check at scheduled HO complete tick
                    k_comp = min(k + (exec_limit - exec_elapsed), n_ticks - 1)
                    if float(trace.sinr_qout_db[k_comp, target_cell]) < q_out:
                        res.hof_benzaghta += 1
                do_recover(k, "hof_exec")
                continue

            if exec_elapsed >= exec_limit:
                # HO complete!
                if in_eval and sinr_qout_target < q_out:
                    res.hof_benzaghta += 1
                is_pp = (
                    last_ho_tick is not None
                    and (k - last_ho_tick) < mts_ticks
                    and target_cell == last_ho_source
                )
                if in_eval:
                    res.ho_ok += 1
                    if is_pp:
                        res.pp += 1

                old_s = serving
                serving = target_cell
                last_ho_source = old_s
                last_ho_tick = k

                a3_timers.fill(0)
                t310_running = False
                t310_elapsed = 0
                in_prep = False
                prep_elapsed = 0
                exec_elapsed = 0
                target_cell = -1
                state = STATE_1

                controller.on_serving_change(k, old_s, serving, "ho_complete")
                controller.on_ho_complete(k, old_s, serving, d3d_at_trigger, is_pp)

        elif in_prep:
            prep_elapsed += 1
            if prep_elapsed >= prep_limit:
                # HO command arrives
                if t310_running:
                    if in_eval:
                        res.hof_euler += 1
                        res.hof_s2_t310_cmd += 1
                        k_comp = min(k + exec_limit, n_ticks - 1)
                        if float(trace.sinr_qout_db[k_comp, target_cell]) < q_out:
                            res.hof_benzaghta += 1
                    do_recover(k, "hof_cmd")
                else:
                    in_prep = False
                    prep_elapsed = 0
                    exec_elapsed = 0
                    state = STATE_3
        else:
            # Evaluate Event A3 for every neighbor cell
            rsrp_s = float(rsrp_k[serving])
            cond = rsrp_k > (rsrp_s + hom_eff)
            cond[serving] = False

            a3_timers = np.where(cond, a3_timers + dt_ms, 0)

            triggered = a3_timers >= ttt_eff
            if np.any(triggered):
                # Pick triggered neighbor with highest RSRP_meas
                trig_indices = np.flatnonzero(triggered)
                best_n = int(trig_indices[int(np.argmax(rsrp_k[trig_indices]))])
                target_cell = best_n
                d3d_at_trigger = float(trace.d3d_cell_m[k, serving])
                if in_eval:
                    res.a3_triggers += 1
                    res.a3_trig_sinr_sum_db += sinr_qout_s
                    if sinr_qout_s < q_out:
                        res.a3_trig_sinr_below_qout += 1
                    if t310_running:
                        res.a3_trig_t310_already_running += 1
                in_prep = True
                prep_elapsed = 0
                state = STATE_2
            else:
                state = STATE_2 if np.any(a3_timers > 0) else STATE_1

    # Collect optional controller diagnostics if available
    if hasattr(controller, "get_diagnostics"):
        res.extra = controller.get_diagnostics()

    return res
