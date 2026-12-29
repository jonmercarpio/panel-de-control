import pytest

from auto_tdp import AutoTdpController, TdpFpsHistory


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def controller(initial=15, minimum=5, maximum=35, target=40, **timing):
    clock = timing.pop("clock", Clock())
    control = AutoTdpController(
        initial_w=initial,
        min_w=minimum,
        max_w=maximum,
        target_fps=target,
        clock=clock,
        warmup_s=timing.get("warmup_s", 0),
        stable_s=timing.get("stable_s", 8),
        qualification_s=timing.get("qualification_s", 0),
        low_load_qualification_s=timing.get("low_load_qualification_s", 60),
        min_adjust_interval_s=timing.get("min_adjust_interval_s", 1.0),
        probe_confirm_samples=timing.get("probe_confirm_samples", 3),
        **{
            key: value
            for key, value in timing.items()
            if key
            not in {
                "warmup_s",
                "stable_s",
                "qualification_s",
                "low_load_qualification_s",
                "min_adjust_interval_s",
                "probe_confirm_samples",
            }
        },
    )
    control.test_clock = clock
    return control


def step(control, fps=40.0, reason="ok", gpu=70.0, after=0):
    control.test_clock.advance(after)
    return control.step(
        fps=fps,
        signal_reason=reason,
        gpu_busy=gpu,
    )


def test_warmup_holds_user_initial_tdp_for_elapsed_time():
    control = controller(initial=18, target=40, warmup_s=10)

    first = step(control, fps=60)
    second = step(control, fps=60, after=9)
    ready = step(control, fps=60, after=1)

    assert (first.setpoint, first.state, first.changed) == (18, "warming", False)
    assert (second.setpoint, second.state, second.changed) == (18, "warming", False)
    assert ready.state != "warming"
    assert ready.setpoint <= 18


def test_proportional_descent_is_limited_to_one_watt_per_second():
    clock = Clock()
    control = AutoTdpController(
        initial_w=24,
        min_w=5,
        max_w=75,
        target_fps=60,
        clock=clock,
        warmup_s=0,
        qualification_s=0,
    )

    clock.advance(1)
    first = control.step(fps=119, signal_reason="ok", gpu_busy=95)
    clock.advance(1)
    second = control.step(fps=119, signal_reason="ok", gpu_busy=95)

    assert (first.setpoint, first.state, first.reason) == (
        23,
        "optimizing",
        "probe_down",
    )
    assert (second.setpoint, second.reason) == (22, "probe_down")


def test_descent_stays_at_one_watt_even_when_fps_is_far_above_target():
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    first = step(control, fps=240, gpu=95, after=1)

    assert (first.setpoint, first.changed, first.reason) == (
        23,
        True,
        "probe_down",
    )


def test_upward_adjustment_is_proportional_and_capped_at_four_watts():
    control = controller(initial=5, minimum=5, maximum=75, target=60)

    hitch = step(control, fps=10, gpu=95)
    raised = step(control, fps=10, gpu=95, after=1)

    assert (hitch.setpoint, hitch.state, hitch.reason) == (
        5,
        "holding",
        "fps_dip",
    )
    assert (raised.setpoint, raised.state, raised.reason) == (
        9,
        "recovering",
        "fps_below_target",
    )


def test_upward_adjustments_respect_the_one_second_interval():
    control = controller(initial=20, minimum=5, maximum=75, target=60)

    step(control, fps=30, gpu=95)
    first = step(control, fps=30, gpu=95, after=1)
    blocked = step(control, fps=30, gpu=95, after=0.5)
    second = step(control, fps=30, gpu=95, after=0.5)

    assert first.setpoint == 24
    assert (blocked.setpoint, blocked.changed) == (24, False)
    assert (second.setpoint, second.reason) == (28, "fps_below_target")


def test_marginal_fps_deficit_needs_a_second_sample_before_raising():
    control = controller(initial=15, maximum=30, target=40)

    hitch = step(control, fps=36.5, gpu=70)
    recovered = step(control, fps=36.5, gpu=70, after=2)

    assert (hitch.setpoint, hitch.state, hitch.changed) == (
        15,
        "holding",
        False,
    )
    assert hitch.reason == "fps_dip"
    assert (recovered.setpoint, recovered.state, recovered.changed) == (
        16,
        "recovering",
        True,
    )
    assert recovered.reason == "fps_below_target"


def test_isolated_frame_hitch_never_raises_tdp():
    control = controller(initial=20, maximum=35, target=40)

    hitch = step(control, fps=35.0, gpu=70)
    recovered = step(control, fps=40.0, gpu=70, after=2)

    assert (hitch.setpoint, hitch.reason) == (20, "fps_dip")
    assert (recovered.setpoint, recovered.state) == (20, "holding")


def test_retarget_up_raises_immediately_from_the_live_fps():
    control = controller(
        initial=5,
        minimum=5,
        maximum=75,
        target=70,
    )
    step(control, fps=72.0)

    decision = control.retarget(100)

    assert decision.target_fps == 100
    assert decision.setpoint == 7
    assert decision.state == "recovering"
    assert decision.changed is True
    assert decision.reason == "fps_below_target"


def test_retarget_uses_smoothed_fps_for_a_transient_dip():
    control = controller(
        initial=11,
        minimum=5,
        maximum=75,
        target=60,
        warmup_s=100,
    )
    step(control, fps=70.0)
    step(control, fps=70.0, after=1)
    step(control, fps=64.0, after=1)

    decision = control.retarget(78)

    # The median FPS is 70, not the raw 64 dip, so the step is 2 W.
    assert (decision.setpoint, decision.changed) == (13, True)


def test_retarget_deferred_through_ui_applies_on_first_fresh_sample():
    control = controller(
        initial=11,
        minimum=5,
        maximum=75,
        target=60,
    )
    step(control, fps=60.0)
    deferred = control.retarget(100, immediate=False)
    control.hold("ui_active")
    resumed = step(control, fps=70.0, after=1)

    assert (deferred.setpoint, deferred.changed, deferred.reason) == (
        11,
        False,
        "retarget",
    )
    assert control._deferred_retarget is False
    assert (resumed.setpoint, resumed.state, resumed.reason) == (
        15,
        "recovering",
        "fps_below_target",
    )


def test_retarget_down_preserves_setpoint_and_clears_probe_floor():
    control = controller(initial=24, minimum=5, maximum=75, target=60)
    down = step(control, fps=119, gpu=95, after=1)
    assert down.setpoint == 23
    control.confirm_apply()
    rollback = step(control, fps=58, gpu=95, after=1)
    assert rollback.setpoint == 24
    assert control._probe_floor_w == 24

    decision = control.retarget(50)

    assert decision.setpoint == 24
    assert decision.reason == "retarget"
    assert control._probe_floor_w is None
    lowered = step(control, fps=60, gpu=95, after=2)
    assert (lowered.setpoint, lowered.reason) == (23, "probe_down")


def test_initial_session_floor_is_relative_to_the_learned_start():
    control = controller(initial=17, minimum=5, maximum=75, target=60)
    assert control._probe_floor_w == 12

    results = [step(control, fps=90, gpu=95, after=1) for _ in range(6)]
    assert control.setpoint == 12
    assert control._probe_floor_w == 12
    assert results[-1].reason == "probe_floor"

    decayed = step(control, fps=90, gpu=95, after=10)
    assert control._probe_floor_w == 11
    assert decayed.setpoint == 11


def test_target_is_a_minimum_with_a_hold_band_above_it():
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    held = step(control, fps=64, gpu=95, after=1)
    assert (held.setpoint, held.changed) == (24, False)

    lowered = step(control, fps=70, gpu=95, after=1)
    assert (lowered.setpoint, lowered.reason) == (23, "probe_down")


def test_urgent_deficit_restores_the_last_stable_setpoint_immediately():
    control = controller(
        initial=24,
        minimum=5,
        maximum=75,
        target=60,
        stable_s=1,
    )
    step(control, fps=64, gpu=95)
    stable = step(control, fps=64, gpu=95, after=1)
    assert stable.reason == "probe_stable"

    for _ in range(4):
        step(control, fps=100, gpu=95, after=1)
    assert control.setpoint == 20

    restored = step(control, fps=50, gpu=95, after=1)
    assert (restored.setpoint, restored.state, restored.reason) == (
        24,
        "recovering",
        "fps_below_target",
    )


def test_tdp_fps_history_estimates_fps_for_each_wattage():
    history = TdpFpsHistory()
    history.record(15, 60.0)
    history.record(15, 62.0)
    history.record(25, 80.0)

    assert history.estimate_fps(15) == 61.0
    assert history.estimate_fps(25) == 80.0
    assert history.estimate_fps(20) == 70.5
    assert history.watts_for_target(75, 5, 75) == 25

    history = TdpFpsHistory()
    history.record(15, 118.0)
    history.record(27, 72.0)
    assert (
        history.watts_for_target(
            70,
            5,
            75,
            reference_ratio=15 / 41,
        )
        == 27
    )


def test_urgent_recovery_prefers_stable_target_band_history():
    control = controller(
        initial=6,
        minimum=5,
        maximum=75,
        target=60,
    )
    control._gameplay_qualified = True
    control._gameplay_gpu_baseline = 95.0
    control._tdp_fps_history.record(13, 97.0)
    control._tdp_fps_history.record_stable(23, 60.5)

    recovered = step(control, fps=42, gpu=98, after=1)

    assert recovered.setpoint == 23
    assert (recovered.state, recovered.reason) == (
        "recovering",
        "fps_below_target",
    )


def test_urgent_recovery_uses_historical_wattage_for_target():
    control = controller(
        initial=15,
        minimum=5,
        maximum=75,
        target=70,
    )
    control._gameplay_qualified = True
    control._gameplay_gpu_baseline = 95.0
    control._tdp_fps_history.record(27, 72.0)

    recovered = step(control, fps=41, gpu=95, after=1)

    # Live ratio predicts ~25 W, history knows 27 W previously held 70+ FPS.
    assert recovered.setpoint == 27
    assert (recovered.state, recovered.reason) == (
        "recovering",
        "fps_below_target",
    )


def test_urgent_recovery_scales_from_live_power_after_a_long_light_scene():
    control = controller(
        initial=15,
        minimum=5,
        maximum=75,
        target=70,
        stable_s=1,
    )
    step(control, fps=75, gpu=95)
    stable = step(control, fps=75, gpu=95, after=1)
    assert stable.reason == "probe_stable"

    recovered = step(control, fps=41, gpu=95, after=1)

    # deficit 29 FPS on 15 W / 41 FPS => ~10 W jump, not just the 1 W floor.
    assert recovered.setpoint == 25
    assert (recovered.state, recovered.reason) == (
        "recovering",
        "fps_below_target",
    )


def test_low_fps_recovery_marks_the_failed_setpoint_as_a_floor():
    control = controller(initial=23, minimum=5, maximum=75, target=60)

    hitch = step(control, fps=57, gpu=95)
    raised = step(control, fps=57, gpu=95, after=1)
    stayed = step(control, fps=64, gpu=95, after=1)

    assert (hitch.setpoint, hitch.reason) == (23, "fps_dip")
    assert (raised.setpoint, raised.reason) == (24, "fps_below_target")
    assert control._probe_floor_w == 24
    assert (stayed.setpoint, stayed.reason) == (24, "probe_floor")

    headroom = step(control, fps=75, gpu=95, after=1)
    assert control._probe_floor_w == 24
    assert headroom.setpoint == 24

    decayed = step(control, fps=75, gpu=95, after=10)
    assert control._probe_floor_w == 23
    assert (decayed.setpoint, decayed.reason) == (23, "probe_down")


def test_failed_down_step_rolls_back_one_watt_and_locks_the_floor():
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    lowered = step(control, fps=119, gpu=95, after=1)
    assert lowered.setpoint == 23
    control.confirm_apply()

    rollback = step(control, fps=58, gpu=95, after=1)
    assert (rollback.setpoint, rollback.state, rollback.reason) == (
        24,
        "recovering",
        "probe_regressed",
    )
    control.confirm_apply()
    assert control._probe_floor_w == 24

    for _ in range(6):
        held = step(control, fps=64, gpu=95, after=2)
        assert held.setpoint == 24
    assert held.reason == "probe_floor"
    assert control._probe_floor_w == 24


def test_probe_floor_still_allows_upward_recovery():
    control = controller(initial=24, minimum=5, maximum=75, target=60)
    step(control, fps=119, gpu=95, after=1)
    control.confirm_apply()
    step(control, fps=58, gpu=95, after=1)
    control.confirm_apply()

    lowered = step(control, fps=30, gpu=95, after=1)
    raised = step(control, fps=30, gpu=95, after=2)

    assert (lowered.state, lowered.reason) == (
        "recovering",
        "fps_below_target",
    )
    assert lowered.setpoint > 24
    assert raised.setpoint >= lowered.setpoint
    assert raised.reason == "fps_below_target"


def test_signal_loss_during_unconfirmed_probe_restores_stable_tdp():
    control = controller(initial=24, minimum=5, maximum=75, target=60)
    probe = step(control, fps=119, gpu=95, after=1)
    assert probe.setpoint == 23
    control.confirm_apply()

    paused = step(control, fps=None, reason="fps_stale", gpu=95, after=1)

    assert (paused.setpoint, paused.state, paused.changed) == (
        24,
        "paused",
        True,
    )
    assert paused.reason == "fps_stale"
    assert control._probe_floor_w == 24
    # A stale sample during a probe should not discard gameplay qualification.
    assert control._gameplay_qualified is True


def test_rejected_apply_restores_previous_setpoint_and_pauses():
    control = controller(initial=24, minimum=5, maximum=75, target=60)
    probe = step(control, fps=119, gpu=95, after=1)
    assert probe.setpoint == 23

    rejected = control.reject_apply("apply_unconfirmed")

    assert (rejected.setpoint, rejected.state, rejected.changed) == (
        24,
        "paused",
        True,
    )
    assert rejected.reason == "apply_unconfirmed"


@pytest.mark.parametrize(
    "reason",
    ["fps_unavailable", "fps_stale", "focus_mismatch", "no_game_focus"],
)
def test_unreliable_fps_pauses_without_changing_tdp(reason):
    control = controller(initial=17, target=40)

    result = step(control, fps=None, reason=reason)

    assert (result.setpoint, result.state, result.changed) == (
        17,
        "paused",
        False,
    )
    assert result.reason == reason


def test_stale_signal_never_raises_tdp_on_its_own():
    control = controller(initial=19, maximum=30, target=60)

    low = step(control, fps=50, gpu=95)
    stale = step(control, fps=None, reason="fps_stale", gpu=95, after=1)
    fresh = step(control, fps=52, gpu=95, after=1)

    assert (low.setpoint, low.reason) == (19, "fps_dip")
    assert (stale.setpoint, stale.state, stale.reason) == (
        19,
        "paused",
        "fps_stale",
    )
    assert fresh.setpoint > 19
    assert fresh.state == "recovering"
    assert fresh.reason == "fps_below_target"


def test_short_stale_gap_keeps_controller_progress():
    control = controller(
        initial=24,
        target=60,
        warmup_s=0,
        stable_s=8,
        qualification_s=0,
    )
    step(control, fps=60, gpu=95)
    stale = step(control, fps=None, reason="fps_stale", gpu=95, after=6)
    lowered = step(control, fps=119, gpu=95, after=2)

    assert (stale.setpoint, stale.state, stale.reason) == (
        24,
        "paused",
        "fps_stale",
    )
    assert (lowered.setpoint, lowered.reason) == (23, "probe_down")


def test_long_stale_gap_restarts_gameplay_qualification():
    control = controller(
        initial=24,
        target=60,
        warmup_s=0,
        qualification_s=8,
    )
    step(control, fps=119, gpu=95)
    step(control, fps=None, reason="fps_stale", gpu=95, after=12)
    resumed = step(control, fps=119, gpu=95, after=1)

    assert resumed.setpoint == 24
    assert resumed.reason == "awaiting_gameplay"


def test_sixty_hz_menu_holds_initial_until_gameplay_is_qualified():
    control = controller(
        initial=20,
        target=60,
        qualification_s=10,
    )

    for _ in range(8):
        result = step(control, fps=60, gpu=8, after=5)

    assert (result.setpoint, result.state, result.changed) == (
        20,
        "holding",
        False,
    )
    assert result.reason == "awaiting_gameplay"


def test_low_demand_game_qualifies_slowly_then_gently_lowers_tdp():
    control = controller(
        initial=15,
        target=60,
        stable_s=30,
        qualification_s=10,
        low_load_qualification_s=60,
    )

    assert step(control, fps=70, gpu=8).reason == "awaiting_gameplay"
    assert step(control, fps=70, gpu=9, after=59).reason == "awaiting_gameplay"
    qualified = step(control, fps=70, gpu=8, after=1)
    results = [step(control, fps=70, gpu=8, after=1) for _ in range(8)]

    assert qualified.reason in {"stable", "probe_down"}
    assert min(result.setpoint for result in results) < 15
    assert any(result.reason == "probe_down" for result in results)


def test_relative_load_collapse_holds_tdp_instead_of_reacting_to_menu():
    control = controller(
        initial=20,
        target=60,
        stable_s=2,
        qualification_s=0,
    )

    assert step(control, fps=60, gpu=75).setpoint == 20
    lowered = step(control, fps=119, gpu=75, after=2)
    assert lowered.setpoint == 19
    control.confirm_apply()

    menu = step(control, fps=60, gpu=8, after=1)

    assert (menu.setpoint, menu.state, menu.changed) == (
        19,
        "paused",
        False,
    )
    assert menu.reason == "load_shift"


def test_low_load_session_restores_starting_tdp_when_demand_returns():
    control = controller(
        initial=15,
        target=60,
        stable_s=30,
        low_load_qualification_s=0,
    )
    step(control, fps=70, gpu=8)
    for _ in range(7):
        lowered = step(control, fps=70, gpu=9, after=1)
    assert lowered.setpoint < 15
    control.confirm_apply()

    gameplay = step(control, fps=30, gpu=60, after=1)

    assert (gameplay.setpoint, gameplay.state, gameplay.changed) == (
        15,
        "recovering",
        True,
    )
    assert gameplay.reason == "load_increase"


def test_recovery_is_clamped_to_device_limits():
    upper = controller(initial=34, maximum=35, target=40)
    lower = controller(initial=5, minimum=5, target=40)

    step(upper, fps=20)
    raised = step(upper, fps=20, after=2)
    assert raised.setpoint == 35
    control_at_max = step(upper, fps=20, after=2)
    assert (control_at_max.setpoint, control_at_max.changed) == (35, False)

    step(lower, fps=100, after=1)
    at_min = step(lower, fps=100, after=2)
    assert (at_min.setpoint, at_min.changed) == (5, False)


def test_failed_probe_floor_is_cleared_by_retarget():
    control = controller(initial=6, minimum=3, maximum=15, target=60)
    step(control, fps=60, gpu=70)
    for _ in range(4):
        lowered = step(control, fps=119, gpu=70, after=2)
    assert lowered.setpoint == 5
    control.confirm_apply()
    rollback = step(control, fps=59, gpu=70, after=1)
    assert rollback.reason == "probe_regressed"
    assert control._probe_floor_w >= 5

    control.retarget(50)
    step(control, fps=60, gpu=70, after=2)
    lowered = step(control, fps=60, gpu=70, after=2)

    assert control._probe_floor_w is None
    assert lowered.setpoint <= 5


def test_plateau_falls_back_instead_of_ramping_to_max():
    control = controller(
        initial=9,
        minimum=5,
        maximum=75,
        target=70,
        warmup_s=0,
        qualification_s=0,
    )

    decisions = []
    for index in range(8):
        decisions.append(
            step(control, fps=60.0, gpu=70, after=0 if index == 0 else 4)
        )

    assert max(decision.setpoint for decision in decisions) < 20
    assert any(decision.reason == "fps_plateau" for decision in decisions)
    assert control.setpoint == 9


def test_plateau_resumes_when_fps_falls_below_the_held_level():
    control = controller(
        initial=9,
        minimum=5,
        maximum=75,
        target=70,
        warmup_s=0,
        qualification_s=0,
    )
    for index in range(8):
        step(control, fps=60.0, gpu=70, after=0 if index == 0 else 4)
    assert control.reason == "fps_plateau"

    resumed = step(control, fps=52.0, gpu=70, after=4)
    raised = step(control, fps=52.0, gpu=70, after=1)

    assert resumed.setpoint == 9
    assert raised.setpoint > 9
    assert raised.reason == "fps_below_target"


def test_stable_controller_emits_one_probe_stable_for_learning():
    control = controller(
        initial=20,
        minimum=20,
        maximum=20,
        target=40,
        stable_s=4,
        qualification_s=0,
    )

    results = [step(control, fps=40, gpu=70, after=1) for _ in range(8)]
    stable_reports = [
        result for result in results if result.reason == "probe_stable"
    ]

    assert len(stable_reports) == 1


def test_adopt_setpoint_clamps_and_resets_control_state():
    control = controller(initial=15, minimum=5, maximum=35, target=40)

    kept = control.adopt_setpoint(3)

    assert kept == 5
    assert control.setpoint == 5
    assert control._auto_w == 5.0
    assert control._starting_w == 5
    assert control._probe_floor_w == 5
    assert control._down_anchor_w is None
