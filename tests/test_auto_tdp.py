from auto_tdp import AutoTdpController


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def controller(initial=15, minimum=5, maximum=75, target=60, **kwargs):
    clock = kwargs.pop("clock", Clock())
    ctl = AutoTdpController(
        initial_w=initial,
        min_w=minimum,
        max_w=maximum,
        target_fps=target,
        clock=clock,
        **kwargs,
    )
    ctl.clock = clock
    return ctl


def step(ctl, fps=60.0, reason="ok", gpu=70.0, after=0):
    ctl.clock.advance(after)
    return ctl.step(fps=fps, signal_reason=reason, gpu_busy=gpu)


def test_menu_gpu_is_ignored():
    control = controller(initial=12, minimum=5, maximum=40, target=60)

    menu = step(control, fps=60, gpu=10)
    game = step(control, fps=24, gpu=95, after=1)

    assert (menu.setpoint, menu.reason) == (12, "awaiting_gameplay")
    assert game.setpoint > 12
    assert game.reason == "fps_below_target"


def test_headroom_lowers_to_save_battery_but_keeps_minimum():
    # Target is a minimum. Clear headroom (119 FPS) lowers to save battery...
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    first = step(control, fps=119, gpu=95, after=1)
    second = step(control, fps=119, gpu=95, after=1)

    assert (first.setpoint, first.reason) == (20, "probe_down")
    assert (second.setpoint, second.reason) == (17, "probe_down")


def test_clear_headroom_steps_down_by_sustained_surplus():
    # At 40 W / 106 FPS one watt costs ~2.65 FPS, so clear headroom lowers 4 W
    # in one sample instead of crawling down 1 W at a time.
    control = controller(initial=40, minimum=5, maximum=75, target=60)

    first = step(control, fps=106, gpu=95, after=1)

    assert (first.setpoint, first.reason) == (36, "probe_down")


def test_near_target_headroom_is_buffered_not_spent():
    # 66 FPS at 22 W is only ~6 FPS above target; a step would eat the hold band
    # and dip below target (the near-target hunt), so it must hold.
    control = controller(initial=22, minimum=5, maximum=75, target=60)

    for _ in range(6):
        control.clock.advance(1)
        control.step(fps=66.4, signal_reason="ok", gpu_busy=95)

    assert control.setpoint == 22


def test_holds_when_just_above_minimum():
    # ...but once near the minimum it holds (no thrashing below target).
    control = controller(initial=20, minimum=5, maximum=75, target=60)

    held = step(control, fps=63, gpu=95, after=1)

    assert held.setpoint == 20
    assert held.reason in ("stable", "probe_stable")


def test_does_not_lower_when_one_watt_would_dip_below_min():
    # Light game at 9 W: FPS ~96, but 1 W moves FPS ~10. Stepping down would drop
    # below the 90 minimum, so it must hold instead of hunting.
    control = controller(initial=9, minimum=5, maximum=20, target=90)

    for _ in range(6):
        control.clock.advance(1)
        control.step(fps=96, signal_reason="ok", gpu_busy=80)

    assert control.setpoint == 9


def test_deficit_raises_proportionally():
    control = controller(initial=20, minimum=5, maximum=75, target=60)

    hitch = step(control, fps=54, gpu=95)
    raised = step(control, fps=54, gpu=95, after=1)

    assert (hitch.setpoint, hitch.reason) == (20, "fps_dip")
    assert (raised.setpoint, raised.reason) == (22, "fps_below_target")


def test_isolated_hitch_does_not_raise():
    control = controller(initial=20, maximum=35, target=40)

    hitch = step(control, fps=35, gpu=70)
    recovered = step(control, fps=40, gpu=70, after=2)

    assert (hitch.setpoint, hitch.reason) == (20, "fps_dip")
    assert recovered.setpoint == 20


def test_closed_area_then_open_area_raises_fast():
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    step(control, fps=64, gpu=95)
    for _ in range(8):
        step(control, fps=100, gpu=95, after=1)
    low = control.setpoint
    assert low < 24  # saved battery in the light scene

    restored = step(control, fps=50, gpu=95, after=1)
    assert restored.setpoint > low
    assert restored.reason == "fps_below_target"


def test_small_shortfall_is_held_as_sample_noise():
    control = controller(initial=20, minimum=5, maximum=75, target=60)

    for _ in range(4):
        control.clock.advance(1)
        result = control.step(fps=58, signal_reason="ok", gpu_busy=95)

    assert control.setpoint == 20
    assert result.reason in ("stable", "probe_stable")


def test_urgent_raise_waits_for_settle_before_another_jump():
    control = controller(initial=12, minimum=5, maximum=75, target=60)

    first = step(control, fps=24, gpu=95)
    raised = control.setpoint
    holding = step(control, fps=30, gpu=95, after=1.5)
    later = step(control, fps=30, gpu=95, after=3.0)

    assert first.reason == "fps_below_target"
    assert (holding.setpoint, holding.reason) == (raised, "fps_settling")
    assert later.setpoint > raised


def test_urgent_deficit_jumps_by_ratio_not_crawling():
    control = controller(initial=12, minimum=5, maximum=40, target=60)

    jump = step(control, fps=24, gpu=95)

    assert jump.setpoint == 29
    assert jump.reason == "fps_below_target"


def test_plateau_falls_back_instead_of_ramping_to_max():
    control = controller(
        initial=9, minimum=5, maximum=75, target=70, plateau_settle_s=1
    )

    step(control, fps=63, gpu=70)
    raised = step(control, fps=63, gpu=70, after=1)
    fell_back = step(control, fps=63, gpu=70, after=1)

    assert raised.setpoint == 10 and raised.reason == "fps_below_target"
    assert (fell_back.setpoint, fell_back.reason) == (9, "fps_plateau")


def test_floor_prevents_dropping_too_far():
    control = controller(initial=17, minimum=5, maximum=75, target=60)

    for _ in range(6):
        step(control, fps=90, gpu=95, after=1)
    blocked = step(control, fps=90, gpu=95, after=1)

    assert control.setpoint == 12
    assert blocked.reason == "probe_floor"


def test_missing_signal_pauses_without_change():
    control = controller(initial=17, target=40)

    result = step(control, fps=None, reason="fps_unavailable")

    assert (result.setpoint, result.state, result.changed) == (17, "paused", False)


def test_rejected_apply_restores_previous_setpoint():
    control = controller(initial=24, target=60)

    probe = step(control, fps=45, gpu=95, after=1)
    assert probe.setpoint > 24

    rejected = control.reject_apply("apply_unconfirmed")

    assert (rejected.setpoint, rejected.state, rejected.changed) == (
        24,
        "paused",
        True,
    )


def test_retarget_up_raises_from_live_fps():
    control = controller(initial=5, minimum=5, maximum=75, target=70)
    step(control, fps=72)

    decision = control.retarget(100)

    assert decision.target_fps == 100
    assert decision.setpoint == 7
    assert decision.reason == "fps_below_target"


def test_adopt_setpoint_clamps_and_resets():
    control = controller(initial=15, minimum=5, maximum=35, target=40)

    kept = control.adopt_setpoint(3)

    assert kept == 5
    assert control.setpoint == 5
