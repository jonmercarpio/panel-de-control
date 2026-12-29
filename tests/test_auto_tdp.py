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


def test_easy_scene_fps_is_not_treated_as_headroom():
    # The same wattage holds target in an easy scene but not under load: 12 W may
    # be 60 FPS in a menu yet 24 FPS in game. The menu's easy FPS must NOT lower the
    # setpoint further, and the game load must ramp back up.
    control = controller(initial=12, minimum=5, maximum=40, target=60)

    menu = step(control, fps=60, gpu=10)
    game = step(control, fps=24, gpu=95, after=1)

    assert (menu.setpoint, menu.reason) == (12, "awaiting_gameplay")
    assert game.setpoint > 12
    assert game.reason == "fps_below_target"


def test_headroom_lowers_one_watt_per_second():
    control = controller(initial=24, target=60)

    first = step(control, fps=119, gpu=95, after=1)
    second = step(control, fps=119, gpu=95, after=1)

    assert (first.setpoint, first.reason) == (23, "probe_down")
    assert (second.setpoint, second.reason) == (22, "probe_down")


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


def test_closed_area_then_open_area_jumps_back_to_last_good():
    control = controller(initial=24, minimum=5, maximum=75, target=60)

    step(control, fps=64, gpu=95)
    for _ in range(8):
        step(control, fps=100, gpu=95, after=1)
    assert control.setpoint == 17  # floored at 70% of start

    restored = step(control, fps=50, gpu=95, after=1)

    assert restored.setpoint == 24
    assert restored.reason == "fps_below_target"


def test_urgent_deficit_jumps_by_ratio_not_crawling():
    control = controller(initial=12, minimum=5, maximum=40, target=60)

    jump = step(control, fps=24, gpu=95)

    # 24 FPS on 12 W predicts ~29 W by the ratio law; a big jump, not a 1 W step.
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


def test_floor_prevents_dropping_below_starting_fraction():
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

    probe = step(control, fps=119, gpu=95, after=1)
    assert probe.setpoint == 23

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


def test_recovery_is_clamped_to_device_limits():
    upper = controller(initial=34, maximum=35, target=40)
    step(upper, fps=20)
    raised = step(upper, fps=20, after=2)
    at_max = step(upper, fps=20, after=2)
    assert raised.setpoint == 35
    assert (at_max.setpoint, at_max.changed) == (35, False)

    lower = controller(initial=5, minimum=5, target=40)
    step(lower, fps=100, after=1)
    at_min = step(lower, fps=100, after=2)
    assert (at_min.setpoint, at_min.changed) == (5, False)


def test_adopt_setpoint_clamps_and_resets():
    control = controller(initial=15, minimum=5, maximum=35, target=40)

    kept = control.adopt_setpoint(3)

    assert kept == 5
    assert control.setpoint == 5
