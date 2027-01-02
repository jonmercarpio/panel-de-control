"""Auto-TDP controller.

Treats the target FPS as a *minimum*: raise watts when the game runs under it, and
only lower when there is clear headroom above it — so the minimum is met but battery
is not wasted holding more power than needed.

The key subtlety is that the *same* wattage can meet the minimum in an easy scene
but fall far short in a heavy one (12 W may be 60 FPS in a menu yet 24 FPS under
game load), so:

- We only steer once the GPU is actually working (``game_gate_gpu``). Below that —
  menus, loading, idle — we hold instead of mistaking easy FPS for headroom.
- We keep ``last_good_w``, the most recent watts that met the minimum. When load
  jumps (closed area -> open area) and FPS crashes, an *urgent* step jumps straight
  back toward that point instead of crawling one watt at a time.

The core law is a ratio controller — scale every watt change by the live
watts-per-FPS ratio so it converges without oscillating:

    next = tdp + (target - fps) * (tdp / fps) * gain

Everything else is a few scalars: a floor, a small hold band, a plateau check, and
a game gate.
"""

from collections import deque
from dataclasses import dataclass
import math
import time

BOOST_DEADBAND_W = 1
_LEGACY_UP_GPU = 97
_LEGACY_DOWN_GPU = 88
_LEGACY_RECENT = 2
_LEGACY_SLACK_HOLD = 6
_LEGACY_DOWN_GAIN = 1 / 3.0
_SAMPLE_FRAMES = 300
_SAMPLE_READ_LAG_S = 2.5
_FPS_TOLERANCE = 2.0


def is_boosting(watts, pl1):
    if watts is None:
        return None
    return round(watts) > round(pl1) + BOOST_DEADBAND_W


def decide(
    current_pl1,
    gpu_window,
    slack_ticks,
    min_w,
    max_w,
    *,
    up_step=2,
    down_step=1,
    max_down_step=5,
):
    """Compatibility contract for the shared-fixture / Windows brain.

    The SteamOS runtime uses :class:`AutoTdpController`; this pure function remains
    available until the independently shipped Windows implementation is redesigned.
    """
    current = max(min_w, min(int(current_pl1), max_w))
    gpu = [sample for sample in gpu_window if sample is not None]
    if not gpu:
        return current, slack_ticks
    if max(gpu[-_LEGACY_RECENT:]) >= _LEGACY_UP_GPU:
        return max(min_w, min(current + up_step, max_w)), 0
    average = sum(gpu) / len(gpu)
    if average > _LEGACY_DOWN_GPU:
        return current, 0
    slack = slack_ticks + 1
    if slack < _LEGACY_SLACK_HOLD:
        return current, slack
    gap = _LEGACY_DOWN_GPU - average
    step_size = round(gap * _LEGACY_DOWN_GAIN)
    step_size = max(down_step, min(step_size, max_down_step))
    return max(min_w, current - step_size), 0


@dataclass(frozen=True)
class AutoTdpDecision:
    setpoint: int
    state: str
    reason: str
    changed: bool
    fps: float | None
    target_fps: int

    def as_dict(self):
        return {
            "setpoint": self.setpoint,
            "state": self.state,
            "reason": self.reason,
            "changed": self.changed,
            "fps": self.fps,
            "target_fps": self.target_fps,
        }


class AutoTdpController:
    """Rate-limited proportional Auto-TDP controller."""

    def __init__(
        self,
        initial_w,
        min_w,
        max_w,
        target_fps,
        *,
        clock=time.monotonic,
        gain=0.9,
        up_step_w=6,
        urgent_up_w=24,
        max_down_step_w=4,
        min_interval_s=1.0,
        stable_s=8.0,
        game_gate_gpu=35.0,
        plateau_settle_s=4.0,
        urgent_deficit_fps=None,
    ):
        self.min_w = int(min_w)
        self.max_w = max(self.min_w, int(max_w))
        self.target_fps = max(1, int(target_fps))
        self.setpoint = self._clamp(initial_w)
        self._auto_w = float(self.setpoint)
        self._clock = clock
        self._gain = max(0.01, float(gain))
        self._up_step_w = max(1, int(up_step_w))
        self._urgent_up_w = max(1, int(urgent_up_w))
        self._max_down_step_w = max(1, int(max_down_step_w))
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._stable_s = max(0.0, float(stable_s))
        self._game_gate_gpu = max(0.0, float(game_gate_gpu))
        self._plateau_settle_s = max(0.0, float(plateau_settle_s))
        self._urgent_deficit_fps = (
            max(8.0, self.target_fps * 0.10)
            if urgent_deficit_fps is None
            else max(1.0, float(urgent_deficit_fps))
        )
        self._plateau_gain_fps = max(0.5, self.target_fps * 0.01)
        self._sample_due_s = _SAMPLE_READ_LAG_S + _SAMPLE_FRAMES / max(
            1.0, self.target_fps - _FPS_TOLERANCE
        )
        self._last_fresh_at = None
        self._last_low_fps_at = None

        self._floor_w = self._initial_floor()
        self._last_good_w = self.setpoint
        self._recent_fps = deque(maxlen=5)
        self._low_streak = 0
        self._last_adjust_at = -math.inf
        self._pending_apply_from = None
        self._deferred_retarget = False
        self._raise_w = None
        self._raise_fps = None
        self._raise_at = None
        self._stable_since = None
        self._stable_reported = False

        self.fps = None
        self.state = "warming"
        self.reason = "starting"

    # -- small helpers ---------------------------------------------------------
    def _clamp(self, watts):
        return max(self.min_w, min(int(watts), self.max_w))

    def _initial_floor(self):
        if self.setpoint < self.min_w + 5:
            return self.min_w
        return self._clamp(int(math.floor(self.setpoint * 0.7 + 0.5)))

    def _target_tolerance(self):
        # Absorb half-second sample noise (a few FPS) around the minimum.
        return max(1.5, self.target_fps * 0.05)

    def _down_margin_fps(self):
        return float(max(3, min(5, round(self.target_fps * 0.08))))

    def _gpu_value(self, gpu_busy):
        if gpu_busy is None:
            return None
        try:
            value = float(gpu_busy)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        return value

    def _result(self, state, reason, previous):
        self.state = state
        self.reason = reason
        return AutoTdpDecision(
            setpoint=self.setpoint,
            state=state,
            reason=reason,
            changed=self.setpoint != previous,
            fps=self.fps,
            target_fps=self.target_fps,
        )

    def _clear_raise(self):
        self._raise_w = None
        self._raise_fps = None
        self._raise_at = None

    def _commit(self, previous, new_w, now, *, state, reason):
        self.setpoint = new_w
        self._auto_w = float(new_w)
        self._pending_apply_from = previous
        self._last_adjust_at = now
        self._stable_since = None
        self._stable_reported = False
        return self._result(state, reason, previous)

    def _propose(self, error, fps):
        ratio_fps = max(5.0, fps)
        desired = self._auto_w + error * (self._auto_w / ratio_fps) * self._gain
        step = max(1, min(self._up_step_w, int(round(desired)) - self.setpoint))
        return self._clamp(self.setpoint + step)

    def _urgent_target(self, error, fps):
        ratio_fps = max(5.0, fps)
        estimate = self.setpoint + max(
            1,
            int(math.ceil(error * (self._auto_w / ratio_fps) * self._gain)),
        )
        target = max(estimate, self._last_good_w)
        return self._clamp(min(target, self.setpoint + self._urgent_up_w))

    def _down_step_watts(self, fps_per_watt):
        """Largest step that keeps the hold band above target after lowering."""
        band = self._down_margin_fps()
        headroom = min(self._recent_fps) - self.target_fps
        if headroom <= band:
            return 0
        step = int((headroom - band) / max(fps_per_watt, 1e-6))
        return min(self._max_down_step_w, max(0, step))

    def _lower(self, previous, now, step):
        new_w = self._clamp(self.setpoint - step)
        if new_w < self._floor_w:
            new_w = self._floor_w
        if new_w == self.setpoint:
            return self._result("holding", "probe_floor", previous)
        self._clear_raise()
        return self._commit(
            previous, new_w, now, state="optimizing", reason="probe_down"
        )

    def _raise(self, previous, new_w, now):
        new_w = self._clamp(new_w)
        if new_w <= self.setpoint:
            return self._result("recovering", "at_maximum", previous)
        self._raise_w = previous
        self._raise_fps = self.fps
        self._raise_at = now
        return self._commit(
            previous, new_w, now, state="recovering", reason="fps_below_target"
        )

    # -- control ---------------------------------------------------------------
    def step(self, *, fps, signal_reason, gpu_busy=None, draw_w=None):
        previous = self.setpoint
        now = self._clock()
        gpu = self._gpu_value(gpu_busy)
        try:
            self.fps = float(fps) if fps is not None else None
        except (TypeError, ValueError, OverflowError):
            self.fps = None

        if (
            signal_reason != "ok"
            or self.fps is None
            or not math.isfinite(self.fps)
            or self.fps <= 0
        ):
            return self._pause(
                signal_reason if signal_reason != "ok" else "fps_unavailable",
                previous,
            )

        self._recent_fps.append(self.fps)
        self._last_fresh_at = now
        if self.fps < self.target_fps - self._target_tolerance():
            self._last_low_fps_at = now
        else:
            self._last_low_fps_at = None

        # Gameplay gate: only steer while the GPU is actually working, so an easy
        # scene (menu, loading) can't be mistaken for headroom.
        if gpu is None or gpu < self._game_gate_gpu:
            return self._result("holding", "awaiting_gameplay", previous)

        if now - self._last_adjust_at < self._min_interval_s:
            return self._result("holding", "cooldown", previous)

        if self._deferred_retarget:
            self._deferred_retarget = False
            if self.target_fps - self.fps > 2.0:
                return self._raise(
                    previous,
                    self._propose(self.target_fps - self.fps, self.fps),
                    now,
                )

        tol = self._target_tolerance()
        fps_per_watt = self.fps / max(float(self.setpoint), 1.0)

        # Target FPS is a minimum. Step down only for *sustained* headroom that
        # covers the FPS the step would cost, sized by live FPS-per-watt (at low
        # TDP one watt can move FPS by 10+, so a fixed step just oscillates).
        if self.fps >= self.target_fps - tol:
            self._low_streak = 0
            step = self._down_step_watts(fps_per_watt)
            if step >= 1:
                self._clear_raise()
                self._stable_since = None
                if self.setpoint <= self._floor_w:
                    return self._result("holding", "probe_floor", previous)
                return self._lower(previous, now, step)
            if self._stable_since is None:
                self._stable_since = now
            self._last_good_w = self.setpoint
            self._clear_raise()
            if (
                not self._stable_reported
                and now - self._stable_since >= self._stable_s
            ):
                self._stable_reported = True
                return self._result("holding", "probe_stable", previous)
            return self._result("holding", "stable", previous)

        # Below target.
        self._stable_reported = False
        self._stable_since = None
        error = self.target_fps - self.fps

        # Let a recent raise show up before jumping again (prevents chained
        # urgent jumps from stacking to a huge overshoot).
        if (
            self._raise_w is not None
            and now - self._raise_at < self._plateau_settle_s
        ):
            return self._result("holding", "fps_settling", previous)

        # Closed→open recovery: jump straight back toward the last watts that held
        # target instead of climbing back one step at a time.
        if error >= self._urgent_deficit_fps:
            self._low_streak = 0
            return self._raise(previous, self._urgent_target(error, self.fps), now)

        # Already at the ceiling: nothing left to give, hold.
        if self.setpoint >= self.max_w:
            return self._result("recovering", "at_maximum", previous)

        self._low_streak += 1
        if self._low_streak < 2:
            return self._result("holding", "fps_dip", previous)

        # Plateau: if the last raise didn't pay off, fall back instead of ramping
        # to max (GPU/CPU bound elsewhere).
        if self._raise_w is not None:
            if now - self._raise_at < self._plateau_settle_s:
                return self._result("holding", "fps_dip", previous)
            if self.fps - self._raise_fps < self._plateau_gain_fps:
                fallback = self._raise_w
                self._clear_raise()
                if fallback != self.setpoint:
                    return self._commit(
                        previous, fallback, now,
                        state="holding", reason="fps_plateau",
                    )
                return self._result("holding", "fps_plateau", previous)
            self._clear_raise()

        return self._raise(previous, self._propose(error, self.fps), now)

    def awaiting_sample(self):
        return bool(
            self.state != "paused"
            and self._last_fresh_at is not None
            and self._last_low_fps_at is None
            and self._clock() - self._last_fresh_at <= self._sample_due_s
        )

    # -- lifecycle -------------------------------------------------------------
    def confirm_apply(self):
        self._pending_apply_from = None

    def reject_apply(self, reason="apply_unconfirmed"):
        previous = self.setpoint
        if self._pending_apply_from is not None:
            self.setpoint = self._clamp(self._pending_apply_from)
            self._auto_w = float(self.setpoint)
            self._pending_apply_from = None
        return self._pause(reason, previous)

    def pause(self, reason):
        return self._pause(reason, self.setpoint)

    def hold(self, reason):
        self._clear_raise()
        self._low_streak = 0
        self._stable_since = None
        self._stable_reported = False
        self._last_adjust_at = -math.inf
        return self._result("paused", reason, self.setpoint)

    def _pause(self, reason, previous):
        self._clear_raise()
        self._low_streak = 0
        self._stable_since = None
        self._stable_reported = False
        self._pending_apply_from = None
        self._deferred_retarget = False
        self._last_adjust_at = -math.inf
        self._last_fresh_at = None
        self._last_low_fps_at = None
        return self._result("paused", reason, previous)

    def retarget(self, target_fps, immediate=True):
        previous = self.setpoint
        old_target = self.target_fps
        self.target_fps = max(1, int(target_fps))
        self._urgent_deficit_fps = max(8.0, self.target_fps * 0.10)
        self._plateau_gain_fps = max(0.5, self.target_fps * 0.01)
        self._sample_due_s = _SAMPLE_READ_LAG_S + _SAMPLE_FRAMES / max(
            1.0, self.target_fps - _FPS_TOLERANCE
        )
        self._clear_raise()
        self._low_streak = 0
        self._stable_since = None
        self._stable_reported = False
        self._recent_fps.clear()
        self._auto_w = float(self.setpoint)
        if (
            self.target_fps > old_target
            and self.fps is not None
            and self.target_fps - self.fps > 2.0
        ):
            if not immediate:
                self._deferred_retarget = True
                return self._result("holding", "retarget", previous)
            return self._raise(
                previous,
                self._propose(self.target_fps - self.fps, self.fps),
                self._clock(),
            )
        return self._result("holding", "retarget", previous)

    def adopt_setpoint(self, watts):
        kept = self._clamp(watts)
        self.setpoint = kept
        self._auto_w = float(kept)
        self._floor_w = self._initial_floor()
        self._last_good_w = kept
        self._recent_fps.clear()
        self._clear_raise()
        self._low_streak = 0
        self._stable_since = None
        self._stable_reported = False
        self._pending_apply_from = None
        self._deferred_retarget = False
        return kept

    def snapshot(self):
        return AutoTdpDecision(
            setpoint=self.setpoint,
            state=self.state,
            reason=self.reason,
            changed=False,
            fps=self.fps,
            target_fps=self.target_fps,
        )
