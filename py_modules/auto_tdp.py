from collections import deque
from dataclasses import dataclass
import math
import statistics
import time

BOOST_DEADBAND_W = 1
_LEGACY_UP_GPU = 97
_LEGACY_DOWN_GPU = 88
_LEGACY_RECENT = 2
_LEGACY_SLACK_HOLD = 6
_LEGACY_DOWN_GAIN = 1 / 3.0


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
    """Compatibility contract for the existing Windows/shared-fixture brain.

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


class TdpFpsHistory:
    """Bounded history of observed setpoint/FPS pairs for response estimates."""

    def __init__(self, max_samples=256, per_watt=8):
        self._samples = deque(maxlen=max_samples)
        self._per_watt = max(1, int(per_watt))
        self._buckets = {}
        self._stable_samples = deque(maxlen=64)

    def record(self, watts, fps):
        if watts is None or fps is None:
            return
        try:
            watt_value = int(watts)
            fps_value = float(fps)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(fps_value) or fps_value <= 0:
            return
        bucket = self._buckets.setdefault(
            watt_value,
            deque(maxlen=self._per_watt),
        )
        bucket.append(fps_value)
        self._samples.append((watt_value, fps_value))

    def record_stable(self, watts, fps):
        if watts is None or fps is None:
            return
        try:
            watt_value = int(watts)
            fps_value = float(fps)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(fps_value) or fps_value <= 0:
            return
        self._stable_samples.append((watt_value, fps_value))

    def watts_for_stable_target(
        self,
        target_fps,
        band_fps,
        min_w,
        max_w,
    ):
        low = target_fps - 0.5
        high = target_fps + band_fps
        for watts, fps in reversed(self._stable_samples):
            if watts < min_w or watts > max_w:
                continue
            if low <= fps <= high:
                return watts
        return None

    def _bucket_fps(self, watts):
        bucket = self._buckets.get(int(watts))
        if not bucket:
            return None
        return float(statistics.median(bucket))

    def estimate_fps(self, watts):
        exact = self._bucket_fps(watts)
        if exact is not None:
            return exact
        keys = sorted(self._buckets)
        if not keys:
            return None
        target = int(watts)
        lower = [key for key in keys if key <= target]
        upper = [key for key in keys if key >= target]
        if lower and upper:
            low_w, high_w = lower[-1], upper[0]
            low_fps = self._bucket_fps(low_w)
            high_fps = self._bucket_fps(high_w)
            if high_w == low_w:
                return low_fps
            span = high_w - low_w
            ratio = (target - low_w) / span
            return low_fps + (high_fps - low_fps) * ratio
        if lower:
            return self._bucket_fps(lower[-1])
        return self._bucket_fps(upper[0])

    def watts_for_target(
        self,
        target_fps,
        min_w,
        max_w,
        reference_ratio=None,
    ):
        for watts in sorted(self._buckets):
            if watts < min_w or watts > max_w:
                continue
            value = self._bucket_fps(watts)
            if value is None or value < target_fps:
                continue
            if reference_ratio is not None:
                ratio = watts / max(value, 5.0)
                if not (
                    reference_ratio * 0.75
                    <= ratio
                    <= reference_ratio * 1.35
                ):
                    continue
            return watts
        return None

    def samples(self):
        return list(self._samples)


class AutoTdpController:
    """Rate-limited proportional Auto-TDP controller with a derivative damper."""

    def __init__(
        self,
        initial_w,
        min_w,
        max_w,
        target_fps,
        *,
        clock=time.monotonic,
        warmup_s=4.0,
        stable_s=8.0,
        qualification_s=8.0,
        qualification_gpu=35.0,
        low_load_qualification_s=12.0,
        load_shift_ratio=0.55,
        stale_progress_s=11.0,
        control_gain=0.9,
        damper_factor=-0.1,
        max_step_up_w=4,
        max_urgent_up_w=24,
        max_step_down_w=1,
        min_adjust_interval_s=1.0,
        probe_confirm_samples=3,
        plateau_settle_s=4.0,
        floor_unlock_s=10.0,
    ):
        self.min_w = int(min_w)
        self.max_w = max(self.min_w, int(max_w))
        self.target_fps = max(1, int(target_fps))
        self.setpoint = self._clamp(initial_w)
        self._auto_w = float(self.setpoint)
        self._starting_w = self.setpoint
        self._clock = clock
        self._warmup_s = max(0.0, float(warmup_s))
        self._stable_s = max(0.0, float(stable_s))
        self._qualification_s = max(0.0, float(qualification_s))
        self._qualification_gpu = max(0.0, float(qualification_gpu))
        self._low_load_qualification_s = max(
            self._qualification_s,
            float(low_load_qualification_s),
        )
        self._load_shift_ratio = max(0.0, min(float(load_shift_ratio), 1.0))
        self._stale_progress_s = max(0.0, float(stale_progress_s))
        self._control_gain = max(0.01, float(control_gain))
        self._damper_factor = float(damper_factor)
        self._max_step_up_w = max(1, int(max_step_up_w))
        self._max_urgent_up_w = max(1, int(max_urgent_up_w))
        self._max_step_down_w = max(1, int(max_step_down_w))
        self._min_adjust_interval_s = max(0.0, float(min_adjust_interval_s))
        self._probe_confirm_samples = max(1, int(probe_confirm_samples))
        self._plateau_settle_s = max(0.0, float(plateau_settle_s))
        self._floor_unlock_s = max(0.0, float(floor_unlock_s))

        self._urgent_deficit_fps = max(8.0, self.target_fps * 0.10)
        self._plateau_gain_fps = max(0.5, self.target_fps * 0.01)
        self._plateau_stall_limit = 3

        self._recent_fps = deque(maxlen=5)
        self._tdp_fps_history = TdpFpsHistory()
        self._prev_fps = None
        self._last_control_at = None
        self._last_adjust_at = -math.inf

        self._low_flags = deque(maxlen=3)
        self._low_since = None
        self._active_since = None
        self._stable_since = None
        self._stable_reported = False

        self._qualification_since = None
        self._qualification_samples = deque(maxlen=32)
        self._low_load_since = None
        self._low_load_samples = deque(maxlen=64)
        self._gameplay_qualified = False
        self._low_load_qualified = False
        self._gameplay_gpu_baseline = None

        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._floor_unlock_since = None
        self._pending_apply_from = None
        self._probe_floor_w = self._initial_floor(self._starting_w)
        self._deferred_retarget = False
        self._last_fresh_at = None
        self._stale_pending = False

        self._plateau_active = False
        self._plateau_fps = None
        self._rise_anchor_w = None
        self._rise_anchor_fps = None
        self._rise_check = None
        self._rise_stalls = 0

        self.state = "warming"
        self.reason = "starting"
        self.fps = None

    def _clamp(self, watts):
        return max(self.min_w, min(int(watts), self.max_w))

    def _initial_floor(self, watts):
        if watts < self.min_w + 5:
            return self.min_w
        return self._clamp(int(math.floor(watts * 0.7 + 0.5)))

    def _target_tolerance(self):
        return max(0.5, self.target_fps * 0.02)

    def _probe_regression_tolerance(self):
        return max(0.5, self.target_fps * 0.015)

    def _down_margin_fps(self):
        return float(max(3, min(5, round(self.target_fps * 0.08))))

    def _floor_unlock_margin_fps(self):
        return max(6.0, min(12.0, self.target_fps * 0.15))

    def _smoothed_fps(self):
        if self._recent_fps:
            ordered = sorted(self._recent_fps)
            return ordered[len(ordered) // 2]
        return self.fps

    def _reset_control_tracking(self):
        self._prev_fps = None
        self._last_control_at = None

    def _reset_qualification_candidates(self):
        self._qualification_since = None
        self._qualification_samples.clear()
        self._low_load_since = None
        self._low_load_samples.clear()

    def _clear_plateau(self):
        self._plateau_active = False
        self._plateau_fps = None
        self._clear_rise_tracking()

    def _clear_rise_tracking(self):
        self._rise_anchor_w = None
        self._rise_anchor_fps = None
        self._rise_check = None
        self._rise_stalls = 0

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

    def _qualify_gameplay(self, gpu_busy, now):
        if self._gameplay_qualified:
            return True
        if gpu_busy is None:
            self._reset_qualification_candidates()
            return False
        if gpu_busy >= self._qualification_gpu:
            self._low_load_since = None
            self._low_load_samples.clear()
            if self._qualification_since is None:
                self._qualification_since = now
            self._qualification_samples.append(gpu_busy)
            if now - self._qualification_since < self._qualification_s:
                return False
            baseline = self._qualification_samples
            self._low_load_qualified = False
        else:
            self._qualification_since = None
            self._qualification_samples.clear()
            if self.fps < self.target_fps - 0.5:
                self._low_load_since = None
                self._low_load_samples.clear()
                return False
            if self._low_load_since is None:
                self._low_load_since = now
            self._low_load_samples.append(gpu_busy)
            if now - self._low_load_since < self._low_load_qualification_s:
                return False
            baseline = self._low_load_samples
            self._low_load_qualified = True
        self._gameplay_qualified = True
        self._gameplay_gpu_baseline = sum(baseline) / len(baseline)
        self._reset_qualification_candidates()
        return True

    def _load_shifted(self, gpu_busy):
        return bool(
            self._gameplay_qualified
            and gpu_busy is not None
            and self._gameplay_gpu_baseline is not None
            and gpu_busy < self._gameplay_gpu_baseline * self._load_shift_ratio
        )

    def _load_increased(self, gpu_busy):
        return bool(
            self._gameplay_qualified
            and self._low_load_qualified
            and gpu_busy is not None
            and self._gameplay_gpu_baseline is not None
            and gpu_busy
            >= max(
                self._qualification_gpu,
                self._gameplay_gpu_baseline / max(self._load_shift_ratio, 0.1),
            )
        )

    def _update_gameplay_baseline(self, gpu_busy):
        if gpu_busy is None or self._gameplay_gpu_baseline is None:
            return
        self._gameplay_gpu_baseline = (
            self._gameplay_gpu_baseline * 0.9 + gpu_busy * 0.1
        )

    def _advance_fps_tracking(self, now):
        if self._prev_fps is None or self._last_control_at is None:
            delta = 0.0
            dt = 1.0
        else:
            delta = self.fps - self._prev_fps
            raw_dt = now - self._last_control_at
            dt = max(0.25, min(raw_dt if raw_dt > 0 else 1.0, 5.0))
        self._prev_fps = self.fps
        self._last_control_at = now
        return delta, dt

    def _calculate_error(self):
        error = self.target_fps - self.fps
        lower = -100.0 if self.fps >= self.target_fps * 2.5 else -5.0
        return max(lower, min(15.0, error))

    def _control_proposal(self, delta_fps, dt, *, raw_ratio=False):
        error = self._calculate_error()
        ratio_fps = (
            self.fps
            if raw_ratio
            else (self._smoothed_fps() or self.fps)
        )
        ratio_fps = max(5.0, min(float(ratio_fps), 500.0))
        current_fps = max(5.0, min(float(self.fps), 500.0))
        adjustment = (
            error * self._auto_w / ratio_fps * self._control_gain
        )
        damper = 0.0
        if delta_fps:
            damper = (
                self._auto_w
                / current_fps
                * self._damper_factor
                * (delta_fps / dt)
            )
        return self._auto_w + adjustment + damper

    def _holding_decision(self, previous, now, floor_blocked=False):
        healthy = self.fps >= self.target_fps - self._target_tolerance()
        if healthy:
            if self._stable_since is None:
                self._stable_since = now
            if (
                not self._stable_reported
                and now - self._stable_since >= self._stable_s
            ):
                self._stable_reported = True
                if self.fps <= self.target_fps + self._down_margin_fps():
                    self._tdp_fps_history.record_stable(
                        previous,
                        self.fps,
                    )
                return self._result("holding", "probe_stable", previous)
        else:
            self._stable_since = None
            self._stable_reported = False

        if floor_blocked:
            return self._result("holding", "probe_floor", previous)
        if now - self._last_adjust_at < self._min_adjust_interval_s:
            return self._result("holding", "cooldown", previous)
        if (
            self._probe_floor_w is not None
            and self.setpoint <= self._probe_floor_w
        ):
            return self._result("holding", "probe_floor", previous)
        return self._result("holding", "stable", previous)

    def _run_control(
        self,
        previous,
        now,
        *,
        delta_fps,
        dt,
        minimum_up=False,
        raw_ratio=False,
    ):
        proposed = self._control_proposal(
            delta_fps,
            dt,
            raw_ratio=raw_ratio,
        )
        floor = self._probe_floor_w
        floor_blocked = False
        lower_bound = float(self.min_w)
        if floor is not None and floor > self.min_w:
            lower_bound = float(floor)
        if proposed < lower_bound:
            if floor is not None and floor > self.min_w:
                floor_blocked = True
            proposed = lower_bound
        proposed = max(
            float(self.min_w),
            min(float(self.max_w), proposed),
        )
        desired = int(math.floor(proposed + 0.5))
        desired = self._clamp(desired)
        if floor is not None and desired < floor:
            desired = self._clamp(floor)
            proposed = max(proposed, float(floor))
        if (
            desired < previous
            and self.fps <= self.target_fps + self._down_margin_fps()
        ):
            self._auto_w = float(previous)
            return self._holding_decision(previous, now, floor_blocked)
        if minimum_up and desired <= previous and previous < self.max_w:
            desired = min(self.max_w, previous + 1)
            proposed = max(proposed, float(desired))

        if desired == previous:
            self._auto_w = proposed
            return self._holding_decision(previous, now, floor_blocked)

        if now - self._last_adjust_at < self._min_adjust_interval_s:
            # Drop the accumulated fraction while rate limited so a later
            # sample cannot make a stale oversized jump.
            self._auto_w = float(previous)
            return self._result("holding", "cooldown", previous)

        step = desired - previous
        if step < 0:
            step = -min(-step, self._max_step_down_w)
        else:
            step = min(step, self._max_step_up_w)
        new_setpoint = self._clamp(previous + step)
        if floor is not None and new_setpoint < floor:
            new_setpoint = self._clamp(floor)
        if new_setpoint == previous:
            self._auto_w = float(previous)
            if floor_blocked or (floor is not None and previous <= floor):
                return self._result("holding", "probe_floor", previous)
            return self._result("holding", "stable", previous)

        self.setpoint = new_setpoint
        self._auto_w = float(new_setpoint)
        self._pending_apply_from = previous
        self._last_adjust_at = now
        self._stable_since = None
        self._stable_reported = False
        if new_setpoint < previous:
            self._down_anchor_w = previous
            self._down_anchor_samples = 0
            self._clear_plateau()
            return self._result("optimizing", "probe_down", previous)

        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._probe_floor_w = max(
            self._probe_floor_w or 0,
            self._clamp(previous + 1),
        )
        self._floor_unlock_since = None
        if self._rise_stalls == 0:
            self._rise_anchor_w = previous
            self._rise_anchor_fps = self.fps
        if self._rise_check is None:
            self._rise_check = (now, self.fps)
        return self._result("recovering", "fps_below_target", previous)

    def _urgent_recovery_available(self, gpu, deficit):
        return bool(
            self._gameplay_qualified
            and gpu is not None
            and gpu >= self._qualification_gpu
            and deficit >= self._urgent_deficit_fps
        )

    def _urgent_recover(self, previous, now, deficit):
        ratio = self._auto_w / max(float(self.fps), 5.0)
        estimate = previous + max(
            1,
            int(math.ceil(deficit * ratio * self._control_gain)),
        )
        target = estimate
        history_target = self._tdp_fps_history.watts_for_stable_target(
            self.target_fps,
            self._down_margin_fps(),
            self.min_w,
            self.max_w,
        )
        if history_target is None:
            reference_ratio = previous / max(float(self.fps), 5.0)
            history_target = self._tdp_fps_history.watts_for_target(
                self.target_fps,
                self.min_w,
                self.max_w,
                reference_ratio=reference_ratio,
            )
        if history_target is not None and history_target > previous:
            target = max(target, history_target)
        target = min(target, previous + self._max_urgent_up_w)
        target = self._clamp(target)
        if target <= previous:
            return self._result("recovering", "at_maximum", previous)
        self.setpoint = target
        self._auto_w = float(target)
        self._pending_apply_from = previous
        self._last_adjust_at = now
        self._stable_since = None
        self._stable_reported = False
        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._probe_floor_w = max(
            self._probe_floor_w or 0,
            self._clamp(previous + 1),
        )
        self._floor_unlock_since = None
        if not self._low_flags or not self._low_flags[-1]:
            self._low_flags.append(True)
        if self._low_since is None:
            self._low_since = now
        if self._rise_stalls == 0:
            self._rise_anchor_w = previous
            self._rise_anchor_fps = self.fps
        if self._rise_check is None:
            self._rise_check = (now, self.fps)
        return self._result("recovering", "fps_below_target", previous)

    def _evaluate_rise(self, previous, now):
        if self._rise_check is None:
            return None
        started_at, base_fps = self._rise_check
        if now - started_at < self._plateau_settle_s:
            return None
        self._rise_check = None
        current_fps = self.fps if self.fps is not None else base_fps
        if current_fps - base_fps >= self._plateau_gain_fps:
            self._rise_stalls = 0
            self._rise_anchor_w = None
            self._rise_anchor_fps = None
            return None
        self._rise_stalls += 1
        if self._rise_stalls < self._plateau_stall_limit:
            return None
        floor = (
            self._rise_anchor_w
            if self._rise_anchor_w is not None
            else previous
        )
        fps_floor = (
            self._rise_anchor_fps
            if self._rise_anchor_fps is not None
            else current_fps
        )
        self._plateau_active = True
        self._plateau_fps = fps_floor
        self._rise_stalls = 0
        self._rise_anchor_w = None
        self._rise_anchor_fps = None
        self._rise_check = None
        self._low_flags.clear()
        self._low_since = None
        if floor != previous:
            self.setpoint = self._clamp(floor)
            self._auto_w = float(self.setpoint)
            self._pending_apply_from = previous
        self._stable_since = None
        self._stable_reported = False
        return self._result("holding", "fps_plateau", previous)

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

    def _pause(self, reason, previous):
        anchor = self._down_anchor_w
        if anchor is not None:
            self._probe_floor_w = max(
                self._probe_floor_w or anchor,
                anchor,
            )
            self.setpoint = self._clamp(anchor)
            self._down_anchor_w = None
            self._down_anchor_samples = 0
        self._auto_w = float(self.setpoint)
        self._pending_apply_from = None
        self._reset_control_tracking()
        self._low_flags.clear()
        self._low_since = None
        self._stable_since = None
        self._stable_reported = False
        self._active_since = None
        self._gameplay_qualified = False
        self._low_load_qualified = False
        self._gameplay_gpu_baseline = None
        self._reset_qualification_candidates()
        self._clear_plateau()
        self._last_fresh_at = None
        self._stale_pending = False
        self._last_adjust_at = -math.inf
        return self._result("paused", reason, previous)

    def _hold(self, reason, previous):
        self._auto_w = float(self.setpoint)
        self._reset_control_tracking()
        self._low_flags.clear()
        self._low_since = None
        self._stable_since = None
        self._stable_reported = False
        self._reset_qualification_candidates()
        return self._result("paused", reason, previous)

    def _restore_starting_tdp(self, previous, now):
        self._auto_w = float(self.setpoint)
        self.setpoint = self._clamp(max(self.setpoint, self._starting_w))
        self._auto_w = float(self.setpoint)
        self._pending_apply_from = previous if self.setpoint != previous else None
        self._last_adjust_at = now
        self._reset_control_tracking()
        self._stable_since = None
        self._stable_reported = False
        self._low_flags.clear()
        self._low_since = None
        self._clear_plateau()
        self._gameplay_qualified = False
        self._low_load_qualified = False
        self._gameplay_gpu_baseline = None
        self._reset_qualification_candidates()
        return self._result("recovering", "load_increase", previous)

    def _rollback_down_probe(self, previous, now):
        anchor = self._down_anchor_w
        if anchor is None:
            return self._result("holding", "stable", previous)
        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._probe_floor_w = max(self._probe_floor_w or anchor, anchor)
        self.setpoint = self._clamp(anchor)
        self._auto_w = float(self.setpoint)
        self._pending_apply_from = None
        self._last_adjust_at = now
        self._reset_control_tracking()
        self._stable_since = None
        self._stable_reported = False
        self._low_flags.clear()
        self._low_since = None
        self._clear_plateau()
        return self._result("recovering", "probe_regressed", previous)

    def _retarget_step(self, previous, now):
        deficit = self.target_fps - self.fps
        ratio_fps = self._smoothed_fps() or self.fps
        ratio_fps = max(5.0, min(float(ratio_fps), 500.0))
        adjustment = (
            deficit
            * self._auto_w
            / ratio_fps
            * self._control_gain
        )
        step = max(1, int(math.ceil(max(0.0, adjustment))))
        step = min(step, self._max_step_up_w)
        new_setpoint = self._clamp(previous + step)
        if new_setpoint == previous:
            return self._result("recovering", "at_maximum", previous)
        self.setpoint = new_setpoint
        self._auto_w = float(new_setpoint)
        self._pending_apply_from = previous
        self._last_adjust_at = now
        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._stable_since = None
        self._stable_reported = False
        self._clear_plateau()
        if self._rise_stalls == 0:
            self._rise_anchor_w = previous
            self._rise_anchor_fps = self.fps
        if self._rise_check is None:
            self._rise_check = (now, self.fps)
        return self._result("recovering", "fps_below_target", previous)

    def adopt_setpoint(self, watts):
        """Keep a current setpoint across a config edit without restarting the ramp."""
        kept = self._clamp(watts)
        self.setpoint = kept
        self._auto_w = float(kept)
        self._starting_w = kept
        self._probe_floor_w = self._initial_floor(kept)
        self._floor_unlock_since = None
        self._pending_apply_from = None
        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._stable_since = None
        self._stable_reported = False
        self._clear_plateau()
        self._reset_control_tracking()
        return kept

    def retarget(self, target_fps, immediate=True):
        """Apply a new FPS target in place, preserving the live session."""
        previous = self.setpoint
        old_target = self.target_fps
        self._deferred_retarget = False
        self.target_fps = max(1, int(target_fps))
        self._urgent_deficit_fps = max(8.0, self.target_fps * 0.10)
        self._plateau_gain_fps = max(0.5, self.target_fps * 0.01)
        self._clear_plateau()
        self._probe_floor_w = None
        self._floor_unlock_since = None
        self._down_anchor_w = None
        self._down_anchor_samples = 0
        self._low_flags.clear()
        self._low_since = None
        self._pending_apply_from = None
        self._stable_since = None
        self._stable_reported = False
        self._reset_control_tracking()
        self._auto_w = float(self.setpoint)
        if (
            self.target_fps > old_target
            and self.fps is not None
            and self.target_fps - self.fps > 2.0
        ):
            if not immediate:
                self._deferred_retarget = True
                return self._result("holding", "retarget", previous)
            now = self._clock()
            return self._retarget_step(previous, now)
        return self._result("holding", "retarget", previous)

    def step(self, *, fps, signal_reason, gpu_busy=None):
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
            if signal_reason == "fps_stale":
                self._stale_pending = True
            reason = (
                signal_reason if signal_reason != "ok" else "fps_unavailable"
            )
            if self._down_anchor_w is not None:
                if reason == "fps_stale":
                    self._rollback_down_probe(previous, now)
                    self.state = "paused"
                    self.reason = reason
                    return AutoTdpDecision(
                        setpoint=self.setpoint,
                        state="paused",
                        reason=reason,
                        changed=self.setpoint != previous,
                        fps=None,
                        target_fps=self.target_fps,
                    )
                return self._pause(reason, previous)
            if reason == "fps_stale":
                self.state = "paused"
                self.reason = reason
                return AutoTdpDecision(
                    setpoint=previous,
                    state="paused",
                    reason=reason,
                    changed=False,
                    fps=None,
                    target_fps=self.target_fps,
                )
            return self._pause(reason, previous)

        bridged_stale = self._stale_pending
        if (
            bridged_stale
            and self._last_fresh_at is not None
            and now - self._last_fresh_at > self._stale_progress_s
        ):
            self._reset_control_tracking()
            self._reset_qualification_candidates()
            self._gameplay_qualified = False
            self._low_load_qualified = False
            self._gameplay_gpu_baseline = None
            self._active_since = None
        self._stale_pending = False
        self._last_fresh_at = now
        self._recent_fps.append(self.fps)
        if self._gameplay_qualified and (
            gpu is None or gpu >= self._qualification_gpu
        ):
            self._tdp_fps_history.record(self.setpoint, self.fps)

        if self._load_increased(gpu):
            return self._restore_starting_tdp(previous, now)

        if self._deferred_retarget:
            if self.target_fps - self.fps > 2.0:
                self._deferred_retarget = False
                return self._retarget_step(previous, now)
            self._deferred_retarget = False

        delta_fps, dt = self._advance_fps_tracking(now)
        deficit = self.target_fps - self.fps

        if self._down_anchor_w is not None:
            if (
                self.fps
                < self.target_fps - self._probe_regression_tolerance()
            ):
                if self._urgent_recovery_available(gpu, deficit):
                    return self._urgent_recover(previous, now, deficit)
                return self._rollback_down_probe(previous, now)
            self._down_anchor_samples += 1
            if self._down_anchor_samples >= self._probe_confirm_samples:
                self._down_anchor_w = None
                self._down_anchor_samples = 0

        if deficit > 2.0:
            if self._plateau_active:
                if (
                    self.fps
                    < self._plateau_fps
                    - max(1.0, self.target_fps * 0.02)
                ):
                    self._clear_plateau()
                else:
                    return self._result("holding", "fps_plateau", previous)
            if self._urgent_recovery_available(gpu, deficit):
                return self._urgent_recover(previous, now, deficit)
            self._low_flags.append(True)
            if self._low_since is None:
                self._low_since = now
            consecutive = (
                len(self._low_flags) >= 2
                and self._low_flags[-1]
                and self._low_flags[-2]
            )
            sustained = sum(self._low_flags) >= 2
            if deficit >= self._urgent_deficit_fps:
                sustained = consecutive
            if (
                self._low_since is not None
                and now - self._low_since >= 6.0
            ):
                sustained = True
            if not sustained:
                self._stable_since = None
                self._stable_reported = False
                return self._result("holding", "fps_dip", previous)
            plateau = self._evaluate_rise(previous, now)
            if plateau is not None:
                return plateau
            if previous >= self.max_w:
                return self._result("recovering", "at_maximum", previous)
            if now - self._last_adjust_at < self._min_adjust_interval_s:
                return self._result("holding", "cooldown", previous)
            return self._run_control(
                previous,
                now,
                delta_fps=delta_fps,
                dt=dt,
                minimum_up=True,
                raw_ratio=True,
            )

        if self._plateau_active:
            self._clear_plateau()
        else:
            self._clear_rise_tracking()
        self._low_flags.clear()
        self._low_since = None

        if self._load_shifted(gpu):
            return self._hold("load_shift", previous)
        if not self._qualify_gameplay(gpu, now):
            self._stable_since = None
            self._stable_reported = False
            return self._result(
                "holding",
                "awaiting_gameplay",
                previous,
            )
        self._update_gameplay_baseline(gpu)

        if self._active_since is None:
            self._active_since = now
        if now - self._active_since < self._warmup_s:
            return self._result("warming", "warming", previous)
        if self._probe_floor_w is not None:
            unlock_fps = self.target_fps + max(
                8.0,
                min(12.0, self.target_fps * 0.20),
            )
            if self.fps >= unlock_fps:
                if self._floor_unlock_since is None:
                    self._floor_unlock_since = now
                elif now - self._floor_unlock_since >= self._floor_unlock_s:
                    self._probe_floor_w = max(
                        self.min_w,
                        self._probe_floor_w - 1,
                    )
                    self._floor_unlock_since = now
            else:
                self._floor_unlock_since = None
        return self._run_control(
            previous,
            now,
            delta_fps=delta_fps,
            dt=dt,
        )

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
        return self._hold(reason, self.setpoint)

    def snapshot(self):
        return AutoTdpDecision(
            setpoint=self.setpoint,
            state=self.state,
            reason=self.reason,
            changed=False,
            fps=self.fps,
            target_fps=self.target_fps,
        )
