"""Offline right elbow angle stream. No feedback to AKC or live control."""

from arm_akc import JOINTS, ray, xyz, flex


def current_angle(points, intr, last):
    if last is None:
        return None
    wrist = xyz(points.get(JOINTS[2]))
    if not wrist:
        return None
    joints = []
    for k, old in zip(JOINTS[:2], last[1:3]):
        direction = ray(points.get(k), intr)
        if not direction:
            return None
        joints.append(tuple(x * old[2] for x in direction))
    return flex(*joints, wrist)


class Continuity:
    def __init__(self):
        self.value = self.time = self.confirmed_at = None
        self.rejoining = False
        self.last_estimate = None
        self.measured_at = None

    def update(self, t, measurement, confirmed=None, fallback=None):
        """Return displayed angle and origin. Use recent measurements for short gaps."""
        if self.time is not None and t <= self.time:
            raise ValueError("Nonmonotonic time")
        dt = min(0.05, t - self.time) if self.time is not None else 0.0
        self.time = t
        anchor = self.measured_at
        if measurement is not None:
            self.measured_at = t
        if self.value is None:
            self.value = measurement
            return self.value, "waiting" if measurement is None else "measured"
        if measurement is not None:
            self.confirmed_at = None
            if not self.rejoining:
                self.value = measurement
                return self.value, "measured"
            target = measurement
            source = "return"
            speed = 240
        else:
            self.rejoining = True
            speed = 360
            if confirmed is not None:
                target = confirmed
                self.confirmed_at = t
                self.last_estimate = confirmed
                source = "akc"
            elif (
                fallback is not None
                and self.confirmed_at is not None
                and t - self.confirmed_at <= 0.1
                and abs(fallback - self.last_estimate) <= 8
            ):
                self.confirmed_at = None
                target = fallback
                source = "ray"
            else:
                self.confirmed_at = None
                if (
                    fallback is not None
                    and anchor is not None
                    and 0 < t - anchor <= 0.18
                    and abs(fallback - self.value) <= 12
                ):
                    target = fallback
                    source = "ray"
                else:
                    return self.value, "hold"
        step = speed * dt
        delta = target - self.value
        if measurement is not None:
            step = max(step, min(24.0, abs(delta) * min(1.0, dt / 0.078)))
        if abs(delta) <= step:
            self.value = target
            if measurement is not None:
                self.rejoining = False
        else:
            self.value += step if delta > 0 else -step
        return self.value, source
