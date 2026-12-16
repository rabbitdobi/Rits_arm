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
        return self.advance(target, source, dt, speed)

    def advance(self, target, source, dt, speed):
        step = speed * dt
        delta = target - self.value
        if source == "return":
            step = max(step, min(24.0, abs(delta) * min(1.0, dt / 0.078)))
        if abs(delta) <= step:
            self.value = target
            if source == "return":
                self.rejoining = False
        else:
            self.value += step if delta > 0 else -step
        return self.value, source


class AdaptiveContinuity(Continuity):
    """P7. Predict only with current image support, never on a hold."""

    def __init__(self):
        super().__init__()
        self.velocity = 0.0
        self.previous_measurement = None

    def update(self, t, measurement, confirmed=None, fallback=None):
        elapsed = t - self.time if self.time is not None else 0.0
        if elapsed > 0.1:
            self.velocity = 0.0
            self.previous_measurement = None
        old = self.value
        value, source = super().update(t, measurement, confirmed, fallback)
        self.previous_measurement = measurement
        if source == "hold":
            self.velocity = 0.0
        elif old is not None and 0 < elapsed <= 0.1:
            v = max(-240, min(240, (value - old) / elapsed))
            self.velocity = 0.6 * v + 0.4 * self.velocity
        return value, source

    def advance(self, target, source, dt, speed):
        delta = target - self.value
        if source == "return":
            # A second consistent depth reading allows faster catch-up.
            consistent = (
                self.previous_measurement is not None
                and abs(target - self.previous_measurement) <= 12
            )
            rate = 480 if consistent else 300
            step = min(
                24.0, max(rate * dt, abs(delta) * dt / (0.045 if consistent else 0.078))
            )
            if abs(delta) <= step:
                self.rejoining = False
                self.value = target
            else:
                self.value += step if delta > 0 else -step
        else:
            # Blend a bounded one-step forecast with the current candidate.
            prior = self.velocity * dt
            if prior * delta <= 0:
                prior = 0.0
            prior = max(-abs(delta), min(abs(delta), prior))
            gain = 0.88 if source == "akc" else 0.68
            gain += min(1.0, max(abs(self.velocity) / 120, (abs(delta) - 3) / 5)) * (
                1 - gain
            )
            change = prior + gain * (delta - prior)
            self.value += max(-speed * dt, min(speed * dt, change))
        return self.value, source
