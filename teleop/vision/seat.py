"""Tell the operator to move forward after sliding back out of the picture.

The operator sits side-on to the camera and faces the robot, on the right of the mirrored picture. The first
tester (2026-12-24 19:48) slid back from 0.33 to 0.08 of the picture's width and noticed nothing. Over the
nine runs of that day the arm followed about 90% of the time with the shoulder at 0.24-0.36, 55% below 0.18.
Display only: the arm does not know about it.
"""
BACK, GOOD = 0.24, 0.27     # right shoulder across the mirrored picture: too far back below, good again above
AFTER_S = 1.0               # leaning back for a moment is fine
MIX_S = 0.5                 # smoothing


class Seat:
    def __init__(self):
        self.x = self.last = self.since = None
        self.back = False

    def update(self, arm, seconds):
        """True while the operator should move forward. Without a visible shoulder: as it was last seen."""
        if self.last is not None and seconds < self.last:      # a new run
            self.__init__()
        dt, self.last = 0.0 if self.last is None else seconds - self.last, seconds
        point = ((arm or {}).get("points") or {}).get("Right_Shoulder") or {}
        if point.get("visible") and point.get("image_x") is not None and arm.get("operator") != "other person":
            x = 1 - point["image_x"]
            self.x = x if self.x is None else self.x + min(1.0, dt / MIX_S) * (x - self.x)
        if self.x is None:
            return False
        if self.x >= (GOOD if self.back else BACK):
            self.since, self.back = None, False
        elif self.since is None:
            self.since = seconds
        elif seconds - self.since >= AFTER_S:
            self.back = True
        return self.back
