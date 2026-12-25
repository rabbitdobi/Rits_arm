"""Draw and record the mirror dashboard in a background thread.

Drawing the panel and encoding the video took 20 of the 94 ms of every loop on the lab
laptop (2026-12-22 18:41 run) although the arm control needs neither. The loop now hands
over the camera image and a copy of what the panel shows, and goes on. Only the newest
frame waits: when drawing falls behind, display frames are skipped, never queued (the
video holds the previous picture, so its timing stays right).

The window and its keys stay in the main thread: OpenCV windows need that, and S (stop)
must never wait for drawing. If the picture stops updating (drawing failed, encoder stuck),
the operator no longer sees what the arm does: `trouble()` says so and the main loop stops
the arm. A recording error alone only ends the recording.
"""

import copy
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from mirror_view import render_mirror

PLAIN = ("state", "reason", "fault", "view_issue", "not_before", "last_frame", "view_distance",
         "tired", "edge")
COPIED = ("joints", "view_verdicts", "catching_up", "limits", "absolute", "home", "ranges",
          "floor", "ceiling", "goal", "present", "blocked", "lift")


def snapshot(live):
    """Copy what the panel reads, so that drawing never sees a half-updated controller."""
    view = {n: getattr(live, n) for n in PLAIN}
    for n in COPIED:
        value = getattr(live, n)
        view[n] = None if value is None else type(value)(value)
    view["hand_status"] = getattr(live, "hand_status", None)
    view["guide_view"] = getattr(live, "guide_view", None)       # made anew every frame
    view["wrist_fixed"] = getattr(live, "wrist_fixed", None)
    view["model"] = copy.copy(getattr(live, "model", None))      # with the hand as it is now
    return SimpleNamespace(**view)


def draw(job):
    image = job["image"] if job["mirrored"] else cv2.flip(job["image"], 1)
    if job["roi"] is not None:
        # Zoom box on the mirrored view: green = hand in the crop, yellow = found by a
        # full-frame scan, red = not found.
        (x0, y0, side), source = job["roi"]
        x0 = image.shape[1] - x0 - side
        colour = {"crop": (90, 220, 90), "full": (40, 200, 240)}.get(source, (60, 60, 230))
        image = image.copy()
        cv2.rectangle(image, (x0, y0), (x0 + side, y0 + side), colour, 2)
    live = job["live"]
    if getattr(live, "guide_view", None) is not None and job["view"] != "Pose":
        from play_window import render_play
        return render_play(image, job["arm"], live, job["fps"], job["elapsed_ms"], job["filtered"], job["recording"])
    return render_mirror(image, job["arm"], live, job["fps"], job["elapsed_ms"],
                         job["filtered"], job["view"], job["recording"])


STALE_S = 2.0   # no new picture for this long while frames are waiting: the view is not live


def notice(text, picture=None):
    """Picture made by the main loop itself: before the first drawing, or when drawing fails."""
    out = np.zeros((608, 1184, 3), np.uint8) if picture is None else picture.copy()
    cv2.rectangle(out, (0, 270), (out.shape[1], 330), (40, 40, 200) if picture is not None else (34, 29, 24), -1)
    cv2.putText(out, text, (24, 309), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class DashboardThread:
    def __init__(self, open_recorder=None):
        """open_recorder(size) -> VideoRecorder, called in the thread for the first picture."""
        self.open_recorder = open_recorder
        self.condition = threading.Condition()
        self.job = self.picture = self.error = None
        self.stopping = False
        self.submitted = self.drawn = self.skipped = 0
        self.draw_ms = []
        self.waiting_since = None     # first frame handed over since the last finished picture
        self.recording = open_recorder is not None
        # Not a daemon: Python waits for it at exit, so the video is always finished, but
        # only after the arm's own shutdown (motor hold) has run.
        self.thread = threading.Thread(target=self._run, name="dashboard", daemon=False)
        self.thread.start()

    def submit(self, image, arm, live, fps, elapsed_ms, filtered, view, mirrored=False, roi=None):
        """Hand over one frame. Never waits for drawing. image and arm must not change later."""
        job = dict(image=image, arm=arm, live=snapshot(live), fps=fps, elapsed_ms=elapsed_ms,
                   filtered=filtered, view=view, mirrored=mirrored, roi=roi,
                   recording=self.recording)
        with self.condition:
            if self.waiting_since is None:
                self.waiting_since = time.monotonic()
            self.submitted += 1
            self.skipped += self.job is not None
            self.job = job
            self.condition.notify_all()

    def latest(self, wait_s=0.0):
        """Newest picture not returned before, or None."""
        with self.condition:
            if wait_s:
                self.condition.wait_for(lambda: self.picture is not None or self.error is not None, wait_s)
            picture, self.picture = self.picture, None
            return picture

    def trouble(self):
        """Why the picture on screen cannot be trusted, or None. Never raises: S must get through."""
        with self.condition:
            if self.error is not None:
                return "Display failed"
            if self.waiting_since is not None and time.monotonic() - self.waiting_since > STALE_S:
                return "Display not updating"
            return None

    def _run(self):
        recorder = None
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.job is not None or self.stopping)
                    job, self.job = self.job, None
                if job is None:
                    return
                start = time.perf_counter()
                picture = draw(job)
                with self.condition:
                    self.picture = picture     # shown even if the encoder is slow
                    self.drawn += 1
                    self.waiting_since = None if self.job is None else time.monotonic()
                    self.condition.notify_all()
                # Nobody is filmed before they agreed to it on the welcome page: the video is black meanwhile. It must
                # go on: made up for afterwards, a minute of pages took 3 s and more, and the arm was stopped
                # ("Display not updating", 2026-12-25 13:25).
                film = picture
                if getattr(job["live"].guide_view, "step", None) == "welcome":
                    film = np.zeros_like(picture)
                if self.recording:
                    try:
                        if recorder is None:
                            height, width = picture.shape[:2]
                            recorder = self.open_recorder((width, height))
                        recorder.write(film, job["elapsed_ms"])
                    except Exception as error:
                        self.recording = False
                        print(f"VIDEO INCOMPLETE: recording stopped: {error}", file=sys.stderr)
                with self.condition:
                    self.draw_ms.append((time.perf_counter() - start) * 1000)
        except Exception as error:
            print(f"Dashboard drawing failed: {error!r}", file=sys.stderr)
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            if recorder is not None:
                try:
                    recorder.close()
                except Exception as error:
                    self.recording = False
                    print(f"VIDEO INCOMPLETE: {error}", file=sys.stderr)
                if self.recording and self.error is None:
                    print("Video finished.", file=sys.stderr)

    def close(self):
        """Finish the waiting frame and the video in the background. Never blocks."""
        with self.condition:
            self.stopping = True
            self.condition.notify_all()

    def summary(self):
        with self.condition:
            times = sorted(self.draw_ms)
            if not times:
                return "Dashboard thread: nothing drawn"
            return (f"Dashboard thread: {self.drawn} drawn, {self.skipped} skipped, "
                    f"{times[len(times) // 2]:.0f}/{times[int(.9 * (len(times) - 1))]:.0f} ms "
                    "median/p90 (outside the loop)")
