"""Record the aligned D455 depth image of every frame, for offline analysis.

Written in a background thread so compression never stalls the control loop. Frames are
halved in each direction (every second pixel, 320x240 from 640x480) and saved in chunks:
<stem>.depthrec-000.npz, -001, ... each holding

  depth         uint16 (N, H, W)   raw Z16 units; metres = depth * meters_per_unit
  timestamp_ms  float64 (N,)        same clock as timestamp_ms in the other logs
  frame_index   int64 (N,)
  meters_per_unit, decimate         scalars (pixel (u, v) here = (u, v) * decimate in color)

Intrinsics are in <stem>.depth.json (full resolution: divide fx, fy, ppx, ppy by decimate).
If the writer falls behind, frames are dropped (counted), never queued without limit.

A chunk is written as <name>.npz.part and renamed when complete, so ./demo.sh upload
(which looks for *.npz) never sees a half-written file. close() never blocks: the writer
thread is not a daemon, so Python finishes the last chunk after the arm's own shutdown
(motor hold) has run.
"""

import os
import queue
import sys
import threading
from pathlib import Path

import numpy as np

CHUNK_FRAMES = 150   # ~15 s at 10 Hz, about 5-10 MB compressed
QUEUE_FRAMES = 300


class DepthRecorder:
    def __init__(self, stem, meters_per_unit, decimate=2, chunk_frames=CHUNK_FRAMES, created_paths=None):
        self.stem = Path(stem).with_suffix("")  # fingers-<time>.csv -> fingers-<time>
        self.scale = float(meters_per_unit)
        self.decimate = int(decimate)
        self.chunk_frames = int(chunk_frames)
        self.created_paths = created_paths if created_paths is not None else []
        self.queue = queue.Queue(maxsize=QUEUE_FRAMES)
        self.stopping = threading.Event()
        self.recorded = self.dropped = self.chunks = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, name="depth-recorder", daemon=False)
        self.thread.start()

    def add(self, raw, timestamp_ms, frame_index):
        """Queue one aligned depth frame (copied, decimated). Never blocks."""
        if raw is None or self.error is not None or self.stopping.is_set():
            return
        d = self.decimate
        try:
            self.queue.put_nowait((np.ascontiguousarray(raw[::d, ::d]), float(timestamp_ms), int(frame_index)))
        except queue.Full:
            self.dropped += 1

    def _write(self, frames):
        final = self.stem.with_name(f"{self.stem.name}.depthrec-{self.chunks:03d}.npz")
        part = final.with_name(final.name + ".part")
        if final.exists():
            raise FileExistsError(final)
        try:
            with part.open("xb") as f:
                np.savez_compressed(f, depth=np.stack([x[0] for x in frames]),
                                    timestamp_ms=np.array([x[1] for x in frames], dtype=np.float64),
                                    frame_index=np.array([x[2] for x in frames], dtype=np.int64),
                                    meters_per_unit=np.float64(self.scale),
                                    decimate=np.int64(self.decimate))
            os.rename(part, final)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        self.created_paths.append(final)
        self.chunks += 1
        self.recorded += len(frames)

    def _run(self):
        frames = []
        while True:
            try:
                item = self.queue.get(timeout=.2)
            except queue.Empty:
                item = None if self.stopping.is_set() else ...
            if item is ...:
                continue
            try:
                if item is not None:
                    frames.append(item)
                if frames and (item is None or len(frames) >= self.chunk_frames):
                    if self.error is None:
                        self._write(frames)
                    frames = []
            except Exception as error:  # reported at the end; recording must not stop control
                self.error = error
                frames = []
            if item is None:
                break
        print(f"Depth images: {self.recorded} frames in {self.chunks} files, {self.dropped} dropped"
              + (f"; ERROR {self.error}" if self.error else ""), file=sys.stderr)

    def close(self):
        """Stop taking frames; the writer drains the queue and exits on its own. Never blocks."""
        self.stopping.set()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass  # the writer sees `stopping` once the queue is empty

    def finish(self, timeout=None):
        """Close and wait for the writer (tests and offline use)."""
        self.close()
        self.thread.join(timeout)
        return self.recorded, self.dropped, self.chunks, self.error
