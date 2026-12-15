"""Live tracking state machine (frame in -> overlay state out).

This is the streaming counterpart of the offline harness.  Frames are
sampled, warped and classified as they arrive; judgment counting runs
with a short lag (``lag_sec``) so the combo-break gate can see breaks
that complete slightly after the judgment word appears.  The overlay
therefore trails the game by roughly the lag, which is acceptable for
a points display and can be tuned down later.

Screen states: ``waiting`` (not playing), ``playing``, ``result``.
A new song (waiting -> playing after a result, or a manual reset)
clears the counters.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration
from .combo import combo_width, find_resets, near_reset
from .judgment import EventCounter, classify_frame, is_playing
from .result_reader import point_loss, read_counts


@dataclass
class Tracker:
    calibration: Calibration
    word_templates: dict
    digit_templates: dict
    result_label_template: np.ndarray  # PERFECT label from reference result
    lag_sec: float = 0.8
    threshold: float = 0.55

    state: str = "waiting"
    counter: EventCounter = field(default_factory=EventCounter)
    result: dict | None = None
    song: dict | None = None  # filled by jacket recognition (not yet)
    _samples: deque = field(default_factory=deque)  # (t, scores, width)
    _processed_until: float = -1.0
    _breaks_noted: set = field(default_factory=set)
    _last_result_check: float = 0.0
    _was_playing: bool = False

    def reset(self) -> None:
        self.state = "waiting"
        self.counter = EventCounter(threshold=self.threshold)
        self.result = None
        self._samples.clear()
        self._processed_until = -1.0
        self._breaks_noted.clear()
        self._was_playing = False

    # -- per-frame entry point -------------------------------------------
    def feed_frame(self, frame: np.ndarray, t: float | None = None) -> dict:
        t = time.monotonic() if t is None else t
        warped_half = self.calibration.warp(frame, scale=0.5)
        playing = is_playing(warped_half)

        if playing and not self._was_playing and self.state == "result":
            self.reset()  # next song started
        self._was_playing = playing

        if playing:
            self.state = "playing"
            self._samples.append(
                (t, classify_frame(warped_half, self.word_templates),
                 combo_width(warped_half))
            )
            self._process_lagged(t)
        elif self.state == "playing":
            self._flush()
            self.state = "waiting"

        if not playing and t - self._last_result_check >= 1.0:
            self._last_result_check = t
            self._check_result(frame)

        return self.snapshot()

    # -- judgment counting with combo gate -------------------------------
    def _process_lagged(self, now: float) -> None:
        horizon = now - self.lag_sec
        if horizon <= self._processed_until:
            return
        times = [s[0] for s in self._samples]
        widths = [s[2] for s in self._samples]
        resets = find_resets(times, widths)
        for r in resets:
            # FC/AP end on combo breaks, not on word detections.  Only
            # note breaks inside the processed window, once each.
            key = round(r, 2)
            if r <= horizon and key not in self._breaks_noted:
                self._breaks_noted.add(key)
                self.counter.note_combo_break()
        for t, scores, _ in self._samples:
            if self._processed_until < t <= horizon:
                scores = dict(scores)
                if not near_reset(t, resets):
                    scores["BAD"] -= 0.3
                    scores["MISS"] -= 0.3
                self.counter.feed(t, scores)
        self._processed_until = horizon
        # Drop samples that can no longer affect gate decisions.
        while self._samples and self._samples[0][0] < horizon - 2.0:
            self._samples.popleft()

    def _flush(self) -> None:
        if self._samples:
            self._process_lagged(self._samples[-1][0] + self.lag_sec + 1.0)

    # -- result screen ----------------------------------------------------
    def _check_result(self, frame: np.ndarray) -> None:
        warped = self.calibration.warp(frame, scale=1.0)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        # PERFECT label sits at a fixed position on the result screen.
        roi = gray[850:980, 240:560]
        score = float(
            cv2.matchTemplate(roi, self.result_label_template,
                              cv2.TM_CCOEFF_NORMED).max()
        )
        if score < 0.75:
            return
        counts = read_counts(warped, self.digit_templates)
        values = {label: c["value"] for label, c in counts.items()}
        if any(v is None for v in values.values()):
            return
        candidate = {
            "counts": values,
            "point_loss": point_loss(values),
            "min_score": min(c["min_score"] for c in counts.values()),
        }
        # The result screen is re-read every second; keep the most
        # confident read instead of letting a later, worse frame
        # (hand passing over, transition) overwrite it.
        if self.result is None or candidate["min_score"] > self.result["min_score"]:
            self.result = candidate
        self.state = "result"

    # -- overlay state ------------------------------------------------------
    def snapshot(self) -> dict:
        counts = dict(self.counter.counts)
        return {
            "state": self.state,
            "song": self.song,
            "ap_alive": self.counter.ap_alive,
            "fc_alive": self.counter.fc_alive,
            "counts": counts,
            "point_loss": point_loss(counts),
            "result": self.result,
        }
