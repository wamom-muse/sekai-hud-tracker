"""Real-time judgment event detection (baseline, known to be approximate).

The judgment word (PERFECT / GREAT / GOOD / BAD / MISS) is shown briefly
at a fixed position in the centre of the screen and is frequently crossed
by long-note trails.  Counting appearances therefore cannot reproduce the
exact counts -- that is what the result screen is for.  This detector's
job is the live display: AP/FC continuation state and an approximate
point loss, corrected at the result screen.

Baseline method: word templates taken from the result-screen labels
(same typeface, scaled to play-screen size), matched in a small ROI
around the judgment position on half-size warped frames.
Measured accuracy on the reference recording is in the README; the main
known weakness is MISS false positives from note shapes.
"""

from __future__ import annotations

import cv2
import numpy as np

LABELS = ["PERFECT", "GREAT", "GOOD", "BAD", "MISS"]

# Label bounding boxes in the reference result screenshot (canonical size).
_LABEL_BOXES = {
    "PERFECT": (880, 950, 280, 505),
    "GREAT": (965, 1035, 280, 460),
    "GOOD": (1055, 1125, 280, 440),
    "BAD": (1145, 1210, 280, 400),
    "MISS": (1230, 1300, 280, 425),
}

# Judgment ROI on half-size (1194x834) warped frames.
ROI = (440, 560, 430, 770)  # y0, y1, x0, x1


def build_word_templates(reference_result: np.ndarray) -> dict[str, np.ndarray]:
    """Word templates from the result labels, scaled for half-size frames.

    Result labels are ~1/1.6 the height of the play-screen judgment word,
    and frames are warped at half size, hence the 0.8 factor.
    """
    gray = cv2.cvtColor(reference_result, cv2.COLOR_BGR2GRAY)
    templates = {}
    for label, (y0, y1, x0, x1) in _LABEL_BOXES.items():
        templates[label] = cv2.resize(gray[y0:y1, x0:x1], None, fx=0.8, fy=0.8)
    return templates


def classify_frame(
    warped_half: np.ndarray, templates: dict[str, np.ndarray]
) -> dict[str, float]:
    """Template-match scores for every judgment word in one frame.

    A colour gate was tried and rejected: camera exposure washes the
    judgment colours out and the cyan FAST label / note trails leak into
    the stroke mask, which turned GREAT detections into GOOD ones.
    """
    y0, y1, x0, x1 = ROI
    roi = cv2.cvtColor(warped_half[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return {
        label: float(cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED).max())
        for label, tmpl in templates.items()
    }


def is_playing(warped_half: np.ndarray) -> bool:
    """Heuristic play-screen gate: the green SCORE bar at top-left.

    Present only during play (not on select / loading / result screens),
    which suppresses judgment false positives outside a song.  The bar
    is short at the very start of a song, so the first notes may be
    gated out; acceptable for the baseline, noted in the README.
    """
    bar = warped_half[25:60, 120:340].astype(np.int16)
    green = (bar[:, :, 1] > 150) & (bar[:, :, 1] - bar[:, :, 2] > 40)
    return int(green.sum()) > 100


class EventCounter:
    """Turn per-sample label scores into judgment events.

    A sample is labelled when the best word clears ``threshold`` and beats
    the runner-up by ``margin``.  An event fires when the label changes,
    with a refractory period so one long display is not counted repeatedly.

    AP/FC state is deliberately more conservative than the counts: a
    single weak detection must not declare "AP over" on stream.  AP ends
    only on a confirmed GREAT-or-worse (``ap_confirm_samples`` consecutive
    samples of the same label clearing a higher bar) or on a combo break.
    FC ends only on a combo break (``note_combo_break``), never on a
    BAD/MISS word detection alone -- combo state is the ground truth
    for FC, and word templates false-fire on note shapes.
    """

    def __init__(self, threshold: float = 0.55, margin: float = 0.03,
                 refractory_samples: int = 4,
                 ap_threshold: float = 0.60, ap_margin: float = 0.05,
                 ap_confirm_samples: int = 2):
        self.threshold = threshold
        self.margin = margin
        self.refractory = refractory_samples
        self.ap_threshold = ap_threshold
        self.ap_margin = ap_margin
        self.ap_confirm_samples = ap_confirm_samples
        self.counts = {label: 0 for label in LABELS}
        self.events: list[tuple[float, str]] = []
        self.ap_alive = True
        self.fc_alive = True
        self._prev: str | None = None
        self._last_event_sample = -10**9
        self._sample = 0
        self._ap_streak_label: str | None = None
        self._ap_streak = 0

    def note_combo_break(self) -> None:
        """A combo break ends both AP and FC, whatever the words said."""
        self.ap_alive = False
        self.fc_alive = False

    def feed(self, t: float, scores: dict[str, float]) -> str | None:
        self._sample += 1
        best = max(scores, key=scores.get)
        runner_up = sorted(scores.values())[-2]
        label = best if scores[best] >= self.threshold and scores[best] - runner_up >= self.margin else None
        fired = None
        if (
            label is not None
            and label != self._prev
            and self._sample - self._last_event_sample >= self.refractory
        ):
            self.counts[label] += 1
            self.events.append((round(t, 2), label))
            self._last_event_sample = self._sample
            fired = label
        if label is not None:
            self._prev = label
        # Conservative AP confirmation, independent of event counting.
        if (
            best != "PERFECT"
            and scores[best] >= self.ap_threshold
            and scores[best] - runner_up >= self.ap_margin
        ):
            if best == self._ap_streak_label:
                self._ap_streak += 1
            else:
                self._ap_streak_label = best
                self._ap_streak = 1
            if self._ap_streak >= self.ap_confirm_samples:
                self.ap_alive = False
        else:
            self._ap_streak_label = None
            self._ap_streak = 0
        return fired
