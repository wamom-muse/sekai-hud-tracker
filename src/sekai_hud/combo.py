"""Combo-break detection from the combo display's ink width.

Reading the combo value itself turned out to be unreliable from the
hand-camera view (digit templates from the result screen do not match
the bolder play-screen digits well enough).  But BAD/MISS judgments
break the combo, and a break usually shrinks the combo display from
2-3 digits to 1 digit.  The bright-pixel width of the combo ROI is a
cheap, robust-enough signal for "a break just happened".

The harness uses this as a gate: BAD/MISS word detections are only
trusted near a combo break, which removes most MISS false positives
(note shapes matching the MISS template).  Measured effect on the
reference recording: MISS 63 -> 17 detections (truth 8), estimated
point loss 252 -> 121 (truth 90).

Known limits: breaks from a combo below 10 do not shrink the display,
and lane lines / skill effects entering the ROI add width noise, so
the width series is median-smoothed before drop detection.
"""

from __future__ import annotations

import cv2
import numpy as np

# Combo digit ROI on half-size (1194x834) warped frames.
COMBO_ROI = (335, 425, 880, 1120)  # y0, y1, x0, x1


def combo_width(warped_half: np.ndarray) -> int:
    """Width in px of the bright combo digits, 0 when not visible."""
    y0, y1, x0, x1 = COMBO_ROI
    roi = warped_half[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = gray > 170
    cols = np.where(mask.sum(axis=0) > 8)[0]
    if len(cols) <= 5:
        return 0
    return int(cols.max() - cols.min())


def find_resets(
    times: list[float],
    widths: list[int],
    drop_px: int = 45,
    lookback_samples: int = 15,
    min_interval_sec: float = 1.0,
) -> list[float]:
    """Times at which the smoothed combo width drops sharply.

    ``lookback_samples`` is in samples (15 samples = 0.5s at the
    harness's 30fps sampling).  The returned time is when the drop
    has completed, slightly after the breaking judgment itself.
    """
    if not widths:
        return []
    w = np.asarray(widths, dtype=float)
    smoothed = np.array(
        [np.median(w[max(0, i - 4) : i + 5]) for i in range(len(w))]
    )
    resets: list[float] = []
    for i in range(lookback_samples, len(smoothed)):
        if smoothed[i - lookback_samples] - smoothed[i] >= drop_px:
            if not resets or times[i] - resets[-1] > min_interval_sec:
                resets.append(times[i])
    return resets


def near_reset(t: float, resets: list[float], window_sec: float = 0.7) -> bool:
    return any(abs(t - r) <= window_sec for r in resets)
