"""Private-room ID recognition on the MATCHING screen.

The room ID is five dark digits on a white pill at bottom-centre.
Result-screen digit templates do not match this font, so rendered
DejaVu Sans digit templates are bundled instead (measured: all five
digits of a real screenshot classified correctly with margin).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Digit cell left edges / top in canonical (2388x1668) coordinates,
# measured from a MATCHING screenshot (ID 32407).
CELL_X = [1225, 1253, 1280, 1307, 1336]
CELL_Y = 1490
SEARCH = 12

_TEMPLATES: dict[str, np.ndarray] | None = None


def _templates() -> dict[str, np.ndarray]:
    global _TEMPLATES
    if _TEMPLATES is None:
        here = Path(__file__).parent / "templates"
        _TEMPLATES = {}
        for d in "0123456789":
            img = cv2.imread(str(here / f"room_digit_{d}.png"),
                             cv2.IMREAD_GRAYSCALE)
            if img is not None:
                _TEMPLATES[d] = img
    return _TEMPLATES


def recognize_room_id(warped_canonical: np.ndarray) -> str | None:
    """Return the 5-digit room ID, or None if not on that screen."""
    gray = cv2.cvtColor(warped_canonical, cv2.COLOR_BGR2GRAY)
    # Gate on the white ID pill so other screens cannot match.
    pill = gray[1475:1550, 1060:1400]
    if float((pill > 140).mean()) < 0.55:
        return None
    digits = ""
    for cx in CELL_X:
        roi = 255 - gray[CELL_Y - SEARCH:CELL_Y + 65 + SEARCH,
                         cx - SEARCH:cx + 36 + SEARCH]
        roi = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX)
        scores = {}
        for d, tpl in _templates().items():
            scores[d] = float(
                cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED).max())
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if ranked[0][1] < 0.55:
            return None
        digits += ranked[0][0]
    return digits
