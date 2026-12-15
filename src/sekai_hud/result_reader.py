"""Read the solo result screen (judgment counts) from a warped frame.

Digit templates are built from a reference result screenshot whose values
the user supplies once (their own screenshot + the numbers on it).  This
avoids bundling game assets and adapts to the exact font rendering.
Each digit cell is then matched with a small search window, which absorbs
the ~10px residual misalignment of the camera calibration.
"""

from __future__ import annotations

import cv2
import numpy as np

# Layout of the count column in canonical (2388x1668) coordinates,
# measured from a reference screenshot.  Rows are the top y of each
# 45px-tall digit cell; cells are 30px wide starting at CELL_X.
ROW_Y = {"PERFECT": 905, "GREAT": 985, "GOOD": 1065, "BAD": 1145, "MISS": 1225}
CELL_X = [565, 595, 625, 655]
CELL_W, CELL_H = 30, 45
SEARCH = 15  # px of slack around each cell when matching


def _cell(img: np.ndarray, y: int, x: int) -> np.ndarray:
    return img[y : y + CELL_H, x : x + CELL_W]


def build_digit_templates(
    reference_result: np.ndarray, known_counts: dict[str, str]
) -> dict[str, list[np.ndarray]]:
    """Extract digit templates from a reference result screenshot.

    ``known_counts`` maps each label to its 4-digit string as shown,
    e.g. ``{"PERFECT": "1134", "GREAT": "0048", ...}``.
    Digits that never appear in the reference cannot be read later;
    pick a reference whose numbers cover as many digits as possible.
    """
    gray = cv2.cvtColor(reference_result, cv2.COLOR_BGR2GRAY)
    templates: dict[str, list[np.ndarray]] = {}
    for label, y in ROW_Y.items():
        digits = known_counts[label]
        if len(digits) != 4:
            raise ValueError(f"{label}: expected 4 digits, got {digits!r}")
        for digit, x in zip(digits, CELL_X):
            templates.setdefault(digit, []).append(_cell(gray, y, x))
    return templates


# Expected position of the PERFECT label template in canonical coords.
LABEL_POS = (280, 880)


def label_offset(gray: np.ndarray,
                 label_template: np.ndarray | None) -> tuple[int, int]:
    """Calibration residual from the PERFECT label position.

    Anchoring the digit cells to the label absorbs shifts larger than
    the per-cell search window (a shifted read once turned 545 into
    646).  Returns (dx, dy), clamped to +-80px.
    """
    if label_template is None:
        return 0, 0
    roi = gray[800:1050, 200:700]
    res = cv2.matchTemplate(roi, label_template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < 0.6:
        return 0, 0
    dx = loc[0] + 200 - LABEL_POS[0]
    dy = loc[1] + 800 - LABEL_POS[1]
    return max(-80, min(80, dx)), max(-80, min(80, dy))


def read_counts(
    warped: np.ndarray,
    templates: dict[str, list[np.ndarray]],
    label_template: np.ndarray | None = None,
) -> dict[str, dict]:
    """Read all five counts from a warped (canonical-size) result frame.

    Returns ``{label: {"value": int, "digits": str, "min_score": float}}``.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    dx, dy = label_offset(gray, label_template)
    result: dict[str, dict] = {}
    for label, y in ROW_Y.items():
        y += dy
        digits = ""
        scores = []
        for x in CELL_X:
            x += dx
            roi = gray[y - SEARCH : y + CELL_H + SEARCH, x - SEARCH : x + CELL_W + SEARCH]
            best_digit, best_score = "?", -1.0
            for digit, tmpls in templates.items():
                for tmpl in tmpls:
                    score = float(cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED).max())
                    if score > best_score:
                        best_digit, best_score = digit, score
            digits += best_digit
            scores.append(best_score)
        result[label] = {
            "value": int(digits) if digits.isdigit() else None,
            "digits": digits,
            "min_score": round(min(scores), 3),
        }
    return result


# Rank-match style point loss, as used for the overlay's "lost points".
POINT_LOSS = {"GREAT": 1, "GOOD": 2, "BAD": 3, "MISS": 3}


# Rank-match score weights.
RANK_SCORE = {"PERFECT": 3, "GREAT": 2, "GOOD": 1, "BAD": 0, "MISS": 0}


def rank_score(counts: dict[str, int]) -> int:
    return sum(RANK_SCORE[label] * counts.get(label, 0) for label in RANK_SCORE)


def is_all_perfect(counts: dict[str, int]) -> bool:
    return all(counts.get(label, 0) == 0
               for label in ("GREAT", "GOOD", "BAD", "MISS"))


def is_full_combo(counts: dict[str, int]) -> bool:
    return all(counts.get(label, 0) == 0 for label in ("GOOD", "BAD", "MISS"))


def point_loss(counts: dict[str, int]) -> int:
    return sum(POINT_LOSS[label] * counts.get(label, 0) for label in POINT_LOSS)
