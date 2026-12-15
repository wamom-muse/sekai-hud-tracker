"""Bundled recognition templates.

Judgment-word and digit templates are small grayscale crops extracted
once from a reference result screenshot, so users do not have to supply
``--result-ref`` / ``--known-counts`` at startup.  (Rendered text with a
generic font was tried first and matched far too weakly.)

Known gap: digit templates for 5 and 7 are missing because neither
appeared in the reference screenshot.  Result counts containing those
digits will be misread until a reference containing them is extracted.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_DIR = Path(__file__).parent / "templates"
LABELS = ["PERFECT", "GREAT", "GOOD", "BAD", "MISS"]


def _load(name: str) -> np.ndarray:
    img = cv2.imread(str(_DIR / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"bundled template missing: {name}")
    return img


def word_templates() -> dict[str, np.ndarray]:
    return {label: _load(f"word_{label}.png") for label in LABELS}


def digit_templates() -> dict[str, list[np.ndarray]]:
    templates: dict[str, list[np.ndarray]] = {}
    for path in sorted(_DIR.glob("digit_*.png")):
        digit = path.stem.removeprefix("digit_").split("_")[0]
        templates.setdefault(digit, []).append(_load(path.name))
    return templates


def result_label_template() -> np.ndarray:
    return _load("result_label.png")
