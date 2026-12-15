"""Rank-match recognition: rank screen, live diff bar, result screen.

Measured from a direct-capture recording (Mr. Showtime MASTER,
ダイヤモンド クラス1, WIN 4460-4455, counts 1476/16/0/0/5).
Coordinates are canonical 2388x1668.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RANK_NAMES = ["ブロンズ", "シルバー", "ゴールド", "プラチナ",
              "ダイヤモンド", "マスター"]

_TPL: dict[str, np.ndarray] = {}


def _tpl(name: str) -> np.ndarray | None:
    if name not in _TPL:
        p = Path(__file__).parent / "templates" / name
        _TPL[name] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) \
            if p.exists() else None
    return _TPL.get(name)


def read_rank(warped: np.ndarray) -> dict | None:
    """Rank name/class/stars from the rank-match top screen."""
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    # Gate: teal マッチング button bottom-centre.
    btn = hsv[1500:1610, 1020:1370]
    teal = ((btn[:, :, 0] > 75) & (btn[:, :, 0] < 95)
            & (btn[:, :, 1] > 100) & (btn[:, :, 2] > 150))
    if float(teal.mean()) < 0.25:
        return None
    roi = hsv[650:820, 1150:1800]
    feat = roi[:, :, 1]
    best_name, best_score = None, 0.0
    for i, name in enumerate(RANK_NAMES):
        tpl = _tpl(f"rank_name_{i}.png")
        if tpl is None or tpl.shape[1] > feat.shape[1]:
            continue
        score = float(cv2.matchTemplate(feat, tpl,
                                        cv2.TM_CCOEFF_NORMED).max())
        if score > best_score:
            best_name, best_score = name, score
    if best_name is None or best_score < 0.55:
        return None
    # Class digit after クラス (grey text ~x1380-1430, y790-850).
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    cls_roi = cv2.normalize(255 - gray[790:870, 1300:1420], None, 0, 255, cv2.NORM_MINMAX)
    scores: dict[str, float] = {}
    for d in "12345":
        best = 0.0
        for name in (f"room_digit_{d}.png", f"class_digit_{d}_44.png",
                     f"class_digit_{d}_52.png"):
            tpl = _tpl(name)
            if tpl is None or tpl.shape[0] > cls_roi.shape[0] \
                    or tpl.shape[1] > cls_roi.shape[1]:
                continue
            best = max(best, float(cv2.matchTemplate(
                cls_roi, tpl, cv2.TM_CCOEFF_NORMED).max()))
        scores[d] = best
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    cls_digit, cls_score = ranked[0]
    # Ambiguous reads (2 read as 1 through the camera) must not
    # overwrite a previously known class.
    if cls_score - ranked[1][1] < 0.08:
        cls_digit, cls_score = None, 0.0
    # Filled note icons (purple) out of five.
    stars = 0
    for cx in [1225, 1310, 1395, 1480, 1565]:
        icon = hsv[890:970, cx - 40:cx + 40]
        purple = ((icon[:, :, 0] > 135) & (icon[:, :, 0] < 165)
                  & (icon[:, :, 1] > 80))
        if float(purple.mean()) > 0.18:
            stars += 1
    return {"name": best_name,
            "class": int(cls_digit) if cls_digit and cls_score > 0.45 else None,
            "stars": stars, "score": round(best_score, 3)}


def diff_offset(warped_half: np.ndarray) -> float | None:
    """YOU/RIVAL bar boundary offset, from a half-size warped frame.

    Positive when the orange (YOU) side extends past centre.
    Returns None when the bar is not on screen.  Only the top-left
    corner is examined, so this is cheap enough for every frame.
    """
    hsv = cv2.cvtColor(warped_half, cv2.COLOR_BGR2HSV)
    band = hsv[40:65, 125:475]  # canonical y80-130, x250-950
    orange = ((band[:, :, 0] > 8) & (band[:, :, 0] < 28)
              & (band[:, :, 1] > 120))
    blue = ((band[:, :, 0] > 90) & (band[:, :, 0] < 105)
            & (band[:, :, 1] > 120))
    if orange.sum() < 400 or blue.sum() < 400:
        return None
    # Majority columns only: background colours in the band otherwise
    # stretch the boundary to the edges (graph saturating).
    oc = np.where(orange.mean(axis=0) > 0.5)[0]
    bc = np.where(blue.mean(axis=0) > 0.5)[0]
    if len(oc) == 0 or len(bc) == 0:
        return None
    boundary = (oc.max() + bc.min()) / 2 + 125  # half-size x
    centre = 263  # canonical 526; 0 often read as -1 at 265
    return float(boundary - centre)


RESULT_ROWS = [493, 633, 773, 913, 1053]
LABELS = ["PERFECT", "GREAT", "GOOD", "BAD", "MISS"]


def read_rank_result(warped: np.ndarray,
                     digit_templates: dict) -> dict | None:
    """WIN/LOSE + own (left) counts from the rank result screen."""
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    top = hsv[0:230]
    orange = float(((top[:, 0:1100, 0] > 8) & (top[:, 0:1100, 0] < 28)
                    & (top[:, 0:1100, 1] > 100)).mean())
    blue = float(((top[:, 1300:2388, 0] > 90) & (top[:, 1300:2388, 0] < 105)
                  & (top[:, 1300:2388, 1] > 100)).mean())
    if orange < 0.3 or blue < 0.3:
        return None
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    white = np.where(gray > 200, 255, 0).astype(np.uint8)
    outcome = None
    # DRAW shows on both banners.  The WIN template also matches a
    # DRAW banner, so compare scores instead of checking in order.
    draw_score = 0.0
    draw_tpl = _tpl("rank_draw.png")
    if draw_tpl is not None:
        draw_score = min(
            float(cv2.matchTemplate(roi, draw_tpl,
                                    cv2.TM_CCOEFF_NORMED).max())
            for roi in (white[40:210, 150:900], white[40:210, 1500:2300]))
    if True:
        # Compare both: the WIN template can score >0.55 on a LOSE
        # banner through the camera, so first-match wins is wrong.
        scores = {}
        for label, tpl_name in [("WIN", "rank_win.png"),
                                ("LOSE", "rank_lose.png")]:
            tpl = _tpl(tpl_name)
            if tpl is None:
                continue
            scores[label] = float(cv2.matchTemplate(
                white[40:210, 150:800], tpl, cv2.TM_CCOEFF_NORMED).max())
        if draw_score > 0.45 and draw_score >= max(
                scores.values(), default=0) - 0.1:
            outcome = "DRAW"
        elif scores:
            best = max(scores, key=scores.get)
            if scores[best] > 0.55:
                outcome = best
    if outcome is None:
        return None
    counts: dict[str, int] = {}
    min_score = 1.0
    for label, ry in zip(LABELS, RESULT_ROWS):
        value = 0
        for i in range(4):
            cx = 850 + i * 48
            roi = gray[ry - 12:ry + 72, cx - 10:cx + 52]
            scores: dict[str, float] = {}
            for d in "0123456789":
                best = 0.0
                for suffix in ("", "b"):
                    tpl = _tpl(f"rank_digit_{d}{suffix}.png")
                    if tpl is not None:
                        best = max(best, float(cv2.matchTemplate(
                            roi, tpl, cv2.TM_CCOEFF_NORMED).max()))
                for t in digit_templates.get(d, []):
                    for sc in (1.25, 1.4):
                        tt = cv2.resize(t, None, fx=sc, fy=sc)
                        if tt.shape[0] > roi.shape[0] or tt.shape[1] > roi.shape[1]:
                            continue
                        best = max(best, float(cv2.matchTemplate(
                            roi, tt, cv2.TM_CCOEFF_NORMED).max()))
                scores[d] = best
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            value = value * 10 + int(ranked[0][0])
            min_score = min(min_score, ranked[0][1])
        counts[label] = value
    return {"outcome": outcome, "counts": counts,
            "min_score": round(min_score, 3)}
