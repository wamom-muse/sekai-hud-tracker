"""Camera-to-screen calibration.

The stream layout is a hand camera (Continuity Camera) showing the iPad.
Recognition therefore works on "the iPad screen as seen by the camera".
Calibration finds the screen rectangle once, using the game's title screen:

1. Take a screenshot of the title screen on the iPad (reference image).
2. Capture one camera frame showing the same title screen.
3. Match SIFT features between the two and estimate a homography.
4. Warp every camera frame into iPad screenshot coordinates, where all
   UI elements sit at fixed positions (fixed ROIs from then on).

The reference screenshot contains the player's user ID in the corners,
so corner regions are masked out before feature extraction, and only the
resulting homography (a 3x3 matrix) is ever saved -- never the image.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# iPad screenshot size the whole pipeline is normalised to.
CANONICAL_W = 2388
CANONICAL_H = 1668


@dataclass
class Calibration:
    """Homography mapping iPad screenshot coordinates to camera pixels."""

    homography: np.ndarray  # 3x3, canonical -> camera
    inliers: int
    matches: int

    @property
    def inverse(self) -> np.ndarray:
        return np.linalg.inv(self.homography)

    def screen_corners(self) -> np.ndarray:
        corners = np.float32(
            [[0, 0], [CANONICAL_W, 0], [CANONICAL_W, CANONICAL_H], [0, CANONICAL_H]]
        ).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(corners, self.homography).reshape(-1, 2)

    def warp(self, frame: np.ndarray, scale: float = 0.5) -> np.ndarray:
        """Warp a camera frame into canonical coordinates (optionally scaled).

        Only the screen's bounding box (plus margin) is warped; the rest
        of the hand-camera frame is desk and hands, and skipping it cuts
        the warp cost to roughly a quarter.
        """
        corners = self.screen_corners()
        margin = 40
        x0 = max(0, int(corners[:, 0].min()) - margin)
        y0 = max(0, int(corners[:, 1].min()) - margin)
        x1 = min(frame.shape[1], int(corners[:, 0].max()) + margin)
        y1 = min(frame.shape[0], int(corners[:, 1].max()) + margin)
        crop = frame[y0:y1, x0:x1]
        shift = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
        m = np.diag([scale, scale, 1.0]) @ self.inverse @ shift
        return cv2.warpPerspective(
            crop, m, (int(CANONICAL_W * scale), int(CANONICAL_H * scale))
        )

    def to_dict(self) -> dict:
        return {
            "homography": self.homography.tolist(),
            "inliers": self.inliers,
            "matches": self.matches,
            "canonical_size": [CANONICAL_W, CANONICAL_H],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        return cls(
            homography=np.array(data["homography"], dtype=np.float64),
            inliers=data.get("inliers", 0),
            matches=data.get("matches", 0),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _mask_corners(gray: np.ndarray, frac: float = 0.16) -> np.ndarray:
    """Black out the corners (user ID / UUID live there on the title screen)."""
    h, w = gray.shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    cw, ch = int(w * frac), int(h * frac)
    mask[:ch, :cw] = 0
    mask[:ch, -cw:] = 0
    mask[-ch:, :cw] = 0
    mask[-ch:, -cw:] = 0
    return mask


def calibrate(reference_title: np.ndarray, camera_frame: np.ndarray) -> Calibration:
    """Estimate the homography from a title-screen screenshot + camera frame.

    ``reference_title`` is the iPad screenshot (CANONICAL_W x CANONICAL_H).
    ``camera_frame`` is one OBS/camera frame showing the same title screen.
    """
    scale = 960 / reference_title.shape[1]
    ref_small = cv2.resize(reference_title, None, fx=scale, fy=scale)
    ref_gray = cv2.cvtColor(ref_small, cv2.COLOR_BGR2GRAY)
    cam_gray = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp_ref, des_ref = sift.detectAndCompute(ref_gray, _mask_corners(ref_gray))
    kp_cam, des_cam = sift.detectAndCompute(cam_gray, None)
    if des_ref is None or des_cam is None:
        raise ValueError("no features found in reference or camera frame")

    matcher = cv2.BFMatcher()
    pairs = matcher.knnMatch(des_ref, des_cam, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        raise ValueError(f"too few feature matches: {len(good)}")

    src = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / scale
    dst = np.float32([kp_cam[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None:
        raise ValueError("homography estimation failed")
    return Calibration(
        homography=homography, inliers=int(mask.sum()), matches=len(good)
    )
