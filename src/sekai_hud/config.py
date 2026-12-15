"""Persistent settings, edited from the /settings page.

Stored as JSON (default ``config.json`` in the working directory) so
the app can be launched with no arguments after the first setup.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Input: "camera" (device index), "video" (path[,path2]), "image" (path)
    source_kind: str = "camera"
    camera_index: int = 3
    source_path: str = ""
    speed: float = 1.0
    # Camera orientation: the streaming camera is mounted upside down
    # and corrected in OBS, so the tracker needs the same correction.
    rotate: int = 180  # 0 / 90 / 180 / 270 (clockwise)
    flip_horizontal: bool = False
    # Calibration
    title_image_path: str = ""
    calibration: dict | None = None  # {homography, inliers, matches}
    lag_sec: float = 0.8
    show_room_id: bool = True  # private-room ID box on the overlay
    port: int = 8765

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def source_spec(self) -> str:
        if self.source_kind == "camera":
            return f"camera:{self.camera_index}"
        return f"{self.source_kind}:{self.source_path}"
