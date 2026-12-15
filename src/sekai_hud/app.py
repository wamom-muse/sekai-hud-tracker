"""Standalone app: capture -> recognition -> browser-source overlay.

Launch with no arguments, then open the settings page once:

    python -m sekai_hud.app
    # overlay:  http://127.0.0.1:8765/          (OBS browser source)
    # settings: http://127.0.0.1:8765/settings  (camera / calibration)

Settings persist to ``config.json`` in the working directory, so later
launches need nothing.  Recognition templates are bundled
(``templates.py``); the only user-supplied image is the title-screen
screenshot used for calibration, set from the settings page.

Architecture (no OBS window capture involved):

    [input]  Continuity Camera / OBS Virtual Camera / video file
        |
    [this process]  orientation fix -> calibration warp -> recognition
        |
    [HTTP/WebSocket server on localhost]
        |
    [OBS browser source]  transparent overlay

If the input is the OBS Virtual Camera (program output), keep the
overlay away from the iPad screen area so the tracker does not read
its own display.  Direct Continuity Camera input has no such feedback.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import templates
from .calibration import Calibration, calibrate
from .config import Config
from .song import SongDatabase
from .song_data import download_and_build, fetch_jacket_image, title_bundle_map
from .tracker import Tracker

STATIC = Path(__file__).parent / "static"


def apply_transform(frame: np.ndarray, rotate: int, flip_horizontal: bool) -> np.ndarray:
    """Fix camera orientation (mounted upside down / mirrored)."""
    if rotate == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate != 0:
        raise ValueError(f"rotate must be 0/90/180/270, got {rotate}")
    if flip_horizontal:
        frame = cv2.flip(frame, 1)
    return frame


class Capture:
    """Frame source: video file(s), camera device, or a still image."""

    def __init__(self, spec: str, speed: float = 1.0):
        kind, _, rest = spec.partition(":")
        self.kind = kind
        self.speed = speed
        self.paths = rest.split(",") if kind == "video" else [rest]
        self.index = 0
        self.cap = None
        self.fps = 60.0
        self._open()

    def _open(self) -> None:
        if self.kind == "camera":
            self.cap = cv2.VideoCapture(int(self.paths[0]))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        elif self.kind == "video":
            self.cap = cv2.VideoCapture(self.paths[self.index])
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60.0
        elif self.kind == "image":
            self.cap = None
        else:
            raise ValueError(f"unknown source kind: {self.kind}")
        if self.kind != "image" and not self.cap.isOpened():
            raise ValueError(f"cannot open source: {self.kind}:{self.paths[self.index]}")

    def read(self):
        """Return (frame, timestamp_sec) or (None, None) at end of input."""
        if self.kind == "image":
            return cv2.imread(self.paths[0]), time.monotonic()
        ok, frame = self.cap.read()
        if not ok:
            if self.kind == "video" and self.index + 1 < len(self.paths):
                self.index += 1
                self._open()
                return self.read()
            return None, None
        pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        t = pos_ms / 1000.0 if self.kind == "video" else time.monotonic()
        return frame, t

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


class Runtime:
    """Owns config, capture thread, tracker and the latest frame."""

    def __init__(self, config: Config, config_path: str):
        self.config = config
        self.config_path = config_path
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None  # after transform
        self.source_ended = False
        self.source_error: str | None = None
        self.rank_state = self._load_rank_state()
        self.snapshot: dict = self._empty_snapshot()
        self._tracker: Tracker | None = None
        self.song_data_status: dict = {"state": "idle", "done": 0, "total": 0,
                                       "songs": self._song_count()}
        self._generation = 0  # bumped to restart the capture thread
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._rebuild_tracker()
        self._start_capture()

    # -- state ---------------------------------------------------------
    def _empty_snapshot(self) -> dict:
        return {
            "visible": False,
            "state": "waiting", "song": None, "fc_alive": True,
            "combo_breaks": 0, "result": None, "room_id": None,
            "rank": self.rank_state["rank"],
            "counters": dict(self.rank_state["counters"]),
            "diff_series": [],
            "needs_calibration": self.config.calibration is None,
            "source_error": self.source_error,
        }

    @property
    def rank_state_path(self) -> Path:
        return Path(self.config_path).resolve().parent / "rank_state.json"

    def _load_rank_state(self) -> dict:
        state = {"rank": None,
                 "counters": {"win": 0, "lose": 0, "draw": 0,
                              "ap": 0, "fc": 0}}
        try:
            data = json.loads(self.rank_state_path.read_text(
                encoding="utf-8"))
            if isinstance(data.get("rank"), dict):
                state["rank"] = data["rank"]
            for key in state["counters"]:
                state["counters"][key] = int(
                    data.get("counters", {}).get(key, 0))
        except Exception:
            pass
        return state

    def _save_rank_state(self) -> None:
        try:
            self.rank_state_path.write_text(
                json.dumps(self.rank_state, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception:
            pass

    def set_rank_state(self, patch: dict) -> dict:
        """Manual edit from the settings page; persisted to JSON."""
        with self.lock:
            if "rank" in patch:
                self.rank_state["rank"] = patch["rank"]
            if "counters" in patch:
                for key in self.rank_state["counters"]:
                    if key in patch["counters"]:
                        self.rank_state["counters"][key] = max(
                            0, int(patch["counters"][key]))
            self._save_rank_state()
            if self._tracker is not None:
                self._tracker.rank = self.rank_state["rank"]
                self._tracker.counters = dict(self.rank_state["counters"])
                self.publish(self._tracker.snapshot())
        return self.rank_state

    @property
    def song_db_path(self) -> Path:
        return Path(self.config_path).resolve().parent / "data" / "songs.json"

    def _song_count(self) -> int:
        return len(SongDatabase(self.song_db_path).songs)

    def _rebuild_tracker(self) -> None:
        if self.config.calibration is None:
            self._tracker = None
            return
        self._tracker = Tracker(
            calibration=Calibration.from_dict(self.config.calibration),
            digit_templates=templates.digit_templates(),
            result_label_template=templates.result_label_template(),
            song_db=SongDatabase(self.song_db_path),
            lag_sec=self.config.lag_sec,
        )
        self._tracker.rank = self.rank_state["rank"]
        self._tracker.counters = dict(self.rank_state["counters"])

    def download_song_data(self) -> None:
        """Fetch jackets/master data and build data/songs.json (thread)."""
        if self.song_data_status["state"] == "downloading":
            return
        self.song_data_status = {"state": "downloading", "done": 0,
                                 "total": 0, "songs": self._song_count()}

        def progress(done: int, total: int) -> None:
            self.song_data_status.update(done=done, total=total)

        def run() -> None:
            try:
                result = download_and_build(self.song_db_path, progress)
                self.song_data_status = {
                    "state": "done", "done": result["songs"],
                    "total": result["songs"], "songs": result["songs"],
                    "missing": result["missing"],
                }
                with self.lock:
                    if self._tracker is not None:
                        self._tracker.song_db = SongDatabase(self.song_db_path)
            except Exception as exc:  # surfaced on the settings page
                self.song_data_status = {
                    "state": "error", "done": 0, "total": 0,
                    "songs": self._song_count(), "error": str(exc),
                }

        threading.Thread(target=run, daemon=True).start()

    def publish(self, snapshot: dict) -> None:
        if snapshot.get("counters") is not None and (
                snapshot["counters"] != self.rank_state["counters"]
                or snapshot.get("rank") != self.rank_state["rank"]):
            self.rank_state = {"rank": snapshot.get("rank"),
                               "counters": dict(snapshot["counters"])}
            self._save_rank_state()
        snapshot = {**snapshot, "show_room_id": self.config.show_room_id,
                    "needs_calibration": self.config.calibration is None,
                    "source_error": self.source_error}
        if snapshot != self.snapshot:
            self.snapshot = snapshot
            if self._loop is not None:
                asyncio.run_coroutine_threadsafe(self._broadcast(), self._loop)

    async def _broadcast(self) -> None:
        payload = json.dumps(self.snapshot, ensure_ascii=False)
        dead = []
        for ws in self._clients:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    # -- capture ---------------------------------------------------------
    def _start_capture(self) -> None:
        self._generation += 1
        generation = self._generation
        threading.Thread(target=self._capture_loop, args=(generation,),
                         daemon=True).start()

    def restart(self) -> None:
        """Apply current config: rebuild tracker and reopen the source."""
        with self.lock:
            self.source_ended = False
            self.source_error = None
            self._rebuild_tracker()
            self.publish(self._empty_snapshot())
        self._start_capture()

    def _capture_loop(self, generation: int) -> None:
        cfg = self.config
        try:
            capture = Capture(cfg.source_spec(), speed=cfg.speed)
        except Exception as exc:  # camera busy / missing etc.
            with self.lock:
                self.source_error = str(exc)
                self.publish(self._empty_snapshot())
            return
        frame_no = 0
        started = time.monotonic()
        video_offset = 0.0
        last_t = 0.0
        try:
            while generation == self._generation:
                frame, t = capture.read()
                if frame is None:
                    if capture.kind == "image":
                        time.sleep(0.5)
                        continue
                    with self.lock:
                        self.source_ended = True
                    return
                frame = apply_transform(frame, cfg.rotate, cfg.flip_horizontal)
                with self.lock:
                    self.latest_frame = frame
                if capture.kind == "video":
                    if t < last_t:  # next file in a split recording
                        video_offset += last_t
                    last_t = t
                    t = t + video_offset
                    if cfg.speed > 0:
                        delay = started + t / cfg.speed - time.monotonic()
                        if delay > 0:
                            time.sleep(min(delay, 0.5))
                frame_no += 1
                if frame_no % 2 == 1 and self._tracker is not None:
                    with self.lock:
                        snapshot = self._tracker.feed_frame(frame, t=t)
                    self.publish(snapshot)
                if capture.kind == "image":
                    time.sleep(0.5)
        finally:
            capture.release()

    # -- settings operations ---------------------------------------------
    def update_config(self, patch: dict) -> Config:
        known = set(Config.__dataclass_fields__)
        with self.lock:
            for key, value in patch.items():
                if key in known:
                    setattr(self.config, key, value)
            self.config.save(self.config_path)
        self.restart()
        return self.config

    def calibrate_now(self) -> dict:
        if not self.config.title_image_path:
            raise HTTPException(400, "タイトル画面スクショが未設定です")
        title_ref = cv2.imread(self.config.title_image_path)
        if title_ref is None:
            raise HTTPException(400, "タイトル画面スクショを読めません: "
                                     f"{self.config.title_image_path}")
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            raise HTTPException(400, "カメラ映像がまだ取得できていません")
        try:
            calibration = calibrate(title_ref, frame)
        except Exception as exc:
            raise HTTPException(400, f"キャリブレーション失敗: {exc}") from exc
        with self.lock:
            self.config.calibration = calibration.to_dict()
            self.config.save(self.config_path)
        self.restart()
        return {
            "inliers": calibration.inliers,
            "matches": calibration.matches,
            "corners": calibration.screen_corners().round(0).astype(int).tolist(),
        }

    def preview_jpeg(self, warped: bool = False) -> bytes | None:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            calibration = self.config.calibration
        if frame is None:
            return None
        if warped:
            if calibration is None:
                return None
            frame = Calibration.from_dict(calibration).warp(frame, scale=0.5)
        else:
            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, int(h * 960 / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None


def probe_cameras(max_index: int = 7) -> list[int]:
    """Indices that open and deliver a frame.  Slow; run on demand only."""
    found = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
        cap.release()
    return found


def create_app(runtime: Runtime) -> FastAPI:
    app = FastAPI(title="sekai-hud-tracker")

    @app.on_event("startup")
    async def startup() -> None:
        runtime._loop = asyncio.get_running_loop()

    # no-store: OBS browser sources cache aggressively, and a stale
    # overlay page after an update is confusing to debug.
    @app.get("/", response_class=HTMLResponse)
    async def overlay() -> HTMLResponse:
        return HTMLResponse(
            (STATIC / "overlay.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"})

    @app.get("/settings", response_class=HTMLResponse)
    async def settings() -> HTMLResponse:
        return HTMLResponse(
            (STATIC / "settings.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"})

    @app.get("/state")
    async def get_state() -> JSONResponse:
        return JSONResponse({**runtime.snapshot,
                             "source_ended": runtime.source_ended})

    @app.post("/reset")
    async def reset() -> JSONResponse:
        with runtime.lock:
            if runtime._tracker is not None:
                runtime._tracker.reset()
                runtime.publish(runtime._tracker.snapshot())
        return JSONResponse(runtime.snapshot)

    @app.get("/jacket/{title}")
    async def jacket(title: str) -> Response:
        """Jacket artwork for display, fetched once and cached locally.

        Artwork is not bundled; it is downloaded per user on first
        recognition and cached under data/jackets/.
        """
        def load() -> bytes | None:
            bundle = ""
            for song in SongDatabase(runtime.song_db_path).songs:
                if song.get("title") == title and song.get("bundle"):
                    bundle = song["bundle"]
                    break
            if not bundle:
                bundle = title_bundle_map().get(title, "")
            if not bundle:
                return None
            cache = (Path(runtime.config_path).resolve().parent
                     / "data" / "jackets" / f"{bundle}.png")
            if cache.exists():
                return cache.read_bytes()
            data = fetch_jacket_image(bundle)
            if data:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(data)
            return data

        data = await asyncio.to_thread(load)
        if not data:
            raise HTTPException(404, "jacket not found")
        return Response(data, media_type="image/png",
                        headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/rank-state")
    async def get_rank_state() -> JSONResponse:
        return JSONResponse(runtime.rank_state)

    @app.post("/api/rank-state")
    async def post_rank_state(patch: dict) -> JSONResponse:
        return JSONResponse(runtime.set_rank_state(patch))

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        return JSONResponse(asdict(runtime.config))

    @app.post("/api/config")
    async def post_config(patch: dict) -> JSONResponse:
        return JSONResponse(asdict(runtime.update_config(patch)))

    @app.get("/api/cameras")
    async def get_cameras() -> JSONResponse:
        cameras = await asyncio.to_thread(probe_cameras)
        return JSONResponse({"cameras": cameras})

    @app.get("/api/preview.jpg")
    async def preview() -> Response:
        jpeg = runtime.preview_jpeg()
        if jpeg is None:
            raise HTTPException(404, "no frame yet")
        return Response(jpeg, media_type="image/jpeg")

    @app.get("/api/warped.jpg")
    async def warped() -> Response:
        jpeg = runtime.preview_jpeg(warped=True)
        if jpeg is None:
            raise HTTPException(404, "not calibrated or no frame yet")
        return Response(jpeg, media_type="image/jpeg")

    @app.post("/api/title-image")
    async def upload_title_image(file: UploadFile = File(...)) -> JSONResponse:
        suffix = Path(file.filename or "title.jpg").suffix or ".jpg"
        dest_dir = Path(runtime.config_path).resolve().parent / "assets"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"title_ref{suffix}"
        dest.write_bytes(await file.read())
        runtime.update_config({"title_image_path": str(dest)})
        return JSONResponse({"title_image_path": str(dest)})

    @app.get("/api/song-data")
    async def get_song_data() -> JSONResponse:
        return JSONResponse(runtime.song_data_status)

    @app.post("/api/song-data/download")
    async def post_song_data_download() -> JSONResponse:
        runtime.download_song_data()
        return JSONResponse(runtime.song_data_status)

    @app.post("/api/calibrate")
    async def post_calibrate() -> JSONResponse:
        result = await asyncio.to_thread(runtime.calibrate_now)
        return JSONResponse(result)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        runtime._clients.add(ws)
        await ws.send_text(json.dumps(runtime.snapshot, ensure_ascii=False))
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            runtime._clients.discard(ws)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json",
                        help="settings file (created from /settings)")
    parser.add_argument("--port", type=int, default=None,
                        help="override the configured port")
    parser.add_argument("--source", default=None,
                        help="override input: video:path[,path2] | camera:N | image:path")
    parser.add_argument("--speed", type=float, default=None,
                        help="video playback speed (0 = as fast as possible)")
    args = parser.parse_args(argv)

    config = Config.load(args.config)
    if args.port is not None:
        config.port = args.port
    if args.speed is not None:
        config.speed = args.speed
    if args.source:
        kind, _, rest = args.source.partition(":")
        config.source_kind = kind
        if kind == "camera":
            config.camera_index = int(rest)
        else:
            config.source_path = rest

    runtime = Runtime(config, args.config)
    app = create_app(runtime)
    print(f"overlay:  http://127.0.0.1:{config.port}/  (OBS browser source)")
    print(f"settings: http://127.0.0.1:{config.port}/settings")
    if config.calibration is None:
        print("not calibrated yet: open /settings, set the camera and "
              "title screenshot, then run calibration")
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=config.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
