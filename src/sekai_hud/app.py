"""Standalone app: capture -> recognition -> browser-source overlay.

Architecture (no OBS window capture involved):

    [input]  Continuity Camera / OBS Virtual Camera / video file
        |
    [this process]  calibration warp + judgment/result recognition
        |
    [HTTP/WebSocket server on localhost]
        |
    [OBS browser source]  http://127.0.0.1:8765/  (transparent overlay)

The same URL also works as a standalone preview in any browser.
Input choice matters for feedback: if the input is the OBS Virtual
Camera (program output), keep the overlay in a corner away from the
iPad screen area so the tracker does not read its own display.
If the input is the Continuity Camera directly, there is no feedback,
but whether macOS lets OBS and this process share the camera has to
be verified on the streaming Mac.

Examples:
    # demo with a recording
    python -m sekai_hud.app --source video:recording.mov \
        --title-ref assets/pad_title.jpg --calib-frame assets/cam_title.jpg \
        --result-ref assets/pad_result.jpg \
        --known-counts PERFECT=1134,GREAT=0048,GOOD=0003,BAD=0004,MISS=0008

    # live camera (index as listed by the OS; try 0, 1, 2...)
    python -m sekai_hud.app --source camera:0 ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from .calibration import Calibration, calibrate
from .harness import parse_known_counts
from .judgment import build_word_templates
from .result_reader import build_digit_templates
from .tracker import Tracker

STATIC = Path(__file__).parent / "static"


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
            raise SystemExit(f"unknown source kind: {self.kind}")
        if self.kind != "image" and not self.cap.isOpened():
            raise SystemExit(f"cannot open source: {self.kind}:{self.paths[self.index]}")

    def read(self):
        """Return (frame, timestamp_sec) or (None, None) at end of input."""
        if self.kind == "image":
            frame = cv2.imread(self.paths[0])
            return frame, time.monotonic()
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


def build_tracker(args) -> Tracker:
    result_ref = cv2.imread(args.result_ref)
    if result_ref is None:
        raise SystemExit("cannot read --result-ref")
    if args.calibration:
        calibration = Calibration.load(args.calibration)
    else:
        title_ref = cv2.imread(args.title_ref)
        calib_frame = cv2.imread(args.calib_frame)
        if title_ref is None or calib_frame is None:
            raise SystemExit("cannot read --title-ref / --calib-frame")
        calibration = calibrate(title_ref, calib_frame)
        print(f"calibrated: inliers {calibration.inliers}/{calibration.matches}, "
              f"screen corners {calibration.screen_corners().round(0).tolist()}")
        if args.save_calibration:
            calibration.save(args.save_calibration)
    known = parse_known_counts(args.known_counts)
    gray = cv2.cvtColor(result_ref, cv2.COLOR_BGR2GRAY)
    return Tracker(
        calibration=calibration,
        word_templates=build_word_templates(result_ref),
        digit_templates=build_digit_templates(result_ref, known),
        result_label_template=gray[880:950, 280:505],
        lag_sec=args.lag,
    )


def create_app(tracker: Tracker, capture: Capture) -> FastAPI:
    app = FastAPI(title="sekai-hud-tracker")
    state = {"snapshot": tracker.snapshot(), "source_ended": False}
    clients: set[WebSocket] = set()
    loop_holder: dict = {}
    stop = threading.Event()

    async def broadcast() -> None:
        payload = json.dumps(state["snapshot"], ensure_ascii=False)
        dead = []
        for ws in clients:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    def publish(snapshot: dict) -> None:
        if snapshot != state["snapshot"]:
            state["snapshot"] = snapshot
            loop = loop_holder.get("loop")
            if loop is not None:
                asyncio.run_coroutine_threadsafe(broadcast(), loop)

    def capture_loop() -> None:
        frame_no = 0
        started = time.monotonic()
        video_offset = 0.0
        last_t = 0.0
        while not stop.is_set():
            frame, t = capture.read()
            if frame is None:
                state["source_ended"] = True
                print("source ended")
                return
            if capture.kind == "video":
                if t < last_t:  # next file in a split recording
                    video_offset += last_t
                last_t = t
                t = t + video_offset
                if capture.speed > 0:
                    # Pace playback to realtime / speed.
                    target = started + t / capture.speed
                    delay = target - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, 0.5))
            frame_no += 1
            if frame_no % 2 == 1:  # sample at ~30fps from a 60fps source
                publish(tracker.feed_frame(frame, t=t))
            if capture.kind == "image":
                time.sleep(0.5)

    @app.on_event("startup")
    async def startup() -> None:
        loop_holder["loop"] = asyncio.get_running_loop()
        threading.Thread(target=capture_loop, daemon=True).start()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        stop.set()

    @app.get("/", response_class=HTMLResponse)
    async def overlay() -> str:
        return (STATIC / "overlay.html").read_text(encoding="utf-8")

    @app.get("/state")
    async def get_state() -> JSONResponse:
        return JSONResponse({**state["snapshot"],
                             "source_ended": state["source_ended"]})

    @app.post("/reset")
    async def reset() -> JSONResponse:
        tracker.reset()
        publish(tracker.snapshot())
        return JSONResponse(state["snapshot"])

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        await ws.send_text(json.dumps(state["snapshot"], ensure_ascii=False))
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            clients.discard(ws)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True,
                        help="video:path[,path2] | camera:INDEX | image:path")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="video playback speed (0 = as fast as possible)")
    parser.add_argument("--title-ref", help="iPad screenshot of the title screen")
    parser.add_argument("--calib-frame", help="camera frame showing the title screen")
    parser.add_argument("--calibration", help="saved calibration JSON (instead of title/calib)")
    parser.add_argument("--save-calibration", help="save computed calibration to this path")
    parser.add_argument("--result-ref", required=True)
    parser.add_argument("--known-counts", required=True)
    parser.add_argument("--lag", type=float, default=0.8,
                        help="judgment counting lag in seconds (combo gate window)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not args.calibration and not (args.title_ref and args.calib_frame):
        parser.error("give --calibration or both --title-ref and --calib-frame")

    tracker = build_tracker(args)
    capture = Capture(args.source, speed=args.speed)
    app = create_app(tracker, capture)
    print(f"overlay: http://{args.host}:{args.port}/  "
          f"(add this URL as an OBS browser source)")
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
