"""Offline verification harness.

Runs the recognition pipeline over recorded OBS videos (hand-camera
layout) and reports detected judgment events plus, when a result-screen
image is supplied, the counts read from it.  Compare the report against
the known result to measure accuracy before wiring up live capture.

Example:
    python -m sekai_hud.harness \
        --video part1.mov --video part2.mov \
        --title-ref assets/pad_title.jpg \
        --calib-frame assets/cam_title.jpg \
        --result-ref assets/pad_result.jpg \
        --known-counts PERFECT=1134,GREAT=0048,GOOD=0003,BAD=0004,MISS=0008 \
        --result-image assets/cam_result.jpg \
        --out report.json

Reference screenshots are the user's own and are never committed;
keep them in a local ``assets/`` directory (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from .calibration import calibrate
from .combo import combo_width, find_resets, near_reset
from .judgment import EventCounter, build_word_templates, classify_frame, is_playing
from .result_reader import build_digit_templates, point_loss, read_counts


def parse_known_counts(text: str) -> dict[str, str]:
    counts = {}
    for part in text.split(","):
        label, _, digits = part.partition("=")
        counts[label.strip()] = digits.strip()
    return counts


def scan_video(path: str, calibration, templates,
               sample_every: int = 2) -> tuple[dict, list]:
    """Collect per-sample judgment scores and combo widths.

    Counting happens afterwards (see count_events) because the combo
    gate needs to know about breaks slightly after the judgment word
    appears.  Live use will buffer samples by the same window.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frames = 0
    started = time.time()
    samples = []  # (t, scores, combo_width)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frames % sample_every == 0:
            warped = calibration.warp(frame, scale=0.5)
            if is_playing(warped):
                samples.append((
                    frames / fps,
                    classify_frame(warped, templates),
                    combo_width(warped),
                ))
        frames += 1
    cap.release()
    info = {
        "path": path,
        "frames": frames,
        "fps": fps,
        "duration_sec": round(frames / fps, 1),
        "scan_wall_sec": round(time.time() - started, 1),
    }
    return info, samples


def count_events(samples: list, threshold: float) -> tuple[EventCounter, list]:
    """Count judgment events, gating BAD/MISS on combo breaks."""
    times = [t for t, _, _ in samples]
    widths = [w for _, _, w in samples]
    resets = find_resets(times, widths)
    counter = EventCounter(threshold=threshold)
    for r in resets:
        counter.note_combo_break()
    for t, scores, _ in samples:
        scores = dict(scores)
        if not near_reset(t, resets):
            # A BAD/MISS with no combo break nearby is almost always a
            # note shape matching the word template.
            scores["BAD"] -= 0.3
            scores["MISS"] -= 0.3
        counter.feed(t, scores)
    return counter, resets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="append", required=True,
                        help="OBS recording to scan (repeatable, in order)")
    parser.add_argument("--title-ref", required=True,
                        help="iPad screenshot of the title screen")
    parser.add_argument("--calib-frame", required=True,
                        help="camera/OBS frame showing the title screen")
    parser.add_argument("--result-ref", required=True,
                        help="iPad screenshot of a result screen")
    parser.add_argument("--known-counts", required=True,
                        help="counts on the reference result, e.g. "
                             "PERFECT=1134,GREAT=0048,GOOD=0003,BAD=0004,MISS=0008")
    parser.add_argument("--result-image",
                        help="camera/OBS frame of a result screen to read back")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--out", help="write the JSON report here")
    args = parser.parse_args(argv)

    title_ref = cv2.imread(args.title_ref)
    calib_frame = cv2.imread(args.calib_frame)
    result_ref = cv2.imread(args.result_ref)
    for name, img in [("title-ref", title_ref), ("calib-frame", calib_frame),
                      ("result-ref", result_ref)]:
        if img is None:
            raise SystemExit(f"cannot read --{name}")

    calibration = calibrate(title_ref, calib_frame)
    known = parse_known_counts(args.known_counts)
    word_templates = build_word_templates(result_ref)
    digit_templates = build_digit_templates(result_ref, known)

    videos = []
    samples = []
    offset = 0.0
    for v in args.video:
        info, video_samples = scan_video(v, calibration, word_templates)
        videos.append(info)
        samples.extend((t + offset, sc, w) for t, sc, w in video_samples)
        offset += info["duration_sec"]
    counter, resets = count_events(samples, args.threshold)

    report: dict = {
        "calibration": {
            "inliers": calibration.inliers,
            "matches": calibration.matches,
            "screen_corners": calibration.screen_corners().round(1).tolist(),
        },
        "videos": videos,
        "judgment_events_detected": counter.counts,
        "combo_resets_detected": [round(r, 2) for r in resets],
        "ap_alive_at_end": counter.ap_alive,
        "fc_alive_at_end": counter.fc_alive,
        "events": counter.events,
    }

    if args.result_image:
        img = cv2.imread(args.result_image)
        if img is None:
            raise SystemExit("cannot read --result-image")
        warped = calibration.warp(img, scale=1.0)
        counts = read_counts(warped, digit_templates)
        values = {label: c["value"] for label, c in counts.items()}
        report["result_read"] = counts
        report["result_point_loss"] = point_loss(
            {k: v for k, v in values.items() if v is not None}
        )

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
