import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sekai_hud.judgment import EventCounter
from sekai_hud.result_reader import point_loss


def test_point_loss_rank_match_weights():
    counts = {"PERFECT": 1134, "GREAT": 48, "GOOD": 3, "BAD": 4, "MISS": 8}
    assert point_loss(counts) == 48 + 6 + 12 + 24


def _scores(best, value=0.9):
    scores = {label: 0.1 for label in ["PERFECT", "GREAT", "GOOD", "BAD", "MISS"]}
    scores[best] = value
    return scores


def test_event_counter_ap_fc_transitions():
    counter = EventCounter()
    for i in range(5):
        counter.feed(i * 0.1, _scores("PERFECT"))
    assert counter.ap_alive and counter.fc_alive
    # A single GREAT detection is not enough to declare AP over.
    counter.feed(0.6, _scores("GREAT"))
    assert counter.ap_alive and counter.fc_alive
    # Two consecutive strong GREAT samples confirm it.
    counter.feed(0.7, _scores("GREAT"))
    assert not counter.ap_alive and counter.fc_alive
    for i in range(5):
        counter.feed(0.8 + i * 0.1, _scores("PERFECT"))
    # A MISS word alone never ends FC; only a combo break does.
    counter.feed(1.4, _scores("MISS"))
    counter.feed(1.5, _scores("MISS"))
    assert counter.fc_alive
    counter.note_combo_break()
    assert not counter.fc_alive
    assert counter.counts["GREAT"] == 1
    assert counter.counts["MISS"] == 1


def test_combo_reset_detection():
    from sekai_hud.combo import find_resets, near_reset

    times = [i / 30 for i in range(120)]
    widths = [170] * 60 + [50] * 60  # 3 digits -> 1 digit at t=2.0
    resets = find_resets(times, widths)
    assert len(resets) == 1
    assert near_reset(2.0, resets)
    assert not near_reset(0.5, resets)



def test_apply_transform_rotation_and_flip():
    import numpy as np

    from sekai_hud.app import apply_transform

    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[0, 0] = (255, 255, 255)  # top-left marker
    assert apply_transform(frame, 0, False).shape == (1080, 1920, 3)
    assert apply_transform(frame, 90, False).shape == (1920, 1080, 3)
    rotated = apply_transform(frame, 180, False)
    assert rotated[-1, -1].any() and not rotated[0, 0].any()
    flipped = apply_transform(frame, 0, True)
    assert flipped[0, -1].any() and not flipped[0, 0].any()


def test_config_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path

    from sekai_hud.config import Config

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "config.json"
        cfg = Config(camera_index=3, rotate=180, flip_horizontal=True)
        cfg.save(path)
        loaded = Config.load(path)
        assert loaded.camera_index == 3
        assert loaded.rotate == 180
        assert loaded.flip_horizontal is True
        assert loaded.source_spec() == "camera:3"
        assert Config.load(Path(td) / "missing.json").camera_index == 3


def test_bundled_templates_load():
    from sekai_hud import templates

    assert set(templates.word_templates()) == {
        "PERFECT", "GREAT", "GOOD", "BAD", "MISS"}
    digits = templates.digit_templates()
    assert set(digits) == set("0123456789")
    assert templates.result_label_template().shape == (70, 225)


def test_rank_score_and_ap_fc():
    from sekai_hud.result_reader import is_all_perfect, is_full_combo, rank_score

    counts = {"PERFECT": 1134, "GREAT": 48, "GOOD": 3, "BAD": 4, "MISS": 8}
    assert rank_score(counts) == 1134 * 3 + 48 * 2 + 3
    assert not is_all_perfect(counts)
    assert not is_full_combo(counts)
    assert is_all_perfect({"PERFECT": 100, "GREAT": 0, "GOOD": 0, "BAD": 0, "MISS": 0})
    fc = {"PERFECT": 90, "GREAT": 10, "GOOD": 0, "BAD": 0, "MISS": 0}
    assert is_full_combo(fc) and not is_all_perfect(fc)


def test_song_database_loads(tmp_path=None):
    import json
    import tempfile
    from pathlib import Path

    from sekai_hud.song import SongDatabase

    # No bundled data: a missing file means an empty database.
    assert SongDatabase(Path("data/songs.json.missing")).songs == []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "songs.json"
        path.write_text(json.dumps(
            [{"title": "熱異常", "phash": "0" * 16, "levels": {"master": 32}}]))
        db = SongDatabase(path)
        assert db.songs[0]["title"] == "熱異常"


def test_difficulty_hues():
    import cv2
    import numpy as np

    from sekai_hud.song import START_DIFFICULTY_ROI, classify_difficulty

    # (hue, saturation) measured from real song-start screenshots.
    measured = {"EASY": (75, 235), "NORMAL": (97, 204), "HARD": (24, 255),
                "EXPERT": (172, 187), "MASTER": (144, 224), "APPEND": (155, 132)}
    y0, y1, x0, x1 = START_DIFFICULTY_ROI
    for name, (hue, sat) in measured.items():
        img = np.zeros((1668, 2388, 3), np.uint8)
        hsv = np.uint8([[[hue, sat, 250]]])
        img[y0:y1, x0:x1] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        assert classify_difficulty(img) == name, name


def test_visibility_lifecycle():
    import numpy as np

    from sekai_hud.calibration import Calibration
    from sekai_hud.song import SongDatabase
    from sekai_hud.tracker import Tracker

    tracker = Tracker(
        calibration=Calibration(np.eye(3), 0, 0),
        digit_templates={},
        result_label_template=np.zeros((10, 10), np.uint8),
        song_db=SongDatabase(),
    )
    assert tracker.snapshot()["visible"] is False  # nothing at startup
    tracker._new_song({"title": "熱異常", "difficulty": "MASTER", "level": 32})
    assert tracker.snapshot()["visible"] is True
    # Result seen, then leaving it (song select) hides after 2 checks.
    tracker._result_seen = True
    tracker._note_other_screen(100.0)
    assert tracker.snapshot()["visible"] is True
    tracker._note_other_screen(101.0)
    assert tracker.snapshot()["visible"] is False
    assert tracker.snapshot()["song"] is None
    # Quit mid-song: unrecognized screen for 15s hides.
    tracker._new_song({"title": "熱異常", "difficulty": "MASTER", "level": 32})
    tracker._note_other_screen(200.0)
    tracker._note_other_screen(214.0)
    assert tracker.snapshot()["visible"] is True  # LIVE CLEAR gap is ~9s
    tracker._note_other_screen(215.0)
    assert tracker.snapshot()["visible"] is False


def test_dialog_detection():
    import numpy as np

    from sekai_hud.tracker import _is_dialog

    blank = np.zeros((1668, 2388, 3), np.uint8)
    assert not _is_dialog(blank)
    dialog = blank.copy()
    dialog[400:1300, 500:1900] = 255
    assert _is_dialog(dialog)
