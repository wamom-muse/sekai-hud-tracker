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
    counter.feed(0.6, _scores("GREAT"))
    assert not counter.ap_alive and counter.fc_alive
    for i in range(5):
        counter.feed(0.7 + i * 0.1, _scores("PERFECT"))
    counter.feed(1.3, _scores("MISS"))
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
