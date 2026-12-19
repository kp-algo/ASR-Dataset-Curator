import numpy as np
import pytest

from curate.schema import Turn, Word
from curate.segment import segment_turns
from curate.text import normalize

FILE_S = 100.0


def turn(start, end, spk="0", text="hello there", words=None):
    return Turn(speaker=spk, start=start, end=end, text=text, words=words or [])


def timed(start, end, n, spk="0", stop_every=None):
    step = (end - start) / n
    words = [
        Word(text=f"w{i}" + ("." if stop_every and i % stop_every == stop_every - 1 else ""),
             start=start + i * step, end=start + (i + 0.9) * step)
        for i in range(n)
    ]
    return turn(start, end, spk, " ".join(w.text for w in words), words)


@pytest.fixture
def seg(cfg):
    def run(turns, energy=None, duration=FILE_S):
        e = np.full(int(duration * 50), -20.0) if energy is None else energy
        return segment_turns(turns, "f1", e, duration, cfg)
    return run


def test_small_overlap_cuts_audio_and_words_together(seg):
    a = [Word(text="one", start=0, end=2), Word(text="yes", start=2.75, end=3)]
    b = [Word(text="no", start=2.75, end=2.95), Word(text="three", start=3, end=5)]
    kept, _ = seg([turn(0, 3, "0", "one yes", a), turn(2.75, 5, "1", "no three", b)])
    assert [c.text_a for c in kept] == ["one", "three"]
    assert not any(c.overlap_flag for c in kept)
    assert kept[0].end == pytest.approx(2) and kept[1].start == pytest.approx(3)  # padding stays out


def test_small_overlap_without_word_times_is_flagged(seg):
    kept, _ = seg([turn(0, 5), turn(4.8, 9, "1")])
    assert all(c.overlap_flag for c in kept)
    assert kept[0].core_end == 5 and kept[1].core_start == pytest.approx(4.8)


def test_large_overlap_flagged(seg):
    kept, _ = seg([turn(0, 5), turn(4, 9, "1")])
    assert all(c.overlap_flag for c in kept)
    assert kept[0].overlap_ratio == pytest.approx(0.2, abs=0.02)


def test_nested_interjection_does_not_truncate_the_main_turn(seg):
    kept, _ = seg([turn(0, 10), turn(5, 5.2, "1", "haan")])
    main = next(c for c in kept if c.speaker_id == "f1_spk0")
    assert main.core_end == 10 and main.overlap_flag


def test_merge_rules(seg):
    assert len(seg([turn(0, 3), turn(3.4, 6)])[0]) == 1
    assert len(seg([turn(0, 3), turn(3.6, 6)])[0]) == 2
    assert len(seg([turn(0, 12), turn(12.2, 22)])[0]) == 2
    merged = seg([turn(0, 3, text="a b"), turn(3.4, 6, text="c")])[0][0]
    assert merged.text_a == "a b c"


def test_no_merge_across_another_speaker(seg):
    kept, _ = seg([turn(0, 3), turn(3.0, 3.3, "1"), turn(3.3, 6)])
    assert len([c for c in kept if c.speaker_id == "f1_spk0"]) == 2


def test_long_turn_splits_at_words(seg, cfg):
    t = timed(0, 45, 90, stop_every=10)
    kept, dropped = seg([t])
    assert not dropped and len(kept) >= 3
    assert all(c.core_end - c.core_start <= cfg.segment.max_clip_s for c in kept)
    assert normalize(" ".join(c.text_a for c in kept)) == normalize(t.text)
    assert all(c.text_a.endswith(".") for c in kept)
    assert not any(c.needs_retranscribe for c in kept)


def test_split_never_leaves_a_tail_too_short_to_keep(seg):
    t = timed(0, 20.5, 41)
    kept, dropped = seg([t])
    assert not dropped
    assert normalize(" ".join(c.text_a for c in kept)) == normalize(t.text)


def test_long_turn_without_words_splits_at_quiet_frame(seg, cfg):
    energy = np.full(5000, -20.0)
    energy[int(17 * 50)] = -80
    energy[int(31 * 50)] = -80
    kept, _ = seg([turn(0, 45)], energy)
    assert [round(c.core_start) for c in kept] == [0, 17, 31]
    assert all(c.needs_retranscribe and c.text_a == "" for c in kept)


def test_short_turn_returned_as_dropped(seg):
    kept, dropped = seg([turn(1, 1.5)])
    assert kept == [] and len(dropped) == 1


def test_padding_limits(seg):
    kept, _ = seg([turn(0.1, 5), turn(5.1, 9.95, "1")], duration=10.0)
    assert kept[0].start == 0 and kept[0].end == pytest.approx(5.1)
    assert kept[1].start == pytest.approx(5.0) and kept[1].end == 10


def test_clip_ids_are_deterministic_and_unique(seg):
    assert seg([turn(1.5, 4)])[0][0].clip_id == "f1_spk0_1500"
    kept, dropped = seg([turn(1.5, 4), turn(1.5, 1.6), turn(1.5, 4, "1")])
    ids = [c.clip_id for c in kept + dropped]
    assert len(ids) == len(set(ids))


def test_turn_outside_file_or_reversed_is_clamped(seg):
    kept, dropped = seg([turn(8, 14), turn(20, 22), turn(5, 4)], duration=10.0)
    assert len(kept) == 1 and kept[0].end == 10
