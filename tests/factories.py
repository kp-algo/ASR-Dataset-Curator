from curate.audio import AudioStats
from curate.schema import Clip, JudgeResult, Signals, Transcript, Word


def clip(text="मेरा नाम राम है", lang="hi-IN", dur=3.0, **kw):
    base = dict(clip_id="f_spk0_0", file_id="f", speaker_id="f_spk0", start=0, end=dur, core_start=0,
                core_end=dur, text_a=text, language_sarvam=lang)
    return Clip(**(base | kw))


def tr(text="मेरा नाम राम है", lang="hi-IN", source="gnani", **kw):
    return Transcript(text=text, language=lang, source=source, **kw)


def stats(snr=30, clipping=0, speech=0.8):
    return AudioStats(snr, clipping, speech, -60)


def words(*spans):
    return [Word(text="क", start=a, end=b) for a, b in spans]


def signals(cer=0.05, soft=(), hard=(), conf=None, lid=True):
    return Signals(
        clip_id="f_spk0_0", cer_agreement=cer, jaccard=None, lid_agree=lid, script_ok=True, whisper_conf=conf,
        repetition=False, chars_per_sec=5, coverage=None, text_on_silence=False, snr_db=30, clipping_ratio=0,
        speech_ratio=0.8, soft_flags=list(soft), hard_flags=list(hard))


def verdict(v="A", text="", conf=0.9, lang="hi-IN", issues=()):
    return JudgeResult(verdict=v, transcript=text, language=lang, confidence=conf, issues=list(issues))
