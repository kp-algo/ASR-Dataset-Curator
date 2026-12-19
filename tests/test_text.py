import pytest

from curate import text as t


def test_matras_survive():
    assert t.normalize("नमस्ते, आप कैसे हैं?") == "नमस्ते आप कैसे हैं"
    assert t.normalize("வணக்கம்!  எப்படி") == "வணக்கம் எப்படி"
    assert t.normalize("ठीक है।") == "ठीक है"


def test_normalize_case_space_and_joiners():
    assert t.normalize("  Hello,\n WORLD ") == "hello world"
    assert t.normalize("क्\u200dया") == t.normalize("क्या")
    assert t.normalize("well-known") == "well known"
    assert t.normalize("don't") == "dont"


@pytest.mark.parametrize("a,b", [
    ("namaste", "नमस्ते"),
    ("mera naam", "मेरा नाम"),
    ("ನಮಸ್ತೆ", "నమస్తే"),
])
def test_same_text_across_scripts(a, b):
    assert t.cer(a, b) <= 0.2


def test_unrelated_text_high_cer():
    assert t.cer("नमस्ते", "धन्यवाद दोस्तों") > 0.5


def test_vowel_length_counts_within_one_script():
    assert t.cer("कम", "काम") > 0


def test_empty_cases():
    assert t.cer("", "नमस्ते") is None
    assert t.cer("नमस्ते", "...") is None
    assert t.cer("", "") == 0.0


@pytest.mark.parametrize("s,script", [
    ("नमस्ते", "Deva"), ("வணக்கம்", "Taml"), ("నమస్తే", "Telu"), ("নমস্কার", "Beng"),
    ("hello", "Latn"), ("سلام", "Arab"), ("123 !", None), ("", None),
])
def test_dominant_script(s, script):
    assert t.dominant_script(s) == script


def test_code_mixing_ratio():
    assert t.other_script_ratio("मेरा account number है", "hi-IN") == 0.5
    assert t.other_script_ratio("मेरा नाम 42", "hi-IN") == 0
    assert t.other_script_ratio("", "hi-IN") == 0


def test_language_codes():
    assert t.lang_base("hi-IN") == t.lang_base("Hindi") == t.lang_base("hi") == "hi"
    assert t.lang_base("od-IN") == t.lang_base("or") == "or"
    assert t.lang_base(None) is None and t.lang_base("unknown") is None
    assert t.same_language("hi-IN", "urdu")
    assert not t.same_language("hi-IN", "mr-IN")
