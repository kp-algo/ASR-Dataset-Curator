"""Transcript normalization, script detection and CER."""

import re
import unicodedata
from collections import Counter

import jiwer
from indic_transliteration import sanscript

# Unicode block -> (ISO 15924 code, indic-transliteration scheme)
_BLOCKS = [
    (0x0900, 0x097F, "Deva", sanscript.DEVANAGARI),
    (0x0980, 0x09FF, "Beng", sanscript.BENGALI),
    (0x0A00, 0x0A7F, "Guru", sanscript.GURMUKHI),
    (0x0A80, 0x0AFF, "Gujr", sanscript.GUJARATI),
    (0x0B00, 0x0B7F, "Orya", sanscript.ORIYA),
    (0x0B80, 0x0BFF, "Taml", sanscript.TAMIL),
    (0x0C00, 0x0C7F, "Telu", sanscript.TELUGU),
    (0x0C80, 0x0CFF, "Knda", sanscript.KANNADA),
    (0x0D00, 0x0D7F, "Mlym", sanscript.MALAYALAM),
    (0x0600, 0x06FF, "Arab", None),
    (0x0750, 0x077F, "Arab", None),
    (0x1C50, 0x1C7F, "Olck", None),
    (0xABC0, 0xABFF, "Mtei", None),
]
_SCHEME = {script: scheme for _, _, script, scheme in _BLOCKS if scheme}

# Language -> scripts a correct transcript may be written in
_SCRIPTS = {
    "hi": {"Deva"}, "mr": {"Deva"}, "ne": {"Deva"}, "sa": {"Deva"}, "kok": {"Deva"}, "mai": {"Deva"},
    "doi": {"Deva"}, "brx": {"Deva"}, "bn": {"Beng"}, "as": {"Beng"}, "pa": {"Guru"}, "gu": {"Gujr"},
    "or": {"Orya"}, "ta": {"Taml"}, "te": {"Telu"}, "kn": {"Knda"}, "ml": {"Mlym"}, "en": {"Latn"},
    "ur": {"Arab"}, "sat": {"Olck", "Deva"}, "ks": {"Arab", "Deva"}, "sd": {"Arab", "Deva"},
    "mni": {"Beng", "Mtei"},
}
_NAMES = {
    "hindi": "hi", "marathi": "mr", "nepali": "ne", "sanskrit": "sa", "bengali": "bn", "assamese": "as",
    "punjabi": "pa", "panjabi": "pa", "gujarati": "gu", "odia": "or", "oriya": "or", "od": "or",
    "tamil": "ta", "telugu": "te", "kannada": "kn", "malayalam": "ml", "english": "en", "urdu": "ur",
    "sindhi": "sd",
}


def normalize(text: str) -> str:
    """NFC, lowercase, no punctuation, single spaces.

    Filters by Unicode category, because `\\w` treats Indic vowel signs as punctuation.
    """
    out = []
    for ch in unicodedata.normalize("NFC", text).lower():
        cat = unicodedata.category(ch)
        if ch in "'’" or cat == "Cf":  # apostrophes and zero-width joiners vanish
            continue
        out.append(ch if cat[0] in "LMN" else " ")
    return " ".join("".join(out).split())


def _script(ch: str) -> str | None:
    cp = ord(ch)
    for lo, hi, script, _ in _BLOCKS:
        if lo <= cp <= hi:
            return script
    return "Latn" if "LATIN" in unicodedata.name(ch, "") else None


def _script_counts(text: str) -> Counter[str]:
    return Counter(s for ch in text if unicodedata.category(ch)[0] in "LM" and (s := _script(ch)))


def dominant_script(text: str) -> str | None:
    counts = _script_counts(text)
    return counts.most_common(1)[0][0] if counts else None


def romanize(text: str) -> str:
    """Normalized text in plain Latin letters. Loses vowel length, so use it only across scripts."""
    words = []
    for word in normalize(text).split():
        scheme = _SCHEME.get(dominant_script(word) or "")
        if scheme:
            word = sanscript.transliterate(word, scheme, sanscript.IAST)
        word = "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if unicodedata.category(c)[0] in "LN")
        words.append(re.sub(r"(.)\1+", r"\1", word))
    return " ".join(words)


def cer(a: str, b: str) -> float | None:
    """Character error rate after normalization. None when exactly one text is empty.

    Texts in the same script are compared as written. Otherwise both are romanized first.
    """
    a, b = normalize(a), normalize(b)
    if not a and not b:
        return 0.0
    if not a or not b:
        return None
    if set(_script_counts(a)) != set(_script_counts(b)):
        a, b = romanize(a), romanize(b)
        if not a or not b:
            return None
    return float(jiwer.cer(a, b))


def jaccard(a: str, b: str) -> float | None:
    x, y = set(normalize(a).split()), set(normalize(b).split())
    return len(x & y) / len(x | y) if x | y else None


def lang_base(lang: str | None) -> str | None:
    """'hi-IN', 'Hindi' and 'hi' all become 'hi'. Unknown becomes None."""
    if not lang:
        return None
    base = lang.strip().lower()
    base = base if base in _NAMES else re.split(r"[-_]", base)[0]
    base = _NAMES.get(base, base)
    return None if base in ("unknown", "und", "") else base


def same_language(a: str | None, b: str | None) -> bool:
    """Spoken Hindi and Urdu are treated as one: models label the same speech either way."""
    x, y = lang_base(a), lang_base(b)
    return x is not None and (x == y or {x, y} == {"hi", "ur"})


def expected_scripts(lang: str | None) -> set[str]:
    return _SCRIPTS.get(lang_base(lang) or "", set())


def other_script_ratio(text: str, lang: str | None) -> float:
    """Share of words written in a script other than the language's own. Numbers are ignored."""
    expected = expected_scripts(lang)
    scripts = [s for w in normalize(text).split() if (s := dominant_script(w))]
    if not scripts or not expected:
        return 0.0
    return sum(s not in expected for s in scripts) / len(scripts)
