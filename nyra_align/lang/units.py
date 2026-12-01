"""Units shared by every language: silence, the vocal-sound tags and transcript normalisation.

Every vocal-sound tag of the verbatim transcripts is one acoustic unit, with the same names as the English
model (phone_inventory.SOUND_TAG_PHONES), so the units mean the same thing in every language. Fillers ([UH],
[UM]) are units of their own, not phones: their realisation differs per language (German "äh", French "euh",
Japanese "えー") and they are often several hundred ms long, which one self-looping unit models well.
"""
from __future__ import annotations

import re
import unicodedata

SIL = "SIL"
SOUND_UNITS = {                      # tag (lower case, without brackets) -> unit
    "uh": "FUH", "um": "FUM",
    "laughter": "LAU", "breath": "BRE", "sigh": "SGH", "cough": "COF", "throatclearing": "TCL",
    "sniff": "SNF", "lipsmack": "LPS", "yawn": "YWN",
    "noise": "NSN", "crying": "CRY", "scream": "SCR", "sneeze": "SNZ",
}
# tree questions over the sound units (the phones' questions come from ipa.questions)
SOUND_QUESTIONS = [
    ["FUH", "FUM"],                                  # fillers (voiced, vowel-like)
    ["BRE", "SGH", "YWN", "SNF"],                    # breathing
    ["COF", "TCL", "SNZ"],                           # throat / bursts
    ["LAU", "CRY", "SCR"],                           # voiced non-speech
]

TAG_RE = re.compile(r"^\[([A-Za-z]+)\]$")
_EDGE_PUNCT = re.compile(r"^[^\w\[]+|[^\w\]*]+$")
_INNER_DROP = re.compile(r"[^\w'\-*\[\]]")
_INNER_SEP = re.compile(r"(?<=\w)[.@/_:+](?=\w)")      # max.müller@gmx.de -> max-müller-gmx-de (parts pronounced)
NATIVE_SCRIPTS = {"ru": {"CYRILLIC"}, "uk": {"CYRILLIC"}, "el": {"GREEK"}, "ko": {"HANGUL"},
                  "ja": {"HIRAGANA", "KATAKANA", "CJK"}}
_MOJIBAKE = re.compile("[ÃÄÅĂÂÐ][\u0080-ſ]")
_DROP_CHARS = dict.fromkeys(map(ord, "­​‌‍⁠﻿"))   # soft hyphen, zero widths
_DROP_CHARS.update(dict.fromkeys(map(ord, "ʼ’ʹ′`´"), "'"))  # apostrophe variants -> '

_STRESS = {"́", "̀"}                      # combining stress accents (Russian / Ukrainian text)


def fix_mojibake(word: str) -> str:
    """'geÃ§en' -> 'geçen', 'Ă©' -> 'é': UTF-8 text that was decoded as cp1252 / latin-1 / cp1250."""
    if not _MOJIBAKE.search(word):
        return word
    for enc in ("cp1252", "latin-1", "cp1250"):
        try:
            fixed = word.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if not _MOJIBAKE.search(fixed):
            return fixed
    return word


def normalise(text: str, strip_stress: bool = False) -> str:
    text = unicodedata.normalize("NFC", text.translate(_DROP_CHARS))
    text = " ".join(fix_mojibake(w) for w in text.split())
    if strip_stress:
        text = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", text)
                                                    if c not in _STRESS))
    return text


def tokens(text: str, strip_stress: bool = False) -> list[str] | None:
    """Verbatim transcript -> word tokens: lower case, edge punctuation removed, tags as '[uh]', fragments
    keep their '*' ('hol*'). Returns None if the text cannot be used (replacement characters)."""
    text = normalise(text, strip_stress)
    if "�" in text:
        return None
    out = []
    for raw in text.split():
        w = _EDGE_PUNCT.sub("", raw)
        m = TAG_RE.match(w)
        if m:
            out.append(f"[{m.group(1).lower()}]")
            continue
        w = _INNER_DROP.sub("", _INNER_SEP.sub("-", w.lower())).strip("'-")
        if w.strip("*"):
            out.append(w)
    return out


def scripts(word: str) -> set[str]:
    return {unicodedata.name(c, "?").split()[0] for c in word if c.isalpha()}


def speakable(word: str, lang: str) -> str:
    """The word as the G2P should read it: words in a script the language does not use (Cyrillic in a French
    transcript) are transliterated to Latin, which every G2P reads (eSpeak would otherwise spell out the script
    name of every letter). Latin is always allowed."""
    allowed = NATIVE_SCRIPTS.get(lang, set()) | {"LATIN"}
    if scripts(word) <= allowed:
        return word
    from anyascii import anyascii
    return anyascii(word).lower()


def sound_unit(token: str) -> str | None:
    m = TAG_RE.match(token)
    return SOUND_UNITS.get(m.group(1).lower()) if m else None
