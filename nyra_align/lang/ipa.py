"""Phonetic features of IPA unit names, for the decision tree's phone-class questions.

A unit is an IPA string: a base symbol with optional modifiers (length ː or :, nasal ̃, palatalised ʲ, aspirated ʰ),
an affricate (ts, tʃ, dʑ, pf, ...) or a diphthong (aɪ, œy, ɐ̃ʊ̃). Questions are the sets of units sharing a feature
value (all nasals, all front vowels, all long vowels, ...), so every language gets the same kind of questions as
the English recipe's hand-written extra_questions.txt without writing them by hand.
"""
from __future__ import annotations

from collections import defaultdict

# vowels: height, backness, rounded
VOWELS = {
    "i": ("close", "front", False), "y": ("close", "front", True), "ɨ": ("close", "central", False),
    "ʉ": ("close", "central", True), "ɯ": ("close", "back", False), "u": ("close", "back", True),
    "ɪ": ("close", "front", False), "ʏ": ("close", "front", True), "ʊ": ("close", "back", True),
    "e": ("mid", "front", False), "ø": ("mid", "front", True), "ɘ": ("mid", "central", False),
    "ɵ": ("mid", "central", True), "ɤ": ("mid", "back", False), "o": ("mid", "back", True),
    "ə": ("mid", "central", False), "ɛ": ("mid", "front", False), "œ": ("mid", "front", True),
    "ɜ": ("mid", "central", False), "ʌ": ("mid", "back", False), "ɔ": ("mid", "back", True),
    "æ": ("open", "front", False), "ɐ": ("open", "central", False), "a": ("open", "front", False),
    "ɶ": ("open", "front", True), "ɑ": ("open", "back", False), "ɒ": ("open", "back", True),
}
# consonants: manner, place, voiced
CONSONANTS = {
    "p": ("stop", "labial", False), "b": ("stop", "labial", True), "t": ("stop", "coronal", False),
    "d": ("stop", "coronal", True), "ʈ": ("stop", "coronal", False), "ɖ": ("stop", "coronal", True),
    "c": ("stop", "palatal", False), "ɟ": ("stop", "palatal", True), "k": ("stop", "dorsal", False),
    "ɡ": ("stop", "dorsal", True), "g": ("stop", "dorsal", True), "q": ("stop", "dorsal", False),
    "ʔ": ("stop", "glottal", False),
    "m": ("nasal", "labial", True), "ɱ": ("nasal", "labial", True), "n": ("nasal", "coronal", True),
    "ɳ": ("nasal", "coronal", True), "ɲ": ("nasal", "palatal", True), "ŋ": ("nasal", "dorsal", True),
    "ɴ": ("nasal", "dorsal", True),
    "r": ("rhotic", "coronal", True), "ɾ": ("rhotic", "coronal", True), "ɹ": ("rhotic", "coronal", True),
    "ʀ": ("rhotic", "dorsal", True), "ʁ": ("rhotic", "dorsal", True),
    "ɸ": ("fricative", "labial", False), "β": ("fricative", "labial", True), "f": ("fricative", "labial", False),
    "v": ("fricative", "labial", True), "θ": ("fricative", "dental", False), "ð": ("fricative", "dental", True),
    "s": ("fricative", "coronal", False), "z": ("fricative", "coronal", True),
    "ʃ": ("fricative", "postalveolar", False), "ʒ": ("fricative", "postalveolar", True),
    "ʂ": ("fricative", "postalveolar", False), "ʐ": ("fricative", "postalveolar", True),
    "ɕ": ("fricative", "palatal", False), "ʑ": ("fricative", "palatal", True),
    "ç": ("fricative", "palatal", False), "ʝ": ("fricative", "palatal", True),
    "x": ("fricative", "dorsal", False), "ɣ": ("fricative", "dorsal", True), "χ": ("fricative", "dorsal", False),
    "ɧ": ("fricative", "postalveolar", False), "h": ("fricative", "glottal", False),
    "ɦ": ("fricative", "glottal", True),
    "ʋ": ("glide", "labial", True), "w": ("glide", "labial", True), "ɥ": ("glide", "palatal", True),
    "j": ("glide", "palatal", True), "ɰ": ("glide", "dorsal", True),
    "l": ("lateral", "coronal", True), "ɫ": ("lateral", "coronal", True), "ɭ": ("lateral", "coronal", True),
    "ʎ": ("lateral", "palatal", True), "ɬ": ("lateral", "coronal", False),
}
MODIFIERS = {"ː": "long", ":": "long", "̃": "nasalised", "ʲ": "palatalised", "ʰ": "aspirated",
             "̯": None, "̩": "syllabic", "̪": None, "ᵝ": None, "͈": "tense"}

PRECOMPOSED = {"ã": "a\u0303", "ẽ": "e\u0303", "ĩ": "i\u0303", "õ": "o\u0303", "ũ": "u\u0303", "ỹ": "y\u0303"}


def features(unit: str) -> dict:
    """Feature dict of an IPA unit; raises KeyError for symbols outside the tables."""
    unit = "".join(PRECOMPOSED.get(c, c) for c in unit)
    mods = {MODIFIERS[c] for c in unit if c in MODIFIERS} - {None}
    base = [c for c in unit if c not in MODIFIERS]
    if unit.endswith("h") and len(base) > 1 and base[0] in CONSONANTS:   # espeak-style aspiration (kh, ph)
        base, mods = base[:-1], mods | {"aspirated"}
    if not base:
        raise KeyError(unit)
    if all(c in VOWELS for c in base):
        h, b, r = VOWELS[base[0]]
        f = {"type": "vowel", "height": h, "backness": b, "rounded": r}
        if len(base) > 1:
            f["diphthong"] = True
            f["offglide"] = VOWELS[base[-1]][1]
    elif all(c in CONSONANTS for c in base):
        m, p, v = CONSONANTS[base[0]]
        if len(base) > 1:
            m2, p2, v2 = CONSONANTS[base[-1]]
            if m == "stop" and m2 == "fricative":
                m, p = "affricate", p2
            elif base == ["s", "x"]:
                m, p = "fricative", "postalveolar"
            else:                                          # cluster unit (rare): first segment's class
                pass
        f = {"type": "consonant", "manner": m, "place": p, "voiced": v}
    else:
        raise KeyError(unit)
    for mod in mods:
        f[mod] = True
    return f


def questions(units: list[str]) -> list[list[str]]:
    """Phone sets for the tree: one per feature value with at least two units, largest first, de-duplicated."""
    groups: dict[tuple, set] = defaultdict(set)
    for u in units:
        f = features(u)
        groups[("type", f["type"])].add(u)
        for k, v in f.items():
            if k == "type":
                continue
            groups[(f["type"], k, v)].add(u)
        if f["type"] == "consonant":
            groups[("sonorant", f["manner"] in ("nasal", "glide", "lateral", "rhotic"))].add(u)
            groups[("obstruent-voice", f["manner"] in ("stop", "fricative", "affricate"), f["voiced"])].add(u)
    out, seen = [], set()
    for s in sorted(groups.values(), key=lambda s: (-len(s), sorted(s))):
        key = frozenset(s)
        if len(s) >= 2 and key not in seen and len(s) < len(units):
            seen.add(key)
            out.append(sorted(s))
    return out


_HEIGHT = {"close": 0, "mid": 1, "open": 2}
_BACK = {"front": 0, "central": 1, "back": 2}
_MANNER = {"stop": 0, "affricate": 0.5, "fricative": 1, "glide": 1.75, "rhotic": 2.5, "lateral": 3.75, "nasal": 4.5}
_PLACE = {"labial": 0, "dental": 0.7, "coronal": 1, "postalveolar": 2, "palatal": 3, "dorsal": 4, "glottal": 5}
_MODS = ("long", "nasalised", "palatalised", "aspirated", "tense", "diphthong")


def distance(f: dict, g: dict) -> float:
    """Phonetic distance of two feature dicts (features()): manner > place > voicing for consonants, height and
    backness > rounding for vowels, modifiers least."""
    if f["type"] != g["type"]:
        return 10.0
    d = 0.25 * sum(bool(f.get(m)) != bool(g.get(m)) for m in _MODS)
    if f["type"] == "consonant":
        return (d + 1.5 * abs(_MANNER[f["manner"]] - _MANNER[g["manner"]]) + 0.6 * abs(_PLACE[f["place"]] - _PLACE[g["place"]])
                + 0.5 * (f["voiced"] != g["voiced"]))
    return (d + abs(_HEIGHT[f["height"]] - _HEIGHT[g["height"]]) + 0.75 * abs(_BACK[f["backness"]] - _BACK[g["backness"]])
            + 0.75 * (f["rounded"] != g["rounded"]))


def segments(token: str) -> list[str]:
    """'tʃʲ' -> ['t', 'ʃʲ'], 'aɪ' -> ['a', 'ɪ']: base symbols with their following modifiers."""
    out: list[str] = []
    for c in "".join(PRECOMPOSED.get(c, c) for c in token):
        if c in MODIFIERS and out:
            out[-1] += c
        elif c in VOWELS or c in CONSONANTS:
            out.append(c)
    return out


def nearest(token: str, inventory: list[str]) -> list[str]:
    """Closest inventory unit(s) for an IPA token the language map does not know: the closest single unit if it is
    close (distance <= 1) or the token is one segment, else one unit per segment (an unknown cluster or diphthong
    becomes its parts). Rhotics and laterals stay within their class when the language has one. Glottal sounds disappear in a language without any ([] , like Italian h); [] also for a
    token without IPA symbols."""
    feats = {u: features(u) for u in inventory}
    has_glottal = any(f.get("place") == "glottal" for f in feats.values())

    def one(f: dict) -> list[str]:
        if f.get("place") == "glottal" and not has_glottal:
            return []
        cands = list(feats)
        if f.get("manner") in ("rhotic", "lateral"):      # an r stays an r (French ʁ for English ɹ), an l an l
            same = [u for u in cands if feats[u].get("manner") == f["manner"]]
            cands = same or cands
        return [min(cands, key=lambda u: (distance(f, feats[u]), u))]

    if token in feats:
        return [token]
    segs = segments(token)
    try:
        f = features(token)
        best = one(f)
        if len(segs) <= 1 or not best or (not f.get("diphthong") and distance(f, feats[best[0]]) <= 1.0):
            return best
    except KeyError:
        pass
    out = []
    for s in segs:
        if s in feats:
            out.append(s)
            continue
        try:
            out += one(features(s))
        except KeyError:
            continue
    return out
