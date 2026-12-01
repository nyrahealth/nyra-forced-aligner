"""Ukrainian: rule-based G2P from Cyrillic spelling (nearly phonemic).

Rules:
  - soft dentals d t z s ts l n r -> dʲ tʲ zʲ sʲ tsʲ lʲ nʲ rʲ before ь, я ю є і (я ю є after a consonant
    are ʲ + vowel, elsewhere j + vowel; ї is always j i; after the apostrophe ' always j + vowel, no softening)
  - labials p b m ʋ f before і / я / ю (after a consonant) are palatalised too (pʲ bʲ mʲ ʋʲ fʲ); velars and
    postalveolars stay plain (half-soft, not distinguished)
  - softness spreads backwards through dental clusters (сніг = sʲ nʲ ...)
  - в after a vowel before a consonant or at the end is the glide w (вовк = ʋ o w k)
  - щ = ʃ tʃ; дж and дз in one morpheme = dʒ / d z; ться / шся = long tsʲ (tsʲ tsʲ a) / s s a
  - doubled consonant letters are two units (знання = z n a nʲ nʲ a)
  - г = ɦ, ґ = ɡ, и = ɪ, і = i, е = ɛ (no stress information: unstressed е/и are not reduced)
Latin words fall back to eSpeak (maps/uk.json), units moved to the nearest unit here.
"""
from __future__ import annotations

from collections import Counter

from . import ipa
from .espeak_g2p import EspeakG2P, load_map

CONS = {"б": "b", "в": "ʋ", "г": "ɦ", "ґ": "ɡ", "д": "d", "ж": "ʒ", "з": "z", "й": "j", "к": "k", "л": "l",
        "м": "m", "н": "n", "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "x", "ц": "ts", "ч": "tʃ",
        "ш": "ʃ", "щ": "ʃ tʃ"}
VOW = {"а": "a", "е": "ɛ", "и": "ɪ", "і": "i", "о": "o", "у": "u"}
IOT = {"я": "a", "ю": "u", "є": "ɛ", "ї": "i"}
SOFTENABLE = {"d", "t", "z", "s", "ts", "l", "n", "r"}
LABIAL_SOFT = {"p", "b", "m", "ʋ", "f"}
DENTAL = {"d", "t", "z", "s", "ts", "l", "n", "dz"}
INVENTORY = ["a", "ɛ", "ɪ", "i", "o", "u", "j", "w",
             "b", "bʲ", "d", "dʲ", "dʒ", "f", "fʲ", "ɡ", "ɦ", "k", "l", "lʲ", "m", "mʲ", "n", "nʲ", "p", "pʲ", "r", "rʲ",
             "s", "sʲ", "t", "tʲ", "ts", "tsʲ", "tʃ", "ʋ", "ʋʲ", "x", "z", "zʲ", "ʒ", "ʃ"]


def pronounce(word: str) -> list[str] | None:
    w = word.lower().replace("ʼ", "'").replace("’", "'")
    if not w or any(not ("а" <= c <= "я" or c in "іїєґ'-") for c in w):
        return None
    w = w.replace("-", "")
    w = w.replace("ться", "ЦЦа").replace("шся", "ССа")               # long ts / s
    out: list[list] = []                                             # [unit, is_consonant]
    i = 0
    while i < len(w):
        c = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c == "Ц":
            out.append(["ts", True])
            out[-1].append("soft")
        elif c == "С":
            out.append(["s", True])
        elif c == "д" and nxt in "жз" and nxt:
            out.append(["dʒ" if nxt == "ж" else "d", True])
            if nxt == "з":
                out.append(["z", True])
            i += 2
            continue
        elif c in CONS:
            for u in CONS[c].split():
                out.append([u, True])
        elif c in VOW:
            if c == "і" and out and out[-1][1]:
                out[-1].append("soft")
            out.append([VOW[c], False])
        elif c in IOT:
            after_cons = out and out[-1][1] and (i == 0 or w[i - 1] != "'")
            if c != "ї" and after_cons:
                out[-1].append("soft")
            else:
                out.append(["j", False])
            out.append([IOT[c], False])
        elif c == "ь":
            if out and out[-1][1]:
                out[-1].append("soft")
        elif c == "'":
            pass
        i += 1
    # softness: dentals (phonemic) and labials (before і / iotated vowels); spread back through dental clusters
    units = []
    for k, seg in enumerate(out):
        u, is_c = seg[0], seg[1]
        soft = "soft" in seg
        if soft and (u in SOFTENABLE or u in LABIAL_SOFT):
            u = u + "ʲ"
        units.append(u)
    for k in range(len(units) - 2, -1, -1):          # сніг: s before soft n
        if units[k] in DENTAL - {"l"} and units[k + 1].endswith("ʲ") and units[k + 1][:-1] in DENTAL:
            units[k] = units[k] + "ʲ"
    # в as glide after a vowel before a consonant / at the end
    vowels = set(VOW.values())
    for k, u in enumerate(units):
        if u == "ʋ" and k and units[k - 1] in vowels and (k + 1 == len(units) or units[k + 1] not in vowels):
            units[k] = "w"
    return [u for u in units if u] or None


class UkrainianG2P:
    def __init__(self, strict: bool = True):
        self.strict = strict
        self.inventory = list(INVENTORY)
        self.cfg = {**load_map("uk"), "inventory": self.inventory, "g2p": "spelling rules (ukrainian.py) + eSpeak"}
        self.map: dict[str, list[str]] = {}
        self.espeak = EspeakG2P(load_map("uk"), strict=strict)
        self._near: dict[str, list[str]] = {}
        self.source: Counter = Counter()
        self.approx_words: set[str] = set()

    def _fold(self, units: list[str]) -> list[str]:
        out = []
        for u in units:
            if u not in self._near:
                self._near[u] = [u] if u in self.inventory else ipa.nearest(u, self.inventory)
            out += self._near[u]
        return out

    def __call__(self, words: list[str]) -> dict[str, list[str] | None]:
        out, todo = {}, []
        for w in dict.fromkeys(words):
            p = pronounce(w.replace("*", ""))
            if p:
                out[w] = p
                self.source["rules"] += 1
            else:
                todo.append(w)
        if todo:
            es = self.espeak(todo)
            self.approx_words |= self.espeak.approx_words
            for w in todo:
                out[w] = self._fold(es[w]) if es.get(w) else None
                self.source["espeak"] += 1
        return out
