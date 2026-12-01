"""Swedish and Danish: NST pronunciation lexicons (Språkbanken, CC0) with compound splitting and eSpeak fallback.

    word -> NST lexicon (sv 927k / da 238k entries, manual SAMPA) | split into known compound parts
         -> eSpeak with maps/<lang>.json, each unit moved to the nearest NST unit (ipa.nearest)

NST transcriptions (field 11 of the semicolon-separated .pron files, Latin-1) are X-SAMPA with NST's
conventions: ' " "" % stress and tone accents, $ syllable, _ word, ¤ compound marker, * morph marker (dropped);
length ':' after the vowel; Swedish retroflexes with a backtick (n` t` d` l` s`), x\\ the sj-sound, s' the
tj-sound; Danish ? the stød (dropped: not a unit, as with eSpeak), 6 the vocalised r, D the soft d.

Files: /home/ubuntu/data3/lexicons/nst/{sv,da}/... (downloaded from www.nb.no/sbfil/leksikalske_databaser).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import ipa
from .espeak_g2p import EspeakG2P, load_map

NST = {
    "sv": Path("/home/ubuntu/data3/lexicons/nst/sv/NST svensk leksikon/swe030224NST.pron/swe030224NST.pron"),
    "da": Path("/home/ubuntu/data3/lexicons/nst/da/dan030224NST.pron/dan030224NST.pron"),
}
# NST SAMPA symbol -> IPA unit (length ':' is appended as ː)
SYMBOLS = {
    "sv": {"i": "i", "I": "ɪ", "e": "e", "E": "ɛ", "y": "y", "Y": "ʏ", "2": "ø", "9": "œ", "}": "ʉ", "u0": "ɵ",
           "u": "u", "U": "ʊ", "o": "o", "O": "ɔ", "a": "a", "A": "ɑ",
           "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ", "f": "f", "v": "v", "s": "s", "h": "h",
           "m": "m", "n": "n", "N": "ŋ", "l": "l", "r": "r", "j": "j", "x\\": "ɧ", "s'": "ɕ",
           "n`": "ɳ", "t`": "ʈ", "d`": "ɖ", "l`": "ɭ", "s`": "ʂ"},
    "da": {"i": "i", "e": "e", "E": "ɛ", "y": "y", "2": "ø", "9": "œ", "a": "a", "A": "ɑ", "u": "u", "o": "o",
           "O": "ɔ", "Q": "ɒ", "@": "ə", "6": "ɐ",
           "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ", "f": "f", "v": "v", "s": "s", "h": "h",
           "m": "m", "n": "n", "N": "ŋ", "l": "l", "r": "ʁ", "R": "ʁ", "j": "j", "w": "w", "D": "ð", "s'": "ɕ"},
}
_SKIP = set("'\"%$_¤*?-")
LINKS = {"sv": ("s", "e", "a", "u", "o"), "da": ("s", "e")}       # linking morphemes between compound parts


def tokenize(trans: str, table: dict[str, str]) -> list[str] | None:
    """NST transcription -> IPA units; None if it holds a symbol outside the table."""
    out, i = [], 0
    while i < len(trans):
        c = trans[i]
        if c in _SKIP:
            i += 1
            continue
        for n in (2, 1):
            sym = trans[i:i + n]
            if sym in table and (n == 2 or trans[i + 1:i + 2] not in ("\\", "'", "`", "0")):
                unit = table[sym]
                i += n
                if trans[i:i + 1] == ":":
                    unit += "ː"
                    i += 1
                out.append(unit)
                break
        else:
            return None
    return out


def load_nst(lang: str, path: Path | None = None) -> tuple[dict[str, list[str]], Counter]:
    """lower-case word -> units. Single words only; a common word wins over a same-spelled name."""
    table = SYMBOLS[lang]
    lex: dict[str, tuple[int, list[str]]] = {}
    bad: Counter = Counter()
    for line in Path(path or NST[lang]).read_text(encoding="latin-1").splitlines():
        f = line.split(";")
        if len(f) < 12 or not f[11] or "_" in f[0] or " " in f[0]:
            continue
        units = tokenize(f[11], table)
        if units is None:
            bad[f[11]] += 1
            continue
        rank = 1 if f[1].startswith("PM") else 0               # proper names after common words
        w = f[0].lower()
        if w not in lex or rank < lex[w][0]:
            lex[w] = (rank, units)
    return {w: u for w, (_, u) in lex.items()}, bad


class NSTG2P:
    def __init__(self, lang: str, path: Path | None = None, strict: bool = True, dump: Path | None = None):
        """dump: the lexicon as shipped with a model (word<TAB>units per line, gzip; written by `save`), already
        folded onto the inventory. Otherwise the NST .pron file is read."""
        self.lang = lang
        self.strict = strict
        if dump is not None:
            import gzip
            with gzip.open(dump, "rt", encoding="utf-8") as f:
                self.lex = {w: u.split() for w, u in (line.rstrip("\n").split("\t") for line in f)}
            self.bad = Counter()
            self.inventory = sorted({u for p in self.lex.values() for u in p})
        else:
            self.lex, self.bad = load_nst(lang, path)
            units = Counter(u for p in self.lex.values() for u in p)
            self.inventory = sorted(u for u, c in units.items() if c >= 20)
            rare = {u for u in units if units[u] < 20}
            if rare:                                               # rare units -> nearest frequent one
                self.lex = {w: [u if u not in rare else ipa.nearest(u, self.inventory)[0] for u in p]
                            for w, p in self.lex.items()}
        cfg = load_map(lang)
        self.cfg = {**cfg, "inventory": self.inventory, "g2p": "NST lexicon + compounds + eSpeak"}
        self.map: dict[str, list[str]] = {}
        self.espeak = EspeakG2P(cfg, strict=strict)
        self._near: dict[str, list[str]] = {}
        self.source: Counter = Counter()
        self.approx_words: set[str] = set()

    def _fold(self, units: list[str]) -> list[str]:
        """eSpeak units -> NST inventory."""
        out = []
        for u in units:
            if u not in self._near:
                self._near[u] = [u] if u in self.inventory else ipa.nearest(u, self.inventory)
            out += self._near[u]
        return out

    def compound(self, w: str, depth: int = 0) -> list[str] | None:
        """Longest known head + known (or recursively split) tail, with optional linking morpheme."""
        if w in self.lex:
            return self.lex[w]
        if depth > 3 or len(w) < 6:
            return None
        for k in range(len(w) - 3, 2, -1):
            head, tail = w[:k], w[k:]
            if head not in self.lex:
                continue
            rest = self.compound(tail, depth + 1)
            if rest is not None:
                return self.lex[head] + rest
            for link in LINKS[self.lang]:
                if tail.startswith(link) and len(tail) > len(link) + 2:
                    rest = self.compound(tail[len(link):], depth + 1)
                    if rest is not None:
                        return self.lex[head] + self.lex.get(link, self._fold(self.espeak([link]).get(link) or [])) \
                            + rest
        return None

    def __call__(self, words: list[str]) -> dict[str, list[str] | None]:
        out: dict[str, list[str] | None] = {}
        todo = []
        for w in dict.fromkeys(words):
            s = w.replace("*", "")
            parts = [p for p in s.split("-") if p]
            if s in self.lex:
                out[w] = self.lex[s]
                self.source["nst"] += 1
                continue
            got = [self.compound(p) for p in parts]
            if parts and all(g is not None for g in got):
                out[w] = [u for g in got for u in g]
                self.source["nst compound"] += 1
            else:
                todo.append(w)
        if todo:
            es = self.espeak(todo)
            self.approx_words |= self.espeak.approx_words
            for w in todo:
                out[w] = self._fold(es[w]) if es.get(w) else None
                self.source["espeak"] += 1
        return out

    def save(self, path: Path) -> None:
        import gzip
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for w, u in sorted(self.lex.items()):
                if w and "\t" not in w and u:
                    f.write(f"{w}\t{' '.join(u)}\n")
