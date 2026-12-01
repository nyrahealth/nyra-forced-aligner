"""German: the nyra pronunciation dictionary with the phoneme recognizer's eSpeak fallback and mapping.

    word -> dictionary (phon_deu_hoch_nyra_phonemes_v3_llm.json) | hyphen parts | eSpeak 1.50 mapped
         -> recognizer mapping (maps/de.json: r-vowels / syllabic consonants / affricates split, rare merged)
         -> units with IPA length marks (a: -> aː)

The same pipeline as the German phoneme model (german_phonemizer.py), so aligner and recognizer share one
inventory; only the drop list is not applied: the vocal sounds are units here (units.SOUND_UNITS), also when the
dictionary writes them for a literal filler word (äh -> <uh> -> FUH).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .espeak_g2p import load_map, select_library
from .german_phonemizer import FILLERS, GermanPhonemizer, PhonemeMapping
from .units import SOUND_UNITS, speakable


def unit_name(p: str) -> str:
    """Dictionary phoneme -> unit: IPA length mark; <uh> / <um> / <cough> ... -> the shared sound units."""
    if p.startswith("<"):
        return SOUND_UNITS[p.strip("<>")]
    return p.replace(":", "ː")


class GermanG2P:
    def __init__(self, dictionary: str | Path | None = None, strict: bool = True):
        cfg = load_map("de")
        self.strict = strict
        self.approx_words: set[str] = set()
        self.cfg = cfg
        path = Path(dictionary or cfg["dictionary"])
        if path.suffix == ".gz":
            import gzip
            with gzip.open(path, "rt", encoding="utf-8") as f:
                lex = json.load(f)
        else:
            lex = json.loads(path.read_text())
        select_library(cfg.get("library", "system"))
        self.mapping = PhonemeMapping(map=cfg["map"], collapse_repeats=cfg["collapse_repeats"])
        self.ph = GermanPhonemizer(lex, mapping=self.mapping)
        self.inventory = [unit_name(p) for p in self.mapping.inventory() if p not in FILLERS]
        self.source: Counter = Counter()

    def word(self, w: str) -> list[str] | None:
        spoken = speakable(w.replace("*", ""), "de")
        if not spoken:
            return None
        if self.ph.lookup(spoken) is not None:
            self.source["dictionary"] += 1
        elif all(self.ph.lookup(p) is not None for p in spoken.split("-") if p) and "-" in spoken:
            self.source["dictionary parts"] += 1
        else:
            self.source["espeak"] += 1
        units = [unit_name(p) for p in self.mapping(self.ph.word(spoken))]
        if not units and not self.strict:           # nothing eSpeak could say: a schwa keeps the word's slot
            self.approx_words.add(w)
            return ["ə"]
        return units or None

    def __call__(self, words: list[str]) -> dict[str, list[str] | None]:
        return {w: self.word(w) for w in dict.fromkeys(words)}
