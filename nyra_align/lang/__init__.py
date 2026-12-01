"""Pronunciations per language, exactly as the models were trained.

Every model folder says how its words are pronounced: meta.json["g2p"]["kind"] names one of the G2P classes
below, and g2p.json (plus the data files it names, all in the model folder) configures it. A new language that
uses eSpeak with a unit map therefore needs no code: a folder with meta.json, model.npz, lexicon.txt, g2p.json.

  espeak      eSpeak-ng + per-language unit map (espeak_g2p.py)
  german      nyra pronunciation dictionary, eSpeak fallback (german.py)
  nordic      NST lexicon + compound splitting, eSpeak fallback (nordic.py; sv, da)
  korean      hangul rules, eSpeak fallback (korean.py)
  ukrainian   spelling rules, eSpeak fallback (ukrainian.py)
  japanese    MeCab readings + kana rules (japanese.py; needs the [ja] extra)

`Pronouncer(model)(text)` gives one entry per aligned word: (key, original, pronunciations). Lookup order: the
model's lexicon, the vocal-sound tags, the G2P; a unit the model was not trained with is replaced by the nearest
one it knows. Inference is lenient: every spoken word gets a pronunciation, because a skipped word would push its
audio into its neighbours.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from . import ipa
from .espeak_g2p import register_map
from .units import normalise, sound_unit, tokens

LOG = logging.getLogger(__name__)
STRIP_STRESS = {"ru", "uk"}            # stress accents written in the text are not part of the word
# CrisperWhisper-style cut-off: "resched-," (trailing hyphen) = the fragment "resched*"
_CUTOFF = re.compile(r"^(.*\w)-+([^\w\[\]*]*)$")


def _espeak(lang, cfg, model_dir):
    from .espeak_g2p import EspeakG2P
    return EspeakG2P(cfg, strict=False)


def _german(lang, cfg, model_dir):
    from .german import GermanG2P
    return GermanG2P(model_dir / cfg["dictionary"], strict=False)


def _nordic(lang, cfg, model_dir):
    from .nordic import NSTG2P
    return NSTG2P(lang, strict=False, dump=model_dir / cfg["lexicon"])


def _korean(lang, cfg, model_dir):
    from .korean import KoreanG2P
    return KoreanG2P(strict=False)


def _ukrainian(lang, cfg, model_dir):
    from .ukrainian import UkrainianG2P
    return UkrainianG2P(strict=False)


def _japanese(lang, cfg, model_dir):
    try:
        from .japanese import JapaneseG2P
        return JapaneseG2P(strict=False)
    except ImportError as exc:
        raise ImportError("Japanese needs MeCab: pip install 'nyra-forced-aligner[ja]'") from exc


G2P_KINDS = {"espeak": _espeak, "german": _german, "nordic": _nordic, "korean": _korean,
             "ukrainian": _ukrainian, "japanese": _japanese}


def make_g2p(lang: str, kind: str, model_dir: Path):
    """The lenient (inference) G2P of a model folder."""
    if kind not in G2P_KINDS:
        raise ValueError(f"unknown G2P kind {kind!r} (this version knows {', '.join(G2P_KINDS)}); "
                         f"upgrade nyra-forced-aligner")
    p = Path(model_dir) / "g2p.json"
    cfg = json.loads(p.read_text()) if p.exists() else {"language": lang}
    register_map(lang, cfg)
    return G2P_KINDS[kind](lang, cfg, Path(model_dir))


class Pronouncer:
    def __init__(self, lang: str, kind: str, model_dir: Path, lexicon: dict[str, list[list[str]]],
                 phones: set[str], sound_units: set[str]):
        """lexicon: the model's word -> pronunciations; phones: every unit the model has;
        sound_units: its vocal-sound units (never used for a spoken word)."""
        self.lang = lang
        self.lexicon = {w: [list(p) for p in prons] for w, prons in lexicon.items()}
        self.phones = set(phones)
        self.sounds = set(sound_units)
        self.speech = sorted(self.phones - self.sounds - {"SIL", "<eps>"})
        self.kind, self.model_dir = kind, Path(model_dir)
        self._g2p = None
        self._near: dict[str, list[str]] = {}
        self.sources: dict[str, str] = {}           # word key -> lexicon | g2p | approximated

    @property
    def g2p(self):
        if self._g2p is None:                       # built on the first word outside the lexicon
            self._g2p = make_g2p(self.lang, self.kind, self.model_dir)
        return self._g2p

    def _fit(self, units: list[str] | None) -> list[str] | None:
        """Units the model does not have -> the nearest ones it has."""
        if not units:
            return None
        out = []
        for u in units:
            if u not in self.phones or u in self.sounds:
                if u not in self._near:
                    self._near[u] = ipa.nearest(u, self.speech)
                out += self._near[u]
            else:
                out.append(u)
        return out or None

    def _raw_tokens(self, text: str) -> list[tuple[str, str]]:
        """(original token, normalised word) per transcript token that is a word or a tag."""
        strip = self.lang in STRIP_STRESS
        out = []
        for raw in normalise(text, strip).split():
            m = _CUTOFF.match(raw)
            tok = tokens(m.group(1) + "*" if m and not raw.startswith("[") else raw, strip_stress=strip)
            if tok:
                out.append((raw, tok[0]))
        return out

    def __call__(self, text: str) -> tuple[list[tuple[str, str, list[list[str]]]], list[str]]:
        """-> ([(key, original, pronunciations)], skipped originals)"""
        pairs = self._raw_tokens(text)
        words: list[tuple[str, str]] = []           # (key, original)
        new: dict[str, list[str] | None] = {}
        if self.kind == "japanese":                 # a chunk is a phrase: MeCab splits it into words
            chunks = [w for _, w in pairs if not w.startswith("[")]
            j = 0
            for raw, w in pairs:
                if w.startswith("["):
                    words.append((w, raw))
                    continue
                for key, units in self.g2p.chunk(w, chunks[j + 1:]):
                    words.append((key, key.rstrip("*").rsplit("_", 1)[0] + ("*" if key.endswith("*") else "")))
                    if key not in self.lexicon:
                        new[key] = units
                j += 1
        else:
            words = [(w, raw) for raw, w in pairs]
            todo = list(dict.fromkeys(w for w, _ in words if not w.startswith("[") and w not in self.lexicon))
            if todo:
                new = self.g2p(todo)
        approx = getattr(self._g2p, "approx_words", set()) if self._g2p is not None else set()
        for key, units in new.items():
            fitted = self._fit(units)
            if fitted:
                self.lexicon[key] = [fitted]
                self.sources[key] = "approximated" if key in approx or fitted != units else "g2p"
                LOG.info("OOV %r -> %s (%s)", key, " ".join(fitted), self.sources[key])
        out, skipped = [], []
        for key, raw in words:
            if key.startswith("["):
                unit = sound_unit(key)
                if unit in self.phones:
                    out.append((key, raw, [[unit]]))
                else:
                    skipped.append(raw)
            elif key in self.lexicon:
                out.append((key, raw, self.lexicon[key]))
            else:
                skipped.append(raw)
        return out, skipped
