"""eSpeak-ng G2P with a per-language map onto that language's own unit inventory (maps/<lang>.json).

    word -> eSpeak IPA tokens (no stress, language switches removed) -> map -> units of the inventory

A map file holds:
  espeak      eSpeak voice (pt-br, fr-fr, ...)
  library     "loader" (espeak-ng 1.52 from the espeakng-loader wheel; has Ukrainian) or "system" (1.50)
  inventory   the language's units (IPA names). Only these can come out.
  map         eSpeak token -> list of units ([] drops it). Covers eSpeak quirks, allophones that are merged,
              and the phones of other languages that eSpeak's language switching produces (English words).
  strip_prefix  token prefixes carrying no unit of their own (Danish stød 'ʔe' -> 'e')
  sequences   adjacent eSpeak tokens that are one unit ("t h" -> tʰ in Korean)
Tokens not in map/inventory: a long consonant 'tː' becomes two units (geminate), a long vowel its short unit if
the long one is not in the inventory; anything else is unknown. strict (training): the word gets no
pronunciation (reported). lenient (inference): the nearest unit(s) by phonetic features (ipa.nearest), and a word
eSpeak says nothing for is phonemized letter by letter, so every word gets a pronunciation.
"""
from __future__ import annotations

import logging
import os
import unicodedata
from collections import Counter

from .ipa import CONSONANTS, nearest
from .units import speakable

LOG = logging.getLogger(__name__)
_MAPS: dict[str, dict] = {}        # language -> map; filled from the model folder's g2p.json (lang.make_g2p)


def register_map(lang: str, cfg: dict) -> None:
    _MAPS[lang] = cfg


def load_map(lang: str) -> dict:
    if lang not in _MAPS:
        raise KeyError(f"no G2P map registered for {lang!r}: the model folder has no g2p.json")
    return _MAPS[lang]


def _system_library() -> str | None:
    """Full path of the installed espeak-ng library. The bare name ("libespeak-ng.so.1") must not be handed to
    the loader: once the wheel's library is in the process, dlopen resolves that name to the wheel's copy, which
    then starts without its data directory and takes the process down."""
    import ctypes.util
    import glob
    import subprocess
    for name in ("espeak-ng", "espeak"):
        so = ctypes.util.find_library(name)
        if not so:
            continue
        if os.path.isabs(so):
            return so
        try:
            out = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                if line.strip().startswith(so + " ") and "=>" in line:
                    return line.split("=>", 1)[1].strip()
        except (OSError, subprocess.SubprocessError):
            pass
        for d in ("/usr/lib", "/usr/lib64", "/usr/local/lib", "/opt/homebrew/lib", "/opt/local/lib"):
            hits = glob.glob(f"{d}/{so}") + glob.glob(f"{d}/*/{so}")
            if hits:
                return hits[0]
    return None


def select_library(library: str) -> None:
    """Point phonemizer at the eSpeak build the model's pronunciations were made with: "loader" = espeak-ng 1.52
    from the espeakng-loader wheel, "system" = the installed espeak-ng (German: 1.50). A missing system library
    falls back to the wheel, so only `pip install` is ever needed. Call it right before creating a backend: the
    backend keeps the library it was created with, so languages with different builds can live in one process."""
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    set_data = getattr(EspeakWrapper, "set_data_path", None)          # phonemizer >= 3.3
    if library == "system":
        path = _system_library()
        if path:
            EspeakWrapper.set_library(path)
            if set_data:
                set_data(None)
            os.environ.pop("ESPEAK_DATA_PATH", None)
            return
        LOG.info("no system espeak-ng; using the espeakng-loader wheel")
    import espeakng_loader
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    if set_data:
        set_data(espeakng_loader.get_data_path())
    else:
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()


def _backend(voice: str, library: str):
    from phonemizer.backend import EspeakBackend
    select_library(library)
    return EspeakBackend(voice, with_stress=False, language_switch="remove-flags")


class EspeakG2P:
    def __init__(self, cfg: dict, njobs: int = 8, strict: bool = True):
        self.cfg = cfg
        nfc = lambda x: unicodedata.normalize("NFC", x)          # eSpeak writes nasal vowels decomposed (u + ̃)
        self.inventory = [nfc(u) for u in cfg["inventory"]]
        self.inv = set(self.inventory)
        self.map = {nfc(k): [nfc(u) for u in v] for k, v in cfg.get("map", {}).items()}
        self.strip = tuple(cfg.get("strip_prefix", []))
        self.sequences = {tuple(k.split()): v for k, v in cfg.get("sequences", {}).items()}   # 't h' -> tʰ
        bad = {u for v in self.map.values() for u in v} - self.inv
        if bad:
            raise ValueError(f"{cfg['espeak']}: map targets outside the inventory: {sorted(bad)}")
        self.njobs = njobs
        self.strict = strict
        self.approx: Counter = Counter()          # lenient mode: token -> how often it was approximated
        self.approx_words: set[str] = set()
        self.unknown: Counter = Counter()
        self.unknown_examples: dict[str, list[str]] = {}
        self._be = None

    def token(self, t: str) -> list[str] | None:
        t = unicodedata.normalize("NFC", t)
        if t in self.map:
            return self.map[t]
        if t in self.inv:
            return [t]
        for p in self.strip:
            if t.startswith(p) and len(t) > len(p):
                return self.token(t[len(p):])
        if t.endswith("ː") and len(t) > 1:
            base = self.token(t[:-1])
            if base and len(base) == 1 and base[0] in self.inv:
                return base * 2 if base[0][0] in CONSONANTS else base
        return None

    def tokens(self, word: str, toks: list[str]) -> list[str] | None:
        out = []
        if self.sequences:
            merged, i = [], 0
            while i < len(toks):
                for n in (2, 3):
                    key = tuple(toks[i:i + n])
                    if len(key) == n and key in self.sequences:
                        merged.append(key)
                        i += n
                        break
                else:
                    merged.append(toks[i])
                    i += 1
            toks = merged
        for t in toks:
            if isinstance(t, tuple):            # a merged token sequence
                out += self.sequences[t]
                continue
            u = self.token(t)
            if u is None:
                self.unknown[t] += 1
                self.unknown_examples.setdefault(t, [])
                if len(self.unknown_examples[t]) < 5:
                    self.unknown_examples[t].append(word)
                if self.strict:
                    return None
                u = nearest(t, self.inventory)
                self.approx[f"{t} -> {' '.join(u) or '(dropped)'}"] += 1
                self.approx_words.add(word)
            out += u
        return out or None

    def raw(self, words: list[str]) -> list[list[str]]:
        from phonemizer.separator import Separator
        if self._be is None:
            self._be = _backend(self.cfg["espeak"], self.cfg.get("library", "loader"))
        sep = Separator(phone=" ", word=" | ", syllable="")
        words = list(words)

        def run(ws):
            """eSpeak can segfault on rare words (seen in Ukrainian): the joblib worker dies, the batch is
            bisected and the offending word gets no pronunciation (its utterances are dropped in training)."""
            if not ws:
                return []
            if not self.strict:           # inference: in this process (no worker start-up per unknown word)
                return self._be.phonemize(ws, separator=sep, strip=True, njobs=1)
            try:
                if len(ws) == 1:          # two copies so the word still runs in a worker process
                    return self._be.phonemize(ws * 2, separator=sep, strip=True, njobs=2)[:1]
                return self._be.phonemize(ws, separator=sep, strip=True, njobs=max(2, self.njobs))
            except Exception as exc:  # noqa: BLE001
                if len(ws) == 1:
                    self.crashed.append(ws[0])
                    return [""]
                if "Terminated" not in type(exc).__name__ and "Terminated" not in str(exc):
                    raise
                h = len(ws) // 2
                return run(ws[:h]) + run(ws[h:])

        if not hasattr(self, "crashed"):
            self.crashed = []
        prons = run(words)
        return [p.replace("|", " ").split() for p in prons]

    def __call__(self, words: list[str]) -> dict[str, list[str] | None]:
        """Pronunciations for many words at once (one eSpeak batch); fragments 'hol*' are phonemized as 'hol'."""
        words = list(dict.fromkeys(words))
        spoken = [speakable(w.replace("*", ""), self.cfg.get("language", "")) for w in words]
        out = {w: self.tokens(w, r) for w, r in zip(words, self.raw(spoken))}
        if not self.strict:                     # eSpeak said nothing: letter by letter, then a neutral vowel
            empty = [w for w, p in out.items() if not p]
            if empty:
                letters = sorted({c for w in empty for c in w if c.isalpha()})
                per = {c: self.tokens(c, r) or [] for c, r in zip(letters, self.raw(letters))}
                for w in empty:
                    out[w] = [u for c in w if c.isalpha() for u in per.get(c, [])] or nearest("ə", self.inventory)
                    self.approx["(spelled) " + w] += 1
                    self.approx_words.add(w)
        return out
