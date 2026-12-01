"""Japanese: MeCab (fugashi + unidic-lite) word segmentation and readings, then kana -> units by rule.

eSpeak cannot read kanji, and Japanese has no spaces, so the words are MeCab's tokens and a word's key is
'<surface>_<reading>' (日 is ひ, にち or か depending on context; the reading picks the pronunciation).
Units: 5 vowels and their long forms (ー, or two equal vowels), moraic nasal ɴ, palatalised consonants as units
of their own (kʲ ɡʲ ɲ ç bʲ pʲ mʲ ɾʲ), and the sokuon (ッ) as a doubled following consonant, which gives the
closure its duration. A sokuon before a vowel or at the end (an emphatic stop) is a glottal stop ʔ.
"""
from __future__ import annotations

import unicodedata

from .units import speakable

INVENTORY = ["a", "i", "ɯ", "e", "o", "aː", "iː", "ɯː", "eː", "oː", "ɴ", "j", "w",
             "k", "ɡ", "s", "z", "t", "d", "n", "h", "ç", "ɸ", "b", "p", "m", "ɾ", "ts", "tɕ", "ɕ", "dʑ",
             "kʲ", "ɡʲ", "ɲ", "bʲ", "pʲ", "mʲ", "ɾʲ", "ʔ"]

_ROWS = {  # consonant per row, vowels a i u e o; None = no kana
    "": "アイウエオ", "k": "カキクケコ", "ɡ": "ガギグゲゴ", "s": "サシスセソ", "z": "ザジズゼゾ",
    "t": "タチツテト", "d": "ダヂヅデド", "n": "ナニヌネノ", "h": "ハヒフヘホ", "b": "バビブベボ",
    "p": "パピプペポ", "m": "マミムメモ", "ɾ": "ラリルレロ",
}
VOWEL = "aiɯeo"
KANA: dict[str, tuple[str, str]] = {}
for c, row in _ROWS.items():
    for v, k in zip(VOWEL, row):
        KANA[k] = (c, v)
KANA.update({"シ": ("ɕ", "i"), "ジ": ("dʑ", "i"), "チ": ("tɕ", "i"), "ヂ": ("dʑ", "i"), "ツ": ("ts", "ɯ"),
             "ヅ": ("z", "ɯ"), "ヒ": ("ç", "i"), "フ": ("ɸ", "ɯ"), "ヤ": ("j", "a"), "ユ": ("j", "ɯ"),
             "ヨ": ("j", "o"), "ワ": ("w", "a"), "ヰ": ("", "i"), "ヱ": ("", "e"), "ヲ": ("", "o"),
             "ヴ": ("b", "ɯ"), "ヮ": ("w", "a")})
SMALL_Y = {"ャ": "a", "ュ": "ɯ", "ョ": "o"}
SMALL_V = {"ァ": "a", "ィ": "i", "ゥ": "ɯ", "ェ": "e", "ォ": "o"}
PALATAL = {"k": "kʲ", "ɡ": "ɡʲ", "n": "ɲ", "h": "ç", "b": "bʲ", "p": "pʲ", "m": "mʲ", "ɾ": "ɾʲ",
           "ɕ": "ɕ", "dʑ": "dʑ", "tɕ": "tɕ", "ç": "ç", "z": "dʑ", "s": "ɕ", "t": "tɕ", "d": "dʑ", "ɸ": "ɸ"}
LONG = {v: v + "ː" for v in VOWEL}


def hira2kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def kana_units(kana: str) -> list[str] | None:
    """Katakana reading -> units; None if it contains anything else."""
    moras: list[list[str]] = []          # [consonant, vowel] or ["ɴ"] / ["Q"]
    for ch in hira2kata(kana):
        if ch in KANA:
            moras.append(list(KANA[ch]))
        elif ch in SMALL_Y and moras and len(moras[-1]) == 2:
            c = moras[-1][0]
            moras[-1] = [PALATAL.get(c, c) if c else "j", SMALL_Y[ch]]
        elif ch in SMALL_V and moras and len(moras[-1]) == 2:
            c, v = moras[-1]
            if c == "" and v == "ɯ":     # ウィ ウェ ウォ
                c = "w"
            elif c == "" and v == "i":   # イェ
                c = "j"
            moras[-1] = [c, SMALL_V[ch]]
        elif ch == "ン":
            moras.append(["ɴ"])
        elif ch == "ッ":
            moras.append(["Q"])
        elif ch == "ー":
            moras.append(["ー"])
        else:
            return None
    out: list[str] = []
    for i, m in enumerate(moras):
        if m == ["ɴ"]:
            out.append("ɴ")
        elif m == ["Q"]:
            nxt = moras[i + 1] if i + 1 < len(moras) else None
            if nxt and len(nxt) == 2 and nxt[0]:
                out.append({"tɕ": "t", "ts": "t", "dʑ": "d"}.get(nxt[0], nxt[0]))
            else:
                out.append("ʔ")
        elif m == ["ー"]:
            if out and out[-1] in LONG:
                out[-1] = LONG[out[-1]]
        else:
            c, v = m
            if c:
                out.append(c)
            if not c and out and out[-1] == v:       # equal vowels across a mora boundary: one long vowel
                out[-1] = LONG[v]
            else:
                out.append(v)
    return out or None


# Latin text in Japanese transcripts (e-mail addresses, names): Hepburn romaji is read as Japanese, everything
# else is spelled with the Japanese letter names (www = ダブリューダブリューダブリュー).
LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ "
                   "オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット".split()))
_ROMAJI = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ", "shi": "シ", "chi": "チ", "tsu": "ツ", "fu": "フ",
           "ji": "ジ", "n'": "ン"}
for _c, _row in {"k": "カキクケコ", "s": "サシスセソ", "t": "タチツテト", "n": "ナニヌネノ", "h": "ハヒフヘホ",
                 "m": "マミムメモ", "r": "ラリルレロ", "g": "ガギグゲゴ", "z": "ザジズゼゾ", "d": "ダヂヅデド",
                 "b": "バビブベボ", "p": "パピプペポ"}.items():
    for _v, _k in zip("aiueo", _row):
        _ROMAJI.setdefault(_c + _v, _k)
_ROMAJI.update({"ya": "ヤ", "yu": "ユ", "yo": "ヨ", "wa": "ワ", "wo": "ヲ"})
for _c, _k in {"k": "キ", "g": "ギ", "n": "ニ", "h": "ヒ", "b": "ビ", "p": "ピ", "m": "ミ", "r": "リ", "sh": "シ",
               "ch": "チ", "j": "ジ"}.items():
    for _v, _s in zip("auo", "ャュョ"):
        _ROMAJI[(_c + "y" + _v) if _c not in ("sh", "ch", "j") else (_c + _v)] = _k + _s


def romaji_kana(word: str) -> str | None:
    """Hepburn romaji -> katakana ('tanaka' -> タナカ, 'kenji' -> ケンジ); None if it is not romaji."""
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == word[i + 1] and word[i] not in "aiueon":
            out.append("ッ")
            i += 1
            continue
        for n in (3, 2, 1):
            if word[i:i + n] in _ROMAJI:
                out.append(_ROMAJI[word[i:i + n]])
                i += n
                break
        else:
            if word[i] == "n":
                out.append("ン")
                i += 1
            else:
                return None
    return "".join(out)


LOANS = {"gmail": "ジーメール", "yahoo": "ヤフー", "icloud": "アイクラウド", "docomo": "ドコモ", "com": "コム",
         "co": "コ", "ne": "ネ", "net": "ネット", "org": "オルグ", "outlook": "アウトルック", "hotmail": "ホットメール",
         "info": "インフォ", "mail": "メール", "line": "ライン", "softbank": "ソフトバンク", "au": "エーユー",
         "ezweb": "イージーウェブ", "biglobe": "ビッグローブ", "nifty": "ニフティ", "ocn": "オーシーエヌ"}


def latin_kana(word: str) -> str:
    word = word.lower()
    if word in LOANS:
        return LOANS[word]
    kana = romaji_kana(word) if len(word) > 1 else None
    return kana or "".join(LETTERS[c] for c in word if c in LETTERS)


def _is_kana(s: str) -> bool:
    return bool(s) and all("ァ" <= c <= "ヺ" or "ぁ" <= c <= "ゖ" or c == "ー" for c in s)


class JapaneseG2P:
    """Segments verbatim transcript chunks into (word key, units) with MeCab.

    Readings, in order: MeCab; kana as written; romaji / letter names for Latin text; for a fragment ('送*'),
    the reading of the following word that starts with it, without its kana ending (送* 送ります -> オク);
    lenient only (inference): pykakasi's kanji dictionary (送 -> ソウ). Strict mode leaves the rest without a
    pronunciation, so training never sees a guessed reading.
    """

    def __init__(self, strict: bool = True):
        import fugashi
        self.tagger = fugashi.Tagger()
        self.inventory = INVENTORY
        self.strict = strict
        self.failed: dict[str, int] = {}
        self.source: dict[str, int] = {}
        self.approx_words: set[str] = set()
        self._kakasi = None

    def _count(self, k: str) -> None:
        self.source[k] = self.source.get(k, 0) + 1

    def _words(self, text: str) -> list[tuple[str, str | None]]:
        """(surface, katakana reading or None) per MeCab token; punctuation removed."""
        out = []
        for w in self.tagger(text):
            pron = getattr(w.feature, "pron", None)
            if not pron or pron == "*":
                pron = hira2kata(w.surface) if _is_kana(w.surface) else None
            if pron is None and w.surface.isalpha() and not _is_kana(w.surface) and \
                    not any("CJK" in unicodedata.name(c, "") for c in w.surface):
                latin = speakable(w.surface, "en")            # Cyrillic, Hangul, ... -> Latin
                if self.strict or latin.lower() in LOANS or len(latin) <= 2 or romaji_kana(latin.lower()):
                    pron = latin_kana(latin)
                # lenient: other Latin words (github, push) are read as English in chunk()
            if pron is None and (w.feature.pos1 in ("補助記号", "記号", "空白")
                                 or not w.surface.strip("、。！？「」・〜~{}-")):
                continue
            if pron is not None and kana_units(pron) is None and w.feature.pos1 in ("補助記号", "記号"):
                continue
            out.append((w.surface, pron))
        return out

    def _from_next(self, frag: str, following: list[str]) -> str | None:
        """Reading of fragment `frag` from the next chunk that starts with it (the word it was cut from)."""
        for nxt in following[:3]:
            nxt = nxt.replace("*", "")
            if not nxt.startswith(frag):
                continue
            for surf, pron in self._words(nxt)[:1]:
                if not pron or not surf.startswith(frag):
                    return None
                if surf == frag:
                    return pron
                tail = hira2kata(surf[len(frag):])
                if _is_kana(tail) and pron.endswith(tail) and len(pron) > len(tail):
                    return pron[: len(pron) - len(tail)]
            return None
        return None

    def _english(self, word: str) -> list[str] | None:
        """Lenient: a Latin word that is not romaji, read by English eSpeak and mapped onto the nearest units."""
        if getattr(self, "_en", None) is None:
            from .espeak_g2p import EspeakG2P
            self._en = EspeakG2P({"language": "en", "espeak": "en-us", "library": "loader", "inventory": INVENTORY},
                                 strict=False)
        return self._en([word.lower()]).get(word.lower())

    def _kanji(self, surface: str) -> str | None:
        if self._kakasi is None:
            import pykakasi
            self._kakasi = pykakasi.kakasi()
        kana = "".join(x["kana"] for x in self._kakasi.convert(surface))
        return kana if kana_units(kana) else None

    def chunk(self, text: str, following: list[str] | None = None) -> list[tuple[str, list[str] | None]]:
        fragment = text.endswith("*")
        text = text.replace("*", "")
        words = self._words(text)
        out = []
        for i, (surf, pron) in enumerate(words):
            src = "mecab"
            if pron is None and fragment and i == len(words) - 1:
                pron, src = self._from_next(surf, following or []), "next word"
            if pron is None and not self.strict and surf.isalpha() and not any(
                    "CJK" in unicodedata.name(c, "") for c in surf):
                units = self._english(speakable(surf, "en"))
                if units:
                    self._count("english")
                    key = f"{surf}_EN"
                    self.approx_words.add(key + ("*" if fragment and i == len(words) - 1 else ""))
                    out.append((key, units))
                    continue
            if pron is None and not self.strict:
                pron, src = self._kanji(surf), "kanji dictionary"
            if pron is None:
                self.failed[surf] = self.failed.get(surf, 0) + 1
                out.append((surf, None))
                continue
            self._count(src)
            key = f"{surf}_{hira2kata(pron)}"
            if src == "kanji dictionary":
                self.approx_words.add(key + ("*" if fragment and i == len(words) - 1 else ""))
            out.append((key, kana_units(pron)))
        if fragment and out:
            k, u = out[-1]
            out[-1] = (k + "*", u)
        return out

    def utterance(self, chunks: list[str]) -> list[tuple[str, list[str] | None]]:
        """All non-tag chunks of one transcript (tags are handled by the caller)."""
        out = []
        for i, c in enumerate(chunks):
            out += self.chunk(c, chunks[i + 1:])
        return out
