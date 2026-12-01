"""Korean: rule-based G2P on hangul letters (jamo), with the standard pronunciation rules.

    eojeol -> jamo (onset, vowel, coda per syllable) -> rules -> units

Rules, in the order they apply (Standard Korean pronunciation, as in g2pK; morphology-dependent tensing such as
compound sai-siot and after the -(으)ㄹ future ending is not modelled):
  1. coda ㅎ: aspirates a following lenis stop (좋다 = 조타) or a preceding one (축하 = 추카), is silent before a
     vowel (좋아 = 조아) and ㄶ/ㅀ keep their ㄴ/ㄹ (않아 = 아나)
  2. linking: a coda moves to a following vowel-initial syllable (옷이 = 오시; double codas move their second part)
  3. palatalisation: ㄷ/ㅌ before 이 -> ㅈ/ㅊ (굳이 = 구지, 같이 = 가치)
  4. coda neutralisation to 7 values (k t p n m ŋ l; double codas reduced)
  5. nasalisation: k t p before ㄴ/ㅁ -> ŋ n m; ㄹ after a non-ㄹ coda -> ㄴ (and k p -> ŋ m)
  6. ㄴ + ㄹ / ㄹ + ㄴ -> ㄹㄹ (신라 = 실라)
  7. tensing: a lenis onset after a k/t/p coda becomes tense (학교 = 학꾜)
Units: tense consonants (k͈ t͈ p͈ s͈ tɕ͈), aspirated (kʰ tʰ pʰ tɕʰ), lenis (k t p tɕ, voiced between voiced
sounds: ɡ d b dʑ), ㄹ as ɾ in the onset and l in the coda / geminate, ㅐ and ㅔ merged (e, as in Seoul speech).
Non-hangul words fall back to eSpeak (maps/ko.json) with units moved to the nearest unit here.
"""
from __future__ import annotations

from collections import Counter

from . import ipa
from .espeak_g2p import EspeakG2P, load_map

L = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
V = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ",
     "ㅢ", "ㅣ"]
T = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ",
     "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
VOWEL = {"ㅏ": ["a"], "ㅐ": ["e"], "ㅑ": ["j", "a"], "ㅒ": ["j", "e"], "ㅓ": ["ʌ"], "ㅔ": ["e"], "ㅕ": ["j", "ʌ"],
         "ㅖ": ["j", "e"], "ㅗ": ["o"], "ㅘ": ["w", "a"], "ㅙ": ["w", "e"], "ㅚ": ["w", "e"], "ㅛ": ["j", "o"],
         "ㅜ": ["u"], "ㅝ": ["w", "ʌ"], "ㅞ": ["w", "e"], "ㅟ": ["w", "i"], "ㅠ": ["j", "u"], "ㅡ": ["ɯ"],
         "ㅢ": ["ɰ", "i"], "ㅣ": ["i"]}
ONSET = {"ㄱ": "k", "ㄲ": "k͈", "ㄴ": "n", "ㄷ": "t", "ㄸ": "t͈", "ㄹ": "ɾ", "ㅁ": "m", "ㅂ": "p", "ㅃ": "p͈",
         "ㅅ": "s", "ㅆ": "s͈", "ㅇ": "", "ㅈ": "tɕ", "ㅉ": "tɕ͈", "ㅊ": "tɕʰ", "ㅋ": "kʰ", "ㅌ": "tʰ", "ㅍ": "pʰ",
         "ㅎ": "h"}
VOICED_LENIS = {"k": "ɡ", "t": "d", "p": "b", "tɕ": "dʑ"}
TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
SPLIT = {"ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"), "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"),
         "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"),
         "ㅄ": ("ㅂ", "ㅅ"), "ㄲ": ("", "ㄲ"), "ㅆ": ("", "ㅆ")}
NEUTRAL = {"ㄱ": "k", "ㄲ": "k", "ㅋ": "k", "ㄳ": "k", "ㄺ": "k", "ㄴ": "n", "ㄵ": "n", "ㄶ": "n", "ㄷ": "t",
           "ㅅ": "t", "ㅆ": "t", "ㅈ": "t", "ㅊ": "t", "ㅌ": "t", "ㅎ": "t", "ㄹ": "l", "ㄼ": "l", "ㄽ": "l",
           "ㄾ": "l", "ㅀ": "l", "ㅁ": "m", "ㄻ": "m", "ㅂ": "p", "ㅍ": "p", "ㅄ": "p", "ㄿ": "p", "ㅇ": "ŋ"}
INVENTORY = ["a", "e", "i", "o", "u", "ɯ", "ʌ", "j", "w", "ɰ",
             "k", "k͈", "kʰ", "ɡ", "t", "t͈", "tʰ", "d", "p", "p͈", "pʰ", "b", "tɕ", "tɕ͈", "tɕʰ", "dʑ",
             "s", "s͈", "h", "m", "n", "ŋ", "l", "ɾ"]


def is_hangul(c: str) -> bool:
    return "가" <= c <= "힣"


def syllables(word: str) -> list[list[str]] | None:
    out = []
    for c in word:
        if not is_hangul(c):
            return None
        n = ord(c) - 0xAC00
        out.append([L[n // 588], V[(n % 588) // 28], T[n % 28]])
    return out


def pronounce(word: str) -> list[str] | None:
    sy = syllables(word)
    if not sy:
        return None
    n = len(sy)
    # 1. coda ㅎ (and ㄶ ㅀ)
    for i in range(n):
        o, v, c = sy[i]
        nxt = sy[i + 1] if i + 1 < n else None
        if c in ("ㅎ", "ㄶ", "ㅀ"):
            keep = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[c]
            if nxt and nxt[0] in ASPIRATE:
                nxt[0], sy[i][2] = ASPIRATE[nxt[0]], keep
            elif nxt and nxt[0] == "ㅇ":
                sy[i][2] = keep
            elif nxt and nxt[0] == "ㅅ" and c == "ㅎ":
                nxt[0], sy[i][2] = "ㅆ", ""
            elif nxt and nxt[0] == "ㄴ" and c == "ㅎ":
                sy[i][2] = "ㄴ"
        elif nxt and nxt[0] == "ㅎ" and c in ("ㄱ", "ㄷ", "ㅂ", "ㅈ", "ㄺ", "ㄼ", "ㄵ"):
            first, last = SPLIT.get(c, ("", c))
            nxt[0], sy[i][2] = ASPIRATE[last], first
        # ㅎ after a sonorant coda stays (breathy ɦ, audible; 전화 = 전화, not 저놔)
    # 2. linking and 3. palatalisation
    for i in range(n - 1):
        o, v, c = sy[i]
        nxt = sy[i + 1]
        if c and c != "ㅇ" and nxt[0] == "ㅇ":
            first, last = SPLIT.get(c, ("", c))
            if c in ("ㄷ", "ㅌ") and nxt[1] == "ㅣ":
                last = "ㅈ" if c == "ㄷ" else "ㅊ"
            elif last == "ㄷ" and nxt[1] == "ㅣ":
                last = "ㅈ"
            sy[i][2], nxt[0] = first, last
    # 4. neutralisation
    coda = [NEUTRAL.get(s[2], "") for s in sy]
    onset = [s[0] for s in sy]
    # 5./6. nasalisation, ㄹ rules; 7. tensing
    for i in range(n - 1):
        c, o = coda[i], onset[i + 1]
        if o == "ㄹ" and c and c not in ("l", "n"):
            onset[i + 1] = o = "ㄴ"
            if c in ("k", "p"):
                coda[i] = c = {"k": "ŋ", "p": "m"}[c]
        if c in ("k", "t", "p") and o in ("ㄴ", "ㅁ"):
            coda[i] = {"k": "ŋ", "t": "n", "p": "m"}[c]
        elif c == "n" and o == "ㄹ":
            coda[i] = "l"
        elif c == "l" and o == "ㄴ":
            onset[i + 1] = "ㄹ"
        elif c in ("k", "t", "p") and o in TENSE:
            onset[i + 1] = TENSE[o]
    out: list[str] = []
    for i in range(n):
        o = onset[i]
        if o == "ㄹ" and i and coda[i - 1] == "l":
            out.append("l")
        elif o:
            u = ONSET[o]
            prev_voiced = i > 0 and (coda[i - 1] in ("", "n", "m", "ŋ", "l"))
            if u in VOICED_LENIS and prev_voiced:
                u = VOICED_LENIS[u]
            if u:                                        # ㅇ: no onset
                out.append(u)
        vow = list(VOWEL[sy[i][1]])
        if sy[i][1] == "ㅢ" and (i > 0 or o != "ㅇ"):      # 의 after a consonant / not word-initial: i
            vow = ["i"]
        if o in ("ㅈ", "ㅉ", "ㅊ") and vow[0] == "j":      # 져 = 저
            vow = vow[1:]
        out += vow
        if coda[i]:
            out.append(coda[i])
    return out


class KoreanG2P:
    def __init__(self, strict: bool = True):
        self.strict = strict
        self.inventory = list(INVENTORY)
        self.cfg = {**load_map("ko"), "inventory": self.inventory, "g2p": "hangul rules (korean.py) + eSpeak"}
        self.map: dict[str, list[str]] = {}
        self.espeak = EspeakG2P(load_map("ko"), strict=strict)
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
            p = pronounce(w.replace("*", "").replace("-", ""))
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
