# Vendored from research@a92bd2e (branch phoneme_model_training) data/german_phonemizer.py, unchanged below this line.
"""German phonemization: dictionary lookup per word, eSpeak fallback mapped onto the dictionary inventory.

    text -> lowercase, split on spaces -> strip punctuation -> dictionary lookup
                                                            -> not found: eSpeak (de), mapped to our phonemes

Every emitted phoneme is in INVENTORY, so the eSpeak fallback never produces a symbol the model
vocabulary does not know.
"""

import json
import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)

VOWELS = ["a", "a:", "ɛ", "ɛ:", "e", "e:", "ɪ", "i", "i:", "ɔ", "ɔ:", "o", "o:", "ʊ", "u", "u:", "ʏ", "y", "y:",
          "œ", "œ:", "ø", "ø:", "ə", "ɐ", "aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ"]
R_VOWELS = ["aɐ", "a:ɐ", "ɛɐ", "e:ɐ", "ɪɐ", "i:ɐ", "ɔɐ", "o:ɐ", "ʊɐ", "u:ɐ", "ʏɐ", "y:ɐ", "œɐ", "ø:ɐ"]
CONSONANTS = ["p", "b", "t", "d", "k", "ɡ", "pf", "ʦ", "ʧ", "f", "v", "w", "s", "z", "ʃ", "ʒ", "ç", "x", "h",
              "j", "m", "n", "ŋ", "l", "r", "n̩", "l̩"]
FILLERS = ["<uh>", "<um>", "<sniff>", "<laughter>", "<throatclearing>", "<sigh>", "<cough>"]
INVENTORY_ORDER = VOWELS + R_VOWELS + CONSONANTS + FILLERS
INVENTORY = set(INVENTORY_ORDER)


class PhonemeMapping:
    """Post-processing of phonemizer output, kept out of the dictionary so it can be changed per training run.

    Config (JSON): {"map": {"w": "u", "n̩": ["ə", "n"]}, "drop": ["<um>"], "collapse_repeats": true}. A map value is
    one phoneme or a list of phonemes; dropped phonemes are removed, and a word left without phonemes is removed from
    the label. collapse_repeats merges identical adjacent phonemes within a word (siebennull: ə n n ʊ -> ə n ʊ).
    Applied per word, so repeats across word boundaries are kept.
    """

    def __init__(self, map=None, drop=None, collapse_repeats=False, **_):
        self.map = {k: ([v] if isinstance(v, str) else list(v)) for k, v in (map or {}).items()}
        self.drop = set(drop or [])
        self.collapse_repeats = bool(collapse_repeats)
        unknown = (set(self.map) | self.drop | {p for v in self.map.values() for p in v}) - INVENTORY
        if unknown:
            raise ValueError(f"phoneme mapping uses phonemes outside the inventory: {sorted(unknown)}")
        chained = {p for v in self.map.values() for p in v} & (set(self.map) | self.drop)
        if chained:
            raise ValueError(f"phoneme mapping targets are themselves mapped or dropped: {sorted(chained)}")

    @classmethod
    def load(cls, path_or_dict):
        if path_or_dict is None or isinstance(path_or_dict, PhonemeMapping):
            return path_or_dict or cls()
        if isinstance(path_or_dict, dict):
            return cls(**path_or_dict)
        with open(path_or_dict) as f:
            return cls(**json.load(f))

    def __call__(self, phones):
        """Maps the phonemes of one word."""
        out = []
        for p in phones:
            if p in self.drop:
                continue
            for q in self.map.get(p, [p]):
                if not (self.collapse_repeats and out and out[-1] == q):
                    out.append(q)
        return out

    def inventory(self):
        """Phonemes that can still occur after the mapping, in inventory order."""
        return [p for p in INVENTORY_ORDER if p not in self.map and p not in self.drop]

    def vocab(self, pad="[PAD]", word_delimiter="|"):
        return {t: i for i, t in enumerate([pad] + self.inventory() + [word_delimiter])}

OBSTRUENTS = {"p", "b", "t", "d", "k", "ɡ", "pf", "ʦ", "ʧ", "f", "v", "s", "z", "ʃ", "ʒ", "ç", "x"}
SYLLABIC_VOWELS = set(VOWELS + R_VOWELS)
PLAIN_CONSONANTS = set(CONSONANTS) - {"pf", "ʦ", "ʧ", "n̩", "l̩"}

# Every phone German eSpeak-ng 1.50 produced on the 783k distinct words of /ephemeral/german_speech
# (tools/llm_g2p/espeak_inventory.py), including English/Polish/... phones of its language switching.
# Loanword phones follow the dictionary: chance = ʃ ɔ: s ə, parfum = p aɐ f œ:, thriller = s r ɪ l ɐ,
# window = v ɪ n d o.
ESPEAK_DE = {
    # German
    "a": ["a"], "ɑ": ["a"], "ɑː": ["a:"], "aː": ["a:"], "ɛ": ["ɛ"], "ɛː": ["ɛ:"], "e": ["e"], "eː": ["e:"],
    "ɪ": ["ɪ"], "ɪː": ["i:"], "i": ["i"], "iː": ["i:"], "ɔ": ["ɔ"], "ɔː": ["ɔ:"], "o": ["o"], "oː": ["o:"],
    "ʊ": ["ʊ"], "u": ["u"], "uː": ["u:"], "y": ["ʏ"], "yː": ["y:"], "œ": ["œ"], "øː": ["ø:"], "ə": ["ə"],
    "ɜ": ["ɐ"], "??": ["ʊɐ"], "aɪ": ["aɪ"], "aʊ": ["aʊ"], "ɔø": ["ɔɪ"], "ɔɪ": ["ɔɪ"],
    "p": ["p"], "b": ["b"], "t": ["t"], "d": ["d"], "k": ["k"], "ɡ": ["ɡ"], "pf": ["pf"], "ts": ["ʦ"],
    "tʃ": ["ʧ"], "dʒ": ["d", "ʒ"], "f": ["f"], "v": ["v"], "s": ["s"], "z": ["z"], "ʃ": ["ʃ"], "ʒ": ["ʒ"],
    "ç": ["ç"], "x": ["x"], "h": ["h"], "j": ["j"], "m": ["m"], "n": ["n"], "ŋ": ["ŋ"], "l": ["l"],
    "r": ["r"], "ɾ": ["r"],
    # French nasals
    "ɑ̃": ["ɔ:"], "ɔ̃": ["ɔ:"], "ɛ̃": ["ɛ:"], "œ̃": ["œ:"],
    # English
    "ɐ": ["ə"], "ʌ": ["a"], "ɒ": ["ɔ"], "ɜː": ["œɐ"], "eɪ": ["eɪ"], "ɛɪ": ["eɪ"], "əʊ": ["oʊ"],
    "eə": ["ɛ:"], "iə": ["i:", "ɐ"], "ʊə": ["u:ɐ"], "aɪə": ["aɪ", "ɐ"], "əl": ["l̩"], "ɹ": ["r"],
    "w": ["v"], "θ": ["s"], "ð": ["d"],
    # Polish, Greek, Russian, ...
    "ɨ": ["ɪ"], "ɕ": ["ʃ"], "ʑ": ["ʒ"], "tɕ": ["ʧ"], "dʑ": ["d", "ʒ"], "ɲ": ["n", "j"], "ɣ": ["ɡ"],
    "bʲ": ["b", "j"], "dʲ": ["d", "j"], "fʲ": ["f", "j"], "ɡʲ": ["ɡ", "j"], "kʲ": ["k", "j"], "mʲ": ["m", "j"],
    "tʲ": ["t", "j"], "vʲ": ["v", "j"],
    # glottal stop and stress digits carry no phoneme
    "ʔ": [], "1": [], "2": [],
}
assert all(p in INVENTORY for ps in ESPEAK_DE.values() for p in ps)

# Unstressed tense vowels are short in the dictionary (reduziertest = r e d u ʦ i:ɐ t ə s t)
UNSTRESSED_SHORT = {"eː": "e", "iː": "i", "oː": "o", "uː": "u", "yː": "y", "øː": "ø"}

PUNCT_RE = re.compile(r"[^\w\s'-]")
TAG_RE = re.compile(r"[^\w\[\]]")
ICH_OR_IG_RE = re.compile(r"[iy]e?ch|ig(?![aeiouäöüy])")


def _fuse_r(phones):
    """eSpeak's vocalized r (ɾ) and -er (ɐ) after a vowel become the dictionary's r-vowels (u: ɐ -> u:ɐ)."""
    out = []
    for raw, p in phones:
        if raw in ("ɾ", "ɜ") and out and out[-1] in SYLLABIC_VOWELS:
            fused = out[-1] + "ɐ"
            if fused in INVENTORY:
                out[-1] = fused
                continue
            if raw == "ɾ":
                out.append("ɐ")
                continue
        out.append(p)
    return out


def _syllabic(phones):
    """-en after obstruents -> n̩, -el after consonants -> l̩ (windhunden = ... d n̩, kugel = k u: ɡ l̩)."""
    out = []
    for i, p in enumerate(phones):
        nxt = phones[i + 1] if i + 1 < len(phones) else None
        after = phones[i + 2] if i + 2 < len(phones) else None
        if (p == "ə" and out and after not in SYLLABIC_VOWELS
                and ((nxt == "n" and out[-1] in OBSTRUENTS) or (nxt == "l" and out[-1] not in SYLLABIC_VOWELS))):
            phones[i + 1] = "n̩" if nxt == "n" else "l̩"
            continue
        out.append(p)
    return out


def _ig_as_ik(word, phones):
    """eSpeak says ɪ ç (or ɪ ɡ before a consonant) for -ig; the dictionary always writes ɪ k
    (zwanzig = ʦ v a n ʦ ɪ k, zwanzigmal = ʦ v a n ʦ ɪ k m a: l)."""
    spelled = ICH_OR_IG_RE.findall(word)
    positions = [i for i in range(len(phones) - 1) if phones[i] == "ɪ" and (
        phones[i + 1] == "ç"
        or (phones[i + 1] == "ɡ" and (i + 2 == len(phones) or phones[i + 2] not in SYLLABIC_VOWELS)))]
    if len(spelled) == len(positions):
        for s, i in zip(spelled, positions):
            if s == "ig":
                phones[i + 1] = "k"
    return phones


def _degeminate(phones):
    return [p for i, p in enumerate(phones) if not (i and p == phones[i - 1] and p in PLAIN_CONSONANTS)]


def map_espeak(word, espeak_phones):
    """eSpeak (de, with stress marks) phones -> dictionary phonemes. Unknown phones are dropped with a warning."""
    mapped = []
    seen_primary = False
    for raw in espeak_phones:
        if raw.startswith("(") and raw.endswith(")"):  # language switch flags like (en)
            continue
        stress = raw[0] if raw[0] in "ˈˌ" else None
        raw = raw.lstrip("ˈˌ")
        if not raw:
            continue
        if raw not in ESPEAK_DE:
            logger.warning(f"unknown eSpeak phone {raw!r} in {word!r}, dropped")
            continue
        # secondary stress after the primary one marks a compound part and keeps its long vowel (haustür)
        if raw in UNSTRESSED_SHORT and (stress is None or (stress == "ˌ" and not seen_primary)):
            mapped.append((raw, UNSTRESSED_SHORT[raw]))
        else:
            mapped += [(raw, p) for p in ESPEAK_DE[raw]]
        seen_primary |= stress == "ˈ"
    phones = _fuse_r(mapped)
    phones = _syllabic(phones)
    phones = _ig_as_ik(word, phones)
    return _degeminate(phones)


class GermanPhonemizer:
    def __init__(self, lexicon, word_delimiter="|", mapping=None):
        from phonemizer.backend import EspeakBackend
        from phonemizer.separator import Separator

        self.lexicon = lexicon
        self.word_delimiter = word_delimiter
        self.mapping = PhonemeMapping.load(mapping)
        self._esp = EspeakBackend(language="de", with_stress=True, language_switch="remove-flags")
        self._sep = Separator(phone=" ", word="|", syllable="")

    def words(self, text):
        """Lowercase, split on spaces, strip punctuation. Tags like [UM] are kept as dictionary keys."""
        out = []
        for word in text.lower().replace("\xa0", " ").split(" "):
            tag = TAG_RE.sub("", word)
            if tag.startswith("[") and tag in self.lexicon:
                out.append(tag)
                continue
            word = PUNCT_RE.sub("", word).strip()
            if word:
                out.append(word)
        return out

    def lookup(self, word):
        entry = self.lexicon.get(word)
        if entry is None:
            return None
        return entry[0] if entry and isinstance(entry[0], list) else entry

    @lru_cache(maxsize=500000)
    def espeak(self, word):
        pron = self._esp.phonemize([word], separator=self._sep, strip=True)[0]
        return tuple(map_espeak(word, pron.replace("|", " ").split()))

    def word(self, word):
        phones = self.lookup(word)
        if phones is not None:
            return list(phones)
        parts = [p for p in word.split("-") if p]
        if len(parts) > 1:  # flugsoftware-account: look up every part before falling back to eSpeak
            return [ph for p in parts for ph in self.word(p)]
        return list(self.espeak(word))

    def __call__(self, text):
        out = []
        for w in self.words(text):
            phones = self.mapping(self.word(w))
            if phones:
                out += phones + [self.word_delimiter]
        return " ".join(out[:-1])
