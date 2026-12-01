"""The user-facing Aligner: audio + transcript -> word/phone timings.

Pure-Python inference path (no Kaldi):
  [voice isolator] -> backbone features -> model projection chain -> decode
  graph for the transcript -> GMM beam Viterbi (beam ladder) -> word/phone
  segments.

Every language uses one shared XLS-R backbone and a small model folder of its
own (GMM, LDA, lexicon, G2P data); the backbone is loaded once per process.
Words outside the lexicon are pronounced by the language's G2P exactly as in
training and cached.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .boundary import correct, load_correction
from .confidence import frame_log_likelihoods, word_confidence
from .decoder import EmissionComputer, align_path, decode_with_ladder
from .decoder_gpu import _emission_costs, viterbi_gpu
from .features import (apply_chain, apply_chain_torch, extract_frontend,
                       extract_wavlm, load_audio, load_backbone, load_wavlm)

try:
    from .decoder_jit import JitDecoder
except ImportError:          # numba not installed
    JitDecoder = None
from .g2p import (G2P, consonant_fragment_pron, cutoff_stem,
                  preferred_oov_form, word_candidates)
from .graph import Token, build_graph
from .model import NyraModel, resolve_language_dir
from .outputs import AlignmentResult, Phone, Word

log = logging.getLogger(__name__)

# The first English models: WavLM-large backbone bundled with each model
# (`backbone="wavlm"`).
LEGACY_MODELS: dict[str, dict[str, str]] = {
    "en": {"standard": "nyralabs/nyra_forced_aligner_en"},
}
DEFAULT_MODELS = LEGACY_MODELS          # name kept for 0.2.x imports
# Languages of the multilingual repo at release time. The repo's languages.json
# decides what is available (model.available_languages()), so a language added
# there works without a new package version.
SUPPORTED_LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl", "pt", "ru",
                       "sv", "da", "tr", "uk", "el", "ja", "ko")


def _norm_lang(language: str) -> str:
    return language.strip().lower().replace("_", "-").split("-")[0]


def resolve_model(model: str | Path | None, language: str = "en",
                  backbone: str | None = None) -> str | Path:
    """The model to load: an explicit one (local dir or Hub id), the first
    English WavLM model for `backbone="wavlm"`, else the folder of `language`
    in the multilingual repo."""
    if model is not None:
        return model
    lang = _norm_lang(language)
    if backbone not in (None, "xlsr", "wavlm"):
        raise ValueError(f"backbone must be 'xlsr' or 'wavlm', not {backbone!r}")
    if backbone == "wavlm":
        if lang not in LEGACY_MODELS:
            raise NotImplementedError(
                f"WavLM models exist only for: {', '.join(LEGACY_MODELS)}")
        return LEGACY_MODELS[lang]["standard"]
    return resolve_language_dir(lang)


class Aligner:
    def __init__(self, model: str | Path | None = None, *,
                 language: str = "en",
                 backbone: str | None = None,
                 device: str | None = None, precision: str | None = None,
                 wavlm_batch: int = 8, boundary_correction: bool = True,
                 denoise: bool | None = None):
        """Forced aligner.

        model:     local model directory or Hugging Face repo id. Default:
                   the model of `language` in the multilingual repo (shared
                   XLS-R backbone + one small folder per language; only the
                   requested language is downloaded). $NYRA_ALIGN_MODELS
                   points at a local copy of that repo.
        language:  alignment language, e.g. 'en', 'de', 'fr'
                   (SUPPORTED_LANGUAGES; NotImplementedError otherwise).
        backbone:  'wavlm' selects the first English models (WavLM-large);
                   default is the shared XLS-R model of the language.
        denoise:   run the voice isolator on the audio before alignment
                   (denoise.py; needs CUDA and the [denoise] extra). Works
                   with every model.
        precision: 'fp16' | 'bf16' | 'fp32'. Defaults to fp16 on CUDA
                   (verified boundary-safe, ~2x faster backbone), fp32 on CPU.
        wavlm_batch: 30 s windows per backbone forward for long audio.
        boundary_correction: apply the timing offsets shipped with the
                   model (boundary.py).
        """
        self.language = _norm_lang(language)
        self.model = NyraModel(resolve_model(model, language, backbone))
        meta = self.model.meta
        model_lang = _norm_lang(meta.get("language")
                                or meta.get("espeak", {}).get("language", "en"))
        if model_lang != self.language:
            raise NotImplementedError(
                f"model is for {model_lang!r}, requested language {self.language!r}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if precision is None:
            precision = "fp16" if device.startswith("cuda") else "fp32"
        self.precision = precision
        self.wavlm_batch = wavlm_batch
        self.correction = (load_correction(self.model.dir, self.model.meta)
                           if boundary_correction else None)
        if denoise is None:
            denoise = bool(meta.get("denoise"))
        self.denoise = bool(denoise)
        self._isolator = None
        if self.denoise:
            self.isolator                       # fail now, not on the first file
        self._wavlm = None
        self._all_pdfs = None
        self.filler_tags = {t.lower() for t in meta.get("filler_tags", ("[UH]", "[UM]"))}
        # pronunciations: models with meta["g2p"] bring their language's G2P
        # (lang/); the English models use the espeak map of phone_map.json
        self.pronouncer = None
        self.g2p = None
        if meta.get("g2p"):
            from .lang import Pronouncer
            self.pronouncer = Pronouncer(
                model_lang, meta["g2p"]["kind"], self.model.dir, self.model.lexicon,
                phones=set(self.model.phone_to_id),
                sound_units=set(self.model.sound_tags.values()))
        else:
            self.g2p = G2P(self.model.phone_map,
                           language=meta["espeak"]["language"],
                           with_stress=meta["espeak"]["with_stress"])
        # runtime lexicon = model lexicon + espeak-extended entries
        self.lexicon = {w: list(prons)
                        for w, prons in self.model.lexicon.items()}
        # event tags are matched case-insensitively ("[um]", "[Laughter]" ->
        # the model's "[UM]", "[laughter]") so ASR output in any casing reaches
        # the dedicated filler / vocal-event units
        self._tag_canon = {t.lower(): t for t in self.model.sound_tags
                           if t in self.lexicon}

    # -- components ---------------------------------------------------------

    @property
    def wavlm(self):
        """The backbone (XLS-R or WavLM), shared across Aligner objects."""
        if self._wavlm is None:
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                     "fp32": torch.float32}[self.precision]
            if self.model.frontend is not None:
                self._wavlm = load_backbone(self.model.backbone_path,
                                            self.model.frontend["layers"],
                                            self.device, dtype=dtype)
            else:
                self._wavlm = load_wavlm(self.model.wavlm_path,
                                         self.device, dtype=dtype)
        return self._wavlm

    backbone = wavlm

    @property
    def isolator(self):
        if self._isolator is None:
            from .denoise import load_isolator
            from .model import resolve_isolator_weights
            self._isolator = load_isolator(self.device, weights=resolve_isolator_weights())
        return self._isolator

    def features(self, audio) -> np.ndarray:
        return self.features_torch(audio).cpu().numpy()

    def features_torch(self, audio) -> "torch.Tensor":
        """Extract + project features fully on self.device (float32)."""
        waveform = load_audio(audio)
        if self.denoise:
            waveform = self.isolator.isolate(waveform[0], 16_000).float().clone()[None]
        if self.model.frontend is not None:
            raw = extract_frontend(self.wavlm, waveform, self.model.frontend,
                                   device=self.device, batch_size=self.wavlm_batch)
        else:
            raw = extract_wavlm(self.wavlm, waveform,
                                layer=self.model.meta["wavlm_layer"],
                                device=self.device, batch_size=self.wavlm_batch,
                                return_torch=True)
        return apply_chain_torch(raw, self.model.feature_chain,
                                 self.model.torch_arrays(self.device))

    @property
    def all_pdfs(self) -> EmissionComputer:
        """Emissions of every pdf of the model, for confidence scores."""
        if self._all_pdfs is None:
            self._all_pdfs = EmissionComputer(
                self.model, np.arange(self.model.num_pdfs), self.device)
        return self._all_pdfs

    # -- transcript -----------------------------------------------------------

    def tokenize(self, text: str) -> tuple[list[Token], list[str]]:
        """Map raw transcript tokens to lexicon forms; G2P the OOVs."""
        tokens: list[Token] = []
        skipped: list[str] = []
        if self.pronouncer is not None:
            entries, skipped = self.pronouncer(text)
            return [Token(word=key, original=raw, prons=prons, index=i)
                    for i, (key, raw, prons) in enumerate(entries)], skipped
        known_phones = set(self.model.phone_to_id)
        for raw in text.split():
            core = raw.strip(".,!?;:\u2026\"'()")
            tag = self._tag_canon.get(core.lower())
            if tag is not None:
                tokens.append(Token(word=tag, original=raw,
                                    prons=self.lexicon[tag], index=len(tokens)))
                continue
            stem = cutoff_stem(raw)
            if stem is not None:            # "th-" -> cut-off form "th*"
                form = stem + "*"
                # vowel-less fragments ("th-", "s-"): use the sounds, overriding
                # espeak's letter-name spelling ("T IY EY CH"), whose minimum
                # duration cannot fit a short fragment and displaces neighbours
                frag = consonant_fragment_pron(stem)
                if frag and all(p in known_phones for p in frag):
                    self.lexicon[form] = [frag]
                elif form not in self.lexicon:
                    pron = self.g2p.pronounce(form)
                    if pron and all(p in known_phones for p in pron):
                        self.lexicon[form] = [pron]
                if form in self.lexicon:
                    tokens.append(Token(word=form, original=raw,
                                        prons=self.lexicon[form], index=len(tokens)))
                else:
                    skipped.append(raw)
                continue
            cands = word_candidates(raw)
            if not cands:
                continue
            form = next((c for c in cands if c in self.lexicon), None)
            if form is None:
                oov = preferred_oov_form(cands)
                pron = self.g2p.pronounce(oov) if oov else None
                if pron and all(p in known_phones for p in pron):
                    self.lexicon[oov] = [pron]
                    form = oov
                    log.info("OOV %r -> espeak %s", raw, " ".join(pron))
                else:
                    skipped.append(raw)
                    continue
            tokens.append(Token(word=form, original=raw,
                                prons=self.lexicon[form], index=len(tokens)))
        return tokens, skipped

    # -- main entry -------------------------------------------------------------

    def align(self, audio, text: str) -> AlignmentResult:
        feats = self.features_torch(audio)
        return self.align_features(feats, text)

    def align_features(self, feats, text: str,
                       junction_phones: list[str] | None = None,
                       junction_costs: dict[str, float] | None = None,
                       acoustic_scale: float | None = None) -> AlignmentResult:
        model = self.model
        tokens, skipped = self.tokenize(text)
        duration = len(feats) * model.frame_shift
        if not tokens:
            return AlignmentResult([], [], skipped, duration)
        ac_scale = model.acoustic_scale if acoustic_scale is None else acoustic_scale

        graph = build_graph(tokens, model, junction_phones, junction_costs)
        computer = EmissionComputer(model, graph.unique_pdfs, self.device)

        feats_t = (feats if isinstance(feats, torch.Tensor)
                   else torch.from_numpy(np.ascontiguousarray(feats)))
        feats_t = feats_t.to(self.device, dtype=torch.float32)

        path = None
        if JitDecoder is not None:
            # emissions on GPU (if available), DP loop in compiled code
            E = _emission_costs(feats_t, computer, ac_scale).cpu().numpy()
            dec = JitDecoder(graph)
            failed = 0.0                    # a beam that failed rules out every narrower one
            for rung in model.beam_ladder:
                for beam in rung:
                    if beam > failed:
                        path = dec.decode(E, beam)
                        if path is not None:
                            break
                        failed = beam
                if path is not None:
                    break
        elif self.device.startswith("cuda"):
            path = viterbi_gpu(graph, feats_t, computer, ac_scale)
        if path is None:
            feats_np = (feats.cpu().numpy()
                        if isinstance(feats, torch.Tensor) else feats)
            path = decode_with_ladder(graph, feats_np, computer,
                                      ac_scale, model.beam_ladder)
        if path is None:
            raise RuntimeError(
                f"alignment failed at all beams "
                f"({len(tokens)} tokens, {len(feats)} frames)")

        segs = align_path(graph, path, model.frame_shift)
        sound_tags = set(model.sound_tags.values())
        id2p = model.id_to_phone
        forced_ll, best_ll = frame_log_likelihoods(
            feats_t, self.all_pdfs, graph.pdf[path])

        words: list[Word] = []
        silences: list[Phone] = []
        spans: list[list[int]] = []
        for tok_idx, phone_id, start, end in segs:
            name = id2p[phone_id]
            if tok_idx < 0:
                silences.append(Phone(name, start, end))
                continue
            tok = tokens[tok_idx]
            f0 = round(start / model.frame_shift)
            f1 = round(end / model.frame_shift)
            if not words or words[-1]._tok_idx != tok_idx:  # type: ignore
                w = Word(word=tok.original, start=start, end=end,
                         type=_word_type(tok.word, name, sound_tags, self.filler_tags))
                w._tok_idx = tok_idx  # type: ignore
                words.append(w)
                spans.append([f0, f1])
            words[-1].phones.append(Phone(name, start, end))
            words[-1].end = end
            spans[-1][1] = f1
        for w, (f0, f1) in zip(words, spans):
            del w._tok_idx  # type: ignore
            w.confidence = word_confidence(forced_ll[f0:f1], best_ll[f0:f1])
        return correct(AlignmentResult(words, silences, skipped, duration), self.correction)


def _word_type(word: str, phone: str, sound_tags: set[str],
               filler_tags: set[str] = frozenset(("[uh]", "[um]"))) -> str:
    if word.lower() in filler_tags:
        return "f"
    if word.startswith("[") and word.endswith("]") and phone in sound_tags:
        return "s"
    if word.endswith("*"):
        return "c"
    return "w"
