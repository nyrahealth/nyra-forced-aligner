"""Fast tests: no model download, no GPU, no Kaldi, no espeak.

A tiny synthetic model (8 phones, 1 Gaussian per state, context-independent
tree) exercises the real graph builder, emission code and both Viterbi
backends end to end.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

PHONES = {"<eps>": 0, "SIL": 1, "AA": 2, "B": 3, "S": 4, "TH": 5, "FUM": 6, "LAU": 7, "W": 8}
DIM = 2


def _mean(phone_id: int, state: int) -> np.ndarray:
    return np.array([3.0 * phone_id, 1.5 * state], dtype=np.float32)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_model")
    real = [p for p in PHONES.values() if p > 0]
    n_pdf = len(real) * 3
    means = np.stack([_mean(p, s) for p in real for s in range(3)])
    gconsts = (-0.5 * (DIM * math.log(2 * math.pi) + (means ** 2).sum(1))).astype(np.float32)
    max_pid = max(real)
    table = np.full((max_pid + 1, max_pid + 1, max_pid + 1, 3), -1, dtype=np.int32)
    for p in real:
        for s in range(3):
            table[:, p, :, s] = (p - 1) * 3 + s
    tuples = np.array([(p, s, (p - 1) * 3 + s, (p - 1) * 3 + s) for p in real for s in range(3)], dtype=np.int32)
    n_ts = len(tuples)
    state2id = np.zeros(n_ts + 2, dtype=np.int64)
    state2id[1:] = 1 + 2 * np.arange(n_ts + 1)
    log_probs = np.full(2 * n_ts + 1, math.log(0.5), dtype=np.float32)
    np.savez(d / "model.npz", gconsts=gconsts, means_invvars=means,
             inv_vars=np.ones_like(means), pdf_offsets=np.arange(n_pdf + 1, dtype=np.int64),
             pdf_table=table, tuples=tuples, state2id=state2id, log_probs=log_probs)
    meta = {
        "frame_shift": 0.01, "acoustic_scale": 0.1,
        "beam_ladder": [[40, 160], [100, 400], [2000, 40000]],
        "wavlm_model": "microsoft/wavlm-large", "wavlm_layer": 23,
        "feature_chain": [], "phones": PHONES, "silence_phone": "SIL",
        "topology": [{"phones": real, "states": [
            {"pdf_class": s, "transitions": [[s, 0.5], [s + 1, 0.5]]} for s in range(3)]}],
        "espeak": {"language": "en-us", "with_stress": False},
        "sound_tags": {"[UM]": "FUM", "[laughter]": "LAU"},
    }
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "lexicon.txt").write_text(
        "ab AA B\nba B AA\n[UM] FUM\n[laughter] LAU\n[um] S\nth* AA AA AA AA\n")
    (d / "phone_map.json").write_text(json.dumps({"ipa_to_canonical": {}, "manual_prons": {}}))
    return d


def _features(segments, frames_per_state=2, seed=0):
    """segments: list of phone names -> (feats, [(name, start_frame, end_frame)])."""
    rng = np.random.RandomState(seed)
    rows, spans, t = [], [], 0
    for name in segments:
        n = 3 * frames_per_state
        for s in range(3):
            for _ in range(frames_per_state):
                rows.append(_mean(PHONES[name], s) + 0.05 * rng.randn(DIM).astype(np.float32))
        spans.append((name, t, t + n)); t += n
    return np.stack(rows).astype(np.float32), spans


def test_model_resolution(tmp_path, monkeypatch):
    """Explicit model > WavLM English models > the language's folder in the multilingual repo."""
    from nyra_align import available_languages, resolve_model
    assert resolve_model("some/dir", language="de") == "some/dir"
    assert resolve_model(None, backbone="wavlm") == "nyralabs/nyra_forced_aligner_en"
    with pytest.raises(NotImplementedError):
        resolve_model(None, language="de", backbone="wavlm")
    with pytest.raises(ValueError):
        resolve_model(None, backbone="hubert")
    (tmp_path / "languages.json").write_text(json.dumps({"backbone": "xlsr", "languages": {
        "en": {"path": "en", "status": "ok"}, "de": {"path": "de", "status": "ok"},
        "el": {"path": "el", "status": "experimental", "note": "low accuracy"}}}))
    monkeypatch.setenv("NYRA_ALIGN_MODELS", str(tmp_path))
    assert set(available_languages()) == {"en", "de", "el"}
    assert resolve_model(None) == tmp_path / "en"
    assert resolve_model(None, language="de-DE") == tmp_path / "de"
    assert resolve_model(None, language="el") == tmp_path / "el"          # experimental: warns, still loads
    with pytest.raises(NotImplementedError, match="available: de, el, en"):
        resolve_model(None, language="xx")
    monkeypatch.setenv("NYRA_ALIGN_MODELS", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        resolve_model(None, language="de")


def test_cutoff_and_fragment_rules():
    from nyra_align.g2p import consonant_fragment_pron, cutoff_stem, word_candidates
    assert cutoff_stem("th-") == "th" and cutoff_stem("Resched-,") == "resched"
    assert cutoff_stem("well-known") is None and cutoff_stem("the") is None
    assert consonant_fragment_pron("th") == ["TH"]
    assert consonant_fragment_pron("str") == ["S", "T", "R"]
    assert consonant_fragment_pron("so") is None          # has a vowel -> G2P instead
    assert "okay" in word_candidates("Okay.")


def test_tokenizer_conventions(model_dir):
    from nyra_align import Aligner
    al = Aligner(model_dir, device="cpu")
    toks, skipped = al.tokenize("Ab, [um] th- BA. [Laughter] [music]")
    got = {t.original: (t.word, t.prons[0]) for t in toks}
    assert got["Ab,"] == ("ab", ["AA", "B"]) and got["BA."] == ("ba", ["B", "AA"])
    assert got["[um]"] == ("[UM]", ["FUM"])          # not the junk "[um]" lexicon entry
    assert got["[Laughter]"] == ("[laughter]", ["LAU"])
    assert got["th-"] == ("th*", ["TH"])             # sounds, overriding the lexicon's letter names
    assert skipped == ["[music]"]


def test_alignment_recovers_boundaries_and_backends_agree(model_dir):
    import torch
    from nyra_align import Aligner
    from nyra_align.decoder import EmissionComputer, align_path, decode_with_ladder
    from nyra_align.decoder_gpu import _emission_costs
    from nyra_align.decoder_jit import JitDecoder
    from nyra_align.graph import build_graph

    feats, spans = _features(["SIL", "AA", "B", "SIL", "FUM", "B", "AA", "SIL"])
    al = Aligner(model_dir, device="cpu")
    res = al.align_features(feats, "ab [UM] ba")
    assert [w.word for w in res.words] == ["ab", "[UM]", "ba"]
    assert [w.type for w in res.words] == ["w", "f", "w"]
    expect = {"ab": (spans[1][1], spans[2][2]), "[UM]": (spans[4][1], spans[4][2]), "ba": (spans[5][1], spans[6][2])}
    for w in res.words:
        s, e = expect[w.word]
        assert abs(w.start - s * 0.01) <= 0.0101 and abs(w.end - e * 0.01) <= 0.0101, (w, s, e)
    assert res.events and res.events[0].word == "[UM]"
    assert "IntervalTier" in res.to_textgrid() and json.loads(res.to_json())["words"]

    tokens, _ = al.tokenize("ab [UM] ba")
    graph = build_graph(tokens, al.model)
    comp = EmissionComputer(al.model, graph.unique_pdfs, "cpu")
    E = _emission_costs(torch.from_numpy(feats), comp, 0.1).numpy()
    jit_path = JitDecoder(graph).decode(E, 40.0)
    np_path = decode_with_ladder(graph, feats, comp, 0.1, al.model.beam_ladder)
    assert jit_path is not None and np.array_equal(jit_path, np_path)
    assert [seg[1] for seg in align_path(graph, np_path, 0.01)][0] == PHONES["SIL"]


def test_too_short_audio_fails_cleanly(model_dir):
    from nyra_align import Aligner
    feats, _ = _features(["AA"], frames_per_state=1)      # 3 frames, transcript needs >= 12
    with pytest.raises(RuntimeError):
        Aligner(model_dir, device="cpu").align_features(feats, "ab ba")


def test_tree_parser():
    from nyra_align.kaldi_text import parse_tree
    tree = parse_tree("ContextDependency 3 1 ToPdf TE 1 3 ( NULL CE 7 SE -1 [ 0 ] { CE 1 CE 2 } ) EndContextDependency")
    assert tree.map_pdf([0, 1, 0], 0) == 7
    assert tree.map_pdf([0, 2, 0], 0) == 1 and tree.map_pdf([0, 2, 0], 2) == 2


def test_audio_loading_without_torchaudio(tmp_path):
    """File I/O must work from a clean install: soundfile + soxr only."""
    import soundfile as sf
    import torch
    from nyra_align.features import load_audio
    sr = 8000
    t = np.arange(sr) / sr                                   # 1 s, stereo, 8 kHz
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
    path = tmp_path / "tone.wav"; sf.write(path, stereo, sr)
    wav = load_audio(str(path))
    assert isinstance(wav, torch.Tensor) and wav.dtype == torch.float32
    assert wav.shape[0] == 1 and abs(wav.shape[1] - 16000) <= 2      # mono, resampled to 16 kHz
    same = load_audio(np.zeros(16000, dtype=np.float32))              # arrays pass through
    assert same.shape == (1, 16000)
    with pytest.raises(RuntimeError):
        (tmp_path / "bad.m4a").write_bytes(b"not audio"); load_audio(str(tmp_path / "bad.m4a"))


def test_long_audio_windows_stitch_on_the_exact_frame_grid():
    """Each 20 ms frame lands at its own place; up to 0.2.2 a frame was lost per window."""
    import torch
    from nyra_align.features import HOP, stitch_windows, wavlm_frames

    window = 30 * 16_000
    for seconds in (1, 30, 31, 59.5, 600, 3600 + 7.3):
        n = round(seconds * 16_000)
        starts = [0]
        while starts[-1] + window < n:
            starts.append(starts[-1] + window - 16_000)
        feats = [torch.arange(wavlm_frames(min(window, n - s)), dtype=torch.float32)[:, None] + s // HOP
                 for s in starts]
        assert stitch_windows(starts, feats)[:, 0].tolist() == list(range(wavlm_frames(n)))


def test_word_confidence_separates_matching_from_mismatched_audio(model_dir):
    from nyra_align import Aligner

    feats, _ = _features(["SIL", "AA", "B", "SIL", "FUM", "B", "AA", "SIL"])
    al = Aligner(model_dir, device="cpu")
    right = al.align_features(feats, "ab [UM] ba")
    wrong = al.align_features(feats, "ba [UM] ab")
    assert all(0.0 < w.confidence <= 1.0 for w in right.words + wrong.words)
    assert min(w.confidence for w in right.words) > 0.9
    for good, bad in zip(right.words, wrong.words):
        if good.word != "[UM]":
            assert bad.confidence < good.confidence
    assert right.to_dict()["words"][0]["confidence"] == round(right.words[0].confidence, 3)


class _LocalWavLM:
    """Stand-in for WavLM whose frame j depends only on its own 400 samples."""

    def parameters(self):
        import torch
        yield torch.zeros(1)

    def __call__(self, x, output_hidden_states=True):
        from types import SimpleNamespace
        frames = x.unfold(1, 400, 320).mean(-1, keepdim=True)
        return SimpleNamespace(hidden_states=[frames] * 24)


@pytest.mark.parametrize("seconds", [2.0, 65.3])
def test_leading_pad_keeps_every_frame_in_place(seconds):
    """The 0.24 s pad changes WavLM's left context, never the frame grid."""
    import torch
    from nyra_align.features import LEAD_PAD_SAMPLES, extract_wavlm, wavlm_frames

    n = round(seconds * 16_000)
    wave = torch.linspace(-1, 1, n)[None, :]
    plain = extract_wavlm(_LocalWavLM(), wave, layer=23, return_torch=True, lead_pad_samples=0)
    padded = extract_wavlm(_LocalWavLM(), wave, layer=23, return_torch=True)
    assert LEAD_PAD_SAMPLES == 3840
    assert len(plain) == len(padded) == 2 * wavlm_frames(n)
    # Frame 0 is interpolated against the pad instead of clamped; the rest match.
    assert torch.allclose(plain[1:], padded[1:], atol=1e-6)
    with pytest.raises(ValueError):
        extract_wavlm(_LocalWavLM(), wave, layer=23, lead_pad_samples=100)


def _result(spans, sil=()):
    from nyra_align.outputs import AlignmentResult, Phone, Word
    words = []
    for name, s, e in spans:
        m = round((s + e) / 2, 6)
        words.append(Word(name, s, e, phones=[Phone("A", s, m), Phone("B", m, e)]))
    return AlignmentResult(words, [Phone("SIL", s, e) for s, e in sil], [], 2.0)


def test_boundary_correction_classes_and_phones():
    from nyra_align.boundary import correct
    r = _result([("a", 0.10, 0.40), ("b", 0.40, 0.70), ("c", 1.00, 1.30)], sil=[(0.0, 0.10), (0.70, 1.00), (1.30, 2.0)])
    correct(r, {"start_after_pause_s": -0.01, "end_before_pause_s": 0.02, "junction_s": 0.009})
    got = [(w.word, w.start, w.end) for w in r.words]
    assert got == [("a", 0.11, 0.391), ("b", 0.391, 0.68), ("c", 1.01, 1.28)]
    for w in r.words:                                   # phones follow the word edges, stay ordered
        assert w.phones[0].start == w.start and w.phones[-1].end == w.end
        assert all(p.start <= p.end for p in w.phones)
        assert all(a.end <= b.start + 1e-9 for a, b in zip(w.phones, w.phones[1:]))
    assert [(p.start, p.end) for p in r.silences] == [(0.0, 0.11), (0.68, 1.01), (1.28, 2.0)]


def test_boundary_correction_clamps_and_can_be_off():
    from nyra_align.boundary import correct
    r = _result([("a", 0.0, 0.03), ("b", 0.2, 0.25)])
    correct(r, {"start_after_pause_s": -0.5, "end_before_pause_s": 0.5})
    assert all(0 <= w.start <= w.end for w in r.words) and r.words[0].end <= r.words[1].start
    r = _result([("a", 0.10, 0.40)])
    assert correct(r, None).words[0].start == 0.10


def test_boundary_correction_loads_from_model_dir(tmp_path):
    from nyra_align.boundary import load_correction
    assert load_correction(tmp_path, {}) is None
    (tmp_path / "boundary_correction.json").write_text(json.dumps({"junction_s": 0.009, "method": "x"}))
    assert load_correction(tmp_path) == {"junction_s": 0.009}
    assert load_correction(tmp_path / "none", {"boundary_correction": {"end_before_pause_s": 0.02}}) == {"end_before_pause_s": 0.02}


# ---------------------------------------------------------------- multilingual models

def _tiny_w2v2(layers=4):
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=16, num_hidden_layers=layers, num_attention_heads=2, intermediate_size=32,
                         conv_dim=(8, 8, 8, 8, 8, 8, 8), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                         do_stable_layer_norm=True, feat_extract_norm="layer", mask_time_prob=0.0)
    return Wav2Vec2Model(cfg).eval()


def test_backbone_is_cut_exactly_and_shared(tmp_path):
    import torch
    from nyra_align.features import load_backbone
    full = _tiny_w2v2(4)
    full.save_pretrained(tmp_path / "bb")
    cut = load_backbone(str(tmp_path / "bb"), [3, 1, 2])
    assert len(cut.encoder.layers) == 3
    assert load_backbone(str(tmp_path / "bb"), [3, 1, 2]) is cut           # one copy per process
    x = torch.randn(1, 8000)
    with torch.no_grad():
        a = full(x, output_hidden_states=True).hidden_states
        b = cut(x, output_hidden_states=True).hidden_states
    for l in (1, 2, 3):                                                   # the top one too: no final layer norm
        assert torch.allclose(a[l], b[l], atol=1e-6)


@pytest.mark.parametrize("n", [399, 400, 16000, 16123, 30 * 16000 - 3840, 61 * 16000 + 77])
def test_frontend_length_rule_and_layout(n):
    """T = 2 * ((n - 400) // 320 + 1) for any length, layers concatenated; long audio is windowed."""
    import torch
    from nyra_align.features import extract_frontend
    model = _tiny_w2v2(3)
    spec = {"layers": [3, 1, 2], "dither": 1e-3, "lead_pad_samples": 3840, "wave_norm": True}
    wave = torch.randn(1, n, generator=torch.Generator().manual_seed(n))
    x = extract_frontend(model, wave, spec)
    T = 2 * max(0, (n - 400) // 320 + 1)
    assert len(x) == T
    if T:
        assert x.shape[1] == 3 * 16 and torch.isfinite(x).all()
        assert torch.equal(x, extract_frontend(model, wave, spec))          # the dither is deterministic


def test_frontend_long_audio_has_no_drift():
    """A feature that is a pure function of the frame position must come out in place after windowing."""
    import torch
    from nyra_align.features import HOP, extract_frontend

    class Pos(torch.nn.Module):                      # hidden state = global sample position of each frame
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.offsets = []

        def forward(self, x, output_hidden_states=True):
            n = (x.shape[1] - 400) // HOP + 1
            base = torch.stack([torch.arange(n, dtype=torch.float32) + self.offsets.pop(0) / HOP
                                for _ in range(x.shape[0])])
            return type("O", (), {"hidden_states": [base[..., None]]})()

    import nyra_align.features as F
    n = 95 * 16000 + 123
    m = Pos()
    m.offsets = list(F.window_starts(n))
    full = [i for i, s in enumerate(m.offsets) if s + 30 * 16000 <= n]
    m.offsets = [m.offsets[i] for i in full] + [s for i, s in enumerate(m.offsets) if i not in full]
    x = extract_frontend(m, torch.zeros(1, n), {"layers": [0], "dither": 0.0, "lead_pad_samples": 0,
                                                "wave_norm": False})
    want = torch.arange(len(x), dtype=torch.float32) / 2 - 0.25     # 20 ms positions seen from the 10 ms grid
    assert torch.allclose(x[1:-1, 0], want[1:-1], atol=1e-3)


def _lang_model(tmp_path, lexicon, kind="stub"):
    from nyra_align import lang as L

    class Stub:
        approx_words = {"zzz"}

        def __call__(self, words):
            return {w: (["a", "q"] if w.strip("*") != "xx" else None) for w in words}

    L.G2P_KINDS["stub"] = lambda lang, cfg, d: Stub()
    return L.Pronouncer("de", kind, tmp_path, lexicon, phones={"SIL", "a", "b", "FUH", "LAU"},
                        sound_units={"FUH", "LAU"})


def test_pronouncer_lexicon_tags_cutoffs_and_oov(tmp_path):
    p = _lang_model(tmp_path, {"haus": [["a", "b"], ["b", "a"]]})
    entries, skipped = p("Haus, [UH] [laughter] [cough] neu- «zzz» xx … Haus.")
    assert [(k, raw) for k, raw, _ in entries] == [
        ("haus", "Haus,"), ("[uh]", "[UH]"), ("[laughter]", "[laughter]"), ("neu*", "neu-"),
        ("zzz", "«zzz»"), ("haus", "Haus.")]
    assert entries[0][2] == [["a", "b"], ["b", "a"]]            # every lexicon pronunciation
    assert entries[1][2] == [["FUH"]]
    assert skipped == ["[cough]", "xx"]                         # a sound the model lacks, a word without G2P output
    assert entries[3][2] == [["a", "a"]] or entries[3][2] == [["a", "b"]]   # 'q' is not a model unit: nearest one
    assert p.sources["zzz"] == "approximated"
    assert p("")[0] == [] and p("... !")[0] == []


def test_pronouncer_unknown_kind(tmp_path):
    from nyra_align.lang import make_g2p
    with pytest.raises(ValueError, match="upgrade"):
        make_g2p("xx", "quantum", tmp_path)


def test_word_types_any_language():
    from nyra_align.aligner import _word_type
    tags = {"FUH", "LAU"}
    assert _word_type("[uh]", "FUH", tags) == "f" and _word_type("[UM]", "FUM", tags) == "f"
    assert _word_type("[laughter]", "LAU", tags) == "s"
    assert _word_type("neu*", "a", tags) == "c" and _word_type("haus", "a", tags) == "w"


def test_small_correction_moves_no_boundary_by_more_than_itself():
    """Offsets of a few milliseconds."""
    from nyra_align.boundary import correct
    spans = [("a", 0.10, 0.40), ("b", 0.40, 0.70), ("c", 1.00, 1.30), ("d", 1.30, 1.31)]
    r = _result(spans, sil=[(0.0, 0.10), (0.70, 1.00), (1.31, 2.0)])
    correct(r, {"start_after_pause_s": -0.0015, "end_before_pause_s": 0.003, "junction_s": 0.0015})
    for w, (_, s0, e0) in zip(r.words, spans):
        assert abs(w.start - s0) <= 0.003 + 1e-9 and abs(w.end - e0) <= 0.003 + 1e-9
        assert w.start <= w.end
    assert r.words[0].end == r.words[1].start and r.words[2].end == r.words[3].start     # junctions stay junctions
