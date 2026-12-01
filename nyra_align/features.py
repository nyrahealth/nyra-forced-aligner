"""Front-end: backbone feature extraction + the model's projection chain.

Two front ends, chosen by the model's meta.json:
  "frontend" present   shared XLS-R backbone, several layers (extract_frontend):
                       the multilingual models
  otherwise            WavLM-large layer 23 (extract_wavlm): the first English
                       models, described below

Mirrors the training/eval feature path exactly:
  waveform (16 kHz mono)
    -> WavLM-large hidden layer 23 (20 ms frames), long audio in 30 s windows
       with 1 s overlap, each window's frames placed on the global 20 ms grid
       and the overlap split at its midpoint
    -> linear upsample 20 ms -> 10 ms
    -> feature chain from meta.json (e.g. PCA -> per-utt CMVN -> splice -> LDA)
"""

from __future__ import annotations

import numpy as np
import torch

MAX_AUDIO_SECONDS = 30
BATCH_OVERLAP_SECONDS = 1
# WavLM's convolutional front end: 400-sample receptive field, 320-sample hop.
# A 30 s window therefore gives 1499 frames, not 1500.
RECEPTIVE_FIELD = 400
HOP = 320
# Silence prepended before WavLM and cut off again afterwards. Without left
# context WavLM's first frames do not look like the silence they are, so leading
# silence was absorbed into the first word (TIMIT: 77 ms mean error on the first
# word's start, 42% of them over 100 ms). 0.24 s is 12 WavLM frames, so the
# padded frames drop off exactly and every timestamp stays on its grid. Measured
# against 0.48 s, 1 s and an extra trailing pad: 0.24 s at the start only is best.
LEAD_PAD_SAMPLES = 12 * HOP


def wavlm_frames(num_samples: int) -> int:
    """Frames WavLM returns for `num_samples` of 16 kHz audio in one pass."""
    return max(0, (num_samples - RECEPTIVE_FIELD) // HOP + 1)


def stitch_windows(starts: list[int], window_feats: list) -> "torch.Tensor":
    """Join per-window 20 ms frames on the global grid.

    `starts` are the windows' start samples (multiples of HOP). Frame j of the
    window starting at sample s is global frame s // HOP + j; where two windows
    overlap, each frame comes from the window it is more central in. The
    result has exactly as many frames as one pass over the whole recording.
    """
    if len(window_feats) == 1:
        return window_feats[0]
    window_frames = wavlm_frames(MAX_AUDIO_SECONDS * 16_000)

    def seam(left: int, right: int) -> int:
        return (right // HOP + left // HOP + window_frames) // 2

    pieces = []
    for i, (start, feats) in enumerate(zip(starts, window_feats)):
        first = start // HOP
        begin = 0 if i == 0 else seam(starts[i - 1], start) - first
        end = len(feats) if i == len(starts) - 1 else seam(start, starts[i + 1]) - first
        pieces.append(feats[begin:end])
    return torch.cat(pieces, dim=0)


# Backbones are shared by every Aligner of a process: several languages (or
# several Aligner objects) load the feature extractor once per device/precision.
_BACKBONES: dict[tuple, "torch.nn.Module"] = {}


def load_wavlm(model_name: str = "microsoft/wavlm-large",
               device: str = "cpu",
               dtype: "torch.dtype | None" = None) -> "torch.nn.Module":
    key = ("wavlm", str(model_name), str(device), str(dtype or torch.float32))
    if key not in _BACKBONES:
        from transformers import WavLMModel
        model = WavLMModel.from_pretrained(model_name)
        model.eval()
        model.to(device)
        if dtype is not None and dtype != torch.float32:
            model.to(dtype)
        _BACKBONES[key] = model
    return _BACKBONES[key]


def load_backbone(path: str, layers: list[int], device: str = "cpu",
                  dtype: "torch.dtype | None" = None) -> "torch.nn.Module":
    """The shared wav2vec2-style encoder (XLS-R) of the multilingual models.

    Only the hidden states listed in `layers` are used, so the transformer is
    cut after layer max(layers) (the released backbone already is). XLS-R
    normalises before each layer and once more after the last one; that final
    layer norm is removed, which makes hidden_states[max(layers)] of the cut
    model equal to the same hidden state of the full one.
    """
    top = max(layers)
    key = ("w2v2", str(path), top, str(device), str(dtype or torch.float32))
    if key in _BACKBONES:
        return _BACKBONES[key]
    from transformers import AutoModel
    model = AutoModel.from_pretrained(path, torch_dtype=dtype or torch.float32)
    enc = model.encoder
    if len(enc.layers) < top:
        raise ValueError(f"backbone {path} has {len(enc.layers)} layers, the model needs {top}")
    enc.layers = enc.layers[:top]
    model.config.num_hidden_layers = top
    if getattr(model.config, "do_stable_layer_norm", False):
        enc.layer_norm = torch.nn.Identity()
    model.eval()
    model.to(device)
    _BACKBONES[key] = model
    return model


def window_starts(num_samples: int) -> list[int]:
    """Start samples of the 30 s windows (1 s overlap) covering a recording."""
    max_samples = MAX_AUDIO_SECONDS * 16_000
    starts = [0]
    while starts[-1] + max_samples < num_samples:
        starts.append(starts[-1] + max_samples - BATCH_OVERLAP_SECONDS * 16_000)
    return starts


def extract_frontend(model, waveform: torch.Tensor, spec: dict,
                     device: str = "cpu", batch_size: int = 8) -> torch.Tensor:
    """(1, N) waveform -> (T_10ms, len(layers) * D) float32 on `device`.

    The front end of the multilingual models, as in their training:

      dither       Gaussian noise of std `spec["dither"]`, seeded by the length
      lead pad     `spec["lead_pad_samples"]` zeros in front (see LEAD_PAD_SAMPLES)
      backbone     one pass, hidden states `spec["layers"]` at 20 ms; each 30 s
                   window is normalised to zero mean / unit variance first
                   (`spec["wave_norm"]`, the XLS-R feature extractor's rule)
      stitch       windows joined on the global 20 ms grid (stitch_windows:
                   no drift, however long the recording)
      10 ms        pad frames dropped, linear upsampling x2, length fitted to
                   T = 2 * ((N - 400) // 320 + 1), layers concatenated

    A recording of up to 30 s minus the pad gives exactly the training
    features; a longer one is upsampled once after stitching, so windows leave
    no interpolation seams.
    """
    layers = list(spec["layers"])
    lead = int(spec.get("lead_pad_samples", LEAD_PAD_SAMPLES))
    if lead % HOP:
        raise ValueError(f"lead_pad_samples must be a multiple of {HOP}")
    wav = waveform[0].float().to(device)
    n = wav.shape[0]
    target = 2 * max(0, (n - RECEPTIVE_FIELD) // HOP + 1)
    if target == 0:
        return torch.zeros((0, 0), device=device)
    dither = float(spec.get("dither", 0.0))
    if dither:                                        # CPU generator: the same noise on every device
        wav = wav + (dither * torch.randn(n, generator=torch.Generator().manual_seed(n))).to(device)
    if lead:
        wav = torch.cat([wav.new_zeros(lead), wav])
    max_samples = MAX_AUDIO_SECONDS * 16_000
    starts = window_starts(wav.shape[0])
    chunks = [wav[s:s + max_samples] for s in starts]
    if spec.get("wave_norm", True):
        chunks = [(c - c.mean()) / torch.sqrt(c.var(unbiased=False) + 1e-7) for c in chunks]
    dtype = next(model.parameters()).dtype
    feats: list = [None] * len(chunks)

    def run(batch):                                   # (B, n) -> (B, T20, L*D)
        hs = model(batch.to(dtype), output_hidden_states=True).hidden_states
        return torch.cat([hs[l] for l in layers], dim=-1).float()

    with torch.no_grad():
        full = [i for i, c in enumerate(chunks) if c.shape[0] == max_samples]
        for b0 in range(0, len(full), batch_size):
            idx = full[b0:b0 + batch_size]
            out = run(torch.stack([chunks[i] for i in idx]))
            for j, i in enumerate(idx):
                feats[i] = out[j]
        for i, c in enumerate(chunks):
            if feats[i] is None:
                feats[i] = run(c[None])[0]
    x = stitch_windows(starts, feats)[lead // HOP:]
    x = torch.nn.functional.interpolate(x.T.unsqueeze(0), scale_factor=2, mode="linear",
                                        align_corners=False).squeeze(0).T
    if len(x) >= target:
        return x[:target]
    return torch.cat([x, x[-1:].expand(target - len(x), -1)])


def _read_file(path: str) -> tuple[np.ndarray, int]:
    """Decode an audio file -> (channels, samples) float32, sample rate.

    soundfile (bundled libsndfile: wav, flac, ogg, mp3) is the primary reader;
    torchaudio is tried only if it happens to be installed and soundfile
    cannot decode the container (e.g. m4a)."""
    import soundfile as sf
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data.T, int(sr)
    except Exception as sf_err:                      # noqa: BLE001
        try:
            import torchaudio
            wav, sr = torchaudio.load(path)
            return wav.numpy().astype(np.float32), int(sr)
        except Exception:                            # noqa: BLE001
            raise RuntimeError(
                f"cannot decode {path!r} ({sf_err}). Convert it to wav/flac first, "
                f"e.g. `ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`.") from sf_err


def load_audio(audio, sample_rate: int = 16_000) -> torch.Tensor:
    """Accept a path, numpy array, or tensor; return mono 16 kHz (1, T).

    Arrays/tensors are assumed to be sampled at `sample_rate`."""
    if isinstance(audio, (str, bytes)) or hasattr(audio, "__fspath__"):
        wav, sr = _read_file(str(audio))
    else:
        wav = np.asarray(audio.detach().cpu() if isinstance(audio, torch.Tensor) else audio,
                         dtype=np.float32)
        if wav.ndim == 1:
            wav = wav[None, :]
        sr = sample_rate
    if wav.shape[0] > 1:
        wav = wav.mean(axis=0, keepdims=True)
    if sr != 16_000:
        import soxr
        wav = soxr.resample(wav[0], sr, 16_000).astype(np.float32)[None, :]
    return torch.from_numpy(np.ascontiguousarray(wav))


def extract_wavlm(model, waveform: torch.Tensor, layer: int = 23,
                  device: str = "cpu", batch_size: int = 8,
                  return_torch: bool = False,
                  lead_pad_samples: int = LEAD_PAD_SAMPLES):
    """(1, N) waveform -> (T_10ms, 1024) float32, windowed for long audio.

    Long recordings are cut into 30 s windows with 1 s overlap; all
    equal-length windows run through WavLM in batches (one forward per
    `batch_size` windows), the shorter tail window runs on its own. The
    stitch, 20->10 ms upsample, and (optionally) everything downstream stay
    on `device`.

    Up to 0.2.2 the stitch dropped a fixed 50 frames per later window, as if a
    30 s window gave 1500 frames; it gives 1499, so the timeline lost 20 ms
    every 29 s (2.3 s after an hour). Audio of up to 30 s is unaffected.

    Since 0.2.5 `lead_pad_samples` of silence (0.24 s) go in front of the audio
    and their frames are dropped from the result, so frame 0 is still the
    recording's first 10 ms; see LEAD_PAD_SAMPLES. Pass 0 for 0.2.4 behaviour.
    """
    if lead_pad_samples % HOP:
        raise ValueError(f"lead_pad_samples must be a multiple of {HOP}")
    if lead_pad_samples:
        waveform = torch.cat(
            [waveform.new_zeros((waveform.shape[0], lead_pad_samples)), waveform], dim=1)
    sr = 16_000
    num_samples = waveform.shape[1]
    max_samples = MAX_AUDIO_SECONDS * sr
    overlap_samples = BATCH_OVERLAP_SECONDS * sr

    starts = [0]
    if num_samples > max_samples:
        while starts[-1] + max_samples < num_samples:
            starts.append(starts[-1] + max_samples - overlap_samples)
    chunks = [waveform[:, start:start + max_samples] for start in starts]

    model_dtype = next(model.parameters()).dtype
    full = [c for c in chunks if c.shape[1] == max_samples]
    all_feats: list[torch.Tensor] = [None] * len(chunks)  # type: ignore
    with torch.no_grad():
        for b0 in range(0, len(full), batch_size):
            batch = torch.cat(full[b0:b0 + batch_size], dim=0)
            batch = batch.to(device=device, dtype=model_dtype)
            out = model(batch, output_hidden_states=True)
            hs = out.hidden_states[layer].float()
            for j in range(hs.shape[0]):
                all_feats[b0 + j] = hs[j]
        for i, c in enumerate(chunks):
            if all_feats[i] is None:
                out = model(c.to(device=device, dtype=model_dtype),
                            output_hidden_states=True)
                all_feats[i] = out.hidden_states[layer][0].float()

    feats_20ms = stitch_windows(starts, all_feats)

    feats_10ms = torch.nn.functional.interpolate(
        feats_20ms.T.unsqueeze(0), scale_factor=2,
        mode="linear", align_corners=False,
    ).squeeze(0).T
    feats_10ms = feats_10ms[lead_pad_samples // (HOP // 2):]
    if return_torch:
        return feats_10ms.float()
    return feats_10ms.cpu().numpy().astype(np.float32)


def splice(feats: np.ndarray, context: int) -> np.ndarray:
    padded = np.pad(feats, ((context, context), (0, 0)), mode="edge")
    width = 2 * context + 1
    return np.lib.stride_tricks.sliding_window_view(
        padded, (width, feats.shape[1])
    ).reshape(-1, feats.shape[1] * width)[: feats.shape[0]].astype(np.float32)


def apply_chain(raw: np.ndarray, chain: list[dict],
                arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Apply the exported feature chain to raw WavLM features."""
    x = raw
    for op in chain:
        kind = op["op"]
        if kind == "linear":
            x = x @ arrays[op["W"]].T + arrays[op["b"]]
        elif kind == "cmvn":
            mean = x.mean(axis=0)
            std = np.maximum(x.std(axis=0), 1e-10)
            x = (x - mean) / std
        elif kind == "splice":
            x = splice(x, op["context"])
        else:
            raise ValueError(f"unknown chain op {kind!r}")
        x = x.astype(np.float32)
    return x


def splice_torch(x: torch.Tensor, context: int) -> torch.Tensor:
    pad_l = x[:1].expand(context, -1)
    pad_r = x[-1:].expand(context, -1)
    padded = torch.cat([pad_l, x, pad_r], dim=0)
    width = 2 * context + 1
    # (T, D, width) -> (T, width, D) -> (T, width*D), matching numpy layout
    win = padded.unfold(0, width, 1)
    return win.permute(0, 2, 1).reshape(x.shape[0], -1)


def apply_chain_torch(x: torch.Tensor, chain: list[dict],
                      tarrays: dict[str, torch.Tensor]) -> torch.Tensor:
    """GPU/torch version of apply_chain (matches the numpy path)."""
    for op in chain:
        kind = op["op"]
        if kind == "linear":
            x = x @ tarrays[op["W"]].T + tarrays[op["b"]]
        elif kind == "cmvn":
            mean = x.mean(dim=0)
            std = torch.clamp(x.std(dim=0, unbiased=False), min=1e-10)
            x = (x - mean) / std
        elif kind == "splice":
            x = splice_torch(x, op["context"])
        else:
            raise ValueError(f"unknown chain op {kind!r}")
        x = x.float()
    return x
