"""Faster offline inference for the Inworld voice isolator, same weights.

`FastIsolator(isolator)` gives the same output as the package's
`VoiceIsolator.isolate` (to bfloat16 rounding, > 45 dB SNR) about 2x faster.
A one-hour recording takes 77 s in one call (shared L40, 3.6 GB):

  io       16 kHz <-> 48 kHz resampling on the GPU with cached kernels, the
           result stays on the GPU (the package resamples the output on the
           CPU: 30-40% of a call)
  mamba    own CUDA kernels (cupy): depthwise convolution + SiLU, and the
           selective scan with step-size bias, softplus and output gate, both
           reading and writing bfloat16 channels-last in either direction, so
           the float32 casts, transposes and flips around the scan are gone.
           Without cupy: the isolator package's own scan (3-4x slower)
  weights  linear weights stored in bfloat16 (autocast otherwise casts all
           64M parameters on every pass)

  windows  optional: FastIsolator(overlap_seconds=0.5, single_pass_seconds=12),
           the default of load_isolator. Not the package's
           output at waveform level, but the same aligner features (see the
           class docstring)

L40, 8 s of audio: package ~240-290 ms, FastIsolator ~110 ms (70x real time).
What is left is the network: ~94 ms of GPU kernels per 8 s (matrix products
30, scan 21, the rest in pieces under 5 ms). One clip saturates the GPU, so
batching gives nothing; clips of 8-14 s cost two full 8 s windows.

Tried and rejected: running only the bands below 8 kHz for 16 kHz audio
(1.4x faster, but the output below 8 kHz changes, down to 9 dB SNR against
the full model: the network relies on the empty upper bands);
torch.compile of the blocks (~5%).

Used by `Aligner(denoise=True)` / `nyra-align --denoise` on the 16 kHz audio
before feature extraction. Needs CUDA and `pip install
'nyra-forced-aligner[denoise]'` (inworld-voice-isolation; nothing to compile).
The kernels above additionally need cupy for the CUDA version of the installed
PyTorch: the extras `denoise-cu12` / `denoise-cu13` add it.
The isolator is Inworld Voice Isolator v1 (Apache-2.0, github.com/inworld-ai/
voice-isolator); its weights ship with the aligner models and are downloaded
with them the first time denoising is used.
"""

from __future__ import annotations

import sys
import time
import types

import logging

import torch
import torch.nn.functional as F

LOG = logging.getLogger(__name__)

SR = 16000


def _mamba_forward(self, x, state=None):
    """Offline Mamba layer, (B, L, W) -> (B, L, W); same result as
    inworld.voice_isolation.model.Mamba.forward up to rounding."""
    if state is not None or not x.is_cuda or self._scan is None:
        return self._orig_forward(x, state)
    L = x.shape[1]
    dtype = x.dtype
    xz = self.in_proj(x)                                           # (B, L, 2I)
    inner = xz.shape[-1] // 2
    xz = xz.transpose(1, 2)                                        # (B, 2I, L) view
    u = F.conv1d(xz[:, :inner], self.conv1d.weight.to(xz.dtype), self.conv1d.bias.to(xz.dtype),
                 padding=self.conv1d.padding[0], groups=self.conv1d.groups)[..., :L]
    u = F.silu(u)                                                  # (B, I, L) channels first
    dbc = F.conv1d(u, self.x_proj.weight.to(u.dtype)[:, :, None])  # (B, r + 2S, L)
    dt, b, c = torch.split(dbc.float(), [self.dt_rank, self.d_state, self.d_state], dim=1)
    with torch.autocast("cuda", enabled=False):
        delta = F.conv1d(dt, self._dt_w)                           # (B, I, L) float32; bias + softplus in the kernel
        y = self._scan(u.float(), delta, self._A, b.contiguous(), c.contiguous(), self._D,
                       z=xz[:, inner:].float(), delta_bias=self._dt_b, delta_softplus=True)
    return self.out_proj(y.transpose(1, 2).to(dtype)), None


def _patch_mamba(m) -> None:
    from inworld.voice_isolation import scan
    m._scan = scan.kernel()
    m._orig_forward = m.forward
    m._dt_w = m.dt_proj.weight.detach().float()[:, :, None].contiguous()
    m._dt_b = m.dt_proj.bias.detach().float().contiguous()
    m._A = (-torch.exp(m.A_log.detach().float())).contiguous()
    m._D = m.D.detach().float().contiguous()
    m.forward = types.MethodType(_mamba_forward, m)


# ------------------------------------------------- own CUDA kernels (cupy)
# bfloat16 in and out, channels last, either direction: no casts, transposes
# or flips around the scan. Arithmetic in float32 as in the reference.

_CUDA_SRC = r"""
__device__ __forceinline__ float bf(unsigned short v) { return __uint_as_float(((unsigned int)v) << 16); }
__device__ __forceinline__ unsigned short to_bf(float f) {
  unsigned int b = __float_as_uint(f);
  b += 0x7FFFu + ((b >> 16) & 1u);                 // round to nearest even
  return (unsigned short)(b >> 16);
}

// u[r,t,c] = silu(bias[c] + sum_k w[c,k] * x[r, t - (K-1) + k, c])   (reverse: t + (K-1) - k)
extern "C" __global__ void conv_silu(
    unsigned short* out, const unsigned short* xz, const float* w, const float* bias,
    int rows, int frames, int channels, int stride, int taps, int reverse) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)rows * frames * channels;
  if (i >= total) return;
  int c = (int)(i % channels);
  long long rt = i / channels;
  int t = (int)(rt % frames);
  long long row = rt / frames;
  float acc = bias[c];
  for (int k = 0; k < taps; ++k) {
    int s = reverse ? t + (taps - 1) - k : t - (taps - 1) + k;
    if (s >= 0 && s < frames) acc += w[c * taps + k] * bf(xz[(row * frames + s) * stride + c]);
  }
  out[i] = to_bf(acc / (1.0f + expf(-acc)));
}

// selective scan; one thread per (row, channel)
extern "C" __global__ void scan(
    unsigned short* y, const unsigned short* u, const unsigned short* dt, const unsigned short* xz,
    const unsigned short* dbc, const float* a, const float* d, const float* dt_bias,
    int rows, int frames, int channels, int states, int dbc_width, int reverse) {
  long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)rows * channels) return;
  int c = (int)(index % channels);
  long long row = index / channels;
  float h[16], rate[16];
  for (int n = 0; n < states; ++n) { h[n] = 0.0f; rate[n] = a[c * states + n]; }
  const float skip = d[c], bias = dt_bias[c];
  const int b_off = dbc_width - 2 * states, c_off = dbc_width - states;
  for (int i = 0; i < frames; ++i) {
    int t = reverse ? frames - 1 - i : i;
    long long rt = row * frames + t;
    float step = bf(dt[rt * channels + c]) + bias;
    step = step <= 20.0f ? log1pf(expf(step)) : step;
    const float x = bf(u[rt * channels + c]);
    const float drive = step * x;
    const unsigned short* bc = dbc + rt * dbc_width;
    float out = 0.0f;
    for (int n = 0; n < states; ++n) {
      h[n] = expf(step * rate[n]) * h[n] + drive * bf(bc[b_off + n]);
      out += h[n] * bf(bc[c_off + n]);
    }
    out += x * skip;
    const float g = bf(xz[rt * 2 * channels + channels + c]);
    out *= g / (1.0f + expf(-g));
    y[rt * channels + c] = to_bf(out);
  }
}
"""
_K: dict = {}


def _kernels():
    """(conv_silu, scan, cupy) or None when cupy is not usable."""
    if "k" not in _K:
        try:
            import cupy as cp
            mod = cp.RawModule(code=_CUDA_SRC, options=("-std=c++14", "--use_fast_math"))   # <= 1 bf16 ulp
            _K["k"] = (mod.get_function("conv_silu"), mod.get_function("scan"), cp)
        except Exception:  # noqa: BLE001  no usable cupy: the isolator package's scan stays
            _K["k"] = None
            cuda = (torch.version.cuda or "12").split(".")[0]
            LOG.warning("denoise: running without the fast CUDA kernels (3-4x slower, same result). "
                        "For the fast path: pip install cupy-cuda%sx", cuda)
    return _K["k"]


def _raw(t: torch.Tensor):
    """cupy view of a contiguous CUDA tensor (bfloat16 as int16 bits)."""
    cp = _K["k"][2]
    return cp.asarray(t.view(torch.int16) if t.dtype == torch.bfloat16 else t)


def _mamba_forward_cuda(self, x, state=None, reverse: bool = False):
    """As _mamba_forward with the two kernels above; reverse=True equals
    forward(x.flip(1))[0].flip(1)."""
    k = _kernels()
    if (state is not None or k is None or not x.is_cuda or self.d_state > 16
            or torch.get_autocast_dtype("cuda") != torch.bfloat16 or not torch.is_autocast_enabled()):
        if reverse:
            return self.forward_any(x.flip(1), state)[0].flip(1), None
        return self.forward_any(x, state)
    conv_silu, scan, cp = k
    R, L, _ = x.shape
    xz = self.in_proj(x).contiguous()                               # (R, L, 2I) bf16
    C = xz.shape[-1] // 2
    u = torch.empty((R, L, C), dtype=torch.int16, device=x.device)
    n = R * L * C
    conv_silu(((n + 255) // 256,), (256,),
              (_raw(u), _raw(xz), _raw(self._cw), _raw(self._cb), cp.int32(R), cp.int32(L), cp.int32(C),
               cp.int32(2 * C), cp.int32(self._cw.shape[1]), cp.int32(int(reverse))))
    u = u.view(torch.bfloat16)
    dbc = F.linear(u, self._xw).contiguous()                        # (R, L, r + 2S)
    dt = F.linear(dbc[..., :self.dt_rank], self._dw).contiguous()   # (R, L, I), bias + softplus in the kernel
    y = torch.empty((R, L, C), dtype=torch.int16, device=x.device)
    scan(((R * C + 63) // 64,), (64,),
         (_raw(y), _raw(u), _raw(dt), _raw(xz), _raw(dbc), _raw(self._A), _raw(self._D), _raw(self._dt_b),
          cp.int32(R), cp.int32(L), cp.int32(C), cp.int32(self.d_state), cp.int32(dbc.shape[-1]),
          cp.int32(int(reverse))))
    return self.out_proj(y.view(torch.bfloat16)), None


def _bimamba_forward(self, x, causal: bool = False):
    if self.causal or causal:
        return self._orig_forward(x, causal)
    fwd, _ = self.forward_blocks.forward_cuda(x)
    bwd, _ = self.backward_blocks.forward_cuda(x, reverse=True)
    return self.norm(self.output_proj(torch.cat((fwd + x, bwd + x), dim=-1)))


def accelerate(isolator, own_kernels: bool = True):
    """Patch a loaded offline VoiceIsolator in place; returns it.
    own_kernels=False keeps the mamba_ssm scan (first stage only)."""
    from inworld.voice_isolation import model as M
    net = isolator.model
    assert net.offline, "offline checkpoints only"
    for mod in net.modules():
        if isinstance(mod, M.Mamba) and not hasattr(mod, "_orig_forward"):
            _patch_mamba(mod)
            mod.forward_any = mod.forward
            mod._cw = mod.conv1d.weight.detach().float()[:, 0].contiguous()        # (I, K)
            mod._cb = mod.conv1d.bias.detach().float().contiguous()
            mod._xw = mod.x_proj.weight.detach().to(torch.bfloat16)
            mod._dw = mod.dt_proj.weight.detach().to(torch.bfloat16)
            mod.forward_cuda = types.MethodType(_mamba_forward_cuda, mod)
    for mod in net.modules():
        if isinstance(mod, M.BidirectionalMamba):
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
            mod.forward = (types.MethodType(_bimamba_forward, mod) if own_kernels and _kernels() is not None
                           else mod._orig_forward)
    return isolator


class FastIsolator:
    """Drop-in for VoiceIsolator.isolate on one GPU; with the default
    arguments the output equals the package's to bfloat16 rounding."""

    def __init__(self, isolator, overlap_seconds: float | None = None, single_pass_seconds: float | None = None):
        """overlap_seconds: crossfade between the 8 s windows of long audio
        (None = the checkpoint's 2 s, the exact package output). 0.5 gives
        1.25x fewer windows; WavLM L23 frames of the result stay at cosine
        0.985-0.994 to the exact output, seams included (undenoised input at
        0-10 dB SNR: 0.46-0.75); 0 is visibly worse at the seams (0.92).
        single_pass_seconds: clips up to this length run as one window
        (None = the checkpoint's 8 s; 12 avoids two full windows for clips
        of 8-12 s, same feature agreement)."""
        self.overlap, self.single = overlap_seconds, single_pass_seconds
        self.iso = accelerate(isolator)
        if isolator.precision == "bf16":
            # autocast casts every float32 weight on every call (64M parameters per pass);
            # stored in bfloat16 the products are the same and the casts are gone
            for mod in isolator.model.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data.to(torch.bfloat16)
                elif isinstance(mod, torch.nn.MultiheadAttention):
                    mod.in_proj_weight.data = mod.in_proj_weight.data.to(torch.bfloat16)
                    mod.in_proj_bias.data = mod.in_proj_bias.data.to(torch.bfloat16)
        self.net, self.device = isolator.model, isolator.device
        self.sample_rate = isolator.sample_rate
        self._rs: dict = {}

    def _resample(self, x: torch.Tensor, a: int, b: int) -> torch.Tensor:
        if a == b:
            return x
        if (a, b) not in self._rs:
            import torchaudio
            from inworld.voice_isolation import audio as A
            self._rs[a, b] = torchaudio.transforms.Resample(a, b, **A.KAISER_BEST).to(self.device)
        return self._rs[a, b](x)

    @torch.inference_mode()
    def isolate(self, wav: torch.Tensor, sample_rate: int = SR) -> torch.Tensor:
        """Mono float waveform [T] -> isolated voice [T], same rate, on the GPU."""
        n = wav.shape[-1]
        x = self._resample(wav.to(self.device, torch.float32), sample_rate, self.sample_rate)
        chunk = None
        if self.single is not None and x.shape[-1] <= self.single * self.sample_rate:
            chunk = max(self.net.config.chunk_seconds, x.shape[-1] / self.sample_rate + 1e-3)
        with self.iso._autocast():
            y = self.net.enhance(x, chunk, self.overlap)
        y = self._resample(y.float(), self.sample_rate, sample_rate)
        return y[:n] if y.shape[-1] >= n else F.pad(y, (0, n - y.shape[-1]))


def _snr(ref: torch.Tensor, x: torch.Tensor) -> float:
    return float(10 * torch.log10(ref.pow(2).sum() / (ref - x).pow(2).sum().clamp_min(1e-20)))


def _time(fn, n=15):
    """Best wall time of n calls: the GPU is shared, the minimum is the
    least disturbed run."""
    fn()
    best = float("inf")
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.time() - t0)
    return best


# ------------------------------------------------------------- loading

_ISOLATORS: dict[tuple, "FastIsolator"] = {}


def load_isolator(device: str = "cuda", exact: bool = False,
                  weights: str | None = None) -> "FastIsolator":
    """The voice isolator on `device`, loaded once per process.

    weights: path of the checkpoint (the copy shipped with the aligner
    models); None lets the isolator package download Inworld's release.

    exact=True keeps the checkpoint's own windows (8 s, 2 s overlap: the
    package's output to bfloat16 rounding); the default 12 s single pass and
    0.5 s overlap is 1.25-2x faster above 8 s with the same aligner features.
    """
    if not str(device).startswith("cuda"):
        raise RuntimeError("denoise=True needs a CUDA device: the voice isolator has no CPU path here")
    key = (str(device), bool(exact), weights)
    if key in _ISOLATORS:
        return _ISOLATORS[key]
    import importlib.util
    # mamba_ssm/__init__ imports its language models, which break with current
    # transformers; only its scan is needed, so the package is registered
    # without running its __init__
    if "mamba_ssm" not in sys.modules:
        spec = importlib.util.find_spec("mamba_ssm")
        if spec is not None:
            m = types.ModuleType("mamba_ssm")
            m.__path__ = list(spec.submodule_search_locations)
            sys.modules["mamba_ssm"] = m
    try:
        from inworld import voice_isolation
    except ImportError as exc:
        raise ImportError("denoise=True needs the voice isolator: "
                          "pip install 'nyra-forced-aligner[denoise]'") from exc
    iso = voice_isolation.VoiceIsolator(weights or "inworld/voice-isolator", device=device)
    fast = FastIsolator(iso) if exact else FastIsolator(iso, overlap_seconds=0.5, single_pass_seconds=12.0)
    _ISOLATORS[key] = fast
    return fast


def has_own_kernels() -> bool:
    """True when the cupy CUDA kernels are in use (else the isolator package's scan)."""
    return _kernels() is not None
