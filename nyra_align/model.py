"""Portable model artifact: loads the exported npz + meta + lexicon."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def resolve_model_dir(model: str | Path) -> Path:
    """Local directory, or a Hugging Face Hub repo id ('org/name') which is
    downloaded (and cached) with huggingface_hub."""
    p = Path(model)
    if p.is_dir():
        return p
    s = str(model)
    if "/" in s and not s.startswith(("/", ".", "~")) and s.count("/") == 1:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import (GatedRepoError,
                                            RepositoryNotFoundError)
        try:
            return Path(snapshot_download(repo_id=s))
        except (RepositoryNotFoundError, GatedRepoError) as exc:
            raise PermissionError(
                f"cannot access model {s!r} on the Hugging Face Hub: it does not "
                f"exist or your account has no access (set HF_TOKEN or run "
                f"`huggingface-cli login`).") from exc
    raise FileNotFoundError(f"model not found: {model}")


# One Hub repo holds the shared backbone and a small folder per language:
#   languages.json   {"backbone": "xlsr", "isolator": "isolator/denoiser.safetensors",
#                     "languages": {"de": {"path": "de", "status": "ok"}, ...}}
#   xlsr/            the shared XLS-R encoder
#   isolator/        voice isolator weights for denoise=True (fetched only then)
#   <lang>/          meta.json, model.npz, lexicon.txt, g2p.json (+ its data files)
MULTILINGUAL_REPO = "nyralabs/nyra_forced_aligner_multilingual"
MODELS_ENV = "NYRA_ALIGN_MODELS"      # a local copy of that repo, used instead of the Hub
MANIFEST = "languages.json"


def _manifest_root(language: str | None) -> Path:
    """The multilingual repo on disk: $NYRA_ALIGN_MODELS, else the Hub snapshot with the manifest, the backbone
    and (if given) one language folder. Other languages are not downloaded."""
    local = os.environ.get(MODELS_ENV)
    if local:
        root = Path(local).expanduser()
        if not (root / MANIFEST).exists():
            raise FileNotFoundError(f"${MODELS_ENV}={local} has no {MANIFEST}")
        return root
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    try:
        root = Path(snapshot_download(repo_id=MULTILINGUAL_REPO, allow_patterns=[MANIFEST]))
        if language is None:
            return root
        info = json.loads((root / MANIFEST).read_text())
        entry = info["languages"].get(language)
        if entry is None:
            return root
        return Path(snapshot_download(repo_id=MULTILINGUAL_REPO, allow_patterns=[
            MANIFEST, f"{info.get('backbone', 'xlsr')}/*", f"{entry['path']}/*"]))
    except (RepositoryNotFoundError, GatedRepoError) as exc:
        raise PermissionError(
            f"cannot access {MULTILINGUAL_REPO!r} on the Hugging Face Hub (set HF_TOKEN or run "
            f"`huggingface-cli login`), or point ${MODELS_ENV} at a local copy.") from exc


def resolve_isolator_weights() -> str | None:
    """The voice isolator weights shipped in the multilingual repo (languages.json["isolator"]); downloaded only
    when an Aligner asks for denoising. None if the repo has none or cannot be reached: the isolator package
    then fetches its own copy."""
    try:
        root = _manifest_root(None)
        rel = json.loads((root / MANIFEST).read_text()).get("isolator")
        if not rel:
            return None
        if not (root / rel).exists() and not os.environ.get(MODELS_ENV):
            from huggingface_hub import snapshot_download
            root = Path(snapshot_download(repo_id=MULTILINGUAL_REPO,
                                          allow_patterns=[MANIFEST, f"{Path(rel).parent.as_posix()}/*"]))
        path = root / rel
        return str(path) if path.exists() else None
    except Exception as exc:  # noqa: BLE001
        log.info("voice isolator weights not taken from %s (%s)", MULTILINGUAL_REPO, exc)
        return None


def available_languages() -> dict[str, dict]:
    """Languages of the multilingual repo: {code: {"path": ..., "status": "ok" | "experimental", ...}}."""
    return json.loads((_manifest_root(None) / MANIFEST).read_text())["languages"]


def resolve_language_dir(language: str) -> Path:
    """Model folder of `language` in the multilingual repo (downloads the backbone and that folder only)."""
    root = _manifest_root(language)
    langs = json.loads((root / MANIFEST).read_text())["languages"]
    if language not in langs:
        raise NotImplementedError(
            f"language {language!r} is not available; available: {', '.join(sorted(langs))}")
    entry = langs[language]
    if entry.get("status", "ok") != "ok":
        log.warning("the %r aligner is %s: %s", language, entry["status"],
                    entry.get("note", "expect lower accuracy than the other languages"))
    return root / entry["path"]


class NyraModel:
    def __init__(self, model_dir: str | Path):
        model_dir = resolve_model_dir(model_dir)
        self.dir = model_dir
        self.meta = json.loads((model_dir / "meta.json").read_text())
        npz = np.load(model_dir / "model.npz")
        self.arrays = {k: npz[k] for k in npz.files}

        # GMM parameters
        self.gconsts = self.arrays["gconsts"]
        self.means_invvars = self.arrays["means_invvars"]
        self.inv_vars = self.arrays["inv_vars"]
        self.pdf_offsets = self.arrays["pdf_offsets"]
        self.num_pdfs = len(self.pdf_offsets) - 1
        self.dim = self.means_invvars.shape[1]

        # Transition model
        self.tuples = self.arrays["tuples"]          # (n_ts, 4)
        self.state2id = self.arrays["state2id"]
        self.log_probs = self.arrays["log_probs"]
        self.pdf_table = self.arrays["pdf_table"]

        if not np.array_equal(self.tuples[:, 2], self.tuples[:, 3]):
            raise ValueError("forward/self-loop pdfs differ; not supported")
        self.tstate_index: dict[tuple[int, int, int], int] = {
            (int(p), int(s), int(fp)): i
            for i, (p, s, fp, _sp) in enumerate(self.tuples)
        }

        # Phones
        self.phone_to_id: dict[str, int] = {
            p: int(i) for p, i in self.meta["phones"].items()}
        self.id_to_phone = {i: p for p, i in self.phone_to_id.items()}
        self.silence_id = self.phone_to_id[self.meta["silence_phone"]]

        # Topology: phone id -> list of (pdf_class, [(dest, prob), ...])
        self.topo: dict[int, list] = {}
        for entry in self.meta["topology"]:
            states = [(s["pdf_class"], s["transitions"])
                      for s in entry["states"]]
            for p in entry["phones"]:
                self.topo[p] = states

        # Lexicon: word -> list of pronunciations (each a list of phone names)
        self.lexicon: dict[str, list[list[str]]] = {}
        for line in (model_dir / "lexicon.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                self.lexicon.setdefault(parts[0], []).append(parts[1:])

        pm = model_dir / "phone_map.json"          # English espeak map; other languages ship g2p.json
        self.phone_map = json.loads(pm.read_text()) if pm.exists() else {}
        self.frontend: dict | None = self.meta.get("frontend")
        self.language: str | None = self.meta.get("language")
        self.sound_tags: dict[str, str] = self.meta["sound_tags"]

        self.frame_shift = float(self.meta["frame_shift"])
        self.acoustic_scale = float(self.meta["acoustic_scale"])
        self.beam_ladder = [tuple(b) for b in self.meta["beam_ladder"]]
        self.feature_chain = self.meta["feature_chain"]
        self._torch_arrays: dict[str, dict] = {}

    @property
    def wavlm_path(self) -> str:
        """WavLM weights: a subdirectory bundled with the model, else a Hub id."""
        name = self.meta.get("wavlm_model", "microsoft/wavlm-large")
        local = self.dir / name
        return str(local) if local.is_dir() else name

    @property
    def backbone_path(self) -> str:
        """Shared backbone of a multilingual model: a path relative to the
        model folder ("../xlsr"), else a Hub id."""
        name = self.frontend["backbone"]
        local = (self.dir / name).resolve()
        return str(local) if local.is_dir() else name

    def torch_arrays(self, device: str) -> dict:
        """Feature-chain matrices as torch tensors on `device` (cached)."""
        if device not in self._torch_arrays:
            import torch
            self._torch_arrays[device] = {
                k: torch.from_numpy(v).to(device)
                for k, v in self.arrays.items()
                if k.endswith("_W") or k.endswith("_b")
            }
        return self._torch_arrays[device]

    def transition_ids(self, phone: int, hmm_state: int,
                       pdf: int) -> tuple[int, float, float]:
        """(tstate, self_loop_cost, forward_cost) for one HMM state.

        Costs are -log transition probability (trained values from the model,
        applied with scale 1.0 exactly like gmm-align-compiled defaults).
        """
        ts = self.tstate_index[(phone, hmm_state, pdf)]
        first_tid = int(self.state2id[ts + 1])
        transitions = self.topo[phone][hmm_state][1]
        self_cost = fwd_cost = None
        for idx, (dest, _prob) in enumerate(transitions):
            cost = -float(self.log_probs[first_tid + idx])
            if dest == hmm_state:
                self_cost = cost
            else:
                fwd_cost = cost
        if self_cost is None or fwd_cost is None:
            raise ValueError(
                f"unsupported topology for phone {phone} state {hmm_state}")
        return ts, self_cost, fwd_cost
