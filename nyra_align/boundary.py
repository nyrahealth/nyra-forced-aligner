"""Per-model timing offsets for word (and phone) boundaries.

A model folder can carry boundary_correction.json (or the same under
meta.json["boundary_correction"]) with an offset in seconds for three kinds of
word boundary, read from the alignment itself:

  start after pause   the first word, or a word that follows silence
  end before pause    the last word, or a word followed by silence
  junction            a word that ends exactly where the next one starts

    {"start_after_pause_s": -0.010, "end_before_pause_s": 0.0215, "junction_s": 0.009}

The offset is subtracted from the boundary. Missing keys mean no shift. A
junction moves as one boundary, so touching words stay touching. A pause edge
never moves past the middle of its pause, a junction never past the middle of
either word, and no word or phone gets a negative length. The first and last
phone of a word follow the word's edges; the silence next to a moved pause
edge follows it too.
"""

from __future__ import annotations

import json
from pathlib import Path

from .outputs import AlignmentResult

FILE = "boundary_correction.json"
KEYS = ("start_after_pause_s", "end_before_pause_s", "junction_s")
_EPS = 1e-3


def load_correction(model_dir: str | Path, meta: dict | None = None) -> dict | None:
    """The model's offsets: boundary_correction.json, else meta.json's entry."""
    p = Path(model_dir) / FILE
    corr = json.loads(p.read_text()) if p.exists() else (meta or {}).get("boundary_correction")
    if not corr:
        return None
    return {k: float(corr[k]) for k in KEYS if k in corr}


def correct(result: AlignmentResult, corr: dict | None) -> AlignmentResult:
    """Apply the offsets to `result` in place and return it."""
    words = result.words
    if not corr or not words:
        return result
    ds = corr.get("start_after_pause_s", 0.0)
    de = corr.get("end_before_pause_s", 0.0)
    dj = corr.get("junction_s", 0.0)
    old = [(w.start, w.end) for w in words]
    new = [list(t) for t in old]
    for i, (s, e) in enumerate(old):
        joined_before = i > 0 and abs(s - old[i - 1][1]) < _EPS
        joined_after = i + 1 < len(old) and abs(old[i + 1][0] - e) < _EPS
        if not joined_before:
            lo = (old[i - 1][1] + s) / 2 if i > 0 else 0.0
            new[i][0] = min(max(s - ds, lo, 0.0), e)
        if not joined_after:
            hi = (e + old[i + 1][0]) / 2 if i + 1 < len(old) else result.duration
            new[i][1] = max(min(e - de, hi), new[i][0])
        elif dj:
            lo, hi = (s + e) / 2, (old[i + 1][0] + old[i + 1][1]) / 2
            new[i][1] = new[i + 1][0] = min(max(e - dj, lo), hi)
    start_map, end_map = {}, {}                 # old word edge -> new (silences follow the words)
    for w, (s0, e0), (s, e) in zip(words, old, new):
        w.start, w.end = round(s, 6), round(max(e, s), 6)
        start_map[round(s0, 6)], end_map[round(e0, 6)] = w.start, w.end
        _fit_phones(w)
    for p in result.silences:
        p.start = end_map.get(round(p.start, 6), p.start)
        p.end = start_map.get(round(p.end, 6), p.end)
    result.silences = [p for p in result.silences if p.end > p.start]
    return result


def _fit_phones(w) -> None:
    """Move the word's outer phone edges to its new edges; keep every phone inside it and ordered."""
    ph = w.phones
    if not ph:
        return
    ph[0].start, ph[-1].end = w.start, w.end
    t = w.start
    for p in ph:
        p.start = min(max(p.start, t), w.end)
        p.end = min(max(p.end, p.start), w.end)
        t = p.end
    ph[-1].end = w.end
