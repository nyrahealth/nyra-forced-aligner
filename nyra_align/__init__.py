"""nyra-align: verbatim-aware, noise-robust forced alignment without Kaldi.

    from nyra_align import Aligner
    aligner = Aligner()                    # English, device auto
    aligner = Aligner(language="de")       # 16 languages share one XLS-R backbone
    aligner = Aligner(denoise=True)        # voice isolator in front (noisy audio)
    result = aligner.align("audio.wav", "so i uhm [laughter] went there")
    result.words                # Word(word, start, end, type, phones, confidence)
    result.to_textgrid("out.TextGrid")
"""

from .aligner import (DEFAULT_MODELS, LEGACY_MODELS, SUPPORTED_LANGUAGES,
                      Aligner, resolve_model)
from .model import MULTILINGUAL_REPO, NyraModel, available_languages
from .outputs import AlignmentResult, Phone, Word

from .version import __version__
__all__ = ["Aligner", "NyraModel", "AlignmentResult", "Word", "Phone",
           "DEFAULT_MODELS", "LEGACY_MODELS", "SUPPORTED_LANGUAGES",
           "MULTILINGUAL_REPO", "available_languages", "resolve_model"]
