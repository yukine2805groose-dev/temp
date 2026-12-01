"""Offline Vietnamese accent restoration using Underthesea's small bigram model.

The model and adapted Viterbi decoder are from Underthesea (Apache-2.0).
See third_party/UNDER_THE_SEA_LICENSE.
"""

from __future__ import annotations

import gzip
import math
import pickle
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


_MODEL_PATH = Path(__file__).resolve().parent / "models" / "rd_model_2026_08_19.bin"
_WORD_RE = re.compile(r"[a-zA-ZÀ-ɏḀ-ỿ]+")
_EDGE_PUNCT = "\"'“”‘’.,!?;:()[]{}…-"
_HARD_PUNCT_RE = r"[,;!?…]+"
_NUM_TOKEN = "<num>"
_NUM_RE = re.compile(r"[0-9]+(?:[.,:][0-9]+)*")
_LAMBDA = 0.8


def _remove_diacritics(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    return "".join(
        char for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )


def _match_case(source: str, restored: str) -> str:
    if source.isupper() and len(source) > 1:
        return restored.upper()
    if source[:1].isupper():
        return restored[:1].upper() + restored[1:]
    return restored


class _Restorer:
    def __init__(self) -> None:
        with gzip.open(_MODEL_PATH, "rb") as handle:
            model = pickle.load(handle)
        self.unigrams = model["unigrams"]
        self.bigrams = model["bigrams"]
        variants: dict[str, set[str]] = {}
        for syllable in self.unigrams:
            variants.setdefault(_remove_diacritics(syllable), set()).add(syllable)
        self.variants = variants
        self.total = sum(self.unigrams.values())
        self.vocab = len(self.unigrams) or 1

    def restore(self, text: str) -> str:
        parts = re.split(r"(\s+|" + _HARD_PUNCT_RE + r")", text)
        for chain in self._chains(parts):
            candidates = [
                [_NUM_TOKEN] if is_number else self._candidates(core)
                for _, _, core, _, is_number in chain
            ]
            restored = self._viterbi(candidates)
            for (index, prefix, token, suffix, is_number), chosen in zip(chain, restored):
                if not is_number and chosen != token.lower():
                    parts[index] = prefix + _match_case(token, chosen) + suffix
        return "".join(parts)

    def _chains(self, parts: list[str]) -> list[list[tuple[int, str, str, str, bool]]]:
        chains: list[list[tuple[int, str, str, str, bool]]] = []
        current: list[tuple[int, str, str, str, bool]] = []
        previous_has_suffix = False
        for index, part in enumerate(parts):
            if not part or part.isspace():
                continue
            core = part.strip(_EDGE_PUNCT)
            prefix = part[:len(part) - len(part.lstrip(_EDGE_PUNCT))]
            suffix = part[len(part.rstrip(_EDGE_PUNCT)):]
            is_number = bool(_NUM_RE.fullmatch(core))
            if not is_number and not (core and _WORD_RE.fullmatch(core)):
                if current:
                    chains.append(current)
                    current = []
                previous_has_suffix = False
                continue
            if current and (previous_has_suffix or prefix):
                chains.append(current)
                current = []
            current.append((index, prefix, core, suffix, is_number))
            previous_has_suffix = bool(suffix)
        if current:
            chains.append(current)
        return chains

    def _candidates(self, token: str) -> list[str]:
        lower = token.lower()
        if lower != _remove_diacritics(lower):
            return [lower]
        return sorted(self.variants.get(lower, {lower}))

    def _unigram_prob(self, syllable: str) -> float:
        return (self.unigrams.get(syllable, 0) + 1) / (self.total + self.vocab)

    def _transition(self, previous: str, current: str) -> float:
        count = self.bigrams.get((previous, current), 0)
        bigram_prob = count / self.unigrams[previous] if count else 0.0
        return math.log(_LAMBDA * bigram_prob + (1 - _LAMBDA) * self._unigram_prob(current))

    def _viterbi(self, candidates: list[list[str]]) -> list[str]:
        trellis = [{word: (math.log(self._unigram_prob(word)), None) for word in candidates[0]}]
        for choices in candidates[1:]:
            layer = {}
            for current in choices:
                layer[current] = max(
                    (score + self._transition(previous, current), previous)
                    for previous, (score, _) in trellis[-1].items()
                )
            trellis.append(layer)
        best = max(trellis[-1], key=lambda word: trellis[-1][word][0])
        path = [best]
        for layer in reversed(trellis[1:]):
            path.append(layer[path[-1]][1])
        return list(reversed(path))


@lru_cache(maxsize=1)
def _model() -> _Restorer:
    return _Restorer()


def restore_diacritics(text: str) -> str:
    """Restore Vietnamese diacritics locally while preserving punctuation/case."""
    if not text:
        return text
    return _model().restore(text)
