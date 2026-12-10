#!/usr/bin/env python3
"""Dependency-light Cohere ASR v2 CTC and word-boundary alignment.

The neural heads run through CKE.  This module performs only tokenizer-driven
target construction and deterministic dynamic programming over their logits;
it deliberately has no Torch, torchaudio, or Transformers dependency.
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np


def _log_softmax_f32(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    maximum = value.max(axis=-1, keepdims=True)
    shifted = np.asarray(value - maximum, dtype=np.float32)
    total = np.sum(np.exp(shifted, dtype=np.float32), axis=-1, keepdims=True,
                   dtype=np.float32)
    return np.asarray(shifted - np.log(total, dtype=np.float32), dtype=np.float32)


def ctc_forced_align_spans(
    logits: np.ndarray, labels: list[int], blank_id: int
) -> list[tuple[int, int]]:
    """Return one half-open frame span per label using CTC Viterbi alignment."""
    if not labels:
        return []
    log_probs = _log_softmax_f32(logits)
    frames, classes = log_probs.shape
    if not 0 <= blank_id < classes or any(not 0 <= label < classes for label in labels):
        raise ValueError("CTC label or blank ID is outside the logits vocabulary")
    repeats = sum(left == right for left, right in zip(labels, labels[1:]))
    if frames < len(labels) + repeats:
        raise ValueError("too few CTC frames for labels and adjacent repeats")

    extended = np.empty(2 * len(labels) + 1, dtype=np.int64)
    extended[0::2] = blank_id
    extended[1::2] = labels
    states = extended.size
    unreachable = np.float32(-np.inf)
    previous = np.full(states, unreachable, dtype=np.float32)
    previous[0] = log_probs[0, blank_id]
    previous[1] = log_probs[0, labels[0]]
    back = np.full((frames, states), -1, dtype=np.int32)

    for frame in range(1, frames):
        current = np.full(states, unreachable, dtype=np.float32)
        for state in range(states):
            candidates = [(previous[state], state)]
            if state:
                candidates.append((previous[state - 1], state - 1))
            if (
                state >= 2
                and extended[state] != blank_id
                and extended[state] != extended[state - 2]
            ):
                candidates.append((previous[state - 2], state - 2))
            # Match torch's first-maximum behavior by keeping transition order.
            best_value, best_state = candidates[0]
            for candidate_value, candidate_state in candidates[1:]:
                if candidate_value > best_value:
                    best_value, best_state = candidate_value, candidate_state
            if np.isfinite(best_value):
                current[state] = np.float32(best_value + log_probs[frame, extended[state]])
                back[frame, state] = best_state
        previous = current

    terminal = states - 2
    if previous[states - 1] > previous[terminal]:
        terminal = states - 1
    if not np.isfinite(previous[terminal]):
        raise ValueError("no finite CTC alignment path")
    path = np.empty(frames, dtype=np.int32)
    path[-1] = terminal
    for frame in range(frames - 1, 0, -1):
        path[frame - 1] = back[frame, path[frame]]

    spans: list[tuple[int, int]] = []
    for label_index in range(len(labels)):
        positions = np.flatnonzero(path == 2 * label_index + 1)
        if positions.size == 0:
            raise ValueError(f"CTC alignment omitted target label {label_index}")
        spans.append((int(positions[0]), int(positions[-1]) + 1))
    return spans


def place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """Place monotonic starts/ends near CTC anchors using Cohere's DP contract."""
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        source = start_scores if boundary % 2 == 0 else end_scores
        scores = source[low : high + 1] - penalty * np.abs(positions - anchor)
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(
                positions - gap, previous_start + len(previous_values) - 1
            ) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (previous_start, np.where(reachable, previous_best_index[latest], 0))
            )
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(
            np.where(values >= previous_best, indices, 0)
        )

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


class AlignmentTokenizer:
    """Exact Rust-tokenizers wrapper without a Transformers dependency."""

    def __init__(self, model_dir: Path, word_start_token: str = "▁") -> None:
        try:
            from tokenizers import Tokenizer
            from tokenizers.pre_tokenizers import Metaspace
        except ImportError as error:
            raise RuntimeError(
                "word timestamps require the lightweight 'tokenizers' package"
            ) from error
        self.main = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.alignment = Tokenizer.from_file(
            str(model_dir / "alignment_tokenizer" / "tokenizer.json")
        )
        self.splitter = Metaspace(
            replacement=word_start_token, prepend_scheme="never", split=True
        )
        self.word_start_token = word_start_token
        self.blank_id = self.alignment.token_to_id(word_start_token)
        if self.blank_id is None:
            raise ValueError("alignment tokenizer has no word-start/blank token")

    def words_and_labels(
        self, text: str, no_space: bool = False
    ) -> list[tuple[str, list[int]]]:
        if self.main.normalizer is None or self.main.decoder is None:
            raise ValueError("main tokenizer requires both normalizer and decoder")
        normalized = self.main.normalizer.normalize_str(text)
        pieces = (
            self.main.encode(text).tokens
            if no_space
            else [piece for piece, _ in self.splitter.pre_tokenize_str(normalized)]
        )
        words: list[tuple[str, list[int]]] = []
        for piece in pieces:
            word = self.main.decoder.decode([piece])
            normalized_word = unicodedata.normalize("NFKC", word).casefold()
            labels = [
                token_id
                for token_id in self.alignment.encode(normalized_word).ids
                if token_id != self.blank_id
            ]
            words.append((word, labels))
        return words


def align_words(
    text: str,
    timestamp_logits: np.ndarray,
    boundary_logits: np.ndarray,
    valid_spectrogram_frames: int,
    tokenizer: AlignmentTokenizer,
    *,
    subsampling_factor: int = 8,
    hop_seconds: float = 0.01,
    boundary_window_frames: int = 48,
    boundary_penalty: float = 0.05,
    min_duration_frames: int = 6,
    language: str | None = "en",
) -> dict:
    """Align one transcript to one audio row and return processor-shaped output."""
    words = tokenizer.words_and_labels(text, no_space=language in {"ja", "zh"})
    labels = [label for _, word_labels in words for label in word_labels]
    repeats = sum(left == right for left, right in zip(labels, labels[1:]))
    num_frames = (valid_spectrogram_frames + subsampling_factor - 1) // subsampling_factor
    split = next(
        (parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats),
        None,
    )
    if split is None:
        return {
            "text": text.strip(),
            "chunks": [],
            "unaligned_words": [
                {"text": word, "index": index}
                for index, (word, word_labels) in enumerate(words) if word_labels
            ],
            "alignment_error": "too few CTC frames for transcript",
        }
    logits = np.asarray(timestamp_logits[:num_frames], dtype=np.float32)
    if split == 2:
        logits = np.repeat(logits, 2, axis=0)
    label_spans = ctc_forced_align_spans(logits, labels, tokenizer.blank_id)
    step = subsampling_factor // split
    spectrogram_spans = [(start * step, end * step) for start, end in label_spans]
    span_iterator = iter(spectrogram_spans)
    word_spans = []
    for word, word_labels in words:
        spans = [next(span_iterator) for _ in word_labels]
        if spans:
            word_spans.append((word, spans[0][0], spans[-1][1]))

    scores = np.asarray(boundary_logits[:valid_spectrogram_frames], dtype=np.float32)
    scores = -np.logaddexp(0.0, -scores.astype(np.float64))
    scores = np.concatenate([scores, scores[-1:]], axis=0)
    boundaries = place_word_boundaries(
        scores[:, 0], scores[:, 1],
        [(start, end) for _, start, end in word_spans],
        boundary_window_frames, boundary_penalty, min_duration_frames,
    )
    error = None
    if boundaries is None:
        boundaries = [
            (start, min(end, valid_spectrogram_frames))
            for _, start, end in word_spans
        ]
        error = "infeasible word boundary placement; retained CTC times"
    chunks = [
        {
            "text": word,
            "timestamp": (
                round(start * hop_seconds, 2), round(end * hop_seconds, 2)
            ),
        }
        for (word, _, _), (start, end) in zip(word_spans, boundaries, strict=True)
    ]
    return {
        "text": text.strip(),
        "chunks": chunks,
        "unaligned_words": [],
        "alignment_error": error,
    }
