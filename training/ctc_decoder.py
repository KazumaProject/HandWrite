"""CTC Greedy & Prefix Beam Search Decoder (mirrors C++ `ctc_decoder.cpp`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vocab import BLANK_ID, Vocab

NEG_INF = -1e30


def _logsumexp2(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@dataclass
class DecodedCandidate:
    text: str
    score: float
    token_ids: tuple[int, ...]


def greedy_decode(log_probs: np.ndarray, vocab: Vocab) -> str:
    """Fast CTC greedy decode on [T, V] log probabilities."""
    ids = np.argmax(log_probs, axis=-1).tolist()
    return vocab.decode_ids(ids, collapse_ctc=True)


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    vocab: Vocab,
    beam_width: int = 12,
    top_chars_per_frame: int = 8,
    top_k: int = 10,
    blank_skip_threshold: float = -0.005,
) -> list[DecodedCandidate]:
    """CTC Prefix Beam Search with blank-skip fast path matching Sumire's `slm_decoder.cpp`."""
    T, V = log_probs.shape
    # Map: prefix tuple[int, ...] -> (p_blank, p_non_blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        frame = log_probs[t]
        p_blank_t = float(frame[BLANK_ID])

        # Fast path when >99.5% probability mass is blank
        if p_blank_t > blank_skip_threshold:
            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
            for pref, (pb, pnb) in beams.items():
                p_tot = _logsumexp2(pb, pnb)
                next_beams[pref] = (p_tot + p_blank_t, NEG_INF)
            beams = next_beams
            continue

        # Select top non-blank characters for this frame
        non_blank = frame[1:]
        k = min(top_chars_per_frame, V - 1)
        if k < V - 1:
            top_idx = np.argpartition(non_blank, -k)[-k:]
        else:
            top_idx = np.arange(V - 1)
        top_chars = [
            (int(i) + 1, float(non_blank[i]))
            for i in top_idx
            if float(non_blank[i]) > -12.0
        ]

        next_beams = {}

        def _add(pref: tuple[int, ...], pb_add: float, pnb_add: float) -> None:
            prev = next_beams.get(pref)
            if prev is None:
                next_beams[pref] = (pb_add, pnb_add)
            else:
                next_beams[pref] = (_logsumexp2(prev[0], pb_add), _logsumexp2(prev[1], pnb_add))

        for pref, (pb, pnb) in beams.items():
            p_tot = _logsumexp2(pb, pnb)
            # 1. Blank transition
            _add(pref, p_tot + p_blank_t, NEG_INF)

            last_c = pref[-1] if pref else BLANK_ID
            # 2. Non-blank transitions
            for cid, lp_c in top_chars:
                if cid == last_c:
                    # CTC repeat collapse
                    if pnb > NEG_INF * 0.5:
                        _add(pref, NEG_INF, pnb + lp_c)
                    # Repeated char separated by blank
                    if pb > NEG_INF * 0.5:
                        _add(pref + (cid,), NEG_INF, pb + lp_c)
                else:
                    _add(pref + (cid,), NEG_INF, p_tot + lp_c)

        # Prune to beam_width
        if len(next_beams) > beam_width:
            ranked = sorted(
                next_beams.items(),
                key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beams = dict(ranked)
        else:
            beams = next_beams

    results: list[DecodedCandidate] = []
    for pref, (pb, pnb) in beams.items():
        if not pref:
            continue
        score = _logsumexp2(pb, pnb)
        text = vocab.decode_ids(list(pref), collapse_ctc=False)
        results.append(DecodedCandidate(text=text, score=score, token_ids=pref))

    results.sort(key=lambda c: c.score, reverse=True)
    return results[:top_k]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein character edit distance for CER computation."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]
