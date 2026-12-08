"""Vocabulary loader and lookup utilities for Sumire HandWrite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

BLANK_ID = 0
BLANK_TOKEN = "<BLANK>"
DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "vocab_ja_v1.json"


@dataclass(frozen=True)
class Vocab:
    """Character vocabulary with CTC blank at index 0."""

    version: str
    tokens: tuple[str, ...]
    categories: dict[str, list[int]]
    char_to_id: dict[str, int]

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def num_classes(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            idx = self.char_to_id.get(ch)
            if idx is None:
                raise KeyError(f"Character {ch!r} (U+{ord(ch):04X}) not in vocabulary")
            ids.append(idx)
        return ids

    def can_encode(self, text: str) -> bool:
        return bool(text) and all(ch in self.char_to_id for ch in text)

    def decode_ids(self, ids: list[int], collapse_ctc: bool = False) -> str:
        out: list[str] = []
        prev = BLANK_ID
        for idx in ids:
            if collapse_ctc:
                if idx != BLANK_ID and idx != prev and 0 < idx < len(self.tokens):
                    out.append(self.tokens[idx])
                prev = idx
            else:
                if 0 < idx < len(self.tokens):
                    out.append(self.tokens[idx])
        return "".join(out)

    def all_chars(self) -> list[str]:
        return list(self.tokens[1:])


def load_vocab(path: str | Path | None = None) -> Vocab:
    vocab_path = Path(path) if path is not None else DEFAULT_VOCAB_PATH
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = tuple(raw["tokens"])
    assert tokens[BLANK_ID] == BLANK_TOKEN, "Index 0 must be <BLANK>"
    char_to_id = {tok: i for i, tok in enumerate(tokens) if i != BLANK_ID}
    return Vocab(
        version=raw["version"],
        tokens=tokens,
        categories=raw.get("categories", {}),
        char_to_id=char_to_id,
    )
