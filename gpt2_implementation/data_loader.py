"""Character-level data preparation for next-token prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


FALLBACK_TEXT = (
    """
Economics studies how people allocate scarce resources. Prices communicate
information about supply and demand. A market reaches equilibrium when planned
supply equals planned demand. Investors compare expected return with risk.
Diversification may reduce idiosyncratic risk, while systematic risk remains.
A model is a simplified representation of reality. Its assumptions should be
stated clearly, and its predictions should be evaluated using evidence.
"""
    * 12
).strip()


def load_text(path: str | None = None) -> str:
    """Load UTF-8 text, or use a bundled fallback when no file is available."""
    if path and Path(path).is_file():
        return Path(path).read_text(encoding="utf-8")
    if path:
        print(f"Data file not found: {path}. Using fallback text.")
    return FALLBACK_TEXT


def create_vocabulary(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Create the character vocabulary and both lookup tables."""
    characters = sorted(set(text))
    stoi = {character: index for index, character in enumerate(characters)}
    itos = {index: character for character, index in stoi.items()}
    return characters, stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Convert text to character token IDs."""
    try:
        return [stoi[character] for character in text]
    except KeyError as error:
        raise ValueError(f"Character not in vocabulary: {error.args[0]!r}") from error


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    """Convert character token IDs back to text."""
    return "".join(itos[token] for token in tokens)


def train_validation_split(
    data: torch.Tensor, train_fraction: float = 0.9
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    split_index = int(train_fraction * len(data))
    return data[:split_index], data[split_index:]


def get_batch(
    split: str,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random context windows and their one-token-shifted targets."""
    data = train_data if split == "train" else validation_data
    if split not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation'")
    if len(data) <= block_size:
        raise ValueError(f"{split} data must be longer than block_size")
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@dataclass
class CharacterData:
    """Prepared vocabulary and train/validation tensors."""

    characters: list[str]
    stoi: dict[str, int]
    itos: dict[int, str]
    train_data: torch.Tensor
    validation_data: torch.Tensor

    @classmethod
    def from_text(cls, text: str) -> "CharacterData":
        characters, stoi, itos = create_vocabulary(text)
        data = torch.tensor(encode(text, stoi), dtype=torch.long)
        train_data, validation_data = train_validation_split(data)
        return cls(characters, stoi, itos, train_data, validation_data)

    def get_batch(
        self, split: str, block_size: int, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return get_batch(
            split,
            self.train_data,
            self.validation_data,
            block_size,
            batch_size,
            device,
        )
