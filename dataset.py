# dataset.py
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModularAdditionData:
    prime: int
    train_frac: float
    seed: int

    def __post_init__(self) -> None:
        if not 0.0 < self.train_frac < 1.0:
            raise ValueError("train_frac must be in (0, 1)")
        self.eq_token = self.prime
        self._build_pairs()

    def _build_pairs(self) -> None:
        a_vals = torch.arange(self.prime, dtype=torch.long)
        b_vals = torch.arange(self.prime, dtype=torch.long)
        a_grid, b_grid = torch.meshgrid(a_vals, b_vals, indexing="ij")
        pairs = torch.stack([a_grid.reshape(-1), b_grid.reshape(-1)], dim=1)
        self.all_pairs = pairs

        total = pairs.shape[0]
        train_size = int(total * self.train_frac)
        gen = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(total, generator=gen)
        self.train_indices = perm[:train_size]
        self.test_indices = perm[train_size:]

    def _tokens_from_pairs(self, pairs: torch.Tensor) -> torch.Tensor:
        eq = torch.full((pairs.shape[0], 1), self.eq_token, dtype=torch.long)
        return torch.cat([pairs, eq], dim=1)

    def _labels_from_pairs(self, pairs: torch.Tensor) -> torch.Tensor:
        return (pairs[:, 0] + pairs[:, 1]) % self.prime

    def train_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = self.all_pairs[self.train_indices]
        return (
            self._tokens_from_pairs(pairs).to(device),
            self._labels_from_pairs(pairs).to(device),
        )

    def test_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = self.all_pairs[self.test_indices]
        return (
            self._tokens_from_pairs(pairs).to(device),
            self._labels_from_pairs(pairs).to(device),
        )

    def full_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._tokens_from_pairs(self.all_pairs).to(device),
            self._labels_from_pairs(self.all_pairs).to(device),
        )

    def train_pairs(self) -> torch.Tensor:
        return self.all_pairs[self.train_indices]

    def test_pairs(self) -> torch.Tensor:
        return self.all_pairs[self.test_indices]


if __name__ == "__main__":
    data = ModularAdditionData(prime=113, train_frac=0.3, seed=0)
    tokens, labels = data.train_tensors(torch.device("cpu"))
    print(tokens.shape, labels.shape)
