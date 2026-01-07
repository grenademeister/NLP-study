# dataset.py
from typing import Sequence

import torch
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    """
    Simple synthetic dataset for template wiring.

    Replace this with a real Dataset implementation.
    """

    def __init__(
        self,
        size: int,
        input_shape: Sequence[int],
        num_classes: int,
    ):
        self.size = size
        self.input_shape = tuple(input_shape)
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(self.input_shape)
        y = torch.randint(0, self.num_classes, (1,)).item()
        return x, torch.tensor(y, dtype=torch.long)


if __name__ == "__main__":
    ds = SyntheticDataset(size=8, input_shape=(1, 28, 28), num_classes=10)
    x, y = ds[0]
    print(x.shape, y)
