import torch
from torch import nn


class SimpleMLP(nn.Module):
    """
    Minimal classifier for template wiring.

    Replace with your own model.
    """

    def __init__(self, input_shape, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        flat_dim = 1
        for d in input_shape:
            flat_dim *= d
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    model = SimpleMLP(input_shape=(1, 28, 28), num_classes=10, hidden_dim=64)
    x = torch.randn(2, 1, 28, 28)
    y = model(x)
    print(y.shape)
