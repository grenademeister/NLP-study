import torch
from torch import nn


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_hidden: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, bias=False
        )
        self.mlp_in = nn.Linear(d_model, mlp_hidden, bias=False)
        self.mlp_out = nn.Linear(mlp_hidden, d_model, bias=False)
        self.last_attn = None
        self.last_mlp = None

    def forward(self, x: torch.Tensor, record: bool = False) -> torch.Tensor:
        attn_out, attn_weights = self.attn(
            x, x, x, need_weights=record, average_attn_weights=False
        )
        x = x + attn_out
        mlp_hidden = torch.relu(self.mlp_in(x))
        x = x + self.mlp_out(mlp_hidden)
        if record:
            self.last_attn = attn_weights
            self.last_mlp = mlp_hidden
        return x


class ModularAdditionTransformer(nn.Module):
    def __init__(
        self,
        prime: int,
        d_model: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 512,
        seq_len: int = 3,
    ):
        super().__init__()
        self.prime = prime
        self.seq_len = seq_len
        self.vocab_size = prime + 1
        self.token_embed = nn.Embedding(self.vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.block = TransformerBlock(d_model, n_heads, mlp_hidden)
        self.unembed = nn.Linear(d_model, prime, bias=False)

    def forward(
        self, tokens: torch.Tensor, record: bool = False
    ) -> tuple[torch.Tensor, dict]:
        positions = torch.arange(self.seq_len, device=tokens.device)
        x = self.token_embed(tokens) + self.pos_embed(positions)
        x = self.block(x, record=record)
        logits = self.unembed(x[:, -1, :])
        extras = {}
        if record:
            extras = {
                "attn": self.block.last_attn,
                "mlp": self.block.last_mlp,
            }
        return logits, extras


if __name__ == "__main__":
    model = ModularAdditionTransformer(prime=113)
    tokens = torch.tensor([[0, 1, 113]], dtype=torch.long)
    logits, extras = model(tokens, record=True)
    print(logits.shape, extras["attn"].shape, extras["mlp"].shape)
