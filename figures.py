from __future__ import annotations

import argparse
import csv
import os

import matplotlib.pyplot as plt
import torch
import yaml

from dataset import ModularAdditionData
from model import ModularAdditionTransformer


def load_config(path: str) -> dict:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def read_csv(path: str) -> list[list[float]]:
    rows = []
    with open(path, "r", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            rows.append([float(val) for val in row])
    return rows


def gini_coefficient(values: torch.Tensor) -> float:
    values = values.flatten().abs()
    if values.numel() == 0:
        return 0.0
    total = values.sum()
    if total == 0:
        return 0.0
    sorted_vals, _ = torch.sort(values)
    n = sorted_vals.numel()
    idx = torch.arange(1, n + 1, device=values.device, dtype=values.dtype)
    return (2.0 * (idx * sorted_vals).sum() / (n * total) - (n + 1) / n).item()


def fourier_component_norms(matrix: torch.Tensor) -> torch.Tensor:
    fft = torch.fft.fft(matrix, dim=0)
    return torch.sqrt((fft.abs() ** 2).sum(dim=1))


def compute_logits_grid(
    model: ModularAdditionTransformer,
    data: ModularAdditionData,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    tokens, _ = data.full_tensors(device)
    with torch.no_grad():
        logits, _ = model(tokens)
    prime = data.prime
    return logits.view(prime, prime, prime)


def ablate_frequency(
    logits_grid: torch.Tensor, k: int, remove: bool = True
) -> torch.Tensor:
    prime = logits_grid.shape[0]
    fft = torch.fft.fft2(logits_grid, dim=(0, 1))
    mask = torch.ones((prime, prime), dtype=torch.bool, device=logits_grid.device)
    if remove:
        mask[k, k] = False
        mask[prime - k, prime - k] = False
    fft = fft * mask[..., None]
    return torch.fft.ifft2(fft, dim=(0, 1)).real


def ablate_frequencies(
    logits_grid: torch.Tensor, keep: bool, key_freqs: list[int]
) -> torch.Tensor:
    prime = logits_grid.shape[0]
    fft = torch.fft.fft2(logits_grid, dim=(0, 1))
    mask = torch.zeros((prime, prime), dtype=torch.bool, device=logits_grid.device)
    mask[0, 0] = True
    for k in key_freqs:
        mask[k, k] = True
        mask[prime - k, prime - k] = True
    if keep:
        fft = fft * mask[..., None]
    else:
        fft = fft * (~mask[..., None])
    return torch.fft.ifft2(fft, dim=(0, 1)).real


def plot_figure2(metrics_rows: list[list[float]], out_path: str) -> None:
    epochs = [r[0] for r in metrics_rows]
    train_loss = [r[1] for r in metrics_rows]
    train_acc = [r[2] for r in metrics_rows]
    test_loss = [r[3] for r in metrics_rows]
    test_acc = [r[4] for r in metrics_rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_acc, label="train")
    axes[0].plot(epochs, test_acc, label="test")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, train_loss, label="train")
    axes[1].plot(epochs, test_loss, label="test")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure3(
    model: ModularAdditionTransformer, prime: int, out_path: str
) -> None:
    emb_weights = model.token_embed.weight[:prime]
    we_norms = fourier_component_norms(emb_weights).cpu()
    w_u = model.unembed.weight
    w_out = model.block.mlp_out.weight
    wl = w_u @ w_out
    wl_norms = fourier_component_norms(wl).cpu()
    max_k = (prime - 1) // 2
    ks = torch.arange(1, max_k + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ks, we_norms[1 : max_k + 1])
    axes[0].set_title("WE Fourier norms")
    axes[0].set_xlabel("Frequency k")
    axes[0].set_ylabel("Norm")

    axes[1].plot(ks, wl_norms[1 : max_k + 1])
    axes[1].set_title("WL Fourier norms")
    axes[1].set_xlabel("Frequency k")
    axes[1].set_ylabel("Norm")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure4(
    model: ModularAdditionTransformer,
    data: ModularAdditionData,
    device: torch.device,
    out_path: str,
) -> None:
    model.eval()
    tokens, _ = data.full_tensors(device)
    with torch.no_grad():
        logits, extras = model(tokens, record=True)
    prime = data.prime
    attn = extras["attn"]
    mlp = extras["mlp"]
    attn_scores = attn[:, 0, -1, 0].view(prime, prime).cpu()
    mlp_neuron = mlp[:, -1, 0].view(prime, prime).cpu()
    logits_grid = logits.view(prime, prime, prime)
    fft = torch.fft.fft2(logits_grid, dim=(0, 1))
    logit_norms = torch.sqrt((fft.abs() ** 2).sum(dim=2)).cpu()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(attn_scores, origin="lower", aspect="auto")
    axes[0].set_title("Head 0 attn (= -> a)")
    axes[0].set_xlabel("b")
    axes[0].set_ylabel("a")

    axes[1].imshow(mlp_neuron, origin="lower", aspect="auto")
    axes[1].set_title("MLP neuron 0")
    axes[1].set_xlabel("b")
    axes[1].set_ylabel("a")

    axes[2].imshow(torch.log10(logit_norms + 1e-8), origin="lower", aspect="auto")
    axes[2].set_title("Logit Fourier norms")
    axes[2].set_xlabel("k_b")
    axes[2].set_ylabel("k_a")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure5(
    model: ModularAdditionTransformer,
    data: ModularAdditionData,
    device: torch.device,
    key_freq: int,
    out_path: str,
) -> None:
    model.eval()
    tokens, _ = data.full_tensors(device)
    with torch.no_grad():
        _, extras = model(tokens, record=True)
    prime = data.prime
    mlp = extras["mlp"][:, -1, :].cpu()

    a_vals = torch.arange(prime).repeat_interleave(prime).float()
    b_vals = torch.arange(prime).repeat(prime).float()
    y = mlp
    var_y = y.var(dim=0, unbiased=False) + 1e-12

    max_k = (prime - 1) // 2
    best_fve = torch.zeros(y.shape[1])
    best_k = torch.zeros(y.shape[1], dtype=torch.long)

    for k in range(1, max_k + 1):
        w = 2 * torch.pi * k / prime
        sin_a = torch.sin(w * a_vals)
        cos_a = torch.cos(w * a_vals)
        sin_b = torch.sin(w * b_vals)
        cos_b = torch.cos(w * b_vals)
        features = torch.stack(
            [
                torch.ones_like(sin_a),
                sin_a,
                cos_a,
                sin_b,
                cos_b,
                sin_a * sin_b,
                sin_a * cos_b,
                cos_a * sin_b,
                cos_a * cos_b,
            ],
            dim=1,
        )
        pinv = torch.linalg.pinv(features)
        coeffs = pinv @ y
        y_hat = features @ coeffs
        var_res = (y - y_hat).var(dim=0, unbiased=False)
        fve = 1.0 - var_res / var_y
        improved = fve > best_fve
        best_fve = torch.where(improved, fve, best_fve)
        best_k = torch.where(improved, torch.tensor(k), best_k)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(best_fve.numpy(), bins=20)
    axes[0].set_title("FVE by degree-2 polynomial")
    axes[0].set_xlabel("Fraction variance explained")
    axes[0].set_ylabel("Neurons")

    w_u = model.unembed.weight.cpu()
    w_out = model.block.mlp_out.weight.cpu()
    wl = w_u @ w_out
    selected = (best_k == key_freq).nonzero(as_tuple=True)[0]
    if selected.numel() > 0:
        wl_sub = wl[:, selected]
        dft = torch.fft.fft(wl_sub, dim=0)
        dft_mag = dft.abs()
        axes[1].imshow(
            torch.log10(dft_mag[: (prime - 1) // 2 + 1] + 1e-8),
            origin="lower",
            aspect="auto",
        )
        axes[1].set_title(f"WL components for k={key_freq}")
        axes[1].set_xlabel("Neuron")
        axes[1].set_ylabel("Frequency")
    else:
        axes[1].text(0.5, 0.5, "No neurons for k", ha="center", va="center")
        axes[1].set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure6(
    model: ModularAdditionTransformer,
    data: ModularAdditionData,
    device: torch.device,
    key_freqs: list[int],
    out_path: str,
) -> None:
    logits_grid = compute_logits_grid(model, data, device)
    tokens, labels = data.full_tensors(device)
    labels = labels.cpu()
    prime = data.prime
    max_k = (prime - 1) // 2
    losses = []
    for k in range(1, max_k + 1):
        ablated = ablate_frequency(logits_grid, k, remove=True)
        logits_flat = ablated.view(-1, prime).cpu()
        loss = torch.nn.functional.cross_entropy(logits_flat, labels).item()
        losses.append(loss)

    restricted = ablate_frequencies(logits_grid, keep=True, key_freqs=key_freqs)
    restricted_loss = torch.nn.functional.cross_entropy(
        restricted.view(-1, prime).cpu(), labels
    ).item()
    original_loss = torch.nn.functional.cross_entropy(
        logits_grid.view(-1, prime).cpu(), labels
    ).item()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, max_k + 1), losses, label="Ablate frequency")
    ax.axhline(original_loss, color="black", linestyle="--", label="Original")
    ax.axhline(restricted_loss, color="red", linestyle="--", label="Restricted")
    ax.set_yscale("log")
    ax.set_title("Loss after ablating frequencies")
    ax.set_xlabel("Frequency k")
    ax.set_ylabel("Loss (log)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure7(
    metrics_rows: list[list[float]],
    measures_rows: list[list[float]],
    out_path: str,
) -> None:
    epochs = [r[0] for r in metrics_rows]
    train_loss = [r[1] for r in metrics_rows]
    test_loss = [r[3] for r in metrics_rows]
    m_epochs = [r[0] for r in measures_rows]
    restricted = [r[1] for r in measures_rows]
    excluded = [r[2] for r in measures_rows]
    gini_we = [r[3] for r in measures_rows]
    gini_wl = [r[4] for r in measures_rows]
    weight_l2 = [r[5] for r in measures_rows]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(epochs, train_loss, label="train")
    axes[0, 0].plot(epochs, test_loss, label="test")
    axes[0, 0].plot(m_epochs, excluded, label="excluded")
    axes[0, 0].set_title("Excluded loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(m_epochs, restricted, label="restricted")
    axes[0, 1].plot(epochs, test_loss, label="test")
    axes[0, 1].set_title("Restricted loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()

    axes[1, 0].plot(m_epochs, gini_we, label="WE")
    axes[1, 0].plot(m_epochs, gini_wl, label="WL")
    axes[1, 0].set_title("Gini coefficient")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Gini")
    axes[1, 0].legend()

    axes[1, 1].plot(m_epochs, weight_l2)
    axes[1, 1].set_title("Sum of squared weights")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("L2 sum")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures.")
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get("seed", 0)
    data_cfg = config["data"]
    model_cfg = config["model"]
    log_cfg = config["logging"]
    analysis_cfg = config["analysis"]
    os.makedirs(log_cfg["figures_dir"], exist_ok=True)

    device = torch.device(
        config.get("device", "cpu") if torch.cuda.is_available() else "cpu"
    )
    data = ModularAdditionData(
        prime=data_cfg["prime"], train_frac=data_cfg["train_frac"], seed=seed
    )

    model = ModularAdditionTransformer(
        prime=data_cfg["prime"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        mlp_hidden=model_cfg["mlp_hidden"],
        seq_len=model_cfg.get("seq_len", 3),
    ).to(device)

    if args.checkpoint is None:
        ckpt_name = f"seed_{seed}_epoch_{config['training']['epochs']}.pt"
        checkpoint = os.path.join(log_cfg["checkpoint_dir"], ckpt_name)
    else:
        checkpoint = args.checkpoint

    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    metrics_path = os.path.join(log_cfg["metrics_dir"], f"seed_{seed}_metrics.csv")
    measures_path = os.path.join(log_cfg["metrics_dir"], f"seed_{seed}_measures.csv")
    metrics_rows = read_csv(metrics_path)
    measures_rows = read_csv(measures_path)

    plot_figure2(metrics_rows, os.path.join(log_cfg["figures_dir"], "figure2.png"))
    plot_figure3(model, data_cfg["prime"], os.path.join(log_cfg["figures_dir"], "figure3.png"))
    plot_figure4(
        model,
        data,
        device,
        os.path.join(log_cfg["figures_dir"], "figure4.png"),
    )
    plot_figure5(
        model,
        data,
        device,
        analysis_cfg["key_frequencies"][0],
        os.path.join(log_cfg["figures_dir"], "figure5.png"),
    )
    plot_figure6(
        model,
        data,
        device,
        analysis_cfg["key_frequencies"],
        os.path.join(log_cfg["figures_dir"], "figure6.png"),
    )
    plot_figure7(
        metrics_rows,
        measures_rows,
        os.path.join(log_cfg["figures_dir"], "figure7.png"),
    )


if __name__ == "__main__":
    main()
