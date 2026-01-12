from __future__ import annotations

import argparse
import csv
import logging
import os
import random
from datetime import datetime

import torch
import torch.nn.functional as F
import yaml

from dataset import ModularAdditionData
from model import ModularAdditionTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: str, level: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    fname = datetime.now().strftime("run_%Y%m%d_%H%M%S.log")
    path = os.path.join(log_dir, fname)
    logger = logging.getLogger(f"grokking-{fname}")
    logger.setLevel(getattr(logging, level.upper()))
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(ch)
    return logger


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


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
    logits = torch.fft.ifft2(fft, dim=(0, 1)).real
    return logits


def compute_progress_measures(
    model: ModularAdditionTransformer,
    data: ModularAdditionData,
    device: torch.device,
    key_freqs: list[int],
    train_pairs: torch.Tensor,
) -> dict:
    logits_grid = compute_logits_grid(model, data, device)
    train_a = train_pairs[:, 0].to(device)
    train_b = train_pairs[:, 1].to(device)
    train_labels = (train_a + train_b) % data.prime

    restricted_logits = ablate_frequencies(logits_grid, keep=True, key_freqs=key_freqs)
    excluded_logits = ablate_frequencies(logits_grid, keep=False, key_freqs=key_freqs)

    restricted_train = restricted_logits[train_a, train_b]
    excluded_train = excluded_logits[train_a, train_b]

    restricted_loss = F.cross_entropy(restricted_train, train_labels).item()
    excluded_loss = F.cross_entropy(excluded_train, train_labels).item()

    emb_weights = model.token_embed.weight[: data.prime]
    we_norms = fourier_component_norms(emb_weights)

    w_u = model.unembed.weight
    w_out = model.block.mlp_out.weight
    wl = w_u @ w_out
    wl_norms = fourier_component_norms(wl)

    gini_we = gini_coefficient(we_norms[1:])
    gini_wl = gini_coefficient(wl_norms[1:])

    weight_l2 = 0.0
    for param in model.parameters():
        weight_l2 += (param.detach() ** 2).sum().item()

    return {
        "restricted_loss": restricted_loss,
        "excluded_loss": excluded_loss,
        "gini_we": gini_we,
        "gini_wl": gini_wl,
        "weight_l2": weight_l2,
    }


def ensure_dirs(cfg: dict) -> None:
    for key in ("log_dir", "checkpoint_dir", "metrics_dir", "figures_dir"):
        os.makedirs(cfg[key], exist_ok=True)


def train_once(config: dict, seed: int) -> None:
    set_seed(seed)
    device = torch.device(
        config.get("device", "cpu") if torch.cuda.is_available() else "cpu"
    )
    log_cfg = config["logging"]
    ensure_dirs(log_cfg)
    logger = setup_logging(log_cfg["log_dir"], log_cfg["level"])
    logger.info("Starting training with seed=%d", seed)

    data_cfg = config["data"]
    data = ModularAdditionData(
        prime=data_cfg["prime"], train_frac=data_cfg["train_frac"], seed=seed
    )
    train_tokens, train_labels = data.train_tensors(device)
    test_tokens, test_labels = data.test_tensors(device)
    train_pairs = data.train_pairs()

    model_cfg = config["model"]
    model = ModularAdditionTransformer(
        prime=data_cfg["prime"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        mlp_hidden=model_cfg["mlp_hidden"],
        seq_len=model_cfg.get("seq_len", 3),
    ).to(device)

    opt_cfg = config["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opt_cfg["lr"], weight_decay=opt_cfg["weight_decay"]
    )

    epochs = config["training"]["epochs"]
    log_interval = config["training"]["log_interval"]
    measure_interval = config["training"]["measure_interval"]
    save_interval = config["training"]["save_interval"]
    key_freqs = config["analysis"]["key_frequencies"]

    metrics_path = os.path.join(
        log_cfg["metrics_dir"], f"seed_{seed}_metrics.csv"
    )
    measures_path = os.path.join(
        log_cfg["metrics_dir"], f"seed_{seed}_measures.csv"
    )

    with open(metrics_path, "w", newline="") as metrics_file, open(
        measures_path, "w", newline=""
    ) as measures_file:
        metrics_writer = csv.writer(metrics_file)
        measures_writer = csv.writer(measures_file)
        metrics_writer.writerow(
            ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"]
        )
        measures_writer.writerow(
            [
                "epoch",
                "restricted_loss",
                "excluded_loss",
                "gini_we",
                "gini_wl",
                "weight_l2",
            ]
        )

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            train_logits, _ = model(train_tokens)
            train_loss = F.cross_entropy(train_logits, train_labels)
            train_loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                test_logits, _ = model(test_tokens)
                test_loss = F.cross_entropy(test_logits, test_labels)
            train_acc = accuracy(train_logits, train_labels)
            test_acc = accuracy(test_logits, test_labels)

            metrics_writer.writerow(
                [
                    epoch,
                    f"{train_loss.item():.8f}",
                    f"{train_acc:.6f}",
                    f"{test_loss.item():.8f}",
                    f"{test_acc:.6f}",
                ]
            )

            if epoch % measure_interval == 0 or epoch == 1:
                measures = compute_progress_measures(
                    model, data, device, key_freqs, train_pairs
                )
                measures_writer.writerow(
                    [
                        epoch,
                        f"{measures['restricted_loss']:.8f}",
                        f"{measures['excluded_loss']:.8f}",
                        f"{measures['gini_we']:.6f}",
                        f"{measures['gini_wl']:.6f}",
                        f"{measures['weight_l2']:.6f}",
                    ]
                )

            if epoch % log_interval == 0 or epoch == 1:
                logger.info(
                    "Epoch %d | train loss %.6f acc %.4f | test loss %.6f acc %.4f",
                    epoch,
                    train_loss.item(),
                    train_acc,
                    test_loss.item(),
                    test_acc,
                )

            if epoch % save_interval == 0 or epoch == epochs:
                ckpt_path = os.path.join(
                    log_cfg["checkpoint_dir"], f"seed_{seed}_epoch_{epoch}.pt"
                )
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "config": config,
                        "seed": seed,
                    },
                    ckpt_path,
                )

    logger.info("Training complete.")


def load_config(path: str) -> dict:
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train modular addition transformer.")
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = config.get("seeds", [config.get("seed", 0)])
    if args.seed is not None:
        seeds = [args.seed]
    for seed in seeds:
        train_once(config, seed)


if __name__ == "__main__":
    main()

    def run(self):
        # Attach callbacks
        if self.config["training"].get("resume", False):
            self.callbacks.append(
                CheckpointResume(True, self.config["logging"]["checkpoint_dir"])
            )
        self.callbacks.append(
            EarlyStopping(self.config["training"].get("early_stopping_patience", 5))
        )
        self.callbacks.append(
            ModelCheckpoint(
                self.config["logging"]["checkpoint_dir"],
                save_every_n_epochs=self.config["logging"]["checkpoint_save_interval"],
            )
        )

        # Start training
        for cb in self.callbacks:
            cb.on_train_begin(self)

        epochs = self.config["training"]["epochs"]
        for epoch in range(self.start_epoch, epochs + 1):
            for cb in self.callbacks:
                cb.on_epoch_begin(self, epoch)
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate(epoch)
            logs = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
            self.logger.info(
                f"Epoch {epoch} Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
            )
            for cb in self.callbacks:
                cb.on_epoch_end(self, epoch, logs)
            if self.stop_training:
                break
            if self.scheduler:
                self.scheduler.step()

        for cb in self.callbacks:
            cb.on_train_end(self)
        self.logger.info("Training complete.")


# === Entry point ===
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", default="config.yaml", help="Path to YAML config")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    Trainer(config).run()
