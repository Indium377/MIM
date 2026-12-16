from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class MIMDataset(Dataset):
    def __init__(
        self,
        meta_path: Path,
        npz_path: Path,
        split: str,
        target_size: int = 32,
        max_samples: int | None = None,
    ):
        full_df = pd.read_parquet(meta_path)
        split_mask = (full_df["split"] == split).to_numpy()
        selected_idx = np.flatnonzero(split_mask)
        if max_samples is not None:
            selected_idx = selected_idx[:max_samples]

        df = full_df.iloc[selected_idx].reset_index(drop=True)
        npz = np.load(npz_path)

        pixels = torch.from_numpy(npz["pixels"][selected_idx]).float().unsqueeze(1)
        if pixels.shape[-1] != target_size:
            pixels = F.interpolate(pixels, size=(target_size, target_size), mode="nearest")

        self.pixels = pixels
        self.spectra = torch.from_numpy(npz["spectra"][selected_idx]).float()
        self.a_peak = torch.from_numpy(np.array(df["a_peak"].to_numpy(dtype=np.float32), copy=True))
   
    def __len__(self) -> int:
        return len(self.spectra)

    def __getitem__(self, idx: int):
        return self.pixels[idx], self.spectra[idx], self.a_peak[idx]


class SpectralResNet(nn.Module):
    def __init__(self, out_dim: int = 1001):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 16, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stem(x))


def spectral_peak_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    diff_loss = F.mse_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1])
    weights = 1.0 + 4.0 * target
    peak_mse = (weights * (pred - target) ** 2).mean()
    return mse + 0.5 * diff_loss + 0.5 * peak_mse


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sq_errs, peak_errs = [], []
    for x, y, a_pk in loader:
        x, y, a_pk = x.to(device), y.to(device), a_pk.to(device)
        pred = model(x)
        sq_errs.append((pred - y).pow(2).mean(dim=1).cpu().numpy())
        peak_errs.append((pred.max(dim=1).values - a_pk).abs().cpu().numpy())

    return {
        "spec_mse": float(np.concatenate(sq_errs).mean()),
        "peak_abs_mae": float(np.concatenate(peak_errs).mean()),
    }


def run_experiment(
    release_dir: Path,
    train_res: str = "16x16",
    eval_res: str = "32x32",
    finetune_k: int | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = MIMDataset(release_dir / f"metadata_{train_res}.parquet", release_dir / f"tensors_{train_res}.npz", "train")
    eval_ds = MIMDataset(release_dir / f"metadata_{eval_res}.parquet", release_dir / f"tensors_{eval_res}.npz", "test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    model = SpectralResNet(out_dim=1001).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = spectral_peak_loss(model(x), y)
            loss.backward()
            opt.step()

    zero_shot = evaluate(model, eval_loader, device)
    print(f"[{train_res} -> {eval_res} zero-shot] {zero_shot}")

    if finetune_k is not None:
        ft_ds = MIMDataset(
            release_dir / f"metadata_{eval_res}.parquet",
            release_dir / f"tensors_{eval_res}.npz",
            "train",
            max_samples=finetune_k,
        )
        ft_loader = DataLoader(ft_ds, batch_size=min(batch_size, len(ft_ds)), shuffle=True)
        ft_opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=1e-4)
        for _ in range(max(5, epochs // 2)):
            model.train()
            for x, y, _ in ft_loader:
                x, y = x.to(device), y.to(device)
                ft_opt.zero_grad()
                loss = spectral_peak_loss(model(x), y)
                loss.backward()
                ft_opt.step()
        after_ft = evaluate(model, eval_loader, device)
        print(f"[{train_res} -> {eval_res} after {finetune_k}-shot FT] {after_ft}")