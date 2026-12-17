from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from train_transfer import MIMDataset, SpectralResNet
from run_paper1_benchmarks import evaluate_full, set_seed


class SimpleMLP(nn.Module):
    """Basic flat baseline: treats the 32x32 grid as a 1024-number vector."""
    def __init__(self, in_dim: int = 1024, out_dim: int = 1001):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def weighted_loss(pred: torch.Tensor, target: torch.Tensor, peak_weight: float = 8.0) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    diff_loss = F.mse_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1])
    w = 1.0 + peak_weight * target
    peak_mse = (w * (pred - target) ** 2).mean()
    peak_val = F.l1_loss(pred.max(dim=1).values, target.max(dim=1).values)
    return mse + 0.5 * diff_loss + 0.5 * peak_mse + 0.25 * peak_val


def train_and_eval(name: str, model: nn.Module, train_loader, test_loader, device, epochs: int, peak_weight: float):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = weighted_loss(model(x), y, peak_weight=peak_weight)
            loss.backward()
            opt.step()
    metrics = evaluate_full(model, test_loader, device)
    print(f"[{name:24s}] MSE={metrics['spec_mse']:.6f} | PeakMAE={metrics['peak_mae_all']:.4f} | IntPeakMAE={metrics['interior_peak_mae']:.4f} | f_dip={metrics['interior_f_dip_mae_mhz']:.1f} MHz")


if __name__ == "__main__":
    rel = PROJECT_DIR / "clean_release"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_32 = DataLoader(MIMDataset(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "train"), batch_size=64, shuffle=True)
    test_32 = DataLoader(MIMDataset(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "test"), batch_size=64)

    set_seed(42)
    train_and_eval("MLP (w=8)", SimpleMLP().to(device), train_32, test_32, device, epochs=12, peak_weight=8.0)

    set_seed(42)
    train_and_eval("ResNet (w=8, baseline)", SpectralResNet().to(device), train_32, test_32, device, epochs=12, peak_weight=8.0)

    set_seed(42)
    train_and_eval("ResNet (w=25, peak-focus)", SpectralResNet().to(device), train_32, test_32, device, epochs=12, peak_weight=25.0)