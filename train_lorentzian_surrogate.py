from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from train_transfer import MIMDataset, SpectralResNet
from run_paper1_benchmarks import FREQS_GHZ, evaluate_full, set_seed


class LorentzianResonanceNet(nn.Module):
    """Physics-structured surrogate: smooth background + explicit Lorentzian dip."""

    def __init__(self, freqs_ghz: np.ndarray = FREQS_GHZ, n_freqs: int = 1001):
        super().__init__()
        self.register_buffer("freqs", torch.from_numpy(freqs_ghz.astype(np.float32)))  # (F,)

        self.backbone = nn.Sequential(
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
            nn.Linear(128 * 16, 256),
            nn.SiLU(),
        )
        # Smooth background spectrum (1001 pts)
        self.bg_head = nn.Sequential(nn.Linear(256, n_freqs), nn.Sigmoid())
        # Resonance parameters: [f0_raw, gamma_raw, strength_raw]
        self.dip_head = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor):
        h = self.backbone(x)
        bg = self.bg_head(h)  # (B, F)
        raw = self.dip_head(h)

        # f0 constrained to [8.0, 18.0] GHz
        f0 = 8.0 + 10.0 * torch.sigmoid(raw[:, 0])  # (B,)
        # linewidth gamma constrained to [0.05, 4.05] GHz
        gamma = 0.05 + 4.0 * torch.sigmoid(raw[:, 1])  # (B,)
        # peak strength S constrained to [0.0, 1.0]
        strength = torch.sigmoid(raw[:, 2])  # (B,)

        f = self.freqs.unsqueeze(0)  # (1, F)
        half_w = 0.5 * gamma.unsqueeze(1)  # (B, 1)
        lorentz = strength.unsqueeze(1) * (half_w ** 2) / ((f - f0.unsqueeze(1)) ** 2 + half_w ** 2)

        spec = torch.clamp(bg + lorentz, 0.0, 1.0)
        return spec, f0, strength, gamma


def lorentzian_loss(pred_spec, pred_f0, pred_s, target_spec, target_f0, target_peak, has_dip):
    # Full spectrum MSE + peak-weighted MSE
    spec_mse = F.mse_loss(pred_spec, target_spec)
    w = 1.0 + 10.0 * target_spec
    peak_w_mse = (w * (pred_spec - target_spec) ** 2).mean()

    # Peak strength supervision on all samples
    s_loss = F.l1_loss(pred_s, target_peak)

    # Direct resonance frequency loss on interior-dip samples
    if has_dip.any():
        f_loss = F.l1_loss(pred_f0[has_dip], target_f0[has_dip])
    else:
        f_loss = torch.tensor(0.0, device=pred_spec.device)

    return spec_mse + 0.5 * peak_w_mse + 0.3 * s_loss + 0.1 * f_loss


def main():
    rel = PROJECT_DIR / "clean_release"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_meta = pd.read_parquet(rel / "metadata_32x32.parquet")
    test_meta = pd.read_parquet(rel / "metadata_32x32.parquet")

    train_idx = np.flatnonzero((train_meta["split"] == "train").to_numpy())
    test_idx = np.flatnonzero((test_meta["split"] == "test").to_numpy())

    npz = np.load(rel / "tensors_32x32.npz")
    tr_pix = torch.from_numpy(npz["pixels"][train_idx]).float().unsqueeze(1)
    tr_spec = torch.from_numpy(npz["spectra"][train_idx]).float()
    tr_f0 = torch.from_numpy(np.array(train_meta.iloc[train_idx]["f_dip_ghz"].to_numpy(dtype=np.float32), copy=True))
    tr_pk = torch.from_numpy(np.array(train_meta.iloc[train_idx]["a_peak"].to_numpy(dtype=np.float32), copy=True))
    tr_dip = torch.from_numpy(np.array(train_meta.iloc[train_idx]["has_interior_dip"].to_numpy(dtype=bool), copy=True))

    te_pix = torch.from_numpy(npz["pixels"][test_idx]).float().unsqueeze(1)
    te_spec = torch.from_numpy(npz["spectra"][test_idx]).float()
    te_f0 = np.array(test_meta.iloc[test_idx]["f_dip_ghz"].to_numpy(dtype=np.float32), copy=True)
    te_pk = np.array(test_meta.iloc[test_idx]["a_peak"].to_numpy(dtype=np.float32), copy=True)
    te_dip = np.array(test_meta.iloc[test_idx]["has_interior_dip"].to_numpy(dtype=bool), copy=True)

    tr_loader = DataLoader(
        torch.utils.data.TensorDataset(tr_pix, tr_spec, tr_f0, tr_pk, tr_dip),
        batch_size=64,
        shuffle=True,
    )

    set_seed(42)
    model = LorentzianResonanceNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(1, 13):
        model.train()
        for bx, bspec, bf0, bpk, bdip in tr_loader:
            bx, bspec, bf0, bpk, bdip = bx.to(device), bspec.to(device), bf0.to(device), bpk.to(device), bdip.to(device)
            opt.zero_grad()
            pspec, pf0, ps, _ = model(bx)
            loss = lorentzian_loss(pspec, pf0, ps, bspec, bf0, bpk, bdip)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pspec, pf0, ps, _ = model(te_pix.to(device))
        pspec_np = pspec.cpu().numpy()
        pf0_np = pf0.cpu().numpy()
        ps_np = ps.cpu().numpy()

    spec_mse = float(np.mean((pspec_np - te_spec.numpy()) ** 2))
    pk_mae_all = float(np.mean(np.abs(pspec_np.max(axis=1) - te_pk)))
    f_err_mhz = float(np.mean(np.abs(pf0_np[te_dip] - te_f0[te_dip])) * 1000.0)
    int_pk_mae = float(np.mean(np.abs(pspec_np[te_dip].max(axis=1) - te_pk[te_dip])))

    print(f"[LorentzianNet 32x32] MSE={spec_mse:.6f} | PeakMAE={pk_mae_all:.4f} | IntPeakMAE={int_pk_mae:.4f} | Direct f_dip MAE={f_err_mhz:.1f} MHz")


if __name__ == "__main__":
    main()