from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from run_paper1_benchmarks import FREQS_GHZ, dip_aware_loss, extract_batch_dips, set_seed

PARAM_COLS = ["P_mm", "h_mm", "eps_r", "tan_d"]
# Physical normalization bounds across 32x32 Sobol sweep
PARAM_MIN = np.array([7.0, 0.8, 2.2, 0.002], dtype=np.float32)
PARAM_MAX = np.array([12.0, 3.2, 4.5, 0.025], dtype=np.float32)


def extract_norm_params(df: pd.DataFrame) -> np.ndarray:
    """Return normalized [P_mm, h_mm, eps_r, tan_d] in [0, 1]; missing cols map to 0.5."""
    n = len(df)
    out = np.full((n, len(PARAM_COLS)), 0.5, dtype=np.float32)
    for j, col in enumerate(PARAM_COLS):
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.float32)
            valid = np.isfinite(vals)
            norm = (vals - PARAM_MIN[j]) / max(PARAM_MAX[j] - PARAM_MIN[j], 1e-6)
            out[valid, j] = np.clip(norm[valid], 0.0, 1.0)
    return out


def augment_d4_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply random D4 (rot90 + horizontal flip) per sample while keeping spectra invariant."""
    out = x.clone()
    for i in range(out.shape[0]):
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            out[i] = torch.rot90(out[i], k=k, dims=(-2, -1))
        if bool(torch.randint(0, 2, (1,)).item()):
            out[i] = torch.flip(out[i], dims=(-1,))
    return out


def load_split_tensors(
    meta_path: Path,
    npz_path: Path,
    split: str,
    target_size: int = 32,
    max_samples: int | None = None,
):
    df = pd.read_parquet(meta_path)
    idx = np.flatnonzero((df["split"] == split).to_numpy())
    if max_samples is not None:
        idx = idx[:max_samples]

    sub_df = df.iloc[idx].reset_index(drop=True)
    npz = np.load(npz_path)

    pix = torch.from_numpy(np.array(npz["pixels"][idx], copy=True)).float().unsqueeze(1)
    if pix.shape[-1] != target_size:
        pix = F.interpolate(pix, size=(target_size, target_size), mode="nearest")

    params = torch.from_numpy(np.array(extract_norm_params(sub_df), copy=True)).float()
    spec = torch.from_numpy(np.array(npz["spectra"][idx], copy=True)).float()
    f0 = torch.from_numpy(np.array(sub_df["f_dip_ghz"].to_numpy(dtype=np.float32), copy=True))
    pk = torch.from_numpy(np.array(sub_df["a_peak"].to_numpy(dtype=np.float32), copy=True))
    has_dip = torch.from_numpy(np.array(sub_df["has_interior_dip"].to_numpy(dtype=bool), copy=True))
    return pix, params, spec, f0, pk, has_dip


class ParamConditionedResNet(nn.Module):
    def __init__(self, param_dim: int = 4, out_dim: int = 1001):
        super().__init__()
        self.cnn = nn.Sequential(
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
        self.param_mlp = nn.Sequential(
            nn.Linear(param_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 16 + 64, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        h_img = self.cnn(x)
        h_p = self.param_mlp(p)
        return self.head(torch.cat([h_img, h_p], dim=-1))


class ParamLorentzianNet(nn.Module):
    def __init__(self, param_dim: int = 4, freqs_ghz: np.ndarray = FREQS_GHZ, n_freqs: int = 1001):
        super().__init__()
        self.register_buffer("freqs", torch.from_numpy(freqs_ghz.astype(np.float32)))
        self.cnn = nn.Sequential(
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
        self.param_mlp = nn.Sequential(
            nn.Linear(param_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.shared = nn.Sequential(
            nn.Linear(128 * 16 + 64, 256),
            nn.SiLU(),
        )
        self.bg_head = nn.Sequential(nn.Linear(256, n_freqs), nn.Sigmoid())
        self.dip_head = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor, p: torch.Tensor):
        h = self.shared(torch.cat([self.cnn(x), self.param_mlp(p)], dim=-1))
        bg = self.bg_head(h)
        raw = self.dip_head(h)
        f0 = 8.0 + 10.0 * torch.sigmoid(raw[:, 0])
        gamma = 0.05 + 4.0 * torch.sigmoid(raw[:, 1])
        strength = torch.sigmoid(raw[:, 2])
        f = self.freqs.unsqueeze(0)
        half_w = 0.5 * gamma.unsqueeze(1)
        lorentz = strength.unsqueeze(1) * (half_w ** 2) / ((f - f0.unsqueeze(1)) ** 2 + half_w ** 2)
        spec = torch.clamp(bg + lorentz, 0.0, 1.0)
        return spec, f0, strength


@torch.no_grad()
def eval_resnet(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    for bx, bp, bspec, *_ in loader:
        preds.append(model(bx.to(device), bp.to(device)).cpu().numpy())
        targets.append(bspec.numpy())
    p_arr = np.concatenate(preds, axis=0)
    t_arr = np.concatenate(targets, axis=0)
    p_dip = extract_batch_dips(p_arr)
    t_dip = extract_batch_dips(t_arr)
    mask = t_dip["interior"]
    return {
        "spec_mse": float(np.mean((p_arr - t_arr) ** 2)),
        "peak_mae_all": float(np.mean(np.abs(p_dip["a_peak"] - t_dip["a_peak"]))),
        "interior_peak_mae": float(np.mean(np.abs(p_dip["a_peak"][mask] - t_dip["a_peak"][mask]))),
        "interior_f_dip_mae_mhz": float(np.mean(np.abs(p_dip["f_dip"][mask] - t_dip["f_dip"][mask])) * 1000.0),
    }


def fit_resnet(model: nn.Module, loader: DataLoader, device: torch.device, epochs: int, lr: float) -> float:
    t0 = time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for bx, bp, bspec, *_ in loader:
            bx = augment_d4_batch(bx.to(device))
            bp, bspec = bp.to(device), bspec.to(device)
            opt.zero_grad()
            loss = dip_aware_loss(model(bx, bp), bspec)
            loss.backward()
            opt.step()
    return float(time.time() - t0)


def main():
    rel = PROJECT_DIR / "clean_release"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr16 = DataLoader(TensorDataset(*load_split_tensors(rel / "metadata_16x16.parquet", rel / "tensors_16x16.npz", "train")), batch_size=64, shuffle=True)
    tr32_500 = DataLoader(TensorDataset(*load_split_tensors(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "train", max_samples=500)), batch_size=64, shuffle=True)
    tr32_full = DataLoader(TensorDataset(*load_split_tensors(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "train")), batch_size=64, shuffle=True)
    te32 = DataLoader(TensorDataset(*load_split_tensors(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "test")), batch_size=64)

    rows = []

    # 1. 16x16 -> 32x32 transfer (k=500) with D4 + parameter conditioning
    set_seed(42)
    m_tr = ParamConditionedResNet().to(device)
    t_pre = fit_resnet(m_tr, tr16, device, epochs=12, lr=1e-3)
    t_ft = fit_resnet(m_tr, tr32_500, device, epochs=10, lr=3e-4)
    res_tr = eval_resnet(m_tr, te32, device)
    rows.append({"model": "ParamResNet_16to32_FT500", "params": sum(p.numel() for p in m_tr.parameters()), "sec": round(t_pre + t_ft, 1), **res_tr})

    # 2. 32x32 scratch (k=500) with D4 + parameter conditioning
    set_seed(42)
    m_sc = ParamConditionedResNet().to(device)
    t_sc = fit_resnet(m_sc, tr32_500, device, epochs=15, lr=1e-3)
    res_sc = eval_resnet(m_sc, te32, device)
    rows.append({"model": "ParamResNet_32_Scratch500", "params": sum(p.numel() for p in m_sc.parameters()), "sec": round(t_sc, 1), **res_sc})

    # 3. Parameter-conditioned Lorentzian model on full 32x32
    set_seed(42)
    t_lor0 = time.time()
    m_lor = ParamLorentzianNet().to(device)
    opt_lor = torch.optim.AdamW(m_lor.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(12):
        m_lor.train()
        for bx, bp, bspec, bf0, bpk, bdip in tr32_full:
            bx = augment_d4_batch(bx.to(device))
            bp, bspec, bf0, bpk, bdip = bp.to(device), bspec.to(device), bf0.to(device), bpk.to(device), bdip.to(device)
            opt_lor.zero_grad()
            pspec, pf0, ps = m_lor(bx, bp)
            w = 1.0 + 10.0 * bspec
            loss = (
                F.mse_loss(pspec, bspec)
                + 0.5 * (w * (pspec - bspec) ** 2).mean()
                + 0.3 * F.l1_loss(ps, bpk)
                + (0.1 * F.l1_loss(pf0[bdip], bf0[bdip]) if bdip.any() else 0.0)
            )
            loss.backward()
            opt_lor.step()
    t_lor = round(time.time() - t_lor0, 1)

    m_lor.eval()
    all_pspec, all_pf0, all_tspec, all_tf0, all_tpk, all_tdip = [], [], [], [], [], []
    with torch.no_grad():
        for bx, bp, bspec, bf0, bpk, bdip in te32:
            pspec, pf0, _ = m_lor(bx.to(device), bp.to(device))
            all_pspec.append(pspec.cpu().numpy())
            all_pf0.append(pf0.cpu().numpy())
            all_tspec.append(bspec.numpy())
            all_tf0.append(bf0.numpy())
            all_tpk.append(bpk.numpy())
            all_tdip.append(bdip.numpy())

    ps_np = np.concatenate(all_pspec)
    pf_np = np.concatenate(all_pf0)
    ts_np = np.concatenate(all_tspec)
    tf_np = np.concatenate(all_tf0)
    tp_np = np.concatenate(all_tpk)
    td_np = np.concatenate(all_tdip)

    f_arg = FREQS_GHZ[ps_np.argmax(axis=1)]
    argmax_f_dip_mae_mhz = float(np.mean(np.abs(f_arg[td_np] - tf_np[td_np])) * 1000.0)
    print("argmax f_dip MAE:", argmax_f_dip_mae_mhz, "MHz")

    rows.append({
        "model": "ParamLorentzian_32_Full",
        "params": sum(p.numel() for p in m_lor.parameters()),
        "sec": t_lor,
        "spec_mse": float(np.mean((ps_np - ts_np) ** 2)),
        "peak_mae_all": float(np.mean(np.abs(ps_np.max(axis=1) - tp_np))),
        "interior_peak_mae": float(np.mean(np.abs(ps_np[td_np].max(axis=1) - tp_np[td_np]))),
        "interior_f_dip_mae_mhz": float(np.mean(np.abs(pf_np[td_np] - tf_np[td_np])) * 1000.0),
        "argmax_f_dip_mae_mhz": argmax_f_dip_mae_mhz,
    })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(rel / "concrete_results.csv", index=False)
    (rel / "concrete_results.json").write_text(json.dumps(rows, indent=2))
    print("\n=== Concrete Final Experiment Summary ===")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()