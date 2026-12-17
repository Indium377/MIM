from pathlib import Path
import json
import sys
import time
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

FREQS_GHZ = np.round(np.linspace(8.0, 18.0, 1001), 3)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dip_aware_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    diff_loss = F.mse_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1])
    weights = 1.0 + 8.0 * target
    peak_weighted_mse = (weights * (pred - target) ** 2).mean()
    peak_val_loss = F.l1_loss(pred.max(dim=1).values, target.max(dim=1).values)
    return mse + 0.5 * diff_loss + 0.5 * peak_weighted_mse + 0.25 * peak_val_loss


def extract_batch_dips(spectra: np.ndarray, freqs: np.ndarray = FREQS_GHZ) -> dict[str, np.ndarray]:
    n = spectra.shape[0]
    idx = np.argmax(spectra, axis=1)
    a_peak = spectra[np.arange(n), idx]
    f_dip = freqs[idx]
    interior = (idx > 0) & (idx < len(freqs) - 1) & (a_peak >= 0.5)
    q_est = np.full(n, np.nan, dtype=np.float32)

    for i in np.flatnonzero(interior):
        half = 0.5 * a_peak[i]
        k = idx[i]
        l_idx = k
        while l_idx > 0 and spectra[i, l_idx] >= half:
            l_idx -= 1
        r_idx = k
        while r_idx < len(freqs) - 1 and spectra[i, r_idx] >= half:
            r_idx += 1
        bw = freqs[r_idx] - freqs[l_idx]
        if bw > 0:
            q_est[i] = freqs[k] / bw

    return {"f_dip": f_dip, "a_peak": a_peak, "interior": interior, "q": q_est}


@torch.no_grad()
def evaluate_full(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    for x, y, _ in loader:
        preds.append(model(x.to(device)).cpu().numpy())
        targets.append(y.numpy())

    p_arr = np.concatenate(preds, axis=0)
    t_arr = np.concatenate(targets, axis=0)
    p_dip = extract_batch_dips(p_arr)
    t_dip = extract_batch_dips(t_arr)

    mask = t_dip["interior"]
    f_mae_mhz = float(np.mean(np.abs(p_dip["f_dip"][mask] - t_dip["f_dip"][mask])) * 1000.0) if mask.any() else np.nan
    int_pk_mae = float(np.mean(np.abs(p_dip["a_peak"][mask] - t_dip["a_peak"][mask]))) if mask.any() else np.nan

    valid_q = mask & np.isfinite(p_dip["q"]) & np.isfinite(t_dip["q"]) & (p_dip["q"] > 0) & (t_dip["q"] > 0)
    q_log_mae = float(np.mean(np.abs(np.log10(p_dip["q"][valid_q]) - np.log10(t_dip["q"][valid_q])))) if valid_q.any() else np.nan

    return {
        "spec_mse": float(np.mean((p_arr - t_arr) ** 2)),
        "peak_mae_all": float(np.mean(np.abs(p_dip["a_peak"] - t_dip["a_peak"]))),
        "interior_peak_mae": int_pk_mae,
        "interior_f_dip_mae_mhz": f_mae_mhz,
        "interior_q_log10_mae": q_log_mae,
    }


def train_epochs(model: nn.Module, loader: DataLoader, device: torch.device, epochs: int, lr: float) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = dip_aware_loss(model(x), y)
            loss.backward()
            opt.step()


def main():
    release_dir = PROJECT_DIR / "clean_release"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on device:", device)

    test_16 = DataLoader(MIMDataset(release_dir / "metadata_16x16.parquet", release_dir / "tensors_16x16.npz", "test"), batch_size=64)
    test_32 = DataLoader(MIMDataset(release_dir / "metadata_32x32.parquet", release_dir / "tensors_32x32.npz", "test"), batch_size=64)
    train_16 = DataLoader(MIMDataset(release_dir / "metadata_16x16.parquet", release_dir / "tensors_16x16.npz", "train"), batch_size=64, shuffle=True)

    seeds = [42, 43, 44]
    budgets = [250, 500, 1000, 2500]
    records = []

    for seed in seeds:
        t0 = time.time()
        # 1. Pretrain on 16x16
        set_seed(seed)
        base_16 = SpectralResNet(out_dim=1001).to(device)
        train_epochs(base_16, train_16, device, epochs=12, lr=1e-3)

        m_16_in = evaluate_full(base_16, test_16, device)
        records.append({"experiment": "16x16_in_domain", "k": len(train_16.dataset), "seed": seed, **m_16_in})

        m_zs = evaluate_full(base_16, test_32, device)
        records.append({"experiment": "16to32_zero_shot", "k": 0, "seed": seed, **m_zs})

        # 2. Full 32x32 upper bound
        set_seed(seed)
        full_32_ds = MIMDataset(release_dir / "metadata_32x32.parquet", release_dir / "tensors_32x32.npz", "train")
        full_32_loader = DataLoader(full_32_ds, batch_size=64, shuffle=True)
        model_32_full = SpectralResNet(out_dim=1001).to(device)
        train_epochs(model_32_full, full_32_loader, device, epochs=12, lr=1e-3)
        m_32_full = evaluate_full(model_32_full, test_32, device)
        records.append({"experiment": "32x32_scratch_full", "k": len(full_32_ds), "seed": seed, **m_32_full})

        # 3. Few-shot comparison: Scratch vs. Transfer at each k
        for k in budgets:
            ft_ds = MIMDataset(release_dir / "metadata_32x32.parquet", release_dir / "tensors_32x32.npz", "train", max_samples=k)
            ft_loader = DataLoader(ft_ds, batch_size=min(64, k), shuffle=True)

            # Scratch on k samples
            set_seed(seed)
            m_scratch = SpectralResNet(out_dim=1001).to(device)
            train_epochs(m_scratch, ft_loader, device, epochs=15, lr=1e-3)
            res_sc = evaluate_full(m_scratch, test_32, device)
            records.append({"experiment": "32x32_scratch", "k": k, "seed": seed, **res_sc})

            # Fine-tune from 16x16 checkpoint
            set_seed(seed)
            m_ft = SpectralResNet(out_dim=1001).to(device)
            m_ft.load_state_dict(base_16.state_dict())
            train_epochs(m_ft, ft_loader, device, epochs=10, lr=3e-4)
            res_ft = evaluate_full(m_ft, test_32, device)
            records.append({"experiment": "16to32_transfer", "k": k, "seed": seed, **res_ft})

        print(f"Finished seed {seed} in {time.time() - t0:.1f}s")

    df_res = pd.DataFrame(records)
    df_res.to_csv(release_dir / "paper1_raw_runs.csv", index=False)

    summary = (
        df_res.groupby(["experiment", "k"], as_index=False)
        .agg(
            spec_mse_mean=("spec_mse", "mean"),
            spec_mse_std=("spec_mse", "std"),
            peak_mae_mean=("peak_mae_all", "mean"),
            int_peak_mae_mean=("interior_peak_mae", "mean"),
            f_dip_mhz_mean=("interior_f_dip_mae_mhz", "mean"),
            q_log_mae_mean=("interior_q_log10_mae", "mean"),
        )
    )
    summary.to_csv(release_dir / "paper1_summary_table.csv", index=False)
    (release_dir / "benchmark_manifest.json").write_text(
        json.dumps({"device": str(device), "seeds": seeds, "summary": summary.to_dict(orient="records")}, indent=2)
    )
    print("\n=== Paper 1 Benchmark Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()