from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pathlib import Path
import sys

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from train_transfer import MIMDataset, SpectralResNet, run_experiment

FREQS_GHZ = np.round(np.linspace(8.0, 18.0, 1001), 3)


def batch_dip_summary(spectra: np.ndarray, freqs: np.ndarray = FREQS_GHZ) -> dict[str, np.ndarray]:
    n = spectra.shape[0]
    idx = np.argmax(spectra, axis=1)
    a_peak = spectra[np.arange(n), idx]
    f_dip = freqs[idx]
    interior = (idx > 0) & (idx < len(freqs) - 1) & (a_peak >= 0.5)
    q_est = np.full(n, np.nan, dtype=np.float32)

    for i in np.flatnonzero(interior):
        pk = a_peak[i]
        half = 0.5 * pk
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
def detailed_eval(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    for x, y, _ in loader:
        preds.append(model(x.to(device)).cpu().numpy())
        targets.append(y.numpy())

    p_arr = np.concatenate(preds, axis=0)
    t_arr = np.concatenate(targets, axis=0)

    p_dip = batch_dip_summary(p_arr)
    t_dip = batch_dip_summary(t_arr)

    mask = t_dip["interior"]
    f_mae_mhz = float(np.mean(np.abs(p_dip["f_dip"][mask] - t_dip["f_dip"][mask])) * 1000.0) if mask.any() else np.nan
    pk_mae_int = float(np.mean(np.abs(p_dip["a_peak"][mask] - t_dip["a_peak"][mask]))) if mask.any() else np.nan

    valid_q = mask & np.isfinite(p_dip["q"]) & np.isfinite(t_dip["q"]) & (p_dip["q"] > 0) & (t_dip["q"] > 0)
    q_log_mae = float(np.mean(np.abs(np.log10(p_dip["q"][valid_q]) - np.log10(t_dip["q"][valid_q])))) if valid_q.any() else np.nan

    return {
        "spec_mse_all": float(np.mean((p_arr - t_arr) ** 2)),
        "peak_mae_all": float(np.mean(np.abs(p_dip["a_peak"] - t_dip["a_peak"]))),
        "interior_peak_mae": pk_mae_int,
        "interior_f_dip_mae_mhz": f_mae_mhz,
        "interior_q_log10_mae": q_log_mae,
    }


if __name__ == "__main__":
    rel = Path(r"D:\MMA\projects\P3\clean_release")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_32 = DataLoader(MIMDataset(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "test"), batch_size=64)

    # Example sweep across few-shot budgets for 16x16 -> 32x32 transfer
    results = {}
    for k in [0, 250, 500, 1000, 2500]:
        run_experiment(rel, train_res="16x16", eval_res="32x32", finetune_k=(k if k > 0 else None), epochs=12)
        results[f"16to32_ft_{k}"] = "logged_via_run_experiment"

    out_json = rel / "benchmark_manifest.json"
    out_json.write_text(json.dumps({"dataset_32x32_test_n": len(test_32.dataset), "runs": results}, indent=2))
    print(f"Saved {out_json}")