from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from run_paper1_benchmarks import FREQS_GHZ, dip_aware_loss, set_seed
from param_conditioned_transfer import (
    ParamConditionedResNet,
    ParamLorentzianNet,
    augment_d4_batch,
    eval_resnet,
    load_split_tensors,
)


def eval_lorentzian(model: ParamLorentzianNet, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_pspec, all_pf0, all_tspec, all_tf0, all_tpk, all_tdip = [], [], [], [], [], []
    with torch.no_grad():
        for bx, bp, bspec, bf0, bpk, bdip in loader:
            pspec, pf0, _ = model(bx.to(device), bp.to(device))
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
    print(f"Lorentzian argmax f_dip MAE: {argmax_f_dip_mae_mhz:.1f} MHz")

    return {
        "spec_mse": float(np.mean((ps_np - ts_np) ** 2)),
        "peak_mae_all": float(np.mean(np.abs(ps_np.max(axis=1) - tp_np))),
        "interior_peak_mae": float(np.mean(np.abs(ps_np[td_np].max(axis=1) - tp_np[td_np]))),
        "interior_f_dip_mae_mhz": float(np.mean(np.abs(pf_np[td_np] - tf_np[td_np])) * 1000.0),
        "argmax_f_dip_mae_mhz": argmax_f_dip_mae_mhz,
    }


def main():
    rel = PROJECT_DIR / "clean_release"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44]

    tr32_ds = TensorDataset(
        *load_split_tensors(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "train")
    )
    train_n = len(tr32_ds)
    tr32_full = DataLoader(tr32_ds, batch_size=64, shuffle=True)

    te32 = DataLoader(
        TensorDataset(*load_split_tensors(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "test")),
        batch_size=64,
    )

    runs = []
    for seed in seeds:
        # 1. Fair full-data ParamConditionedResNet (13,104 samples, D4 + params)
        set_seed(seed)
        t0 = time.time()
        m_res = ParamConditionedResNet().to(device)
        opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(12):
            m_res.train()
            for bx, bp, bspec, *_ in tr32_full:
                bx = augment_d4_batch(bx.to(device))
                bp, bspec = bp.to(device), bspec.to(device)
                opt_res.zero_grad()
                loss = dip_aware_loss(m_res(bx, bp), bspec)
                loss.backward()
                opt_res.step()
        t_res = round(time.time() - t0, 1)
        res_metrics = eval_resnet(m_res, te32, device)
        runs.append({
            "model": "ParamResNet_32_Full",
            "seed": seed,
            "train_n": train_n,
            "params": sum(p.numel() for p in m_res.parameters()),
            "sec": t_res,
            **res_metrics,
        })

        # 2. Fair full-data ParamLorentzianNet (13,104 samples, D4 + params)
        set_seed(seed)
        t1 = time.time()
        m_lor = ParamLorentzianNet().to(device)
        opt_lor = torch.optim.AdamW(m_lor.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(12):
            m_lor.train()
            for bx, bp, bspec, bf0, bpk, bdip in tr32_full:
                bx = augment_d4_batch(bx.to(device))
                bp, bspec, bf0, bpk, bdip = (
                    bp.to(device),
                    bspec.to(device),
                    bf0.to(device),
                    bpk.to(device),
                    bdip.to(device),
                )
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
        t_lor = round(time.time() - t1, 1)
        lor_metrics = eval_lorentzian(m_lor, te32, device)
        runs.append({
            "model": "ParamLorentzian_32_Full",
            "seed": seed,
            "train_n": train_n,
            "params": sum(p.numel() for p in m_lor.parameters()),
            "sec": t_lor,
            **lor_metrics,
        })

        print(f"Seed {seed} done (ResNet: {t_res}s, Lorentzian: {t_lor}s)")

    df_runs = pd.DataFrame(runs)
    df_runs.to_csv(rel / "fair_3seed_runs.csv", index=False)

    summary = (
        df_runs.groupby(["model", "train_n", "params"], as_index=False)
        .agg(
            sec_mean=("sec", "mean"),
            spec_mse_mean=("spec_mse", "mean"),
            spec_mse_std=("spec_mse", "std"),
            peak_mae_mean=("peak_mae_all", "mean"),
            int_peak_mae_mean=("interior_peak_mae", "mean"),
            f_dip_mhz_mean=("interior_f_dip_mae_mhz", "mean"),
            f_dip_mhz_std=("interior_f_dip_mae_mhz", "std"),
            argmax_f_dip_mhz_mean=("argmax_f_dip_mae_mhz", "mean"),
        )
    )
    summary.to_csv(rel / "fair_3seed_comparison.csv", index=False)
    print(f"\n=== Fair 3-Seed Full-Data (N={train_n:,}) Comparison ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
