from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
CLEAN_RELEASE_DIR = PROJECT_DIR / "clean_release"
TARGET_FREQS_GHZ = 8.0 + 10.0 * np.arange(1001, dtype=np.float64) / 1000.0
SPLIT_SEED = 20261116


def compute_geometry_hash(pixels_2d: np.ndarray) -> str:
    arr = np.asarray(pixels_2d, dtype=np.uint8).reshape(-1)
    packed = np.packbits(arr)
    return hashlib.sha256(packed.tobytes()).hexdigest()[:20]


def assign_grouped_splits(geom_hashes: pd.Series, seed: int = SPLIT_SEED) -> pd.Series:
    """Assign 80/10/10 train/val/test splits deterministically by geometry_hash."""
    unique_hashes = pd.Index(geom_hashes.unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_hashes))
    n_total = len(unique_hashes)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    split_map = {}
    for rank, idx in enumerate(perm):
        h = unique_hashes[idx]
        if rank < n_train:
            split_map[h] = "train"
        elif rank < n_train + n_val:
            split_map[h] = "val"
        else:
            split_map[h] = "test"
    return geom_hashes.map(split_map)


def compute_dip_metrics(spectra: np.ndarray, freqs_ghz: np.ndarray = TARGET_FREQS_GHZ) -> dict[str, np.ndarray]:
    """Compute peak absorption, dip frequency, interior-dip flag, and approximate Q-factor."""
    n_samples, n_freqs = spectra.shape
    peak_idx = np.argmax(spectra, axis=1)
    a_peak = spectra[np.arange(n_samples), peak_idx].astype(np.float32)
    f_dip = freqs_ghz[peak_idx].astype(np.float32)

    is_interior = (peak_idx > 0) & (peak_idx < n_freqs - 1)
    has_interior_dip = is_interior & (a_peak >= 0.5)

    # Half-maximum bandwidth estimate around peak
    q_factor = np.full(n_samples, np.nan, dtype=np.float32)
    for i in range(n_samples):
        if not has_interior_dip[i]:
            continue
        p_idx = int(peak_idx[i])
        f0 = float(freqs_ghz[p_idx])
        half_val = 0.5 * float(a_peak[i])

        left_idx = p_idx
        while left_idx > 0 and spectra[i, left_idx] >= half_val:
            left_idx -= 1
        right_idx = p_idx
        while right_idx < n_freqs - 1 and spectra[i, right_idx] >= half_val:
            right_idx += 1

        f_low = float(freqs_ghz[left_idx])
        f_high = float(freqs_ghz[right_idx])
        bw = max(f_high - f_low, 0.01)
        q_factor[i] = np.float32(f0 / bw)

    return {
        "a_peak": a_peak,
        "f_dip_ghz": f_dip,
        "has_interior_dip": has_interior_dip,
        "q_factor": q_factor,
    }


def load_and_clean_csvs(csv_paths: list[Path], grid_size: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n_pix = grid_size * grid_size
    pixel_cols = [f"pixel_{i}" for i in range(n_pix)]

    frames_meta = []
    frames_pix = []
    frames_abs = []

    for csv_path in csv_paths:
        if not csv_path.exists():
            print(f"[SKIP] Missing file: {csv_path}")
            continue

        for chunk in pd.read_csv(csv_path, chunksize=2000, low_memory=False):
            abs_cols = [c for c in chunk.columns if c.startswith("abs_")]
            if not set(pixel_cols).issubset(chunk.columns) or len(abs_cols) < 10:
                print(f"[SKIP] {csv_path.name}: missing pixel cols or abs_* columns (found {len(abs_cols)} abs cols)")
                continue

            pix_arr = chunk[pixel_cols].to_numpy(dtype=np.float32)
            abs_raw = chunk[abs_cols].to_numpy(dtype=np.float32)

            if abs_raw.shape[1] != 1001:
                x_old = np.linspace(0.0, 1.0, abs_raw.shape[1])
                x_new = np.linspace(0.0, 1.0, 1001)
                abs_arr = np.vstack([np.interp(x_new, x_old, row) for row in abs_raw]).astype(np.float32)
            else:
                abs_arr = abs_raw

            valid = (
                np.all(np.isfinite(pix_arr), axis=1)
                & np.all(np.isfinite(abs_arr), axis=1)
                & (np.min(abs_arr, axis=1) >= -1e-4)
                & (np.max(abs_arr, axis=1) <= 1.0 + 1e-4)
            )
            if not np.any(valid):
                continue

            pix_valid = np.clip(np.rint(pix_arr[valid]), 0.0, 1.0).astype(np.uint8)
            abs_valid = np.clip(abs_arr[valid], 0.0, 1.0).astype(np.float32)

            drop_cols = set(pixel_cols) | set(abs_cols)
            meta_valid = chunk.loc[valid, [c for c in chunk.columns if c not in drop_cols]].copy()
            meta_valid["source_file"] = csv_path.name

            if "geometry_hash" not in meta_valid.columns:
                meta_valid["geometry_hash"] = [
                    compute_geometry_hash(pix_valid[r].reshape(grid_size, grid_size))
                    for r in range(len(pix_valid))
                ]
            else:
                missing_h = meta_valid["geometry_hash"].isna() | (meta_valid["geometry_hash"].astype(str).str.len() == 0)
                if missing_h.any():
                    idxs = np.flatnonzero(missing_h.to_numpy())
                    for r in idxs:
                        meta_valid.iat[r, meta_valid.columns.get_loc("geometry_hash")] = compute_geometry_hash(
                            pix_valid[r].reshape(grid_size, grid_size)
                        )

            frames_meta.append(meta_valid)
            frames_pix.append(pix_valid)
            frames_abs.append(abs_valid)

    if not frames_meta:
        raise RuntimeError(f"No valid {grid_size}x{grid_size} rows found in {csv_paths}")

    full_meta = pd.concat(frames_meta, ignore_index=True)
    pix_all = np.concatenate(frames_pix, axis=0)
    abs_all = np.concatenate(frames_abs, axis=0)

    dedup_keys = ["geometry_hash"] + [c for c in ["P_mm", "h_mm", "eps_r", "tan_d"] if c in full_meta.columns]
    gid = full_meta.groupby(dedup_keys, sort=False, dropna=False).ngroup().to_numpy()
    grouped = pd.DataFrame(abs_all).groupby(gid)
    conflict = ((grouped.max() - grouped.min()).max(axis=1) > 0.01).to_numpy()
    print("conflicting patterns dropped:", conflict.sum())
    keep_mask = ~full_meta.duplicated(subset=dedup_keys).to_numpy() & ~conflict[gid]

    kept_meta = full_meta.loc[keep_mask].reset_index(drop=True)
    kept_pix = pix_all[keep_mask].reshape(-1, grid_size, grid_size)
    kept_abs = abs_all[keep_mask]

    kept_meta["split"] = assign_grouped_splits(kept_meta["geometry_hash"], seed=SPLIT_SEED)
    dip_stats = compute_dip_metrics(kept_abs, TARGET_FREQS_GHZ)
    for k, v in dip_stats.items():
        kept_meta[k] = v

    return kept_meta, kept_pix, kept_abs


def pack_dataset(csv_paths: list[Path], grid_size: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{grid_size}x{grid_size}"
    meta, pix, spec = load_and_clean_csvs(csv_paths, grid_size=grid_size)

    np.savez_compressed(
        out_dir / f"tensors_{tag}.npz",
        pixels=pix,
        spectra=spec,
        freqs_ghz=TARGET_FREQS_GHZ.astype(np.float32),
    )
    meta.to_parquet(out_dir / f"metadata_{tag}.parquet", index=False)

    summary = {
        "resolution": tag,
        "n_samples": int(len(meta)),
        "splits": meta["split"].value_counts().to_dict(),
        "interior_dips": int(meta["has_interior_dip"].sum()),
        "interior_dip_rate": float(meta["has_interior_dip"].mean()),
    }
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {tag}: {len(meta)} samples -> {out_dir}")


def main() -> None:
    csv_16 = [
        PROJECT_DIR / "older" / "MIM_MASTER_8_18_1001POINTS.csv",
        PROJECT_DIR / "mim_16x16.csv",
    ]
    csv_32 = [
        PROJECT_DIR / "dataset_output_32x32" / "mim_32x32_initial_sobol_8192.csv",
        PROJECT_DIR / "dataset_output_32x32_copy" / "mim_32x32_initial_sobol_8192_w2.csv",
    ]

    pack_dataset(csv_16, grid_size=16, out_dir=CLEAN_RELEASE_DIR)
    pack_dataset(csv_32, grid_size=32, out_dir=CLEAN_RELEASE_DIR)


if __name__ == "__main__":
    main()