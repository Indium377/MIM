from pathlib import Path
import numpy as np
import pandas as pd

FREQS_GHZ = np.round(np.linspace(8.0, 18.0, 1001), 3)


def extract_dip_metrics(abs_mat: np.ndarray, freqs: np.ndarray = FREQS_GHZ) -> pd.DataFrame:
    n = abs_mat.shape[0]
    f_dip = np.empty(n, dtype=np.float32)
    a_peak = np.empty(n, dtype=np.float32)
    fwhm = np.full(n, np.nan, dtype=np.float32)
    q_factor = np.full(n, np.nan, dtype=np.float32)
    has_interior_dip = np.zeros(n, dtype=bool)

    for i in range(n):
        row = abs_mat[i]
        idx = int(np.argmax(row))
        peak = float(row[idx])
        a_peak[i] = peak
        f_dip[i] = float(freqs[idx])
        has_interior_dip[i] = (0 < idx < len(freqs) - 1) and (peak >= 0.5)

        if peak >= 0.5:
            half = 0.5 * peak
            left = idx
            while left > 0 and row[left] >= half:
                left -= 1
            right = idx
            while right < len(freqs) - 1 and row[right] >= half:
                right += 1
            if right > left:
                bw = float(freqs[right] - freqs[left])
                fwhm[i] = bw
                if bw > 0:
                    q_factor[i] = float(freqs[idx] / bw)

    return pd.DataFrame({
        "f_dip_ghz": f_dip,
        "a_peak": a_peak,
        "fwhm_ghz": fwhm,
        "q_factor": q_factor,
        "has_interior_dip": has_interior_dip,
    })


def assign_hash_split(geom_hashes: pd.Series, seed: int = 42) -> pd.Series:
    unique_hashes = np.sort(geom_hashes.astype(str).unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_hashes)
    n = len(perm)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)
    split_map = {}
    for h in perm[:n_train]:
        split_map[h] = "train"
    for h in perm[n_train:n_train + n_val]:
        split_map[h] = "val"
    for h in perm[n_train + n_val:]:
        split_map[h] = "test"
    return geom_hashes.astype(str).map(split_map)


def pack_dataset(csv_paths: list[Path], grid_size: int, out_dir: Path, chunksize: int = 2000) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_parts, pix_parts, abs_parts = [], [], []

    for path in csv_paths:
        if not path.exists():
            print(f"[SKIP] Missing: {path}")
            continue
        for chunk in pd.read_csv(path, chunksize=chunksize):
            pix_cols = [f"pixel_{i}" for i in range(grid_size * grid_size)]
            if all(f"abs_{f:.3f}GHz" in chunk.columns for f in FREQS_GHZ):
                abs_cols = [f"abs_{f:.3f}GHz" for f in FREQS_GHZ]
            else:
                abs_cols = [f"abs_{i}" for i in range(len(FREQS_GHZ))]

            meta = chunk.drop(columns=pix_cols + abs_cols, errors="ignore").copy()
            meta["source_file"] = path.name
            meta_parts.append(meta)
            pix_parts.append(chunk[pix_cols].to_numpy(dtype=np.uint8).reshape(-1, grid_size, grid_size))
            abs_parts.append(chunk[abs_cols].to_numpy(dtype=np.float32))

    full_meta = pd.concat(meta_parts, ignore_index=True)
    pix_arr = np.concatenate(pix_parts, axis=0)
    abs_arr = np.concatenate(abs_parts, axis=0)

    dedup_keys = ["geometry_hash"] + [c for c in ["P_mm", "h_mm", "eps_r", "tan_d", "source"] if c in full_meta.columns]
    keep_mask = ~full_meta.duplicated(subset=dedup_keys, keep="first").to_numpy()
    full_meta = full_meta.loc[keep_mask].reset_index(drop=True)
    pix_arr = pix_arr[keep_mask]
    abs_arr = abs_arr[keep_mask]

    dip_df = extract_dip_metrics(abs_arr, FREQS_GHZ)
    full_meta = pd.concat([full_meta, dip_df], axis=1)
    full_meta["split"] = assign_hash_split(full_meta["geometry_hash"])

    tag = f"{grid_size}x{grid_size}"
    try:
        full_meta.to_parquet(out_dir / f"metadata_{tag}.parquet", index=False)
    except ImportError:
        full_meta.to_csv(out_dir / f"metadata_{tag}.csv", index=False)

    np.savez_compressed(
        out_dir / f"tensors_{tag}.npz",
        pixels=pix_arr,
        spectra=abs_arr,
        freqs_ghz=FREQS_GHZ.astype(np.float32),
    )
    print(f"[DONE] {tag}: {len(full_meta)} samples -> {out_dir}")


if __name__ == "__main__":
    base = Path(r"D:\MMA\projects\P3")
    pack_dataset([base / "older" / "MIM_MASTER_8_18_1001POINTS.csv"], grid_size=16, out_dir=base / "clean_release")
    pack_dataset(
        [
            base / "dataset_output_32x32" / "mim_32x32_initial_sobol_8192.csv",
            base / "dataset_output_32x32_copy" / "mim_32x32_initial_sobol_8192_w2.csv",
        ],
        grid_size=32,
        out_dir=base / "clean_release",
    )