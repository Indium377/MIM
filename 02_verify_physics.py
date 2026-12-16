from pathlib import Path
import numpy as np
import pandas as pd

release_dir = Path(r"D:\MMA\projects\P3\clean_release")

for tag in ["16x16", "32x32"]:
    meta = pd.read_parquet(release_dir / f"metadata_{tag}.parquet")
    data = np.load(release_dir / f"tensors_{tag}.npz")
    pix = data["pixels"]
    spec = data["spectra"]

    assert len(meta) == len(pix) == len(spec), f"Length mismatch in {tag}"
    assert set(np.unique(pix)).issubset({0, 1}), f"Non-binary pixels in {tag}"
    assert np.isfinite(spec).all() and spec.min() >= 0.0 and spec.max() <= 1.001, f"Out-of-range spectra in {tag}"

    split_hashes = {s: set(meta.loc[meta["split"] == s, "geometry_hash"]) for s in ["train", "val", "test"]}
    assert len(split_hashes["train"] & split_hashes["val"]) == 0
    assert len(split_hashes["train"] & split_hashes["test"]) == 0
    assert len(split_hashes["val"] & split_hashes["test"]) == 0

    interior = meta[meta["has_interior_dip"]]
    print(f"=== {tag} (N={len(meta)}) ===")
    print("Splits:", meta["split"].value_counts().to_dict())
    print(f"Interior dips (A_peak >= 0.5): {len(interior)} ({len(interior)/len(meta)*100:.2f}%)")