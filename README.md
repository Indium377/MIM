# 32x32 Metal-Insulator-Metal (MIM) Absorber Dataset

Curated 32×32 electromagnetic simulation dataset for narrowband absorption and resonance-dip modeling over 8–18 GHz, supporting the manuscript *"Spectral Error Can Hide Poor Resonance Localization in Metal–Insulator–Metal Absorber Surrogates"*.

## Dataset Summary

- **Resolution:** `32×32` binary (`0`/`1`) top-layer unit-cell metallization patterns with $D_4$ (8-fold) reflection/diagonal symmetry (0.035 mm annealed copper on dielectric substrate backed by a 0.035 mm copper ground plane).
- **Physical Parameters:** Period $P$ (7.0–12.0 mm, 0.5 mm steps), substrate thickness $h$ (0.8–3.2 mm, 0.1 mm steps), relative permittivity $\varepsilon_r$ (2.2–4.5), and loss tangent $\tan\delta$ (0.002–0.025).
- **Frequency Grid:** `8.000 GHz` to `18.000 GHz`, `1,001` points (`0.010 GHz` step), with absorption $A(f) = 1 - \vert{}S_{11}(f)\vert{}^2$.
- **Deduplication & Integrity:** `16,382` samples (`16,257` unique `geometry_hash` values; `0` exact duplicate spectra; `0` conflicting duplicates). Repeat-simulation reproducibility across separate runs was not tested.
- **Splits:** Deterministic `80% train / 10% val / 10% test` split (`13,100` / `1,640` / `1,642`) grouped by `geometry_hash` to prevent leakage across splits.
- **Interior Dips (`A_peak >= 0.5`):** `2,295` samples (`14.01%`).

## Clean Release & Files

Staged in `D:\MMA\projects\P3\Zenodo` for the Zenodo DOI upload (sourced from the curated `32×32` set in `D:\MMA\projects\P3\clean_release\`):

- `metadata_32x32.parquet`: Sample metadata, physical parameters (`P_mm`, `h_mm`, `eps_r`, `tan_d`), `geometry_hash`, split labels, qualification tags, and extracted dip metrics (`a_peak`, `f_dip_ghz`, `has_interior_dip`, `q_factor`).
- `tensors_32x32.npz`: Compressed NumPy archive containing `pixels` (`uint8`, shape `(16382, 32, 32)`), `spectra` (`float32`, shape `(16382, 1001)`), and `freqs_ghz` (`float32`, shape `(1001,)`).
- `LICENSE.md`: License notice (MIT for code; CC-BY-4.0 for dataset artifacts).
- `README.md`: This dataset documentation.

*(Note: `summary_32x32.json`, `fair_3seed_runs.csv`, and `fair_3seed_comparison.csv` remain in `clean_release/` unless copied into the Zenodo upload folder.)*

## Quick Load Example

```python
from pathlib import Path
import numpy as np
import pandas as pd

rel = Path(r"D:\MMA\projects\P3\Zenodo")
meta = pd.read_parquet(rel / "metadata_32x32.parquet")
tensors = np.load(rel / "tensors_32x32.npz")

pixels = tensors["pixels"]       # (16382, 32, 32), uint8
spectra = tensors["spectra"]     # (16382, 1001), float32
freqs_ghz = tensors["freqs_ghz"] # (1001,), float32

train_mask = (meta["split"] == "train").to_numpy()
test_mask = (meta["split"] == "test").to_numpy()
print(f"Train: {train_mask.sum()}, Test: {test_mask.sum()}, Interior dips: {meta['has_interior_dip'].sum()}")
```

## Author, Licenses & Citation

- - **Author:** Astha (ORCID: `0009-0005-4304-6193`) — *Zenodo creator metadata is recorded as `Nautiyal, Astha` due to form requirements; the author publishes as `Astha`.*
- **Dataset License:** CC-BY-4.0
- **Code License:** MIT (see GitHub repository)
- **DOI:** 10.5281/zenodo.25369986
