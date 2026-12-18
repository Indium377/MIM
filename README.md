# 32x32 Metal-Insulator-Metal (MIM) Absorber Dataset

Simulated absorption spectra of 32×32 binary metal–insulator–metal unit cells over 8–18 GHz. It supports the manuscript *"Spectral Error Can Hide Poor Resonance Localization in Metal–Insulator–Metal Absorber Surrogates"*.

## Contents

| File | Description |
| --- | --- |
| `metadata_32x32.parquet` | One row per simulation: physical parameters, pattern hash, split label and peak features |
| `tensors_32x32.npz` | `pixels` (uint8, 16382×32×32), `spectra` (float32, 16382×1001), `freqs_ghz` (float32, 1001) |
| `LICENSE.md` | CC-BY-4.0 for the data; MIT for the code |
| `README.md` | This file |

Row *i* of `metadata_32x32.parquet` corresponds to `pixels[i]` and `spectra[i]`.

## Dataset summary

- **Samples:** 16,382 simulations of 16,257 unique patterns. 125 patterns appear twice, each time with different physical parameters. There are no duplicate spectra.
- **Patterns:** 32×32 binary top-layer metallization, D4-symmetric (built from a 16×16 quadrant). Four generators with nominal sampling probabilities: canonical resonators 35%, smoothed thresholded noise 30%, dilated/eroded sparse random 22%, dilated random 13%.
- **Parameters (Sobol sampling):** period P 7.0–12.0 mm (0.5 mm steps); substrate thickness h 0.8–3.2 mm (0.1 mm steps); relative permittivity 2.2–4.5; loss tangent 0.002–0.025.
- **Materials:** 0.035 mm annealed copper top pattern and ground plane.
- **Frequencies:** 8.000–18.000 GHz, 1,001 points (0.01 GHz step). Absorption A(f) = 1 − |S11(f)|².
- **Splits:** 13,100 train / 1,640 validation / 1,642 test, grouped by `geometry_hash` so no pattern appears in more than one split.
- **Interior peaks:** 2,295 samples (14.01%) have a spectral maximum of at least 0.5 away from the band edges (`has_interior_dip`).

## Simulation settings

CST Studio Suite 2024, frequency-domain solver, tetrahedral mesh with adaptive refinement (3–8 passes; convergence 0.02 on all S-parameters, 0.005 on port-mode kz/k0). Initial mesh: 10 cells per maximum model box edge, minimum cell 0.15 mm. Unit-cell boundaries in x and y; electric boundary at z_min; open (add space) boundary at z_max; Floquet-port excitation.

## Metadata columns
- Parameters & identifiers: `sample_index`, `geometry_hash`, `material_id`, `P_mm`, `h_mm`, `eps_r`, `tan_d`, `phase`, `validation_split`, `source_file`, `split`
- Band/reflection metrics: `X_Band_Cov_%`, `Ku_Band_Cov_%`, `Min_S11_X_dB`, `Min_S11_Ku_dB`, `Min_S11_All_dB`, `qualification`
- Peak/resonance features: `a_peak` (maximum absorption), `f_dip_ghz` (frequency of the maximum; "dip" in column names refers to this absorption peak), `has_interior_dip`, `q_factor`

## Loading

```python
import numpy as np
import pandas as pd

meta = pd.read_parquet("metadata_32x32.parquet")
d = np.load("tensors_32x32.npz")
pixels, spectra, freqs_ghz = d["pixels"], d["spectra"], d["freqs_ghz"]

train = (meta["split"] == "train").to_numpy()
test = (meta["split"] == "test").to_numpy()
print(train.sum(), test.sum(), meta["has_interior_dip"].sum())
```

## Limitations

- Repeat-simulation reproducibility was not tested.
- Results are simulated; there is no experimental validation.
- A separate 16×16 dataset exists but is not included, because repeated patterns in it gave conflicting spectra.

## Authors, licenses and citation

- **Author:** Astha (ORCID: `0009-0005-4304-6193`) — *Zenodo creator metadata is recorded as `Nautiyal, Astha` due to form requirements; the author publishes as `Astha`.*
- **Data license:** CC-BY-4.0. **Code license:** MIT.
- **DOI:** 10.5281/zenodo.25369986
- **Code:** https://github.com/Indium377/MIM
- Please cite the dataset DOI and the manuscript above.

