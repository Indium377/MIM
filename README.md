# Multi-Resolution Metal-Insulator-Metal (MIM) Absorber Dataset (16x16 & 32x32)

Cleaned multi-resolution electromagnetic simulation dataset and benchmark scripts for narrowband absorption/dip prediction and cross-resolution transfer learning (`16x16` <-> `32x32`).

## Dataset Summary

- **Frequency Grid:** `8.000 GHz` to `18.000 GHz`, `1,001` points (`0.010 GHz` step).
- **Geometry Representation:** Binary (`0`/`1`) top-layer unit-cell patterns with $D_4$ (8-fold) reflection/diagonal symmetry.
- **Splits & Deduplication:** Deterministic `80% train / 10% val / 10% test` split grouped by `geometry_hash` to prevent spatial leakage. Conflicting duplicate entries (`max - min > 0.01` across identical parameter/geometry keys) are removed (`2,485` dropped in `16x16`; `0` in `32x32`).

| Resolution | Samples | Train / Val / Test | Interior Dips (`A_peak >= 0.5`) |
| :--- | :---: | :---: | :---: |
| `16x16` | `6,975` | `5,580` / `697` / `698` | `3,222` (`46.19%`) |
| `32x32` | `16,382` | `13,100` / `1,640` / `1,642` | `2,295` (`14.01%`) |

## Files

- `metadata_16x16.parquet`, `metadata_32x32.parquet`: Sample metadata, source/parameter fields, split assignments, and extracted dip metrics (`f_dip_ghz`, `a_peak`, `q_factor`, `has_interior_dip`).
- `tensors_16x16.npz`, `tensors_32x32.npz`: Compressed arrays containing `pixels` (`uint8`, shape `(N, H, W)`), `spectra` (`float32`, shape `(N, 1001)`), and `freqs_ghz` (`float32`, shape `(1001,)`).

## Licenses

- **Dataset:** CC-BY-4.0
- **Code:** MIT
