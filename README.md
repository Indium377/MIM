# Multi-Resolution Metal-Insulator-Metal (MIM) Absorber Dataset (16x16 & 32x32)

Cleaned multi-resolution electromagnetic simulation dataset and benchmark scripts for narrowband absorption/dip prediction and cross-resolution transfer learning (`16x16` <-> `32x32`).

## Dataset Summary

- **Frequency Grid:** `8.000 GHz` to `18.000 GHz`, `1,001` points (`0.010 GHz` step).
- **Geometry Representation:** Binary (`0`/`1`) top-layer unit-cell patterns with $D_4$ (8-fold) reflection/diagonal symmetry.
- **Splits:** Deterministic `80% train / 10% val / 10% test` split grouped by `geometry_hash` to prevent spatial leakage.

| Resolution | Samples | Train / Val / Test | Interior Dips (`A_peak >= 0.5`) | Median `f_dip` | Median `A_peak` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `16x16` | `12,531` | `10,020` / `1,254` / `1,257` | `5,617` (`44.82%`) | `13.80 GHz` | `0.902` |
| `32x32` | `16,382` | `13,104` / `1,643` / `1,635` | `2,295` (`14.01%`) | `15.86 GHz` | `0.793` |

## Files

- `metadata_16x16.parquet`, `metadata_32x32.parquet`: Sample metadata, substrate/source tags, split assignments, and extracted dip metrics (`f_dip_ghz`, `a_peak`, `fwhm_ghz`, `q_factor`, `has_interior_dip`).
- `tensors_16x16.npz`, `tensors_32x32.npz`: Compressed arrays containing `pixels` (`uint8`, shape `(N, H, W)`), `spectra` (`float32`, shape `(N, 1001)`), and `freqs_ghz` (`float32`, shape `(1001,)`).

## Licenses

- **Dataset:** CC-BY-4.0
- **Code:** MIT
