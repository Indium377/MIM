from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(r"D:\MMA\projects\P3")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from train_transfer import MIMDataset, SpectralResNet
from run_paper1_benchmarks import FREQS_GHZ, set_seed, train_epochs

rel = PROJECT_DIR / "clean_release"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_32 = torch.utils.data.DataLoader(
    MIMDataset(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "train"),
    batch_size=64,
    shuffle=True,
)
test_meta = pd.read_parquet(rel / "metadata_32x32.parquet")
test_meta = test_meta[test_meta["split"] == "test"].reset_index(drop=True)
test_ds = MIMDataset(rel / "metadata_32x32.parquet", rel / "tensors_32x32.npz", "test")

set_seed(42)
model = SpectralResNet(out_dim=1001).to(device)
train_epochs(model, train_32, device, epochs=12, lr=1e-3)
model.eval()

with torch.no_grad():
    preds = model(test_ds.pixels.to(device)).cpu().numpy()
targets = test_ds.spectra.numpy()

int_indices = np.flatnonzero(test_meta["has_interior_dip"].to_numpy())
for idx in int_indices[:8]:
    t_row = targets[idx]
    p_row = preds[idx]
    t_f = FREQS_GHZ[int(np.argmax(t_row))]
    p_f = FREQS_GHZ[int(np.argmax(p_row))]
    # Count local peaks >= 0.5 in true spectrum
    peaks_ge_05 = int(np.sum((t_row[1:-1] >= t_row[:-2]) & (t_row[1:-1] >= t_row[2:]) & (t_row[1:-1] >= 0.5)))
    print(
        f"Sample {idx:4d} | True: {t_f:5.2f} GHz (A={t_row.max():.3f}) | "
        f"Pred: {p_f:5.2f} GHz (A={p_row.max():.3f}) | "
        f"Err={abs(p_f - t_f)*1000:6.1f} MHz | Peaks>=0.5: {peaks_ge_05}"
    )