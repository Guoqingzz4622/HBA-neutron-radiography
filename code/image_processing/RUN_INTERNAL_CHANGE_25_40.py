"""Compare attenuation at fixed detector pixels across frames 25 through 40."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FRAMES = range(25, 41)
PANELS = (28, 32, 36, 40)


def read_image(path):
    with Image.open(path) as im:
        if im.n_frames != 1:
            raise ValueError(f"Expected one plane in {path}")
        return np.array(im)


def attenuation_change(image, mask, log_reference):
    result = np.full(mask.shape, np.nan, dtype=np.float32)
    result[mask] = np.log(image[mask].astype(np.float64)) - log_reference
    return result


def run(folder, dest):
    with np.load(folder / "sample_surface.npz", allow_pickle=False) as surf:
        frames = surf["frames"]
        columns = surf["columns"]
        times = surf["seconds"]
        review = surf["review_column"]
    if review.shape != (len(frames), len(columns)) or len(times) != len(frames):
        raise ValueError("Inconsistent frame metadata in sample_surface.npz")
    indices = []
    for f in FRAMES:
        match = np.flatnonzero(frames == f)
        if len(match) != 1:
            raise ValueError(f"Missing or duplicate frame {f} in sample_surface.npz")
        indices.append(match.item())
    if not np.all(np.isfinite(times[indices])) or not np.all(np.diff(times[indices]) > 0):
        raise ValueError("Invalid acquisition times")

    def sample(f):
        return read_image(folder / "sample_tiff" / f"sample_{f:04d}.tif")

    for f in FRAMES:
        mask = read_image(folder / "masks" / f"mask_{f:04d}.tif") > 0
        image = sample(f)
        if mask.ndim != 2 or mask.shape != image.shape:
            raise ValueError(f"Mask/image mismatch at frame {f}")
        if f == 25:
            common = mask.copy()
        if common.shape != mask.shape:
            raise ValueError(f"Frame geometry changed at {f}")
        common &= mask & np.isfinite(image) & (image > 0)
    if columns.size == 0 or np.any(np.diff(columns) != 1) or columns[0] < 0 or columns[-1] >= common.shape[1]:
        raise ValueError("Invalid ROI columns")
    right_half = columns >= (columns[0] + columns[-1]) / 2
    excluded = columns[right_half & np.any(review[indices], axis=0)]
    trimmed = common.copy()
    trimmed[:, excluded] = False
    if not trimmed.any():
        raise ValueError("No valid pixels in the common region after the right-side check")
    yy, xx = np.nonzero(common)
    crop = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
    bounds = (xx.min()-.5, xx.max()+.5, yy.max()+.5, yy.min()-.5)
    original = sample(25)
    ref = np.log(original[common].astype(np.float64))
    for label, mask in (("common", common), ("right_checked", trimmed)):
        Image.fromarray(mask.astype(np.uint8)*255).save(dest / f"mask_{label}.tif", compression="tiff_deflate")
    np.savetxt(dest / "excluded_columns.csv", excluded, fmt="%d", header="native_column_zero_based", comments="")
    panels = {}
    with (dest / "change_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame","seconds","region","pixels","mean_attenuation_decrease","median_attenuation_decrease"])
        for f, i in zip(FRAMES, indices):
            delta = attenuation_change(sample(f), common, ref)
            for label, mask in (("common", common), ("right_checked", trimmed)):
                v = delta[mask]
                writer.writerow([f, float(times[i]), label, len(v), v.mean(dtype=np.float64), np.median(v)])
            if f in PANELS:
                panels[f] = delta[crop].copy()
            if f == 40:
                Image.fromarray(delta).save(dest / "delta_A25_minus_A40.tif", compression="tiff_deflate")
    # Use one symmetric scale for all panels. Clipping applies only to the preview.
    finite = np.concatenate([a[np.isfinite(a)] for a in panels.values()])
    limit = max(float(np.percentile(np.abs(finite), 98)), 1e-6)
    fig, axes = plt.subplots(2, 4, figsize=(12, 8), sharex=True, sharey=True, constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ededed")
    for idx, (f, a) in enumerate(panels.items()):
        for row, support in enumerate((common, trimmed)):
            ax = axes[row, idx]
            artist = ax.imshow(np.where(support[crop], a, np.nan), cmap=cmap, extent=bounds,
                               vmin=-limit, vmax=limit, interpolation="nearest")
            if row == 0:
                ax.set_title(f"Frame {f} vs 25")
            if idx == 0:
                ax.set_ylabel(("Common pixels" if row == 0 else "Right flagged columns removed") + "\nNative row (px)")
            if row == 1:
                ax.set_xlabel("Column (px)")
    fig.colorbar(artist, ax=axes, shrink=.7, extend="both", label="A(25) - A(frame)   |   Red = lower attenuation")
    fig.savefig(dest / "internal_change.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, default=Path.cwd(), help="Folder containing sample_surface.npz")
    folder = p.parse_args().roi.resolve()
    with TemporaryDirectory(dir=folder, prefix="work_25_40_") as temp:
        work = Path(temp)
        run(folder, work)
        dest = folder / ("internal_change_25_40_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        work.rename(dest)
    print("Results:", dest)


if __name__ == "__main__":
    main()
