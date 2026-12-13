"""Map interval attenuation decreases on both fixed supports from the previous run."""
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

ENDPOINTS = (25, 28, 32, 36, 40)
REGIONS = ("common", "right_checked")
BLOCK = 8


def plane(path):
    with Image.open(path) as image:
        if image.n_frames != 1 or len(image.getbands()) != 1:
            raise ValueError(f"Expected a single grayscale plane: {path}")
        return np.array(image)


def block_map(values, support):
    """Bin the displayed crop. Require half a block of finite sample pixels."""
    h, w = values.shape
    pad = ((0, -h % BLOCK), (0, -w % BLOCK))
    def sums(a):
        arr = np.pad(a, pad)
        return arr.reshape(arr.shape[0]//BLOCK, BLOCK, arr.shape[1]//BLOCK, BLOCK).sum(axis=(1, 3))
    counts = sums(support)
    total = sums(np.where(support, values, 0.).astype(np.float64))
    return np.divide(total, counts, out=np.full_like(total, np.nan), where=counts >= BLOCK**2 // 2)


def run(previous, dest):
    masks = {name: plane(previous / f"mask_{name}.tif") > 0 for name in REGIONS}
    common, checked = (masks[k] for k in REGIONS)
    if checked.shape != common.shape or not checked.any() or (checked & ~common).any():
        raise ValueError("Invalid fixed masks")
    with (previous / "change_summary.csv").open(encoding="utf-8-sig", newline="") as fp:
        summary = {}
        for row in csv.DictReader(fp):
            key = int(row["frame"]), row["region"]
            if key in summary:
                raise ValueError(f"Duplicate summary record {key}")
            summary[key] = row
    def log_sample(frame):
        path = previous.parent / "sample_tiff" / f"sample_{frame:04d}.tif"
        image = plane(path)
        if image.shape != common.shape:
            raise ValueError(f"Geometry mismatch: {path}")
        pixels = image[common].astype(np.float64)
        if not (np.isfinite(pixels) & (pixels > 0)).all():
            raise ValueError(f"Invalid transmission on the fixed mask: {path}")
        return np.log(pixels)

    yy, xx = np.where(common)
    x0, y0 = xx.min(), yy.min()
    crop = np.s_[y0:yy.max()+1, x0:xx.max()+1]
    left_log = log_sample(ENDPOINTS[0])
    records, panels, titles = [], [], []
    for start, end in zip(ENDPOINTS, ENDPOINTS[1:]):
        right_log = log_sample(end)
        first, last = (float(summary[f, "common"]["seconds"]) for f in (start, end))
        dt = last - first
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid acquisition times")
        rate = np.full(common.shape, np.nan, dtype=np.float32)
        rate[common] = (right_log - left_log) * (100.0 / dt)
        pair = []
        for name, mask in masks.items():
            a, b = (summary[f, name] for f in (start, end))
            n = int(mask.sum())
            if any(int(r["pixels"]) != n for r in (a,b)) or (float(a["seconds"]),float(b["seconds"])) != (first,last):
                raise ValueError(f"Mask or timing mismatch for {name}")
            expected = (float(b["mean_attenuation_decrease"]) - float(a["mean_attenuation_decrease"])) * 100 / dt
            avg = np.mean(rate[mask], dtype=np.float64)
            if not np.isclose(avg, expected, rtol=1e-5, atol=1e-7):
                raise ValueError(f"Pixel data and change_summary.csv disagree at {start}-{end} ({name})")
            records.append(dict(start_frame=start,end_frame=end,start_seconds=first,end_seconds=last,
                                duration_seconds=dt,region=name,pixels=n,mean_decrease_per_100s=avg,
                                median_decrease_per_100s=float(np.median(rate[mask]))))
            pair.append(block_map(rate[crop], mask[crop]))
        panels.append(pair)
        titles.append(f"Frames {start} to {end}\n{dt:g} seconds")
        Image.fromarray(rate).save(dest / f"rate_{start}_{end}_per100s.tif", compression="tiff_deflate")
        left_log = right_log
    with (dest / "interval_summary.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    finite = np.concatenate([pair[0][np.isfinite(pair[0])] for pair in panels])
    if not finite.size:
        raise ValueError("Common mask too small for 8-pixel display bins")
    limit = max(1e-8, np.quantile(np.abs(finite), .98))
    h,w = panels[0][0].shape
    extent = (x0-.5,x0+w*BLOCK-.5,y0+h*BLOCK-.5,y0-.5)
    fig,axes = plt.subplots(2,4,figsize=(11.8,8.2),sharex=True,sharey=True,constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ededed")
    for col,pair in enumerate(panels):
        for row,values in enumerate(pair):
            ax = axes[row,col]
            mesh = ax.imshow(values,extent=extent,interpolation="nearest",cmap=cmap,vmin=-limit,vmax=limit)
            if row == 0:
                ax.set_title(titles[col])
            if col == 0:
                label = "All common pixels" if row == 0 else "Flagged right columns removed"
                ax.set_ylabel(label + "\nDetector row (px)")
            if row == 1:
                ax.set_xlabel("Detector column (px)")
    fig.colorbar(mesh, ax=axes, shrink=.7, extend="both", label="Attenuation decrease per 100 s")
    fig.supxlabel("Red = decreasing attenuation    |    8 x 8 pixel means for display",fontsize=10)
    fig.savefig(dest / "interval_rates.png",dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path, default=Path(__file__).resolve().parent,
                   help="Prior result folder containing change_summary.csv and both fixed masks")
    folder = p.parse_args().previous.resolve()
    with TemporaryDirectory(dir=folder, prefix="interval_tmp_") as tmp:
        stage = Path(tmp)
        run(folder, stage)
        out = folder / ("interval_rates_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        stage.rename(out)
    print("Results:", out)
