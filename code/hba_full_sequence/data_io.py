# -*- coding: utf-8 -*-
from pathlib import Path
import hashlib
import numpy as np
import tifffile
import common as io


def train_mask(F, cfg, mode):
    mask = np.ones(F, bool)
    if mode == "interpolation":
        for frame in cfg["interpolation_holdout_frames"]:
            if not 2 <= frame < F:
                raise ValueError("Hold only interior frames using one-based indices.")
            mask[frame - 1] = False
    elif mode == "forecast":
        if not 4 <= cfg["forecast_train_frames"] < F:
            raise ValueError("Invalid forecast training frames.")
        mask[cfg["forecast_train_frames"] :] = False
    elif mode != "full":
        raise ValueError("Unknown fit mode.")
    return mask


def prepare(cfg, out):
    files, times, origin = io.files_and_times(cfg)
    roi = tifffile.imread(cfg["roi_mask"]) > 0
    if roi.ndim != 2 or not roi.any():
        raise ValueError("ROI must be nonempty, 2D, same image shape.")
    yy, xx = np.where(roi)
    yy = yy.astype("int32")
    xx = xx.astype("int32")
    F = len(files)
    N = len(yy)
    tile = cfg["parameter_tile_pixels"]
    coords = np.column_stack([yy // tile, xx // tile])
    boxes, gid = np.unique(coords, axis=0, return_inverse=True)
    gid = gid.astype("int32")
    G = len(boxes)
    if G > 128:
        raise ValueError(
            "More than 128 parameter groups; increase parameter_tile_pixels. Pixel resolution is unaffected."
        )
    adj = np.zeros((G, G))
    lookup = {tuple(v): i for i, v in enumerate(boxes)}
    for i, (y, x) in enumerate(boxes):
        for key in [(y + 1, x), (y, x + 1)]:
            if key in lookup:
                adj[i, lookup[key]] = adj[lookup[key], i] = 1
    identity = {
        "source_files": [{"name": p.name, "sha256": io.sha(p)} for p in files],
        "roi_sha256": io.sha(cfg["roi_mask"]),
        "times": times,
        "scale": cfg["transmission_scale"],
        "shape": roi.shape,
        "tile": tile,
        "preprocessing_sha256": io.sha(__file__),
    }
    identity = io.clean(identity)
    manifest = out / "input_manifest.json"
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    if manifest.is_file() and io.read_json(manifest) != identity:
        raise ValueError(
            "Input, ROI, time or parameter layout changed: use a new output directory."
        )
    io.write_json(manifest, identity)
    io.atomic_npz(
        cache / "geometry.npz",
        yy=yy,
        xx=xx,
        group=gid,
        boxes=boxes,
        adjacency=adj,
        times=times,
        shape=roi.shape,
    )
    path = cache / "attenuation_roi.npy"
    progress = cache / "input_progress.json"
    done = io.read_json(progress)["frames"] if progress.is_file() else 0
    if done and not path.exists():
        raise ValueError("Input cache missing despite checkpoint.")
    if path.exists():
        raw = np.load(path, mmap_mode="r+")
        if raw.shape != (F, N) or raw.dtype != np.dtype("float32"):
            raise ValueError("Input cache mismatch.")
    else:
        raw = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(F, N))
    rows = []
    for t, p in enumerate(files):
        if t < done:
            continue
        a = tifffile.imread(p)
        if a.shape != roi.shape or a.ndim != 2:
            raise ValueError("Input frame must match the 2D ROI.")
        v = a[yy, xx].astype("float64") / cfg["transmission_scale"]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = -np.log(v)
        z[(v <= 0) | ~np.isfinite(v)] = np.nan
        raw[t] = z
        raw.flush()
        io.write_json(progress, {"frames": t + 1})
        print("[INPUT ALL PIXELS] %d/%d; ROI=%d" % (t + 1, F, N), flush=True)
    integrity = cache / "input_integrity.json"
    finger = {"raw_sha256": io.sha(path), "identity": io.digest(identity)}
    if integrity.exists() and io.read_json(integrity) != finger:
        raise ValueError("Completed raw cache changed.")
    io.write_json(integrity, finger)
    for t in range(F):
        a = np.asarray(raw[t])
        valid = np.isfinite(a)
        rows.append(
            {
                "frame": t + 1,
                "filename": files[t].name,
                "time_seconds": times[t],
                "valid_roi_pixels": int(valid.sum()),
                "invalid_roi_pixels": int(N - valid.sum()),
                "mean_attenuation": float(a[valid].mean()) if valid.any() else np.nan,
            }
        )
    io.write_csv(out / "input_quality.csv", rows)
    io.write_json(
        out / "input_report.json",
        {
            "frames": F,
            "roi_pixels": N,
            "parameter_groups": G,
            "shape": roi.shape,
            "time_origin": origin,
            "median_dt_seconds": float(np.median(np.diff(times))),
            "inference_scope": "ALL finite ROI observations; no fitting subsample, no profiles",
            "spatial_scope": "shared variance hierarchy and shared temporal component within parameter groups; not same pixel states",
            "geometry": "external fixed ROI, not a time-varying material truth mask",
            "input_identity": io.digest(identity),
        },
    )
    return raw, yy, xx, gid, boxes, adj, times, roi.shape, files


def statistics(raw, gid, G, cfg, out, mask):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sufficient_statistics.npz"
    target = {
        "raw_sha256": io.sha(Path(cfg["output_dir"]) / "cache" / "attenuation_roi.npy"),
        "training_mask": mask.tolist(),
        "groups_sha256": hashlib.sha256(gid.tobytes()).hexdigest(),
        "statistics_sha256": io.sha(__file__),
    }
    meta = out / "statistics_identity.json"
    if path.exists():
        if not meta.exists() or io.read_json(meta) != target:
            raise ValueError("Sufficient statistics target changed.")
        with np.load(path, allow_pickle=False) as z:
            return [
                {k: z[k][i] for k in ["group", "pattern", "n", "mean", "scatter"]}
                for i in range(len(z["n"]))
            ]
    F, N = raw.shape
    if F > 63:
        raise ValueError(
            "This release supports at most 63 frames for exact missing-pattern indexing."
        )
    powers = np.left_shift(np.uint64(1), np.arange(F, dtype="uint64"))
    aggregates = {}
    observed = 0
    for start in range(0, N, cfg["io_pixel_chunk"]):
        stop = min(N, start + cfg["io_pixel_chunk"])
        Y = np.array(raw[:, start:stop].T, dtype="float64")
        valid = np.isfinite(Y) & mask[None, :]
        patterns = valid.astype("uint64") @ powers
        keys = np.column_stack([gid[start:stop].astype("uint64"), patterns])
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        for j, (g, pat) in enumerate(unique):
            take = inverse == j
            idx = np.flatnonzero((pat & powers) != 0)
            key = (int(g), int(pat))
            B = Y[take][:, idx]
            n = len(B)
            mean = np.zeros(F)
            scatter = np.zeros((F, F))
            if len(idx):
                mb = B.mean(axis=0)
                centered = B - mb
                mean[idx] = mb
                scatter[np.ix_(idx, idx)] = centered.T @ centered
                observed += n * len(idx)
            if key in aggregates:
                old = aggregates[key]
                delta = mean - old["mean"]
                total = old["n"] + n
                old["scatter"] += scatter + np.outer(delta, delta) * (
                    old["n"] * n / total
                )
                old["mean"] += delta * n / total
                old["n"] = total
            else:
                aggregates[key] = {
                    "group": int(g),
                    "pattern": pat,
                    "n": n,
                    "mean": mean,
                    "scatter": scatter,
                }
        if len(aggregates) > cfg["max_missing_patterns"]:
            raise ValueError(
                "Too many missing patterns for exact aggregation; no pixels silently dropped. Inspect invalid data."
            )
    rows = list(aggregates.values())
    io.atomic_npz(
        path,
        group=np.array([r["group"] for r in rows], int),
        pattern=np.array([r["pattern"] for r in rows], "uint64"),
        n=np.array([r["n"] for r in rows], int),
        mean=np.array([r["mean"] for r in rows]),
        scatter=np.array([r["scatter"] for r in rows]),
    )
    io.write_json(meta, target)
    io.write_json(
        out / "coverage_report.json",
        {
            "roi_pixels": N,
            "represented_pixels": int(sum(r["n"] for r in rows)),
            "finite_training_observations": int(observed),
            "missing_patterns": len(rows),
            "subsampled": False,
            "note": "Exact count/mean/scatter aggregation for this Gaussian shared-covariance model; NOT replacing pixels by block averages.",
        },
    )
    print(
        "[EXACT STATISTICS] %d pixels, %d finite training observations, %d group/pattern records"
        % (N, observed, len(rows)),
        flush=True,
    )
    return rows
