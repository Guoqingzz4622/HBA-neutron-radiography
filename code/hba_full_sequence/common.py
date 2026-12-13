# -*- coding: ascii -*-
from pathlib import Path
from contextlib import contextmanager
import csv, json, hashlib, re, datetime, os
import numpy as np
import tifffile
from PIL import Image, ImageDraw


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(clean(obj), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def atomic_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


@contextmanager
def lock(root):
    f = (Path(root) / "RUNNING.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            if f.seek(0, 2) == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RuntimeError("Another process owns the output lock.")
    try:
        yield
    finally:
        if os.name == "nt":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def files_and_times(cfg):
    folder = Path(cfg["input_dir"])
    files = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in [".tif", ".tiff"]],
        key=lambda p: [
            int(a) if a.isdigit() else a.lower() for a in re.split(r"(\d+)", p.name)
        ],
    )
    if len(files) != cfg["expected_frames"]:
        raise ValueError(
            "Expected %d frames; found %d." % (cfg["expected_frames"], len(files))
        )
    if cfg["times_file"]:
        time_path=Path(cfg['times_file'])
        with time_path.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.reader(f))
        if not rows:raise ValueError('Empty time CSV.')
        header=[v.strip().lower() for v in rows[0]]
        if 'time_seconds' in header:
            j=header.index('time_seconds')
            if 'frame' in header:
                k=header.index('frame')
                if [int(r[k]) for r in rows[1:] if r]!=list(range(1,len(files)+1)):
                    raise ValueError('Time CSV frame column must be 1..F in image-file order.')
            times=np.array([float(r[j]) for r in rows[1:] if r])
        else:
            times=np.array([float(r[0]) for r in rows if r])
        origin = "explicit time file (seconds)"
    else:
        hits = [
            re.search(r"(20\d{2}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", p.stem)
            for p in files
        ]
        if all(h is not None for h in hits):
            stamps = [
                datetime.datetime.strptime("_".join(h.groups()), "%Y-%m-%d_%H-%M-%S")
                for h in hits
            ]
            times = np.array([(s - stamps[0]).total_seconds() for s in stamps])
            origin = "filename timestamps (seconds)"
        elif any(h is not None for h in hits):
            raise ValueError("Only some filenames have timestamps; supply times_file.")
        else:
            if not cfg.get('allow_fixed_dt',False):
                raise ValueError('No acquisition timestamps in filenames. Supply TIMES_FILE in CONFIG.py; exposure time is not the frame interval.')
            dt=float(cfg['fallback_dt_seconds'])
            if not np.isfinite(dt) or dt<=0:raise ValueError('Explicit fixed interval must be positive.')
            times = np.arange(len(files)) * dt
            origin = "explicitly enabled fixed interval; not inferred from exposure"
    if (
        len(times) != len(files)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Times must be finite, strictly increasing and match frames.")
    return files, np.asarray(times, float), origin


def write_native(path, values, yy, xx, shape):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.tif")
    m = tifffile.memmap(tmp, shape=shape, dtype="float32")
    try:
        for y in range(0, shape[0], 128):
            m[y : y + 128] = np.nan
        m[yy, xx] = values
        m.flush()
    finally:
        m._mmap.close()
    del m
    os.replace(tmp, path)


def preview_loss(path, values, yy, xx, shape, limit, max_side, title):
    from matplotlib import colormaps

    table = (colormaps["RdBu_r"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    h, w = shape
    factor = min(1.0, max_side / max(h, w))
    oh = max(1, round(h * factor))
    ow = max(1, round(w * factor))
    rgb = np.full((oh, ow, 3), 255, np.uint8)
    ry = np.minimum(((np.arange(oh) + 0.5) * h / oh).astype(int), h - 1)
    rx = np.minimum(((np.arange(ow) + 0.5) * w / ow).astype(int), w - 1)
    starts = np.searchsorted(yy, ry, "left")
    ends = np.searchsorted(yy, ry, "right")
    for k, (a, b) in enumerate(zip(starts, ends)):
        if b == a:
            continue
        x = xx[a:b]
        i = np.searchsorted(x, rx)
        j = np.minimum(i, len(x) - 1)
        valid = (i < len(x)) & (x[j] == rx)
        v = values[a + j[valid]]
        finite = np.isfinite(v)
        target = np.flatnonzero(valid)[finite]
        rgb[k, target] = table[
            np.clip((v[finite] / limit + 1) * 127.5, 0, 255).astype(int)
        ]
    im = Image.fromarray(rgb)
    canvas = Image.new("RGB", (ow, oh + 70), "white")
    canvas.paste(im, (0, 50))
    d = ImageDraw.Draw(canvas)
    d.text((5, 4), title, fill="black")
    d.text(
        (5, 22),
        "Latent fixed-coordinate change; not calibrated ice amount",
        fill="black",
    )
    for x in range(ow):
        d.line((x, oh + 53, x, oh + 59), fill=tuple(table[min(255, int(x * 256 / ow))]))
    d.text((2, oh + 60), "-%g attenuation" % limit, fill="black")
    d.text((max(0, ow - 120), oh + 60), "+%g attenuation" % limit, fill="black")
    canvas.save(path)
    im.close()
    canvas.close()


def save_figure(fig,path,**kwargs):
    """Render and verify PNG bytes, then replace atomically; no partial final PNG."""
    from io import BytesIO
    buffer=BytesIO();fig.savefig(buffer,format='png',**kwargs);data=buffer.getvalue()
    with Image.open(BytesIO(data)) as im:im.verify()
    path=Path(path);tmp=path.with_suffix('.tmp.png');tmp.write_bytes(data);os.replace(tmp,path)
