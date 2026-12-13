"""Run the confirmed 40-frame imaging workflow, or check an existing run."""
import argparse
import csv
from datetime import datetime
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

INTERVALS = ((25, 28), (28, 32), (32, 36), (36, 40))
REGIONS = ("common", "right_checked")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_tables(frame_csv, change_csv, interval_csv):
    frames = rows(frame_csv)
    if [int(r["frame"]) for r in frames] != list(range(1, 41)):
        raise ValueError("Expected frame numbers 1..40 in frame_summary.csv")
    times = {int(r["frame"]): float(r["seconds"]) for r in frames}
    if not all(times[f] > times[f-1] for f in range(2,41)):
        raise ValueError("Frame times out of order")
    changes = rows(change_csv)
    observed = {(int(r["frame"]), r["region"]): r for r in changes}
    expected = {(f, region) for f in range(25,41) for region in REGIONS}
    if len(changes) != len(expected) or set(observed) != expected:
        raise ValueError("Missing or duplicated cumulative records")
    for (f, region), row in observed.items():
        n = int(row["pixels"])
        if float(row["seconds"]) != times[f] or n < 1 or n != int(observed[25,region]["pixels"]):
            raise ValueError(f"Times or common support changed at frame {f}")
    rates = rows(interval_csv)
    keys = {(int(r["start_frame"]),int(r["end_frame"]),r["region"]) for r in rates}
    if len(rates) != 8 or keys != {(a,b,k) for a,b in INTERVALS for k in REGIONS}:
        raise ValueError("Missing or duplicated interval records")
    for row in rates:
        a,b = int(row["start_frame"]),int(row["end_frame"])
        k = row["region"]
        dt = times[b] - times[a]
        if (float(row["start_seconds"]), float(row["end_seconds"]),float(row["duration_seconds"])) != (times[a],times[b],dt):
            raise ValueError(f"Interval timing mismatch: {a}-{b}")
        left,right = observed[a,k], observed[b,k]
        value = 100 * (float(right["mean_attenuation_decrease"]) - float(left["mean_attenuation_decrease"])) / dt
        if int(row["pixels"]) != int(left["pixels"]) or not isclose(value,float(row["mean_decrease_per_100s"]),rel_tol=1e-5,abs_tol=1e-7):
            raise ValueError(f"Interval values disagree with cumulative changes: {a}-{b}, {k}")


def verify(interval):
    change = interval.parent
    roi = change.parent
    check_tables(roi/"frame_summary.csv",change/"change_summary.csv",interval/"interval_summary.csv")
    products = [roi/"all_frames_QC.pdf",roi/"sample_surface.npz",roi/"sample_roi_comparison.png",
                roi/"baseline_orange_straight.tif", change/"internal_change.png", change/"delta_A25_minus_A40.tif",
                change/"mask_common.tif",change/"mask_right_checked.tif",interval/"interval_rates.png"]
    for f in range(1,41):
        products += [roi/"masks"/f"mask_{f:04d}.tif",roi/"sample_tiff"/f"sample_{f:04d}.tif"]
    products += [interval/f"rate_{a}_{b}_per100s.tif" for a,b in INTERVALS]
    for p in products:
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f"Missing or empty product: {p}")
    print("PASS: 40 frames, 16 late-stage frames, 4 intervals, 2 fixed supports.")
    print("ROI:", roi, "\nCumulative:", change, "\nInterval:", interval)


def fresh(out):
    from settings import SETTINGS
    from common import files_and_times
    from RUN_SAMPLE_ROI import make
    from RUN_INTERNAL_CHANGE_25_40 import run as cumulative
    from RUN_INTERVAL_RATES_25_40 import run as intervals

    files,times,_ = files_and_times(SETTINGS)
    if len(files) != 40:
        raise ValueError("This workflow expects 40 input frames.")
    root = out or Path(SETTINGS["output_dir"]).parent
    root = root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    final = root / ("imaging_40_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    with TemporaryDirectory(dir=root) as tmp:
        roi = Path(tmp)/"roi"
        roi.mkdir()
        print("1/3 Dynamic sample ROI",flush=True)
        make(files,times,list(range(1,41)),SETTINGS["roi_mask"],float(SETTINGS["transmission_scale"]),roi,
             (SETTINGS["pixel_size_y_mm"],SETTINGS["pixel_size_x_mm"]))
        change = roi/"internal_change_25_40"
        change.mkdir()
        print("2/3 Cumulative attenuation change",flush=True)
        cumulative(roi,change)
        interval = change/"interval_rates"
        interval.mkdir()
        print("3/3 Interval rates",flush=True)
        intervals(change,interval)
        check_tables(roi/"frame_summary.csv",change/"change_summary.csv",interval/"interval_summary.csv")
        roi.rename(final)
    return final/"internal_change_25_40"/"interval_rates"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify",type=Path,help="Existing folder containing interval_summary.csv")
    modes.add_argument("--run",action="store_true",help="Start a new run from the TIFFs specified by CONFIG.py")
    parser.add_argument("--out-parent",type=Path,help="Parent directory for a new run")
    args = parser.parse_args()
    if args.verify and args.out_parent:
        parser.error("--out-parent applies only to --run")
    verify(args.verify.resolve() if args.verify else fresh(args.out_parent))
