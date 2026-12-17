import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", help="file keypoints.jsonl do pose_track.py tạo ra")
    p.add_argument("--id", type=int, required=True, help="track_id của người cần phân tích")
    p.add_argument("--hand", choices=["right", "left"], default="right", )
    p.add_argument("--conf", type=float, default=0.5,
                   )
    p.add_argument("--smooth", type=int, default=2,
                   )
    p.add_argument("--min-speed", type=float, default=0.05,
                   )
    p.add_argument("--min-gap", type=int, default=15,
                   )
    p.add_argument("--out", default="output", )
    return p.parse_args()


def get_point(keypoints, name):

    if name in keypoints:
        return keypoints[name]
    return keypoints.get(name.replace("wrist", "wirst"))


def elbow_angle(shoulder, elbow, wrist):

    v1 = (shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    v2 = (wrist[0] - elbow[0], wrist[1] - elbow[1])
    norm = math.hypot(*v1) * math.hypot(*v2)
    if norm == 0:
        return float("nan")
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))  # kẹp để tránh lỗi làm tròn


def moving_average(values, window):

    half = window // 2
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        chunk = values[max(0, i - half): i + half + 1]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out


def find_swings(speed, min_speed, min_gap):

    order = [i for i in np.argsort(-np.nan_to_num(speed, nan=-1)) if speed[i] >= min_speed]
    picked = []
    for i in order:
        if all(abs(i - j) >= min_gap for j in picked):
            picked.append(int(i))
    return sorted(picked)


def main():
    args = parse_args()
    path = Path(args.jsonl)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    side = args.hand
    shoulder_name, elbow_name, wrist_name = f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"

    records = {}      
    last_frame = 0
    fps = 30.0
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            last_frame = rec["frame"]
            if rec["frame"] > 0 and rec["time_s"] > 0:
                fps = rec["frame"] / rec["time_s"]
            for person in rec["people"]:
                if person["track_id"] == args.id:
                    records[rec["frame"]] = person
    n = last_frame + 1
    if not records:
        raise SystemExit(f"not found track_id={args.id} in file.")
    print(f"{n} frame, {fps:.1f} fps. Human ID {args.id} exists in {len(records)} frame.")

    angle = np.full(n, np.nan)
    wrist_xy = np.full((n, 2), np.nan)
    box_h = np.full(n, np.nan)
    for fr, person in records.items():
        s = get_point(person["keypoints"], shoulder_name)
        e = get_point(person["keypoints"], elbow_name)
        w = get_point(person["keypoints"], wrist_name)
        box_h[fr] = person["box"][3] - person["box"][1]
        if min(s[2], e[2], w[2]) < args.conf:
            continue  
        angle[fr] = elbow_angle(s, e, w)
        wrist_xy[fr] = (w[0], w[1])

    speed = np.full(n, np.nan)
    for fr in range(1, n):
        moved = np.hypot(*(wrist_xy[fr] - wrist_xy[fr - 1]))
        if np.isfinite(moved) and np.isfinite(box_h[fr - 1]):
            speed[fr] = moved / box_h[fr - 1]


    angle_s = moving_average(angle, args.smooth)
    speed_s = moving_average(speed, args.smooth)
    swings = find_swings(speed_s, args.min_speed, args.min_gap)

    stem = f"{path.stem.replace('_keypoints', '')}_id{args.id}"
    csv_path = out_dir / f"{stem}_angles.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s", "elbow_angle_deg", "wrist_speed_h_per_frame"])
        for fr in range(n):
            writer.writerow([fr, round(fr / fps, 4),
                             "" if np.isnan(angle_s[fr]) else round(angle_s[fr], 1),
                             "" if np.isnan(speed_s[fr]) else round(speed_s[fr], 4)])

    t = np.arange(n) / fps
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(t, angle_s, color="tab:blue")
    ax1.set_ylabel("elbow's angle (grad)")
    ax1.set_ylim(0, 190)
    ax2.plot(t, speed_s, color="tab:orange")
    ax2.axhline(args.min_speed, color="gray", linestyle=":", linewidth=1)
    ax2.set_ylabel("speed of wrist\n(human's height / frame)")
    ax2.set_xlabel("time (second)")
    for fr in swings:
        for ax in (ax1, ax2):
            ax.axvline(fr / fps, color="red", linestyle="--", alpha=0.5)
        ax2.text(fr / fps, speed_s[fr], f" f{fr}", color="red", fontsize=9, va="bottom")
    ax1.set_title(f"Human's id {args.id}, hand {'right' if side == 'right' else 'left'}")
    fig.tight_layout()
    png_path = out_dir / f"{stem}_angles.png"
    fig.savefig(png_path, dpi=130)


    valid = int(np.isfinite(angle).sum())
    print(f"useable Frame (3 reliable joints): {valid}/{len(records)}")
    print(f"found {len(swings)} swings (speed >= {args.min_speed}):")
    for fr in swings:
        lo, hi = max(0, fr - 8), min(n, fr + 9)
        window = angle_s[lo:hi]
        rng = (f"{np.nanmin(window):.0f}-{np.nanmax(window):.0f} grad"
               if np.isfinite(window).any() else "no data")
        print(f"  frame {fr:4d} ({fr / fps:5.2f}s) speed {speed_s[fr]:.3f}  elbow's angle surrounding: {rng}")
    print(f"saved: {csv_path}\n        {png_path}")


if __name__ == "__main__":
    main()