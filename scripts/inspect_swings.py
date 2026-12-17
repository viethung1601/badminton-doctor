"""
Bước 3 (bản 2): Phát hiện cú vung theo CỤM, chọn frame chạm cầu, trích đặc trưng + cắt ảnh.

Khác bản 1:
  - Tìm cực đại cục bộ thay vì chọn tham lam theo thứ hạng tốc độ (không còn bỏ sót cú gần nhau).
  - Gộp các đỉnh gần nhau thành MỘT cú vung (lấy đà / chạm cầu / theo đà không bị đếm 3 lần).
  - Trong mỗi cụm, chọn frame có tốc độ cao nhất làm thời điểm chạm cầu.
  - Kiểm tra độ tin cậy tại chính frame chạm cầu.
  - Cờ 'angle_ok': góc khuỷu chỉ đáng tin khi foreshorten nằm trong 0.7-1.3.

Đầu ra (trong thư mục --out):
  <ten>_id<ID>_swings.csv        mỗi dòng = 1 cú vung, cột 'label' để trống cho bạn điền
  <ten>_id<ID>_swing_f<NNN>.jpg  dải 5 ảnh quanh frame chạm cầu

Cách chạy:
  python inspect_swings.py keypoints.jsonl --video goc.mp4 --id 1
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

FORE_MIN, FORE_MAX = 0.7, 1.3   # ngoài khoảng này, tay chĩa về/ra xa camera -> góc 2D sai


def parse_args():
    p = argparse.ArgumentParser(description="Phát hiện cú vung theo cụm và trích đặc trưng")
    p.add_argument("jsonl", help="file keypoints.jsonl")
    p.add_argument("--video", required=True, help="video để cắt ảnh")
    p.add_argument("--id", type=int, required=True, help="track_id cần phân tích")
    p.add_argument("--hand", choices=["right", "left"], default="right")
    p.add_argument("--conf", type=float, default=0.5,
                   help="ngưỡng tin cậy của khớp khi tính tốc độ")
    p.add_argument("--smooth", type=int, default=3, help="số frame làm mượt, số lẻ")
    p.add_argument("--min-speed", type=float, default=0.05, help="ngưỡng tốc độ của một đỉnh")
    p.add_argument("--cluster-gap", type=int, default=15,
                   help="hai đỉnh cách nhau <= số frame này MỚI CÓ THỂ thuộc cùng một cú vung")
    p.add_argument("--valley", type=float, default=0.7,
                   help="gộp hai đỉnh chỉ khi tốc độ giữa chúng không tụt dưới tỉ lệ này "
                        "so với đỉnh thấp hơn (0.7 = tụt quá 30%% thì tách thành hai cú)")
    p.add_argument("--out", default="output")
    return p.parse_args()


def kp(keypoints, name):
    """Lấy [x, y, conf]; chấp nhận cả lỗi chính tả 'wirst'."""
    return keypoints.get(name) or keypoints.get(name.replace("wrist", "wirst"))


def angle_at(a, b, c):
    """Góc tại đỉnh b, giữa hai cạnh b->a và b->c (độ)."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return float("nan")
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def moving_average(values, window):
    half = window // 2
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        chunk = values[max(0, i - half): i + half + 1]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out


def local_peaks(speed, min_speed):
    """Mọi frame cao hơn frame liền trước và liền sau, và vượt ngưỡng.
    Khác bản 1: không loại đỉnh nào vì ở gần đỉnh khác."""
    peaks = []
    for i in range(1, len(speed) - 1):
        a, b, c = speed[i - 1], speed[i], speed[i + 1]
        if np.isfinite(b) and b >= min_speed and b >= np.nan_to_num(a) and b > np.nan_to_num(c):
            peaks.append(i)
    return peaks


def cluster_peaks(peaks, speed, gap, valley_ratio):
    """Gộp hai đỉnh liền nhau thành một cú vung khi CẢ HAI điều kiện đúng:
      - chúng cách nhau <= gap frame, VÀ
      - tốc độ giữa chúng không tụt sâu (không có thung lũng).
    Điều kiện thứ hai tránh việc nhiều cú đánh liên tiếp bị nối thành một chuỗi dài."""
    if not peaks:
        return []
    clusters = [[peaks[0]]]
    for prev, cur in zip(peaks, peaks[1:]):
        between = speed[prev + 1:cur]
        floor = np.nanmin(between) if np.isfinite(between).any() else 0.0
        same_swing = (cur - prev <= gap
                      and floor >= valley_ratio * min(speed[prev], speed[cur]))
        if same_swing:
            clusters[-1].append(cur)
        else:
            clusters.append([cur])
    return clusters


def main():
    args = parse_args()
    path, out_dir = Path(args.jsonl), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    side = args.hand

    # (1) Đọc dữ liệu của một người.
    people, fps, last = {}, 30.0, 0
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        last = rec["frame"]
        if rec["frame"] and rec["time_s"]:
            fps = rec["frame"] / rec["time_s"]
        for person in rec["people"]:
            if person["track_id"] == args.id:
                people[rec["frame"]] = person
    n = last + 1
    if not people:
        raise SystemExit(f"Không thấy track_id={args.id}")

    # (2) Tốc độ cổ tay theo frame.
    wrist = np.full((n, 2), np.nan)
    box_h = np.full(n, np.nan)
    for fr, p in people.items():
        w = kp(p["keypoints"], f"{side}_wrist")
        box_h[fr] = p["box"][3] - p["box"][1]
        if w[2] >= args.conf:
            wrist[fr] = (w[0], w[1])
    speed = np.full(n, np.nan)
    for fr in range(1, n):
        d = np.hypot(*(wrist[fr] - wrist[fr - 1]))
        if np.isfinite(d) and np.isfinite(box_h[fr - 1]):
            speed[fr] = d / box_h[fr - 1]
    speed_s = moving_average(speed, args.smooth)

    # (3) Đỉnh -> cụm -> frame chạm cầu (tốc độ cao nhất trong cụm).
    peaks = local_peaks(speed_s, args.min_speed)
    clusters = cluster_peaks(peaks, speed_s, args.cluster_gap, args.valley)
    print(f"{n} frame, {fps:.1f} fps. {len(peaks)} đỉnh -> {len(clusters)} cú vung.")

    # (4) Đặc trưng tại frame chạm cầu của mỗi cụm.
    rows = []
    for cluster in clusters:
        fr = max(cluster, key=lambda i: speed_s[i])   # frame chạm cầu
        p = people.get(fr)
        if p is None:
            continue
        k = p["keypoints"]
        sh, el, wr = kp(k, f"{side}_shoulder"), kp(k, f"{side}_elbow"), kp(k, f"{side}_wrist")
        h = p["box"][3] - p["box"][1]

        upper = math.hypot(sh[0] - el[0], sh[1] - el[1])
        fore = math.hypot(wr[0] - el[0], wr[1] - el[1])
        ratio = fore / upper if upper else float("nan")
        angle = angle_at(sh, el, wr)
        angle_ok = np.isfinite(ratio) and FORE_MIN <= ratio <= FORE_MAX

        # Hướng cổ tay đi, lấy qua cả cụm để ít phụ thuộc vào một frame lẻ.
        a, b = max(0, min(cluster) - 2), min(n - 1, max(cluster) + 2)
        dx = (wrist[b][0] - wrist[a][0]) / h if np.isfinite(wrist[a][0]) and np.isfinite(wrist[b][0]) else float("nan")
        dy = (wrist[b][1] - wrist[a][1]) / h if np.isfinite(wrist[a][1]) and np.isfinite(wrist[b][1]) else float("nan")

        rows.append({
            "frame": fr,
            "time_s": round(fr / fps, 2),
            "n_peaks": len(cluster),                      # cụm gồm mấy đỉnh
            "peaks": "|".join(str(i) for i in cluster),   # để đối chiếu khi xem video
            "speed": round(float(speed_s[fr]), 3),
            "elbow_angle": round(angle) if np.isfinite(angle) else "",
            "angle_ok": int(angle_ok),                    # 0 = đừng tin góc ở dòng này
            "wrist_above_shoulder": round((sh[1] - wr[1]) / h, 3),
            "wrist_dx": round(dx, 3) if np.isfinite(dx) else "",
            "wrist_dy": round(dy, 3) if np.isfinite(dy) else "",
            "foreshorten": round(ratio, 2) if np.isfinite(ratio) else "",
            "conf_wrist": wr[2],
            "conf_ok": int(wr[2] >= args.conf),           # 0 = cổ tay ở frame này không đáng tin
            "label": "",
            "note": "",
        })

    # (5) Lưu CSV.
    stem = f"{path.stem.replace('_keypoints', '')}_id{args.id}"
    csv_path = out_dir / f"{stem}_swings.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # (6) Dải 5 ảnh quanh frame chạm cầu.
    cap = cv2.VideoCapture(args.video)
    for row in rows:
        fr = row["frame"]
        strip = []
        for offset in (-4, -2, 0, 2, 4):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fr + offset))
            ok, img = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = people[fr]["box"]
            pad = (x2 - x1) * 0.5
            x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            x2, y2 = int(min(img.shape[1], x2 + pad)), int(min(img.shape[0], y2 + pad))
            crop = cv2.resize(img[y1:y2, x1:x2], (260, 360))
            tag = f"f{fr + offset}" + (" <<" if offset == 0 else "")
            cv2.putText(crop, tag, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            strip.append(crop)
        if strip:
            cv2.imwrite(str(out_dir / f"{stem}_swing_f{fr:03d}.jpg"), np.hstack(strip))
    cap.release()

    merged = sum(1 for r in rows if r["n_peaks"] > 1)
    print(f"{merged}/{len(rows)} cú vung được gộp từ nhiều đỉnh.")
    print(f"Góc không đáng tin: {sum(1 for r in rows if not r['angle_ok'])}/{len(rows)}")
    print(f"Cổ tay không đáng tin: {sum(1 for r in rows if not r['conf_ok'])}/{len(rows)}")
    print(f"Đã lưu {csv_path} và {len(rows)} dải ảnh trong {out_dir}")


if __name__ == "__main__":
    main()