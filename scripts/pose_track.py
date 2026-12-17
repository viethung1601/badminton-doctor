import argparse
import torch
import cv2
import json
from ultralytics import YOLO
from pathlib import Path

KEYPOINT_NAMES = [
  "nose", "left_eye", "right_eye", "left_ear", "right_ear",
  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
  "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]

def parse_args():
  p = argparse.ArgumentParser(description="YOLO-pose + tracking for badminton video")
  p.add_argument("video", help="path to input video")
  p.add_argument("--model", default="yolo11m-pose.pt")
  p.add_argument("--tracker", default="bytetrack.yaml")
  p.add_argument("--conf", type=float, default=0.3)
  p.add_argument("--imgsz", type=int, default=640)
  p.add_argument("--out", default="output")

  return p.parse_args()

def main():
  args = parse_args()
  video = Path(args.video)
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)

  device = 0 if torch.cuda.is_available() else "cpu"

  cap = cv2.VideoCapture(str(video))
  if not cap.isOpened():
    raise SystemExit(f"can not open video: {video}")
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  cap.release()
  print(f"Video: {width}x{height}, {fps: .1f} fps, {total} frames")

  model = YOLO(args.model)

  writer = cv2.VideoWriter(
    str(out_dir / f"{video.stem}_pose.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width,height),
  )

  jsonl = open(out_dir / f"{video.stem}_keypoints.jsonl", "w", encoding="utf-8")

  results = model.track(
    source=str(video),
    stream=True,
    persist=True,
    tracker=args.tracker,
    conf=args.conf,
    imgsz=args.imgsz,
    device=device,
    verbose=False,
  )

  for frame_idx, r in enumerate(results):
    people = []

    if r.boxes is not None and r.keypoints is not None and len(r.boxes) > 0:
      if r.boxes.id is not None:
        ids = r.boxes.id.int().cpu().tolist()
      else:
        ids = [None] * len(r.boxes)

      boxes = r.boxes.xyxy.cpu().tolist()
      kxy = r.keypoints.xy.cpu().tolist()
      kconf = r.keypoints.conf.cpu().tolist()

      for i, track_id in enumerate(ids):
        keypoints = {
          name: [round(kxy[i][k][0], 1), round(kxy[i][k][1], 1), round(kconf[i][k], 3)]
          for k, name in enumerate(KEYPOINT_NAMES)
        }
        people.append({
          "track_id": track_id,
          "box": [round(v,1) for v in boxes[i]],
          "keypoints": keypoints, 
        })

    record = {"frame": frame_idx, "time_s": round(frame_idx / fps, 4), "people": people}
    jsonl.write(json.dumps(record) + "\n")

    writer.write(r.plot())


    if frame_idx % 50 == 0:
      print(f" frame {frame_idx}/{total}, {len(people)} people")
  
  writer.release()
  jsonl.close()
  print(f" done. Result in: {out_dir.resolve()}")


if __name__ == "__main__":
  main()
  


