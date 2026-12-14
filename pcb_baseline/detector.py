"""Trusted local seed 42 only. No weight download or browser upload."""
import csv
import io
import json
import threading
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "seed42"
NAMES = ["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole"]


def threshold(meta, raw):
    record = json.loads(meta)
    if record.get("smoke") is not False or record.get("seed") != 42:
        raise ValueError("需要正式 seed42 訓練紀錄")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    grid = [(float(r["f1"]), float(r["conf"])) for r in rows]
    if sorted(x for _, x in grid) != [.01] + [i/100 for i in range(5,96,5)]:
        raise ValueError("驗證集門檻表不完整")
    if not all(0 <= f <= 1 for f, _ in grid):
        raise ValueError("無效的驗證 F1")
    return max(grid)[1]


def config():
    path = MODEL / "best.pt"
    conf = threshold((MODEL/"finished.json").read_bytes(),
                     (MODEL/"validation_thresholds.csv").read_bytes())
    return str(path), path.stat().st_mtime_ns, conf


def load(path, modified):
    from ultralytics import YOLO
    net = YOLO(path)
    if net.task != "detect" or [net.names[i] for i in range(len(net.names))] != NAMES:
        raise ValueError("模型不符合 DeepPCB 六類順序")
    return net, threading.Lock()


def infer(resource, gray, conf):
    net, lock = resource
    with lock:
        out = net.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), conf=.01,
                          iou=.7, agnostic_nms=True, max_det=300, imgsz=640,
                          device="cpu", verbose=False)[0]
        return [p for p in out.boxes.data.cpu().tolist() if p[4] >= conf]
