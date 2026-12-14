"""Stage 2: Reproducible E1-E6 experiments on official trainval (1,000 pairs)
Test comparison deferred to Stage 4.
Requires: opencv-python, numpy
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

CLASS_NAMES = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "spurious_copper",
    6: "pin_hole",
}


def imread_gray_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def collect_dataset(root: Path):
    annotations = defaultdict(list)
    for txt in root.rglob("*.txt"):
        if txt.stem.isdigit():
            annotations[txt.stem].append(txt)
    records = {}
    for temp in sorted(root.rglob("*_temp.jpg")):
        test = temp.with_name(temp.name.replace("_temp.jpg", "_test.jpg"))
        if not test.is_file():
            continue
        img_id = temp.name.removesuffix("_temp.jpg")
        cands = annotations.get(img_id, [])
        if not cands:
            continue
        ann = cands[0] if len(cands) == 1 else sorted(cands, key=lambda p: len(set(p.parts) ^ set(temp.parts)))[0]
        records[img_id] = (temp, test, ann)
    return records


def load_ids(path: Path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")]


def read_gt(path: Path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            vals = list(map(int, line.replace(",", " ").split()))
            boxes.append(tuple(vals))
    return boxes


def detect_defects(temp, test, threshold=40, min_area=10, blur=0, morph_mode="none", morph_k=0, box_pad=0):
    a, b = temp, test
    if blur > 0:
        a = cv2.GaussianBlur(a, (blur, blur), 0)
        b = cv2.GaussianBlur(b, (blur, blur), 0)
    diff = cv2.absdiff(a, b)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    if morph_mode != "none" and morph_k > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_k, morph_k))
        if morph_mode == "open":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        elif morph_mode == "close":
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif morph_mode == "open_close":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        else:
            raise ValueError(f"Unknown morph_mode: {morph_mode}")

    h_img, w_img = mask.shape[:2]
    cnt, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if int(area) >= min_area:
            x1 = max(0, int(x) - box_pad)
            y1 = max(0, int(y) - box_pad)
            x2 = min(w_img, int(x + w) + box_pad)
            y2 = min(h_img, int(y + h) + box_pad)
            boxes.append((x1, y1, x2, y2))
    return boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_one_to_one(pred, gt, iou_thr=0.33):
    opts = sorted(((iou(p, g[:4]), pi, gi) for pi, p in enumerate(pred) for gi, g in enumerate(gt)), reverse=True)
    used_p, used_g = set(), set()
    for score, pi, gi in opts:
        if score < iou_thr:
            break
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
    return len(used_g), len(pred) - len(used_p), len(gt) - len(used_g), used_g


def run_config(dataset_cache, cfg, iou_thr=0.33):
    tp = fp = fn = 0
    by_cls = {c: [0, 0] for c in CLASS_NAMES}
    elapsed_ms = 0.0
    for _, temp, test, gt in dataset_cache:
        t0 = time.perf_counter()
        pred = detect_defects(
            temp, test,
            threshold=cfg["threshold"],
            min_area=cfg["min_area"],
            blur=cfg["blur"],
            morph_mode=cfg["morph_mode"],
            morph_k=cfg["morph_k"],
            box_pad=cfg["box_pad"],
        )
        elapsed_ms += (time.perf_counter()-t0)*1000
        t, f, n, matched_g = match_one_to_one(pred, gt, iou_thr)
        tp += t
        fp += f
        fn += n
        for gi, g in enumerate(gt):
            by_cls[g[4]][1] += 1
            if gi in matched_g:
                by_cls[g[4]][0] += 1

    n_imgs = len(dataset_cache)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    summary_row = dict(
        exp_id=cfg["exp_id"],
        split=cfg["split"],
        threshold=cfg["threshold"],
        min_area=cfg["min_area"],
        blur=cfg["blur"],
        morph_mode=cfg["morph_mode"],
        morph_k=cfg["morph_k"],
        box_pad=cfg["box_pad"],
        images=n_imgs,
        gt_boxes=tp + fn,
        pred_boxes=tp + fp,
        TP=tp,
        FP=fp,
        FN=fn,
        avg_fp_per_img=round(fp / n_imgs, 2),
        precision=round(prec, 6),
        recall=round(rec, 6),
        f1=round(f1, 6),
        avg_ms_per_img=round(elapsed_ms / n_imgs, 2),
    )
    cls_rows = []
    for c in sorted(CLASS_NAMES):
        hits, total = by_cls[c]
        cls_rows.append(dict(
            exp_id=cfg["exp_id"],
            split=cfg["split"],
            class_id=c,
            class_name=CLASS_NAMES[c],
            gt_boxes=total,
            matched=hits,
            recall=round(hits / total, 6) if total else 0.0,
        ))
    return summary_row, cls_rows


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=Path("stage1_audit/splits"))
    ap.add_argument("--output", type=Path, default=Path("stage2_experiments"))
    ap.add_argument("--iou", type=float, default=0.33)
    ap.add_argument("--pad", type=int, default=10, help="Margin alignment padding from Stage 1 trainval median")
    args = ap.parse_args()

    records = collect_dataset(args.data)
    tv_ids = load_ids(args.splits_dir / "official_trainval_ids.txt")


    print(f"Loading official_trainval ({len(tv_ids)} images) into memory...")
    tv_cache = [(i, imread_gray_unicode(records[i][0]), imread_gray_unicode(records[i][1]), read_gt(records[i][2])) for i in tv_ids]

    pad = args.pad
    # Define systematic experiments on official_trainval
    configs = [
        # --- Before debugging (tight box, pad=0) baseline references ---
        dict(exp_id="E1_pad0_tight",   split="trainval", threshold=40, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=0),
        dict(exp_id="E2_pad0_tight",   split="trainval", threshold=40, min_area=10, blur=3, morph_mode="none",       morph_k=0, box_pad=0),
        dict(exp_id="E3_pad0_tight",   split="trainval", threshold=40, min_area=10, blur=3, morph_mode="open_close", morph_k=3, box_pad=0),
        # --- After debugging (margin-aligned box, pad=10) E1-E3 ---
        dict(exp_id="E1_pad10",        split="trainval", threshold=40, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E2_pad10",        split="trainval", threshold=40, min_area=10, blur=3, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E3_pad10",        split="trainval", threshold=40, min_area=10, blur=3, morph_mode="open_close", morph_k=3, box_pad=pad),
        # --- E4: Threshold sweep (pad=10, blur=0, morph=none, min_area=10) ---
        dict(exp_id="E4_T20",          split="trainval", threshold=20, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T30",          split="trainval", threshold=30, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T40",          split="trainval", threshold=40, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T50",          split="trainval", threshold=50, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T60",          split="trainval", threshold=60, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T80",         split="trainval", threshold=80,min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E4_T100",         split="trainval", threshold=100,min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        # --- E5: Min-area sweep (pad=10, T=30, blur=0, morph=none) ---
        dict(exp_id="E5_area10",       split="trainval", threshold=30, min_area=10, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E5_area20",       split="trainval", threshold=30, min_area=20, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E5_area30",       split="trainval", threshold=30, min_area=30, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E5_area50",       split="trainval", threshold=30, min_area=50, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        dict(exp_id="E5_area80",       split="trainval", threshold=30, min_area=80, blur=0, morph_mode="none",       morph_k=0, box_pad=pad),
        # --- E6: Controlled morphology mode & kernel (pad=10, T=30, blur=0, min_area=10 & 30) ---
        dict(exp_id="E6_open3_a10",    split="trainval", threshold=30, min_area=10, blur=0, morph_mode="open",       morph_k=3, box_pad=pad),
        dict(exp_id="E6_close3_a10",   split="trainval", threshold=30, min_area=10, blur=0, morph_mode="close",      morph_k=3, box_pad=pad),
        dict(exp_id="E6_oc3_a10",      split="trainval", threshold=30, min_area=10, blur=0, morph_mode="open_close", morph_k=3, box_pad=pad),
        dict(exp_id="E6_oc3_a30",      split="trainval", threshold=30, min_area=30, blur=0, morph_mode="open_close", morph_k=3, box_pad=pad),
        dict(exp_id="E6_oc5_a30",      split="trainval", threshold=30, min_area=30, blur=0, morph_mode="open_close", morph_k=5, box_pad=pad),
    ]

    tv_summary, tv_cls = [], []
    print(f"\n{'EXP_ID':<16} {'TP':>5} {'FP':>6} {'FN':>5} {'FP/img':>7} {'Prec':>8} {'Recall':>8} {'F1':>8} {'ms/img':>7}")
    print("-" * 82)
    for cfg in configs:
        srow, crows = run_config(tv_cache, cfg, args.iou)
        tv_summary.append(srow)
        tv_cls.extend(crows)
        print(f"{srow['exp_id']:<16} {srow['TP']:>5} {srow['FP']:>6} {srow['FN']:>5} {srow['avg_fp_per_img']:>7.2f} {srow['precision']*100:>7.2f}% {srow['recall']*100:>7.2f}% {srow['f1']*100:>7.2f}% {srow['avg_ms_per_img']:>7.2f}")

    write_csv(args.output / "trainval_summary.csv", tv_summary)
    write_csv(args.output / "trainval_class_recall.csv", tv_cls)

    # Select best config strictly on trainval (highest F1)
    best_idx = max(range(len(tv_summary)), key=lambda k: tv_summary[k]["f1"])
    best_cfg = dict(configs[best_idx])
    print(f"\n>>> Best frozen config selected on official_trainval: {best_cfg['exp_id']} (F1={tv_summary[best_idx]['f1']*100:.2f}%)")



if __name__ == "__main__":
    main()
