"""Stage 1: DeepPCB official split verification & step-by-step localization debugging.
Strictly inspects ONLY official trainval for error/margin diagnostics; official test is never tuned on.
Requires: opencv-python, numpy
"""
import argparse
import csv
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
MIDTERM_50 = {f"00041{i:03d}" for i in range(50)}


def imread_gray_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise ValueError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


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
        if img_id in records or len(cands)!=1:
            raise ValueError(f"Ambiguous ID {img_id}")
        if len(cands) == 1:
            ann = cands[0]
        else:
            ranked = sorted(cands, key=lambda p: len(set(p.parts) ^ set(temp.parts)))
            ann = ranked[0]
        group = next((p for p in temp.parts if p.startswith("group")), "unknown")
        records[img_id] = (temp, test, ann, group)
    return records


def find_split_file(root: Path, filename: str):
    for cand in [root / filename, root.parent / filename]:
        if cand.is_file():
            return cand
    found = list(root.rglob(filename))
    return found[0] if found else None


def parse_split_ids(path: Path):
    ids = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        first = line.split()[0]
        stem = Path(first).stem.replace("_test", "").replace("_temp", "")
        ids.append(stem)
    return ids


def read_gt(path: Path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        vals = list(map(int, line.replace(",", " ").split()))
        if len(vals) != 5:
            raise ValueError(f"Invalid GT line in {path}: {line}")
        boxes.append(tuple(vals))
    return boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def extract_boxes(mask, min_area=10, pad=0):
    h_img, w_img = mask.shape[:2]
    cnt, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if int(area) >= min_area:
            x1 = max(0, int(x) - pad)
            y1 = max(0, int(y) - pad)
            x2 = min(w_img, int(x + w) + pad)
            y2 = min(h_img, int(y + h) + pad)
            boxes.append((x1, y1, x2, y2, int(area)))
    return boxes


def make_panel(img_id, temp, test, diff, mask_raw, mask_oc, gt_boxes, pad_px=10):
    def to_bgr_titled(gray_or_bgr, title):
        im = cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR) if gray_or_bgr.ndim == 2 else gray_or_bgr.copy()
        cv2.rectangle(im, (0, 0), (im.shape[1], 28), (30, 30, 30), -1)
        cv2.putText(im, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return im

    # Panel 5: GT (Green) vs Raw Tight Boxes (Red)
    ov_raw = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
    raw_boxes = extract_boxes(mask_raw, min_area=10, pad=0)
    for x1, y1, x2, y2, _ in raw_boxes:
        cv2.rectangle(ov_raw, (x1, y1), (x2, y2), (0, 0, 255), 1)
    for x1, y1, x2, y2, cls in gt_boxes:
        cv2.rectangle(ov_raw, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(ov_raw, f"c{cls}", (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

    # Panel 6: GT (Green) vs Open+Close 3x3 + Pad Boxes (Cyan)
    ov_pad = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
    oc_pad_boxes = extract_boxes(mask_oc, min_area=10, pad=pad_px)
    for x1, y1, x2, y2, _ in oc_pad_boxes:
        cv2.rectangle(ov_pad, (x1, y1), (x2, y2), (255, 220, 0), 2)
    for x1, y1, x2, y2, cls in gt_boxes:
        cv2.rectangle(ov_pad, (x1, y1), (x2, y2), (0, 220, 0), 1)

    p1 = to_bgr_titled(temp, f"{img_id} | 1. Template")
    p2 = to_bgr_titled(test, "2. Test Image")
    p3 = to_bgr_titled(diff, "3. AbsDiff (T=40)")
    p4 = to_bgr_titled(mask_oc, "4. Binary + Open/Close 3x3")
    p5 = to_bgr_titled(ov_raw, f"5. GT(G) vs E1 Tight(R) [n={len(raw_boxes)}]")
    p6 = to_bgr_titled(ov_pad, f"6. GT(G) vs OC3+Pad{pad_px}(C) [n={len(oc_pad_boxes)}]")

    row1 = np.hstack([p1, p2, p3])
    row2 = np.hstack([p4, p5, p6])
    return np.vstack([row1, row2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Path to DeepPCB PCBData folder")
    ap.add_argument("--output", type=Path, default=Path("stage1_audit"))
    ap.add_argument("--threshold", type=int, default=40)
    ap.add_argument("--debug-count", type=int, default=5)
    args = ap.parse_args()

    records = collect_dataset(args.data)
    print(f"=== 1. Dataset Scan ===")
    print(f"Total paired (temp+test+txt) found on disk: {len(records)}")

    tv_file = find_split_file(args.data, "trainval.txt")
    te_file = find_split_file(args.data, "test.txt")
    if not tv_file or not te_file:
        raise FileNotFoundError(
            f"Could not find official trainval.txt / test.txt under {args.data} or its parent."
        )

    tv_raw = parse_split_ids(tv_file)
    te_raw = parse_split_ids(te_file)
    tv_ids = [i for i in tv_raw if i in records]
    te_ids = [i for i in te_raw if i in records]

    tv_set, te_set = set(tv_ids), set(te_ids)
    overlap = tv_set & te_set
    if overlap or len(tv_set)!=1000 or len(te_set)!=500 or len(tv_raw)!=1000 or len(te_raw)!=500:
        raise ValueError("Expected 1000/500 distinct, complete, disjoint official IDs")
    mid_in_tv = sorted(MIDTERM_50 & tv_set)
    mid_in_te = sorted(MIDTERM_50 & te_set)
    mid_other = sorted(MIDTERM_50 - tv_set - te_set)

    tv_groups = sorted({records[i][3] for i in tv_ids})
    te_groups = sorted({records[i][3] for i in te_ids})

    print(f"Official trainval.txt: {len(tv_raw)} listed, {len(tv_ids)} matched on disk")
    print(f"Official test.txt:     {len(te_raw)} listed, {len(te_ids)} matched on disk")
    print(f"Overlap (trainval & test): {len(overlap)}")
    print(f"Midterm 50 (00041000..00041049) location -> trainval: {len(mid_in_tv)}, test: {len(mid_in_te)}, missing: {len(mid_other)}")
    print(f"Groups in trainval ({len(tv_groups)}): {tv_groups}")
    print(f"Groups in test     ({len(te_groups)}): {te_groups}")
    print(f"Shared groups between trainval and test: {sorted(set(tv_groups) & set(te_groups))}")

    splits_dir = args.output / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "official_trainval_ids.txt").write_text("\n".join(tv_ids) + "\n", encoding="utf-8")
    (splits_dir / "official_test_ids.txt").write_text("\n".join(te_ids) + "\n", encoding="utf-8")
    if mid_in_te:
        te_clean = [i for i in te_ids if i not in MIDTERM_50]
        (splits_dir / "official_test_excl_midterm50_ids.txt").write_text("\n".join(te_clean) + "\n", encoding="utf-8")
        print(f"NOTE: Saved official_test_excl_midterm50_ids.txt ({len(te_clean)} images)")

    # 2. Diagnostics strictly on official_trainval ONLY
    print(f"\n=== 2. Diagnostics on official_trainval ONLY ({len(tv_ids)} images) ===")
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gt_rows = []
    shifts = []
    class_stats = defaultdict(lambda: {"total": 0, "has_raw_fg": 0, "has_oc3_fg": 0, "margins_oc3": [], "tight_ious": []})

    for idx, img_id in enumerate(tv_ids):
        temp_p, test_p, ann_p, group = records[img_id]
        temp = imread_gray_unicode(temp_p)
        test = imread_gray_unicode(test_p)
        if idx < 100:
            (dx, dy), _ = cv2.phaseCorrelate(temp.astype(np.float32), test.astype(np.float32))
            shifts.append((abs(dx), abs(dy)))

        diff = cv2.absdiff(temp, test)
        _, mask_raw = cv2.threshold(diff, args.threshold, 255, cv2.THRESH_BINARY)
        mask_oc3 = cv2.morphologyEx(cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel3), cv2.MORPH_CLOSE, kernel3)

        gts = read_gt(ann_p)
        h_img, w_img = mask_raw.shape
        for gx1, gy1, gx2, gy2, cls in gts:
            cx1, cy1 = max(0, gx1), max(0, gy1)
            cx2, cy2 = min(w_img, gx2), min(h_img, gy2)
            roi_raw = mask_raw[cy1:cy2, cx1:cx2]
            roi_oc3 = mask_oc3[cy1:cy2, cx1:cx2]

            raw_px = int((roi_raw == 255).sum())
            oc3_px = int((roi_oc3 == 255).sum())

            cs = class_stats[cls]
            cs["total"] += 1
            if raw_px > 0:
                cs["has_raw_fg"] += 1
            if oc3_px > 0:
                cs["has_oc3_fg"] += 1

            ys, xs = np.where(roi_oc3 == 255)
            if len(xs) > 0:
                ml = int(xs.min())
                mt = int(ys.min())
                mr = int((cx2 - cx1 - 1) - xs.max())
                mb = int((cy2 - cy1 - 1) - ys.max())
                tx1, ty1 = cx1 + ml, cy1 + mt
                tx2, ty2 = cx1 + int(xs.max()) + 1, cy1 + int(ys.max()) + 1
                t_iou = iou((gx1, gy1, gx2, gy2), (tx1, ty1, tx2, ty2))
                cs["margins_oc3"].extend([ml, mt, mr, mb])
                cs["tight_ious"].append(t_iou)
            else:
                ml = mt = mr = mb = -1
                t_iou = 0.0

            gt_rows.append(dict(
                image_id=img_id, group=group, class_id=cls, class_name=CLASS_NAMES[cls],
                gt_w=gx2 - gx1, gt_h=gy2 - gy1, raw_fg_px=raw_px, oc3_fg_px=oc3_px,
                margin_l=ml, margin_t=mt, margin_r=mr, margin_b=mb, within_gt_tight_iou=round(t_iou, 4)
            ))

    max_dx = max(s[0] for s in shifts) if shifts else 0.0
    max_dy = max(s[1] for s in shifts) if shifts else 0.0
    med_dx = float(np.median([s[0] for s in shifts])) if shifts else 0.0
    med_dy = float(np.median([s[1] for s in shifts])) if shifts else 0.0
    print(f"Alignment check (first 100 trainval pairs): median |dx|={med_dx:.3f}, |dy|={med_dy:.3f}; max |dx|={max_dx:.3f}, |dy|={max_dy:.3f}")

    total_gt = sum(v["total"] for v in class_stats.values())
    total_raw_fg = sum(v["has_raw_fg"] for v in class_stats.values())
    total_oc3_fg = sum(v["has_oc3_fg"] for v in class_stats.values())
    all_margins = [m for v in class_stats.values() for m in v["margins_oc3"]]
    all_tight_ious = [u for v in class_stats.values() for u in v["tight_ious"]]

    p25, p50, p75 = np.percentile(all_margins, [25, 50, 75]) if all_margins else (0, 0, 0)
    print(f"Total GT boxes in trainval: {total_gt}")
    print(f"GT boxes containing raw (D>{args.threshold}) fg pixels: {total_raw_fg}/{total_gt} ({total_raw_fg/total_gt:.2%})")
    print(f"GT boxes containing OC3 fg pixels:            {total_oc3_fg}/{total_gt} ({total_oc3_fg/total_gt:.2%})")
    print(f"All 4-side margins (OC3 inside GT): median={p50:.1f}px, IQR=[{p25:.1f}, {p75:.1f}]px, mean={np.mean(all_margins):.2f}px")
    print(f"Within-GT foreground tight IoU (nonempty only): median={np.median(all_tight_ious):.3f}, % >= 0.33: {np.mean([u >= 0.33 for u in all_tight_ious]):.2%}")

    print("\nClass-wise breakdown (trainval):")
    print(f"{'Class':<16} {'GT':>5} {'RawFG%':>8} {'OC3FG%':>8} {'MedMargin':>10} {'MedTightIoU':>12} {'Tight>=0.33':>12}")
    for cls in sorted(CLASS_NAMES):
        cs = class_stats[cls]
        n = cs["total"]
        if n == 0:
            continue
        med_m = float(np.median(cs["margins_oc3"])) if cs["margins_oc3"] else -1
        med_u = float(np.median(cs["tight_ious"])) if cs["tight_ious"] else 0
        ge33 = float(np.mean([u >= 0.33 for u in cs["tight_ious"]])) if cs["tight_ious"] else 0
        print(f"{CLASS_NAMES[cls]:<16} {n:>5} {cs['has_raw_fg']/n:>7.2%} {cs['has_oc3_fg']/n:>7.2%} {med_m:>9.1f}px {med_u:>12.3f} {ge33:>11.2%}")

    # Save CSV
    csv_path = args.output / "trainval_gt_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gt_rows[0].keys()))
        w.writeheader()
        w.writerows(gt_rows)

    # 3. Generate 5 visual debug panels from official_trainval
    panels_dir = args.output / "debug_panels"
    selected = []
    if "00041000" in tv_set:
        selected.append("00041000")
    # Pick remaining evenly spaced across trainval
    step = max(1, len(tv_ids) // args.debug_count)
    for i in range(0, len(tv_ids), step):
        cand = tv_ids[i]
        if cand not in selected:
            selected.append(cand)
        if len(selected) >= args.debug_count:
            break

    pad_est = max(0, int(round(p50)))
    for img_id in selected:
        temp_p, test_p, ann_p, _ = records[img_id]
        temp = imread_gray_unicode(temp_p)
        test = imread_gray_unicode(test_p)
        diff = cv2.absdiff(temp, test)
        _, mask_raw = cv2.threshold(diff, args.threshold, 255, cv2.THRESH_BINARY)
        mask_oc3 = cv2.morphologyEx(cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel3), cv2.MORPH_CLOSE, kernel3)
        gts = read_gt(ann_p)
        panel = make_panel(img_id, temp, test, diff, mask_raw, mask_oc3, gts, pad_px=pad_est)
        imwrite_unicode(panels_dir / f"{img_id}_debug_panel.png", panel)

    print(f"\n=== 3. Outputs Saved ===")
    print(f"Splits:       {splits_dir.resolve()}")
    print(f"Diagnostics:  {csv_path.resolve()}")
    print(f"Debug panels: {panels_dir.resolve()} ({len(selected)} images: {selected}, pad={pad_est}px)")


if __name__ == "__main__":
    main()