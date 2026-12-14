"""Stage 3 Deepening Part 1 (STRICTLY official_trainval ONLY, zero test leakage):
  (A) Full trainval (1,000 images) absdiff grayscale histogram (explains E4 T=40..100 plateau).
  (B) Full trainval residual shift scan via Hanning-windowed Phase Correlation.
  (C) Controlled V2 ablation on trainval:
      - Residual integer-shift alignment (aligning template -> test so GT stays exact)
      - Kernel shape (Rect 3x3 vs Ellipse 5x5 vs Rect 5x5)
      - Distance-transform thickness + aspect-ratio geometric filtering
      - Nearby candidate box merging (Chapter 6 commitment)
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
        raise ValueError(f"Failed to read: {path}")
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
            boxes.append(tuple(map(int, line.replace(",", " ").split())))
    return boxes


from core import detect_v2, align_temp_to_test, match_one_to_one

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
    ap.add_argument("--output", type=Path, default=Path("stage3_v2_explore"))
    ap.add_argument("--iou", type=float, default=0.33)
    args = ap.parse_args()

    records = collect_dataset(args.data)
    tv_ids = load_ids(args.splits_dir / "official_trainval_ids.txt")
    print(f"Loading official_trainval ({len(tv_ids)} images)...")
    raw_cache = [(i, imread_gray_unicode(records[i][0]), imread_gray_unicode(records[i][1]), read_gt(records[i][2])) for i in tv_ids]

    # --- Part A: Full trainval absdiff grayscale histogram ---
    hist_total = np.zeros(256, dtype=np.int64)
    for _, temp, test, _ in raw_cache:
        diff = cv2.absdiff(temp, test)
        h = np.bincount(diff.ravel(), minlength=256)
        hist_total += h

    total_px = int(hist_total.sum())
    bins = [
        ("0 (identical)", 0, 0),
        ("1..20", 1, 20),
        ("21..30", 21, 30),
        ("31..40", 31, 40),
        ("41..100", 41, 100),
        ("101..200", 101, 200),
        ("201..255", 201, 255),
    ]
    print("\n=== Part A: Full trainval (1,000 images) AbsDiff Histogram ===")
    hist_rows = []
    for label, lo, hi in bins:
        cnt = int(hist_total[lo:hi + 1].sum())
        pct = cnt / total_px * 100.0
        print(f"  {label:<15}: {cnt:>12,} px ({pct:>7.4f}%)")
        hist_rows.append(dict(diff_range=label, pixel_count=cnt, percent=round(pct, 6)))
    write_csv(args.output / "trainval_diff_histogram.csv", hist_rows)

    # --- Part B: Precompute residual integer-shift alignment on trainval ---
    h0, w0 = raw_cache[0][1].shape
    hann = cv2.createHanningWindow((w0, h0), cv2.CV_32F)
    t_align0 = time.perf_counter()
    aligned_cache = []
    shifted_count = 0
    shifts_applied = []
    for img_id, temp, test, gt in raw_cache:
        w_temp, (rx, ry), vmask = align_temp_to_test(temp, test, hann)
        if rx != 0 or ry != 0:
            shifted_count += 1
            shifts_applied.append((img_id, rx, ry))
        aligned_cache.append((img_id, w_temp, test, gt, vmask))
    align_ms = (time.perf_counter() - t_align0) * 1000.0 / len(raw_cache)
    print(f"\n=== Part B: Residual Shift Alignment on trainval ===")
    print(f"Images with accepted non-zero integer shift: {shifted_count}/{len(raw_cache)} (avg alignment cost: {align_ms:.2f} ms/img)")
    if shifts_applied:
        write_csv(args.output/"accepted_shifts.csv",[dict(image_id=i,dx=x,dy=y) for i,x,y in shifts_applied])
        print(f"Sample shifts (first 10): {shifts_applied[:10]}")

    # --- Part C: Controlled V2 Ablation strictly on official_trainval ---
    configs = [
        # Baseline V1 references (no alignment)
        dict(id="V1_oc3_a10",           align=False, shape="rect",    k=3, area=10, rad=0.0, asp=0.0, gap=0),
        dict(id="V1_oc3_a30",           align=False, shape="rect",    k=3, area=30, rad=0.0, asp=0.0, gap=0),
        dict(id="V1_oc5_a30",           align=False, shape="rect",    k=5, area=30, rad=0.0, asp=0.0, gap=0),
        # Test 1: Ellipse 5x5 (gentler on small round defects)
        dict(id="T1_ellip5_a20",        align=False, shape="ellipse", k=5, area=20, rad=0.0, asp=0.0, gap=0),
        dict(id="T1_ellip5_a30",        align=False, shape="ellipse", k=5, area=30, rad=0.0, asp=0.0, gap=0),
        # Test 2: Residual alignment + 3x3 / 5x5
        dict(id="T2_align_oc3_a10",     align=True,  shape="rect",    k=3, area=10, rad=0.0, asp=0.0, gap=0),
        dict(id="T2_align_oc3_a30",     align=True,  shape="rect",    k=3, area=30, rad=0.0, asp=0.0, gap=0),
        dict(id="T2_align_ellip5_a20",  align=True,  shape="ellipse", k=5, area=20, rad=0.0, asp=0.0, gap=0),
        dict(id="T2_align_oc5_a30",     align=True,  shape="rect",    k=5, area=30, rad=0.0, asp=0.0, gap=0),
        # Test 3: Geometric filtering on OC3 (thickness radius + aspect ratio)
        dict(id="T3_oc3_rad2.0_a20",    align=False, shape="rect",    k=3, area=20, rad=2.0, asp=0.0, gap=0),
        dict(id="T3_oc3_rad2.2_a20",    align=False, shape="rect",    k=3, area=20, rad=2.2, asp=0.0, gap=0),
        dict(id="T3_oc3_rad2.5_a20",    align=False, shape="rect",    k=3, area=20, rad=2.5, asp=0.0, gap=0),
        dict(id="T3_oc3_rad2.2_asp6",   align=False, shape="rect",    k=3, area=20, rad=2.2, asp=6.0, gap=0),
        dict(id="T3_align_rad2.2_a20",  align=True,  shape="rect",    k=3, area=20, rad=2.2, asp=0.0, gap=0),
        dict(id="T3_align_rad2.5_a20",  align=True,  shape="rect",    k=3, area=20, rad=2.5, asp=0.0, gap=0),
        # Test 4: Nearby box merging (gap=8, 12 px)
        dict(id="T4_ellip5_a20_m8",     align=False, shape="ellipse", k=5, area=20, rad=0.0, asp=0.0, gap=8),
        dict(id="T4_rad2.2_a20_m8",     align=False, shape="rect",    k=3, area=20, rad=2.2, asp=0.0, gap=8),
        dict(id="T4_rad2.5_a20_m8",     align=False, shape="rect",    k=3, area=20, rad=2.5, asp=0.0, gap=8),
        dict(id="T4_align_rad2.5_m8",   align=True,  shape="rect",    k=3, area=20, rad=2.5, asp=0.0, gap=8),
        dict(id="T4_align_oc5_m10",     align=True,  shape="rect",    k=5, area=30, rad=0.0, asp=0.0, gap=10),
    ]

    print(f"\n=== Part C: V2 Exploration Strictly on official_trainval (1,000 images) ===")
    print(f"{'CONFIG_ID':<22} {'TP':>5} {'FP':>6} {'FN':>5} {'FP/img':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} | {'open':>5} {'shrt':>5} {'mous':>5} {'spur':>5} {'copp':>5} {'pinh':>5} | {'ms':>5}")
    print("-" * 124)

    summary_rows = []
    cls_rows = []
    for cfg in configs:
        tp = fp = fn = 0
        by_cls = {c: [0, 0] for c in CLASS_NAMES}
        detection_s = 0.0
        if cfg["align"]:
            for _, w_temp, test, gt, vmask in aligned_cache:
                start = time.perf_counter()
                pred = detect_v2(w_temp, test, vmask, 30, cfg["shape"], cfg["k"], cfg["area"], cfg["rad"], cfg["asp"], cfg["gap"], 10)
                detection_s += time.perf_counter()-start
                t, f, n, _, mg = match_one_to_one(pred, gt, args.iou)
                tp += t; fp += f; fn += n
                for gi, g in enumerate(gt):
                    by_cls[g[4]][1] += 1
                    if gi in mg:
                        by_cls[g[4]][0] += 1
        else:
            for _, temp, test, gt in raw_cache:
                start = time.perf_counter()
                pred = detect_v2(temp, test, None, 30, cfg["shape"], cfg["k"], cfg["area"], cfg["rad"], cfg["asp"], cfg["gap"], 10)
                detection_s += time.perf_counter()-start
                t, f, n, _, mg = match_one_to_one(pred, gt, args.iou)
                tp += t; fp += f; fn += n
                for gi, g in enumerate(gt):
                    by_cls[g[4]][1] += 1
                    if gi in mg:
                        by_cls[g[4]][0] += 1
        ms_det = detection_s * 1000.0 / len(raw_cache)
        ms_tot = ms_det + (align_ms if cfg["align"] else 0.0)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        cr = {c: by_cls[c][0] / by_cls[c][1] * 100.0 for c in sorted(CLASS_NAMES)}

        print(
            f"{cfg['id']:<22} {tp:>5} {fp:>6} {fn:>5} {fp/len(raw_cache):>7.2f} "
            f"{prec*100:>6.2f}% {rec*100:>6.2f}% {f1*100:>6.2f}% | "
            f"{cr[1]:>5.1f} {cr[2]:>5.1f} {cr[3]:>5.1f} {cr[4]:>5.1f} {cr[5]:>5.1f} {cr[6]:>5.1f} | {ms_tot:>5.2f}"
        )
        summary_rows.append(dict(
            config_id=cfg["id"], align=cfg["align"], morph_shape=cfg["shape"], morph_k=cfg["k"],
            min_area=cfg["area"], min_radius=cfg["rad"], max_aspect=cfg["asp"], merge_gap=cfg["gap"],
            TP=tp, FP=fp, FN=fn, fp_per_img=round(fp / len(raw_cache), 2),
            precision=round(prec, 6), recall=round(rec, 6), f1=round(f1, 6),
            open_rec=round(cr[1], 2), short_rec=round(cr[2], 2), mousebite_rec=round(cr[3], 2),
            spur_rec=round(cr[4], 2), copper_rec=round(cr[5], 2), pinhole_rec=round(cr[6], 2),
            avg_ms=round(ms_tot, 2),
        ))
        for c in sorted(CLASS_NAMES):
            cls_rows.append(dict(config_id=cfg["id"], class_id=c, class_name=CLASS_NAMES[c], gt=by_cls[c][1], matched=by_cls[c][0], recall=round(by_cls[c][0] / by_cls[c][1], 6)))

    write_csv(args.output / "trainval_v2_ablation.csv", summary_rows)
    write_csv(args.output / "trainval_v2_class_recall.csv", cls_rows)
    pad_rows=[]
    accum={p:[0,0,0] for p in (0,6,8,10,12,14)}
    center_hits=0
    for _,template,test,gt,valid in aligned_cache:
        tight=detect_v2(template,test,valid,min_area=20,min_radius=2.5,merge_gap=8,box_pad=0)
        h,w=test.shape
        # Maximum-cardinality one-to-one center hits. Each GT and prediction used at most once.
        links={}
        for idx,(x,y,r,b) in enumerate(tight):
            links[idx]=[j for j,(l,u,v,z,_) in enumerate(gt) if l<=(x+r)/2<v and u<=(y+b)/2<z]
        owner={}
        def assign(i,seen):
            for j in links[i]:
                if j in seen: continue
                seen.add(j)
                if j not in owner or assign(owner[j],seen):
                    owner[j]=i
                    return True
            return False
        center_hits+=sum(assign(i,set()) for i in links)
        for pad,counts in accum.items():
            pred=[(max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,b+pad)) for x,y,r,b in tight]
            vals=match_one_to_one(pred,gt,args.iou)
            for k in range(3): counts[k]+=vals[k]
    for pad,(t,f,n) in accum.items():
        pad_rows.append(dict(pad=pad,TP=t,FP=f,FN=n,precision=t/(t+f),recall=t/(t+n),f1=2*t/(2*t+f+n)))
    write_csv(args.output/"pad_sensitivity.csv",pad_rows)
    write_csv(args.output/"center_hit.csv",[dict(pad=0,hits=center_hits,gt=t+n,pred=t+f,center_recall=center_hits/(t+n),center_precision=center_hits/(t+f))])
    print(f"\nSaved Part A & C results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()