"""Stage 4 (FINAL EXPERIMENT SCRIPT):
  1. Frozen V2 (T4_align_rad2.5_m8) vs V1 (E6_oc5_a30) vs Midterm (E1_pad0) on official_test (500 official images).
  2. Automatic failure-mode taxonomy for all remaining V2 FN cases + 6 annotated visual failure panels.
  3. Controlled synthetic geometric perturbation & auto-registration experiment
     (Translation-only via Phase Correlation; Translation+Rotation via Half-scale ECC Euclidean).
Requires: opencv-python, numpy
"""
import argparse
import csv
import time
from collections import Counter, defaultdict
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


def imwrite_unicode(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise ValueError(f"Failed to encode: {path}")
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


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


from core import process, iou, match_one_to_one, warp_gt_boxes
from debug_and_split import collect_dataset as collect_groups


def summarize(name, rows):
    t,f,n=[sum(r[k] for r in rows) for k in ("TP","FP","FN")]
    return dict(group=name,images=len(rows),gt_boxes=t+n,pred_boxes=t+f,TP=t,FP=f,FN=n,
                precision=t/max(1,t+f),recall=t/max(1,t+n),f1=2*t/max(1,2*t+f+n),
                fp_per_img=f/len(rows))


def title_bar(img, text):
    im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 28), (30, 30, 30), -1)
    cv2.putText(im, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=Path("stage1_audit/splits"))
    ap.add_argument("--output", type=Path, default=Path("stage4_final"))
    ap.add_argument("--iou", type=float, default=0.33)
    ap.add_argument("--reg-count", type=int, default=100, help="Number of test images for synthetic registration benchmark")
    args = ap.parse_args()

    records = collect_dataset(args.data)
    te_ids = load_ids(args.splits_dir / "official_test_ids.txt")
    print(f"Loading official_test ({len(te_ids)} official images)...")
    te_cache = [(i, imread_gray_unicode(records[i][0]), imread_gray_unicode(records[i][1]), read_gt(records[i][2])) for i in te_ids]

    h0, w0 = te_cache[0][1].shape
    hann = cv2.createHanningWindow((w0, h0), cv2.CV_32F)
    groups=collect_groups(args.data)
    known={groups[i][3] for i in load_ids(args.splits_dir/"official_trainval_ids.txt")}
    per_image=[]
    if not 1<=args.reg_count<=len(te_cache): raise ValueError("Invalid reg-count")

    # =========================================================================
    # PART 1: Final Test Set Evaluation (Midterm vs V1 vs V2)
    # =========================================================================
    eval_specs = [
        dict(id="Midterm_E1_pad0", align=False, T=40, k=0, area=10, rad=0.0, gap=0, pad=0),
        dict(id="V1_E6_oc5_a30",   align=False, T=30, k=5, area=30, rad=0.0, gap=0, pad=10),
        dict(id="V2_align_rad2.5_m8", align=True, T=30, k=3, area=20, rad=2.5, gap=8, pad=10),
    ]

    summary_rows, cls_rows = [], []
    v2_failure_records = []
    v2_failure_counts = Counter()
    v2_fail_by_cls = defaultdict(Counter)
    v2_visual_candidates = []
    test_shifts_accepted = 0

    print("\n=== PART 1: Official Test Set (500 Official Images, 3,140 GT) ===")
    print(f"{'MODEL_ID':<20} {'TP':>5} {'FP':>6} {'FN':>5} {'FP/img':>7} {'Prec':>8} {'Recall':>8} {'F1':>8} {'ms/img':>7}")
    print("-" * 86)

    for sp in eval_specs:
        tp = fp = fn = 0
        by_cls = {c: [0, 0] for c in CLASS_NAMES}
        detect_s=eval_s=0.
        for img_id,temp,test,gt in te_cache:
            start=time.perf_counter()
            pred,diff,mask_raw,mask_oc,dist,info,rx,ry=process(
                temp,test,"phase" if sp["align"] else "off",sp["T"],sp["k"],
                sp["area"],sp["rad"],sp["gap"],sp["pad"],hann)
            elapsed=time.perf_counter()-start
            detect_s+=elapsed
            start=time.perf_counter()
            t,f,n,up,ug=match_one_to_one(pred,gt,args.iou)
            if sp["align"]:
                test_shifts_accepted+=int(bool(rx or ry))
                group=groups[img_id][3]
                per_image.append(dict(image_id=img_id,group=group,subset="shared" if group in known else "new",
                                      TP=t,FP=f,FN=n,dx=rx,dy=ry,detect_ms=elapsed*1000))
            tp += t; fp += f; fn += n
            for gi, g in enumerate(gt):
                by_cls[g[4]][1] += 1
                if gi in ug:
                    by_cls[g[4]][0] += 1
                elif sp["id"].startswith("V2"):
                    # Classify why this GT was missed (FN)
                    gx1, gy1, gx2, gy2, gcls = g
                    raw_px = int((mask_raw[gy1:gy2, gx1:gx2] == 255).sum())
                    oc_px = int((mask_oc[gy1:gy2, gx1:gx2] == 255).sum())
                    max_r = float(dist[gy1:gy2, gx1:gx2].max()) if oc_px > 0 else 0.0
                    best_pred_iou = max((iou(p, g[:4]) for p in pred), default=0.0)
                    if best_pred_iou >= args.iou:
                        reason = "matching_conflict"
                    elif best_pred_iou > 0.0:
                        reason = "overlap_below_threshold"
                    elif raw_px == 0:
                        reason = "no_raw_diff_signal"
                    elif oc_px == 0:
                        reason = "removed_by_3x3_opening"
                    elif oc_px < sp["area"]:
                        reason = "filtered_by_min_area_20"
                    elif max_r < sp["rad"]:
                        reason = "filtered_by_thickness_rad_2.5"
                    else:
                        reason = "other_unmatched"
                    v2_failure_counts[reason] += 1
                    v2_fail_by_cls[gcls][reason] += 1
                    v2_failure_records.append(dict(
                        image_id=img_id, gt_index=gi, x1=gx1,y1=gy1,x2=gx2,y2=gy2,class_id=gcls, class_name=CLASS_NAMES[gcls],
                        gt_w=gx2 - gx1, gt_h=gy2 - gy1, raw_px=raw_px, oc_px=oc_px,
                        max_radius=round(max_r, 2), best_pred_iou=best_pred_iou, reason=reason
                    ))

            if sp["id"].startswith("V2") and (n > 0 or f > 0):
                v2_visual_candidates.append((n + f, n, f, img_id, diff, test, mask_oc, pred, gt, up, ug))

            eval_s+=time.perf_counter()-start
        ms = detect_s * 1000 / len(te_cache)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"{sp['id']:<20} {tp:>5} {fp:>6} {fn:>5} {fp/len(te_cache):>7.2f} {prec*100:>7.2f}% {rec*100:>7.2f}% {f1*100:>7.2f}% {ms:>7.2f}")

        summary_rows.append(dict(
            model_id=sp["id"], images=len(te_cache), gt_boxes=tp + fn, pred_boxes=tp + fp,
            TP=tp, FP=fp, FN=fn, fp_per_img=round(fp / len(te_cache), 2),
            precision=round(prec, 6), recall=round(rec, 6), f1=round(f1, 6), avg_ms=round(ms, 3),eval_ms=round(eval_s*1000/len(te_cache),3)
        ))
        for c in sorted(CLASS_NAMES):
            h_c, tot_c = by_cls[c]
            cls_rows.append(dict(
                model_id=sp["id"], class_id=c, class_name=CLASS_NAMES[c],
                gt_boxes=tot_c, matched=h_c, recall=round(h_c / tot_c, 6)
            ))

    print(f"\n(V2 accepted non-zero residual shift on {test_shifts_accepted}/{len(te_cache)} official test images)")
    print("\nTest Set Class-wise Recall Comparison (V1 vs V2):")
    print(f"{'Class':<16} {'GT':>5} {'V1_oc5_a30':>12} {'V2_final':>12} {'Delta':>10}")
    v1_map = {r["class_id"]: r["recall"] * 100 for r in cls_rows if r["model_id"] == "V1_E6_oc5_a30"}
    v2_map = {r["class_id"]: r["recall"] * 100 for r in cls_rows if r["model_id"] == "V2_align_rad2.5_m8"}
    gt_map = {r["class_id"]: r["gt_boxes"] for r in cls_rows if r["model_id"] == "V2_align_rad2.5_m8"}
    for c in sorted(CLASS_NAMES):
        print(f"{CLASS_NAMES[c]:<16} {gt_map[c]:>5} {v1_map[c]:>11.2f}% {v2_map[c]:>11.2f}% {v2_map[c]-v1_map[c]:>+9.2f}%")

    write_csv(args.output / "test_comparison_summary.csv", summary_rows)
    write_csv(args.output / "test_comparison_class_recall.csv", cls_rows)

    # =========================================================================
    # PART 2: V2 Remaining Failure Taxonomy & Visual Failure Panels
    # =========================================================================
    print(f"\n=== PART 2: V2 Remaining FN Failure Taxonomy (Total FN = {len(v2_failure_records)}) ===")
    for reason, cnt in v2_failure_counts.most_common():
        print(f"  {reason:<34}: {cnt:>4} ({cnt/max(1, len(v2_failure_records))*100:>5.1f}%)")
    if v2_failure_records:
        write_csv(args.output / "v2_fn_failure_taxonomy.csv", v2_failure_records)

    write_csv(args.output/"v2_per_image.csv",per_image)
    for key in ("subset","group"):
        write_csv(args.output/f"v2_by_{key}.csv",[summarize(g,[r for r in per_image if r[key]==g])
            for g in sorted({r[key] for r in per_image})])
    write_csv(args.output/"v2_fn_by_class.csv",[dict(class_name=CLASS_NAMES[k],FN=sum(v2_fail_by_cls[k].values()),
            **{reason:v2_fail_by_cls[k][reason] for reason in sorted(v2_failure_counts)}) for k in CLASS_NAMES])
    # Save 6 representative failure panels (pick diverse error images)
    v2_visual_candidates.sort(key=lambda x: (-x[1], -x[2]))
    fail_dir = args.output / "failure_cases"
    for rank, (_, fn_c, fp_c, img_id, diff, test, mask_oc, pred, gt, up, ug) in enumerate(v2_visual_candidates[:6], 1):
        ov = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
        for pi, (x1, y1, x2, y2) in enumerate(pred):
            color = (0, 200, 0) if pi in up else (0, 0, 255)  # Green=TP, Red=FP
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, 2)
        for gi, (x1, y1, x2, y2, gcls) in enumerate(gt):
            if gi not in ug:
                cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 220, 255), 2)  # Yellow=Missed FN
                cv2.putText(ov, f"FN:c{gcls}", (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        p1 = title_bar(diff, f"{img_id} | AbsDiff")
        p2 = title_bar(mask_oc, "OC 3x3 Mask")
        p3 = title_bar(ov, f"V2 Result (G=TP, R=FP:{fp_c}, Y=FN:{fn_c})")
        imwrite_unicode(fail_dir / f"fail_{rank}_{img_id}.png", np.hstack([p1, p2, p3]))

    # =========================================================================
    # PART 3: Synthetic Perturbation & Auto-Registration Benchmark
    # =========================================================================
    rng = np.random.default_rng(20261214)
    reg_subset = te_cache[:args.reg_count]
    print(f"\n=== PART 3: Synthetic Perturbation & Auto-Registration ({len(reg_subset)} official test images, seed=20261214) ===")

    # Generate fixed synthetic perturbations
    syn_trans_data = []
    syn_rot_data = []
    for img_id, temp, test, gt in reg_subset:
        # Pure translation: dx, dy in [-10..-4] U [4..10]
        dx = int(rng.choice([-1, 1]) * rng.integers(4, 11))
        dy = int(rng.choice([-1, 1]) * rng.integers(4, 11))
        M_t = np.float32([[1, 0, dx], [0, 1, dy]])
        test_t = cv2.warpAffine(test, M_t, (w0, h0), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        gt_t = warp_gt_boxes(gt, M_t, w0, h0)
        syn_trans_data.append((img_id, temp, test, gt, test_t, gt_t, dx, dy))

        # Translation + Rotation: angle in [-3..-1.5] U [1.5..3], dx/dy in [-7..-3] U [3..7]
        ang = float(rng.choice([-1, 1]) * rng.uniform(1.5, 3.0))
        rdx = float(rng.choice([-1, 1]) * rng.uniform(3.0, 7.0))
        rdy = float(rng.choice([-1, 1]) * rng.uniform(3.0, 7.0))
        M_r = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), ang, 1.0)
        M_r[0, 2] += rdx
        M_r[1, 2] += rdy
        test_r = cv2.warpAffine(test, M_r, (w0, h0), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        gt_r = warp_gt_boxes(gt, M_r, w0, h0)
        syn_rot_data.append((img_id, temp, test, gt, test_r, gt_r, ang, rdx, rdy))

    def eval_reg_scenario(name,mode):
        rows=[]
        seconds=0.
        misses=0
        for idx,item in enumerate(syn_rot_data if mode.startswith("rot") else syn_trans_data):
            img_id,temp,test,gt,perturbed,gt_warp,*params=item
            if mode!="orig_v2":
                test,gt=perturbed,gt_warp
            method={"orig_v2":"phase","trans_phase_corr":"phase","rot_ecc_corr":"ecc"}.get(mode,"off")
            start=time.perf_counter()
            pred,diff,_,_,_,info,dx,dy=process(temp,test,method,hann=hann)
            seconds+=time.perf_counter()-start
            t,f,n,_,_=match_one_to_one(pred,gt,args.iou)
            rows.append(dict(TP=t,FP=f,FN=n))
            if method=="ecc" and "accepted" not in info: misses+=1
            if idx<2 and mode in ("trans_phase_corr","rot_ecc_corr"):
                p1=title_bar(cv2.absdiff(temp,test),f"{img_id} {mode} before")
                p2=title_bar(diff,info)
                imwrite_unicode(args.output/"registration_examples"/f"{mode}_{img_id}.png",np.hstack([p1,p2]))
        result=summarize(name,rows)
        result.pop("group")
        print(name,result)
        return dict(scenario=name,**result,avg_ms=seconds*1000/len(rows),ecc_fallback=misses)

    reg_rows = [
        eval_reg_scenario("1. Original_Unperturbed_V2", "orig_v2"),
        eval_reg_scenario("2. Syn_Trans_Uncorrected", "trans_uncorr"),
        eval_reg_scenario("3. Syn_Trans_PhaseCorr_V2", "trans_phase_corr"),
        eval_reg_scenario("4. Syn_TransRot_Uncorrected", "rot_uncorr"),
        eval_reg_scenario("5. Syn_TransRot_ECC_V2", "rot_ecc_corr"),
    ]
    write_csv(args.output / "synthetic_registration_benchmark.csv", reg_rows)
    print(f"\nAll Stage 4 final results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()