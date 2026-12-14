"""Common V2 detector. Predictions and GT stay in the test image coordinates."""
import cv2
import numpy as np
MAX_SHIFT = 15
def align_temp_to_test(temp, test, hann, max_shift=MAX_SHIFT):
    """Align template onto test using integer shift from Phase Correlation.
    Only accepts shift if interior absdiff>40 pixel count strictly decreases.
    """
    (dx, dy), _ = cv2.phaseCorrelate(temp.astype(np.float32), test.astype(np.float32), hann)
    if not np.isfinite([dx,dy]).all():
        return temp,(0,0),None
    rx, ry = int(round(dx)), int(round(dy))
    if (rx == 0 and ry == 0) or abs(rx) > max_shift or abs(ry) > max_shift:
        return temp, (0, 0), None
    h, w = temp.shape
    M = np.float32([[1, 0, rx], [0, 1, ry]])
    warped = cv2.warpAffine(temp, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    y0, y1 = max(0, ry), min(h, h + ry)
    x0, x1 = max(0, rx), min(w, w + rx)
    d_orig = int((cv2.absdiff(temp[y0:y1, x0:x1], test[y0:y1, x0:x1]) > 40).sum())
    d_warp = int((cv2.absdiff(warped[y0:y1, x0:x1], test[y0:y1, x0:x1]) > 40).sum())
    if d_warp < d_orig:
        valid = np.zeros((h, w), dtype=np.uint8)
        valid[y0:y1, x0:x1] = 255
        return warped, (rx, ry), valid
    return temp, (0, 0), None


def merge_tight_boxes(boxes, gap=0):
    if gap <= 0 or len(boxes) <= 1:
        return boxes
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        ax1, ay1, ax2, ay2 = boxes[i]
        for j in range(i + 1, n):
            bx1, by1, bx2, by2 = boxes[j]
            if ax1 - gap <= bx2 and bx1 - gap <= ax2 and ay1 - gap <= by2 and by1 - gap <= ay2:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups = {}
    for i, b in enumerate(boxes):
        r = find(i)
        if r not in groups:
            groups[r] = list(b)
        else:
            g = groups[r]
            g[0] = min(g[0], b[0])
            g[1] = min(g[1], b[1])
            g[2] = max(g[2], b[2])
            g[3] = max(g[3], b[3])
    return [tuple(g) for g in groups.values()]


def detect_v2(
    temp, test, valid_mask=None,
    threshold=30, morph_shape="rect", morph_k=3,
    min_area=10, min_radius=0.0, max_aspect=0.0,
    merge_gap=0, box_pad=10, debug=False
):
    diff = cv2.absdiff(temp, test)
    if valid_mask is not None:
        diff = cv2.bitwise_and(diff, valid_mask)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    raw = mask
    if morph_k > 0:
        shape_flag = cv2.MORPH_ELLIPSE if morph_shape == "ellipse" else cv2.MORPH_RECT
        kernel = cv2.getStructuringElement(shape_flag, (morph_k, morph_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3) if min_radius > 0 else None
    cnt, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    tight_boxes = []
    for i in range(1, cnt):
        x, y, w, h, area = map(int, stats[i])
        if area < min_area:
            continue
        if max_aspect > 0:
            asp = max(w, h) / max(1, min(w, h))
            if asp > max_aspect:
                continue
        if dist is not None:
            sub_dist = dist[y:y + h, x:x + w]
            sub_lbl = labels[y:y + h, x:x + w] == i
            if float(sub_dist[sub_lbl].max()) < min_radius:
                continue
        tight_boxes.append((x, y, x + w, y + h))

    if merge_gap > 0:
        tight_boxes = merge_tight_boxes(tight_boxes, gap=merge_gap)

    h_img, w_img = mask.shape[:2]
    boxes = [
        (max(0, x1 - box_pad), max(0, y1 - box_pad), min(w_img, x2 + box_pad), min(h_img, y2 + box_pad))
        for x1, y1, x2, y2 in tight_boxes
    ]
    return (boxes,diff,raw,mask,dist) if debug else boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_one_to_one(pred, gt, iou_thr=0.33):
    opts = sorted(((iou(p, g[:4]), pi, gi) for pi, p in enumerate(pred) for gi, g in enumerate(gt)), reverse=True)
    up, ug = set(), set()
    for s, pi, gi in opts:
        if s < iou_thr:
            break
        if pi not in up and gi not in ug:
            up.add(pi)
            ug.add(gi)
    return len(ug), len(pred) - len(up), len(gt) - len(ug), up, ug


def warp_gt_boxes(gt_boxes, M, w, h):
    out = []
    for x1, y1, x2, y2, cls in gt_boxes:
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
        pts = (M @ corners.T).T
        nx1, ny1 = max(0, int(round(pts[:, 0].min()))), max(0, int(round(pts[:, 1].min())))
        nx2, ny2 = min(w, int(round(pts[:, 0].max()))), min(h, int(round(pts[:, 1].max())))
        if nx2 > nx1 and ny2 > ny1:
            out.append((nx1, ny1, nx2, ny2, cls))
    return out



def align_ecc(temp,test):
    """Estimate the template-to-test warp at half resolution. Reject worse registrations."""
    h,w=test.shape
    size=(max(16,w//2),max(16,h//2))
    def small(img):
        return cv2.GaussianBlur(cv2.resize(img,size),(7,7),0).astype(np.float32)
    a,b=small(temp),small(test)
    shift,_=cv2.phaseCorrelate(a.copy(),b.copy(),cv2.createHanningWindow(size,cv2.CV_32F))
    init=np.float32([[1,0,shift[0]],[0,1,shift[1]]])
    try:
        score,m=cv2.findTransformECC(a,b,init,cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,60,1e-4))
    except cv2.error:
        return temp,None,"ECC failed"
    if not np.isfinite(m).all():
        return temp,None,"ECC invalid"
    scale=np.diag([w/size[0],h/size[1],1.0])
    M=(scale @ np.vstack([m,[0,0,1]]) @ np.linalg.inv(scale))[:2]
    warp=lambda x:cv2.warpAffine(x,M,(w,h),flags=cv2.INTER_NEAREST)
    out=warp(temp)
    valid=cv2.erode(warp(np.full_like(temp,255)),np.ones((5,5),np.uint8))
    good=valid>0
    if good.mean()<0.80 or np.count_nonzero((cv2.absdiff(out,test)>40)&good)>=np.count_nonzero((cv2.absdiff(temp,test)>40)&good):
        return temp,None,"ECC rejected"
    return out,valid,f"ECC accepted CC={score:.4f}"

def process(temp,test,mode="phase",threshold=30,k=3,area=20,radius=2.5,gap=8,pad=10,hann=None):
    """Match in input coordinates. No ground truth is consumed here."""
    valid=None
    info="off"
    dx=dy=0
    if mode=="phase":
        if hann is None:
            hann=cv2.createHanningWindow(temp.shape[::-1],cv2.CV_32F)
        temp,(dx,dy),valid=align_temp_to_test(temp,test,hann)
        info=f"Phase dx={dx}, dy={dy}"
    elif mode=="ecc":
        temp,valid,info=align_ecc(temp,test)
    elif mode!="off":
        raise ValueError(mode)
    boxes,diff,raw,mask,dist=detect_v2(temp,test,valid,threshold,"rect",k,area,radius,0,gap,pad,True)
    return boxes,diff,raw,mask,dist,info,dx,dy
