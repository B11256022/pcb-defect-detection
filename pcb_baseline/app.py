"""Final Streamlit AOI Prototype: V2 Detector + Auto-Registration + Live Perturbation Demo."""
import csv
import io
import time
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

CLASS_NAMES = {
    1: "斷路 (open)",
    2: "短路 (short)",
    3: "鼠咬狀缺口 (mousebite)",
    4: "銅箔毛刺 (spur)",
    5: "多餘銅箔 (spurious_copper)",
    6: "針孔 (pin_hole)",
}


def decode_gray(raw_bytes):
    return cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def read_gt_bytes(raw_bytes):
    boxes = []
    for line in raw_bytes.decode("utf-8-sig").splitlines():
        if line.strip():
            vals = list(map(int, line.replace(",", " ").split()))
            if len(vals)!=5 or vals[4] not in CLASS_NAMES:
                raise ValueError("每列須有 x1 y1 x2 y2 class_id，類別為 1～6")
            boxes.append(tuple(vals))
    return boxes


from core import process, warp_gt_boxes, match_one_to_one

st.set_page_config(page_title="PCB 缺陷檢測 AOI 系統（第十一組）", layout="wide")
import detector
cached_load = st.cache_resource(show_spinner="載入本機模型")(detector.load)

def reset(demo=False):
    for k in list(st.session_state):
        del st.session_state[k]
    if demo:
        st.session_state["dx"] = 8

def clear_parameters():
    for key in ("align","T","kernel","area","radius","gap","pad"):
        st.session_state.pop(key,None)

def draw(image, preds, truth):
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for x,y,r,b,_ in truth or []:
        cv2.rectangle(canvas,(x,y),(r,b),(0,190,105),3)
    for x,y,r,b in preds:
        cv2.rectangle(canvas,(x,y),(r,b),(240,53,45),2)
    return canvas

def scores(preds, truth, threshold):
    t,f,n,_,hits = match_one_to_one(preds,truth,threshold)
    return t,f,n,t/max(t+f,1),t/max(t+n,1),2*t/max(2*t+f+n,1),hits

st.html("""<style>
.stMainBlockContainer {padding-top:3.8rem;max-width:1380px}
[data-testid="stSidebarUserContent"] {padding-top:1.2rem}
[data-testid="stMetricValue"] {font-size:clamp(1.1rem,1.8vw,1.65rem);font-weight:650}
[data-testid="stMetricValue"] div {white-space:normal;overflow-wrap:anywhere}
[data-testid="stMetric"] {border-top:3px solid #149389;padding:6px 0}
.st-key-pair [data-testid="stImage"] img {max-height:46vh;object-fit:contain}
.st-key-pair [data-testid="stImage"] {background:#edf1f4;border-radius:8px}
.stMainBlockContainer [data-testid="stVerticalBlock"] {gap:.48rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.65rem}
.hero {display:flex;align-items:center;gap:16px;flex-wrap:wrap;border-left:5px solid #149389;padding:6px 14px}
.hero strong {font-size:1.55rem}
.hero span {font-size:.86rem;opacity:.8}
@media(max-width:1000px){[data-testid="stMetricLabel"] p {font-size:.76rem}}
</style>""")
st.html('<div class="hero"><strong>PCB 缺陷檢測</strong><span>DeepPCB　 /　 國立屏東科技大學資訊管理系　第十一組</span></div>')
st.sidebar.button("示範右移 8 px",type="primary",width="stretch",on_click=reset,args=(True,))
st.sidebar.button("還原預設值",width="stretch",on_click=reset)
source_mode = st.sidebar.radio("來源模式", ["本機範例", "上傳"], horizontal=True, key="source")

temp_img = test_img = None
gt_boxes = None
img_label = ""

if source_mode == "本機範例":
    search_root = Path("PCBData") if Path("PCBData").is_dir() else Path("sample_data")
    sample_temps = sorted(search_root.rglob("*_temp.jpg")) if search_root.is_dir() else []
    if sample_temps:
        sel = st.sidebar.selectbox("選擇測試影像 ID", [p.name.removesuffix("_temp.jpg") for p in sample_temps], key="sample")
        t_path = next(p for p in sample_temps if p.name==sel+"_temp.jpg")
        x_path = t_path.with_name(f"{sel}_test.jpg")
        temp_img = decode_gray(t_path.read_bytes())
        test_img = decode_gray(x_path.read_bytes())
        img_label = sel
        ann_cands = list(search_root.rglob(f"{sel}.txt"))
        if ann_cands:
            gt_boxes = read_gt_bytes(ann_cands[0].read_bytes())
    else:
        st.warning("找不到 ./PCBData 或 ./sample_data 資料夾，請切換為「上傳」。")
else:
    f_temp = st.sidebar.file_uploader("上傳正常模板圖 (*_temp.jpg / .png)", type=["jpg", "jpeg", "png"])
    f_test = st.sidebar.file_uploader("上傳待測影像 (*_test.jpg / .png)", type=["jpg", "jpeg", "png"])
    f_gt = st.sidebar.file_uploader("選填：上傳真實標註檔 (*.txt)", type=["txt"])
    if f_temp and f_test:
        temp_img = decode_gray(f_temp.read())
        test_img = decode_gray(f_test.read())
        if temp_img is None or test_img is None:
            st.error("影像讀取失敗，請選擇有效的 JPG 或 PNG。")
            st.stop()
        img_label = f_test.name
        if f_gt:
            try:
                gt_boxes = read_gt_bytes(f_gt.read())
            except ValueError as e:
                st.error(str(e))
                st.stop()


with st.sidebar:
    preset=st.selectbox("檢測設定",["V2 改良版","V1 基準","期中基準","自訂"],key="preset",on_change=clear_parameters)
    presets={"V1 基準":("關閉",30,5,30,0.,0,10),"期中基準":("關閉",40,0,10,0.,0,0)}.get(preset,("相位相關",30,3,20,2.5,8,10))
    align_opts=["關閉","相位相關","ECC 平移與旋轉"]
    align_mode=st.selectbox("校正方式",align_opts,index=align_opts.index(presets[0]),key="align")
    compare=st.checkbox("並排比較 YOLOv8n",key="compare")
    syn_dx=st.slider("水平位移 dx (px)",-12,12,0,key="dx")
    with st.expander("垂直位移與旋轉"):
        syn_dy=st.slider("垂直位移 dy (px)",-12,12,0,key="dy")
        syn_ang=st.slider("旋轉角度 (°)",-3.,3.,0.,.5,key="angle")
    with st.expander("進階參數"):
        threshold=st.slider("二值化閾值",5,150,presets[1],5,key="T")
        morph_k=st.selectbox("開閉運算核",[0,3,5,7],index=[0,3,5,7].index(presets[2]),key="kernel")
        min_area=st.slider("最小面積 (px²)",1,120,presets[3],key="area")
        min_radius=st.slider("最小厚度半徑 (px)",0.,5.,presets[4],.1,key="radius")
        merge_gap=st.slider("合併距離 (px)",0,20,presets[5],key="gap")
        box_pad=st.slider("框留白 (px)",0,20,presets[6],key="pad")
        iou_thr=st.slider("IoU 門檻",.1,.9,.33,.01,key="iou")

if temp_img is not None and test_img is not None:
    if temp_img.shape != test_img.shape:
        st.error(f"模板尺寸 {temp_img.shape} 與待測圖尺寸 {test_img.shape} 不一致。")
    else:
        h, w = test_img.shape
        input_test = test_img.copy()
        eval_gt = gt_boxes
        perturbed = (syn_dx != 0 or syn_dy != 0 or syn_ang != 0.0)
        if perturbed:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), syn_ang, 1.0)
            M[0, 2] += syn_dx
            M[1, 2] += syn_dy
            input_test = cv2.warpAffine(test_img, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            if gt_boxes is not None:
                eval_gt = warp_gt_boxes(gt_boxes, M, w, h)

        mode=["off","phase","ecc"][align_opts.index(align_mode)]
        if min(h,w)<32:
            st.error("影像長寬須至少 32 像素")
            st.stop()
        if gt_boxes and any(not(0<=x<r<=w and 0<=y<b<=h) for x,y,r,b,_ in gt_boxes):
            st.error("標註超出待測影像範圍")
            st.stop()
        t0=time.perf_counter()
        boxes,diff,raw,mask,_,align_info,_,_=process(temp_img,input_test,mode,threshold,morph_k,min_area,min_radius,merge_gap,box_pad)
        ms=(time.perf_counter()-t0)*1000

        overlay=draw(input_test,boxes,eval_gt)
        status = "合成擾動" if perturbed else "原始輸入"
        st.text(f"{img_label}  ·  {preset}  ·  {status}   dx={syn_dx}, dy={syn_dy}, 旋轉 {syn_ang}°   ·   IoU ≥ {iou_thr:.2f}")
        st.caption("紅框為預測，綠框為標註。以下為單張定位結果，未計入類別。" if eval_gt is not None else "無標註，僅顯示紅色預測框。")
        if not compare and mode!="off":
            before,bdiff,*_=process(temp_img,input_test,"off",threshold,morph_k,min_area,min_radius,merge_gap,box_pad)
            with st.container(key="pair"):
                kind=st.radio("比較內容",["定位疊圖","差異圖"],horizontal=True,label_visibility="collapsed",key="kind")
                left,right=st.columns(2)
                for col,title,ps,ds in [(left,"關閉校正",before,bdiff),(right,align_mode+" · "+align_info,boxes,diff)]:
                    with col:
                        st.markdown(f"**{title}**　 ·　 {len(ps)} 個候選框")
                        if eval_gt is not None:
                            t,f,n,pr,re,f1,_=scores(ps,eval_gt,iou_thr)
                            for c,name,val in zip(st.columns(3),["Precision","Recall","F1"],[pr,re,f1]):
                                c.metric(name,f"{val:.1%}")
                            st.caption(f"命中 TP　{t}　　 誤判 FP　{f}　　 漏檢 FN　{n}")
                        st.image(ds if kind=="差異圖" else draw(input_test,ps,eval_gt),width="stretch")
        elif not compare:
            st.info("校正已關閉。選擇相位相關或 ECC 可並排比較。")
            st.image(overlay,width=450)
        if compare:
            try:
                path, modified, conf = detector.config()
                model = cached_load(path, modified)
                with st.spinner("YOLOv8n 正在分析待測圖"):
                    predictions = detector.infer(model, input_test, conf)
            except Exception as error:
                st.image(overlay,width=420)
                st.warning(f"YOLO 暫不可用，保留傳統檢測。請確認已執行 05 匯入。{error}")
            else:
                st.subheader(f"單張定位比較 · {img_label}")
                st.caption(f"共用待測圖與 IoU ≥ {iou_thr:.2f}，忽略類別、一對一配對。傳統法另使用模板。紅色為預測，綠色為標註。")
                left, right = st.columns(2)
                left.image(overlay, caption=preset.split("（")[0], width="stretch")
                view = cv2.cvtColor(input_test, cv2.COLOR_GRAY2RGB)
                for x,y,r,b,_ in eval_gt or []:
                    cv2.rectangle(view,(x,y),(r,b),(0,210,0),2)
                records = []
                for x,y,r,b,p,k in predictions:
                    name = detector.NAMES[int(k)]
                    cv2.rectangle(view,(round(x),round(y)),(round(r),round(b)),(255,40,40),2)
                    cv2.putText(view,f"{name} {p:.2f}",(max(0,min(round(x),w-160)),max(15,round(y)-4)),
                                cv2.FONT_HERSHEY_SIMPLEX,.46,(195,35,30),1,cv2.LINE_AA)
                    records.append([x,y,r,b,int(k)+1,name,p])
                right.image(view,caption=f"YOLOv8n · seed 42 · 信心 ≥ {conf:.2f}",width="stretch")
                summary = []
                for label, preds in [(preset.split("（")[0], boxes), ("YOLOv8n", [p[:4] for p in predictions])]:
                    row = {"方法":label,"預測框":len(preds)}
                    if eval_gt is not None:
                        t,f,n,*_ = match_one_to_one(preds,eval_gt,iou_thr)
                        row.update(TP=t,FP=f,FN=n,Precision=f"{t/max(t+f,1):.1%}",
                                   Recall=f"{t/max(t+n,1):.1%}",F1=f"{2*t/max(2*t+f+n,1):.1%}")
                    summary.append(row)
                st.table(summary)
                st.caption("類別文字為 YOLO 預測。單張定位統計不代表六類 mAP 或整批成績。")
                buf_y = io.StringIO()
                writer = csv.writer(buf_y)
                writer.writerow(["x1","y1","x2","y2","DeepPCB_id","class","confidence"])
                writer.writerows(records)
                st.download_button("下載 YOLO 六類預測 CSV",buf_y.getvalue().encode("utf-8-sig"),
                                   f"{img_label}_yolo.csv","text/csv")

        st.caption(f"傳統法目前設定　·　{align_info}　·　{len(boxes)} 個候選框　·　單次檢測 {ms:.2f} ms")
        if eval_gt is not None:
            tp,fp,fn,prec,rec,f1,matched_g=scores(boxes,eval_gt,iou_thr)
            if compare or mode=="off":
                for c,k,v in zip(st.columns(3),["Precision","Recall","F1"],[prec,rec,f1]):
                    c.metric(k,f"{v:.1%}")
                st.caption(f"TP {tp}　 FP {fp}　 FN {fn}")
        with st.expander("傳統影像處理流程與完整疊圖",expanded=False):
            col_a, col_b, col_c = st.columns(3)
            col_a.image(temp_img, caption="1. 正常模板影像", width="stretch")
            col_b.image(input_test, caption="2. 輸入待測影像" + ("（含合成擾動）" if perturbed else ""), width="stretch")
            col_c.image(diff, caption="3. 絕對差異圖", width="stretch")

            col_d, col_e = st.columns(2)
            col_d.image(mask, caption=f"4. 二值與形態學遮罩 (OC k={morph_k})", width="stretch")
            cap = "5. 偵測結果疊圖（紅框：系統預測；綠框：真實標註）" if eval_gt is not None else "5. 偵測結果疊圖（紅框：候選缺陷區域）"
            col_e.image(overlay, caption=cap, width="stretch")

        buf = io.StringIO()
        w_csv = csv.writer(buf)
        w_csv.writerow(["x1", "y1", "x2", "y2", "box_area_px2", "mask_pixels_in_box"])
        for x,y,r,b in boxes:
            w_csv.writerow([x,y,r,b,(r-x)*(b-y),cv2.countNonZero(mask[y:b,x:r])])
        st.download_button(
            label="下載候選缺陷框座標 CSV",
            data=buf.getvalue().encode("utf-8-sig"),
            file_name=f"{img_label}_traditional_predictions.csv",
            mime="text/csv",
        )

        if eval_gt is not None:
            st.subheader("單張分類別定位命中統計（僅供定位評估，非分類器）")
            rows = []
            for c_id, c_name in CLASS_NAMES.items():
                tot = sum(1 for g in eval_gt if g[4] == c_id)
                if tot > 0:
                    hit = sum(1 for idx, g in enumerate(eval_gt) if g[4] == c_id and idx in matched_g)
                    rows.append({"缺陷類別": c_name, "真實框數": tot, "命中數": hit, "定位召回率": f"{hit/tot:.1%}"})
            st.table(rows)
else:
    st.info("請從左側選擇範例影像或上傳模板圖與待測圖以開始檢測。")