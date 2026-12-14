"""Generate all 7 final 300-DPI publication figures from Stage 3 & Stage 4 CSVs."""
import csv
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK JP", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("final_figures")
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# --- Fig 1: Full trainval (1,000 images) AbsDiff Histogram (E4 Plateau Proof) ---
hist = read_csv("stage3_v2_explore/trainval_diff_histogram.csv")
labels = [r["diff_range"] for r in hist]
pcts = [float(r["percent"]) for r in hist]

fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=300)
bars = ax.bar(labels, pcts, color=["#4C72B0", "#55A868", "#8172B3", "#CCB974", "#DD8452", "#C44E52", "#D62728"])
ax.set_yscale("log")
ax.set_ylim(1e-5, 300)
ax.set_yticks([1e-4, 1e-2, 1, 100])
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
ax.set_ylabel("像素比例 (%, 對數刻度)", fontsize=10.5)
ax.set_xlabel("絕對灰階差異區間 (|Template - Test|)", fontsize=10.5)
ax.set_title("DeepPCB 官方 trainval（1,000 組影像）絕對差異灰階分布直方圖", fontsize=12, fontweight="bold")
for bar, p in zip(bars, pcts):
    txt = f"{p:.6f}%" if p<0.0001 else f"{p:.4f}%" if p < 0.1 else f"{p:.2f}%"
    y_pos = max(p, 1.5e-5) * 1.35
    ax.text(bar.get_x() + bar.get_width() / 2, y_pos, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
fig.savefig(OUT / "fig1_trainval_diff_histogram.png")
plt.close(fig)

# --- Fig 2: Independent Test Set Evolution (Midterm -> V1 -> V2) ---
ts = {r["model_id"]: r for r in read_csv("stage4_final/test_comparison_summary.csv")}
models = [
    ("Midterm_E1_pad0", "期中未除錯\n(E1, pad=0)"),
    ("V1_E6_oc5_a30", "V1 除錯基準\n(OC5, a30, pad=10)"),
    ("V2_align_rad2.5_m8", "V2 最終改良版\n(對齊+OC3+厚度+合併)"),
]
x = np.arange(len(models))
w = 0.25
p_v = [float(ts[m]["precision"]) * 100 for m, _ in models]
r_v = [float(ts[m]["recall"]) * 100 for m, _ in models]
f_v = [float(ts[m]["f1"]) * 100 for m, _ in models]

fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=300)
b1 = ax.bar(x - w, p_v, w, label="Precision", color="#FF7F0E")
b2 = ax.bar(x, r_v, w, label="Recall", color="#2CA02C")
b3 = ax.bar(x + w, f_v, w, label="F1-score", color="#1F77B4")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in models], fontsize=10)
ax.set_ylabel("百分比 (%)", fontsize=10.5)
ax.set_ylim(0, 108)
ax.set_title("官方測試集（500 組影像）系統演進效能比較", fontsize=12.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(fontsize=9.5)
plt.tight_layout()
fig.savefig(OUT / "fig2_test_evolution.png")
plt.close(fig)

# --- Fig 3: Independent Test Set 6-Class Recall (V1 vs V2) ---
tc = read_csv("stage4_final/test_comparison_class_recall.csv")
zh_map = {
    "spurious_copper": "多餘銅箔",
    "spur": "銅箔毛刺",
    "short": "短路",
    "pin_hole": "針孔",
    "open": "斷路",
    "mousebite": "鼠咬狀缺口",
}
order = ["spurious_copper", "spur", "short", "pin_hole", "open", "mousebite"]
v1_c = {r["class_name"]: float(r["recall"]) * 100 for r in tc if r["model_id"] == "V1_E6_oc5_a30"}
v2_c = {r["class_name"]: float(r["recall"]) * 100 for r in tc if r["model_id"] == "V2_align_rad2.5_m8"}

y = np.arange(len(order))
h_bar = 0.36
fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=300)
b_v1 = ax.barh(y + h_bar / 2, [v1_c[c] for c in order], h_bar, label="V1 除錯基準 (OC5, a30)", color="#A6BDD7")
b_v2 = ax.barh(y - h_bar / 2, [v2_c[c] for c in order], h_bar, label="V2 最終改良版 (對齊+厚度+合併)", color="#1F77B4")
ax.invert_yaxis()
for i, c in enumerate(order):
    ax.text(v1_c[c] + 1.0, y[i] + h_bar / 2, f"{v1_c[c]:.1f}%", va="center", fontsize=8.5, color="#555555")
    diff_val = v2_c[c] - v1_c[c]
    ax.text(v2_c[c] + 1.0, y[i] - h_bar / 2, f"{v2_c[c]:.1f}% (+{diff_val:.1f} pp)", va="center", fontsize=9, fontweight="bold", color="#0B4F8A")
ax.set_yticks(y)
ax.set_yticklabels([f"{zh_map[c]}\n({c})" for c in order], fontsize=9.5)
ax.set_xlabel("定位召回率（%，pp 表示百分點）", fontsize=10.5)
ax.set_xlim(0, 128)
ax.set_title("官方測試集（500 組）六類缺陷定位召回率比較：V1 vs V2", fontsize=12, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.legend(loc="lower right", fontsize=9.5)
plt.tight_layout()
fig.savefig(OUT / "fig3_test_class_recall_v1_vs_v2.png")
plt.close(fig)

# --- Fig 4: V2 Remaining FN Failure Taxonomy ---
fn_rows = read_csv("stage4_final/v2_fn_failure_taxonomy.csv")
counts = Counter(r["reason"] for r in fn_rows)
reason_zh = {
    "filtered_by_thickness_rad_2.5": "框內最大半徑 < 2.5 px",
    "filtered_by_min_area_20": "框內前景不足 20 像素",
    "overlap_below_threshold": "有重疊但 IoU 低於門檻",
    "matching_conflict": "一對一配對衝突",
    "removed_by_3x3_opening": "開閉運算後框內無前景",
}
items = counts.most_common()
r_lbls = [reason_zh.get(k, k) for k, _ in items]
r_vals = [v for _, v in items]
tot_fn = sum(r_vals)

fig, ax = plt.subplots(figsize=(8.4, 3.9), dpi=300)
y = np.arange(len(r_lbls))
bars = ax.barh(y, r_vals, color=["#E07A5F", "#F2CC8F", "#81B29A", "#3D405B"], height=0.55)
ax.invert_yaxis()
for bar, v in zip(bars, r_vals):
    ax.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v} 件 ({v/tot_fn*100:.1f}%)", va="center", fontsize=9.5, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(r_lbls, fontsize=10)
ax.set_xlabel("漏檢真實框數 (FN)", fontsize=10.5)
ax.set_xlim(0, max(r_vals) * 1.28)
ax.set_title(f"V2 最終模型於官方測試集剩餘漏檢原因推估（總 FN = {tot_fn} / 3,140）", fontsize=12, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
fig.savefig(OUT / "fig4_v2_fn_taxonomy.png")
plt.close(fig)

# --- Fig 5: Synthetic Perturbation & Auto-Registration Recovery ---
reg = read_csv("stage4_final/synthetic_registration_benchmark.csv")
sc_labels = [
    "原始未擾動\n(V2 基準)",
    "合成平移\n(未校正)",
    "合成平移\n(相位相關校正)",
    "平移＋旋轉\n(未校正)",
    "平移＋旋轉\n(ECC 歐氏校正)",
]
f1s = [float(r["f1"]) * 100 for r in reg]
ms_v = [float(r["avg_ms"]) for r in reg]
colors = ["#4C72B0", "#C44E52", "#2CA02C", "#C44E52", "#1F77B4"]

fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)
bars = ax.bar(sc_labels, f1s, color=colors, width=0.55)
for bar, f1, ms in zip(bars, f1s, ms_v):
    ax.text(bar.get_x() + bar.get_width() / 2, f1 + 1.8, f"F1: {f1:.2f}%\n({ms:.1f} ms)", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("F1-score (%)", fontsize=10.5)
ax.set_ylim(0, 108)
ax.set_title("合成幾何擾動與自動影像校正效能比較（官方測試集前 100 組）", fontsize=12, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
fig.savefig(OUT / "fig5_synthetic_registration.png")
plt.close(fig)

for filename, source, key, title in [
    ('fig6_pad.png','stage3_v2_explore/pad_sensitivity.csv','pad','開發集外擴敏感度（1,000 組）'),
    ('fig7_groups.png','stage4_final/v2_by_subset.csv','group','官方測試集依資料夾群組分層')]:
    data=read_csv(source)
    labels=[r[key]+' px' if key=='pad' else ('新群組' if r[key]=='new' else '共享群組')+'（'+r['images']+' 組）' for r in data]
    fig,ax=plt.subplots(figsize=(8.5,4.3),dpi=300)
    x=np.arange(len(data))
    for i,(metric,col) in enumerate(zip(('precision','recall','f1'),('#586C97','#349480','#D97942'))):
        bars=ax.bar(x+(i-1)*0.28,[100*float(r[metric]) for r in data],width=.27,label=metric.upper(),color=col)
        if metric=='f1' or key!='pad': ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,105)
    ax.set_ylabel('百分比 (%)')
    ax.set_title(title,pad=30)
    ax.legend(ncols=3,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/filename)
    plt.close(fig)
print("All 7 figures saved to:", OUT.resolve())
