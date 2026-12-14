# PCB 缺陷檢測 · 第十一組

以 DeepPCB 成對影像展示 OpenCV 傳統定位與 YOLOv8n 六類預測。四組範例隨附。可在沒有模型的情況下獨立展示傳統法。

![DeepPCB 六類標註範例，非模型輸出](training/audit/classes.png)

## 線上展示

- [Streamlit 線上展示（V2 與 YOLOv8n）](https://npust-pcb-defect-detection.streamlit.app/)
- 雲端展示使用 cloud-demo 分支與種子 42 權重，CPU 推論。若服務休眠，重新喚醒後再操作；本機可用 03_Demo.bat。
- 單張展示結果與雲端耗時不等同於正式 500 張測試統計；未完成產線實測或五人試用。

## 查閱與重現

本專案是數位影像處理課程的研究原型。DeepPCB 作者在 [README](https://github.com/tangsanli5201/DeepPCB) 指定資料集僅供研究使用。隨附範例僅用於教學研究展示。
- 只看結果：下方表格及 [各種子實驗檔](evidence/) 可直接瀏覽，不需 GPU。
- 核對數據：在專案根目錄以 Python 3 執行 `python verify.py` 及 `python verify_results.py`，檢查已存結果，並不重新訓練。
- 操作系統：依下方 Windows 步驟啟動。本機 YOLO 並排模式需匯入已訓練的權重；可由雲端直接操作。
- 重跑模型：下載 [Colab 筆記本](training/PCB_YOLO_Colab.ipynb) 並使用 GPU。實驗設定見各種子 args.yaml。
- [開發集重跑](reference/stage2_experiments/trainval_summary.csv) 包含期中 E1–E6 共 23 組設定。期末 E1–E4 分別為方法比較、消融、穩健性和錯誤分析。

## 正式測試結果

500 張影像、3,140 個框。定位忽略類別，六類 mAP 僅適用 YOLO。YOLO 取種子 42、43、44 平均。

|方法|定位 F1@0.33|定位 F1@0.50|六類 mAP50|CPU FPS|
|---|---:|---:|---:|---:|
|傳統 V2|88.97%|87.93%|不適用|72.22|
|YOLOv8n|92.95%|92.59%|94.68%|6.93|

[方法比較](evidence/compare.csv) · [三次數據](evidence/summary.csv) · [速度](evidence/speed.csv) · [64 秒字幕展示影片](PCB_Demo_64s.mp4)

![左為原圖、中為標註、右為預測](evidence/cases.png)

種子 42 在上圖 20085291 命中全部 9 處，下圖 20085311 漏檢 2 處且誤判 1 處。原始影像與標註來自 DeepPCB。此原型尚未驗證產線適用性。

## Windows 快速啟動

使用 64 位元 Python 3.12，解壓至短路徑。第一次安裝需要網路。每步待視窗顯示 SUCCESS 或 OK 才繼續。

1. 雙擊 01_Setup.bat 建立 .venv、安裝傳統版依賴、檢查既有統計。
2. 雙擊 03_Demo.bat，瀏覽 http://localhost:8501 。保留命令視窗，結束時按 Ctrl+C。04_Test_GUI.bat 可選跑介面測試。02_Run_All.bat 需要完整資料，展示不必執行。
3. 要加入 YOLO，先停止展示。把自己訓練的 PCB_YOLO_30e_v1_results.zip 原封不動放在本檔旁，雙擊 05_Import_YOLO.bat。首次安裝 PyTorch 需要較多時間和空間。成功後重開 03，勾選「並排比較 YOLOv8n」。若匯入失敗可先展示 V2。
4. 只匯入自己信任的 Colab 結果。模型載入可能執行程式碼。程式僅讀取 seed42 下的 weights/best.pt、finished.json、validation_thresholds.csv。重匯前先移走 models/seed42 備份。三個檔案須來自同一輪訓練，程式無法驗證來源真偽。

## 指令啟動

從專案根目錄、已啟用的 Python 3.12 虛擬環境執行。

```bash
python -m pip install -r requirements.txt
python verify.py
python verify_results.py
python test_gui.py
python test_compare.py
python -m streamlit run pcb_baseline/app.py --server.address localhost
```

正式雙模型展示另執行以下兩行，再重新啟動 Streamlit。

```bash
python -m pip install -r requirements-yolo.txt
python import_results.py PCB_YOLO_30e_v1_results.zip
```

## 展示順序

1. 選 00041000、V2、相位相關，確認 dx=0、IoU=0.33。
2. 按「示範右移 8 px」回到本機第一張範例，在隨附資料中為 00041000。左側未校正、右側相位相關。切換定位疊圖和差異圖，完成後按「還原預設值」。這是操作示例，勿當作測試集總成績。
3. 選 20085291 示範鼠咬缺口，再以 44000058 對照。勾選「並排比較 YOLOv8n」切換為模型比較，此時雙欄左邊使用模板校正，右邊只讀相同待測圖。上傳時請提供等尺寸模板與待測圖，選填標註每行 x1 y1 x2 y2 class_id（1–6）。無標註時只顯示預測。
4. 保留兩份 CSV。YOLO 類別順序為 open、short、mousebite、spur、spurious_copper、pin_hole。傳統法按標註類別統計定位命中，沒有預測類別。

## 重現實驗

- [DeepPCB 原始資料](https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1) 取出 PCBData 放在根目錄後執行 python run_all.py。參考統計在 reference/，新結果寫入 runs/。範例與資料來源授權見 [MIT](DeepPCB_LICENSE.txt)。
- [訓練筆記本](training/PCB_YOLO_Colab.ipynb) 下載後上傳至 [Colab](https://colab.research.google.com/)，依 [訓練說明](training/README.md) 使用 GPU。800 訓練、200 驗證、500 測試。三個種子 42、43、44。正式實驗數據在 evidence/。模型權重另存於 Colab 結果 ZIP。
- 傳統法使用過完整 1,000 張開發集，官方測試集曾評估。V2 在 500 張、3,140 個標註框上定位 F1 為 88.97%（IoU ≥ 0.33）。[參考結果](reference/stage4_final/test_comparison_summary.csv)。與原資料集分類評估規則不同。
- 展示使用 seed 42。灰階轉三通道、640、信心起點 0.01、跨類 NMS IoU 0.7、最多 300 框。驗證集定位 F1@0.50 最高的信心門檻，同分取較高門檻。兩法以 IoU 由高到低一對一配對，忽略類別。六類 mAP 另見訓練評估流程。單張時間不能換算成正式跨方法 FPS。
- test_compare.py 使用模擬輸出測介面。正式效能需用三份完整實驗紀錄。執行環境和浮點運算可能影響邊界案例。
- 第三方工具 [Streamlit](https://github.com/streamlit/streamlit)、[OpenCV](https://github.com/opencv/opencv)、[Ultralytics](https://github.com/ultralytics/ultralytics) 各依其授權使用。


## 查核與展示

- python verify_results.py 可檢查各種子定位統計與平均值，不需要權重。
- 已匯入種子 42 時，python bench_ui.py 可使用三張隨附測試影像量測 AppTest，結果寫入根目錄 ui.csv。原始紀錄在 evidence/ui.csv。此測試包括框架開銷，不含瀏覽器渲染。
- 00041000 屬訓練集，僅示範平移校正。還原後若滑桿未同步，核對上方 dx 並手動歸零。正式雙方法比較請選 20085291、20085299 或 44000058。
- main 分支不含帳戶憑證、模型權重或完整資料集；cloud-demo 分支另含正式 seed 42 的展示權重。請依各自的授權使用第三方元件。

## 評估範圍

同一 Xeon CPU 上 OpenCV 為 1 執行緒，PyTorch 在 YOLO 列為 1，在 V2 列為 2，但 V2 不用 PyTorch 推論。詳見 [硬體](evidence/hardware.txt) 及 [測速列](evidence/seed42/cpu.csv)。速度不含 GUI 和讀檔。三個訓練種子均採 hsv_v=0.4。公開資料和合成擾動不代表工廠實測。未執行五人試用。影片為實機截圖加字幕，無旁白。
