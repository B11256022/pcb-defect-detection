# DeepPCB｜第二階段操作與驗收

## 最短操作路徑
1. 僅需下載 PCB_YOLO_Colab.ipynb，開啟 https://colab.research.google.com/ ，選「檔案 → 上傳筆記本」。本專案含備份與本機分析資料，不用上傳整包。
2. 選「執行階段 → 變更執行階段類型 → GPU」，T4 可用時優先選用。點「全部執行」，依提示同意存取你自己的 Google 雲端硬碟。請先確認筆記本程式內容。首次需連網，雲端硬碟建議保留至少 1 GB。GPU 類型與配額由 Colab 決定。
3. 正式訓練使用 YOLOv8n COCO 預訓練權重，30 epochs × 三個種子。若無 GPU 會在開頭停止。重連後從頭執行，會跳過有完成紀錄的訓練；中斷時若有可讀 last.pt 會嘗試續跑。若 GPU 記憶體不足，先保留原資料夾，將 RUN 換新名稱並把正式 batch 8 改為 4，三次使用一致設定重跑，記錄變更。若要重新開始，請用新 RUN，避免混入其他版本。
4. 等到第 7 步印出壓縮檔位置。第 8 步下載失敗可直接在「我的雲端硬碟」取得 PCB_YOLO_30e_v1_results.zip。先核對 seed42、seed43、seed44 六類與定位結果都存在。請自行保存結果 ZIP。無須提供密碼、雲端硬碟授權或分享整個雲端資料夾。
5. 若有問題請保留出錯儲存格最後的例外訊息及步驟。切勿把不完整的訓練當作三種子平均。

## 已有成果
- 本機完整資料核對與轉換，audit/counts.csv 為影像和標註框統計，splits.csv 為逐張名單。classes.png 是原始標註局部示例，不能當 YOLO 預測。選取三個完整資料夾 group44000、group50600、group77000 作驗證，與其餘訓練群組互斥。官方測試集跨開發集共享部分資料夾。驗證過 4,503 個檔案雜湊以及 10,013 筆框座標轉換回推。相同檔案內容未跨切分，不能保證原始大圖互斥。
- 只將 *_test.jpg 作為 YOLO 的輸入。「test」檔尾代表待測影像，分割則依官方清單。原始類別 1～6 依序轉 0～5。V2 使用額外模板，開發期間已看過完整 1,000 張。官方測試資料曾在先前版本評估過，不得宣稱首次盲測。
- audit/baseline.csv 是原版 E1、V1、V2 共同定位與 V2 擾動詳細數據，ablation.csv 是開發集單項消融，robustness.csv 為測試集各條件 F1。example 圖自左向右為待測圖、差異、遮罩、疊圖。藍色為命中的標註、黃色為漏檢、綠色為命中的預測、紅色為誤檢。僅擾動待測圖。light70 代表像素乘 0.7，light130 乘 1.3 後飽和，blur2 為高斯 σ=2，noise 為高斯標準差 10 的 3 個種子。上述是合成擾動，不屬於真實場域驗證。
- 本機實測 Python 3.12、OpenCV 5.1.0、NumPy 2.2.6、PyTorch 2.8 CPU、Ultralytics 8.3.228。第一階段使用 OpenCV 4.12，主結果 TP/FP/FN 一致。本機已用 16 張訓練、8 張驗證、8 張測試走通 1 輪 CPU 小規模流程，這些數據與權重沒有打包為正式成績。正式 Colab 訓練已完成，三組統計及逐圖預測在上層 evidence/。

## 結果的解讀
- compare.csv 共同定位，真值與預測忽略類別，以 IoU 降序一對一貪婪配對，0.33 與 0.50 分列。YOLO 先跨類別 NMS（IoU 0.7），再依驗證集定位 F1@0.50 選門檻，固定用於兩個 IoU 及所有測試擾動。掃描 0.01 及 0.05～0.95（間隔 0.05），同分選高門檻。V2 無信心排序，六類 mAP 不適用。
- summary.csv 的 native 為六類 YOLO 原生測試，AP50、AP50:95 與原生 P/R，與共同定位不同。各 seed 的 six_class 內有 PR 與混淆矩陣。樣本標準差分母為 n−1。noise42 等是擾動條件，與模型訓練種子不同維度。輸出均需先按條件分組再解讀。
- cpu.csv 與 speed.csv 是同一執行階段 CPU，預載官方前 100 組、暖機、batch=1、各測三輪。V2 使用模板與待測影像，YOLO 使用單張；包含前處理、各自推論和框輸出，不含讀檔、GUI 或評估。YOLO 速度使用驗證選定門檻。若途中更換 CPU 應在同一裝置重跑三次 bench 再彙總。權重 MB 按檔案位元組除以 1,000,000。整體系統端到端耗時仍需在展示筆電另測。

## 本機備份
本包不含重複的原始 PCBData、訓練後權重或虛擬環境。使用獨立 Python 環境安裝 PyTorch、torchvision 與 ultralytics==8.3.228，依序執行 python fetch.py、python train.py、python metrics.py、python extra.py、python evaluate.py、python summary.py。正式訓練需 CUDA。僅驗證流程可用 python train.py --smoke 和 python evaluate.py --smoke。勿以 smoke_only 內容報告成績。Colab 筆記本已內建上述程式。
- 資料 https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1
- 初始權重 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
- 標註格式 https://docs.ultralytics.com/datasets/detect/
