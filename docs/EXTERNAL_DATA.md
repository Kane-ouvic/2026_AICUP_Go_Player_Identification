# 外部資料與預訓練模型

競賽規則允許使用公開的外部資料、開源程式與預訓練模型，但必須在報告中註明。本文件列出最終系統實際用到的外部資源；逐檔的下載網址、sha256 與下載時間在 [EXTERNAL_SOURCES_FULL.md](EXTERNAL_SOURCES_FULL.md)。

## 1. 預訓練模型

| 項目 | 內容 |
|---|---|
| 模型 | KataGo HumanSL `b18c384nbt-humanv0`（18 個 nested-bottleneck 區塊、384 通道） |
| 下載 | https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt （323,752,318 bytes，sha256 `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27`） |
| 授權 | KataGo Neural Network License（https://katagotraining.org/network_license/ ） |
| 用途 1 | 原始權重凍結，作為家族 B／C 編碼器的逐手特徵抽取器（`src/katago/kg_tokens.py`） |
| 用途 2 | 以競賽訓練棋譜的 10 個段位類別微調，輸出每盤棋的段位 log-likelihood（`src/rank_features/train_ft.py`） |
| 程式 | KataGo v1.15.0 的 `python/` 資料夾（`board.py`、`features.py`、`model_pytorch.py`、`modelconfigs.py`、`sgfmetadata.py`），MIT 式授權 |

## 2. 外部棋譜

最終系統使用三個來源，全部是公開下載的棋譜集合：

| 來源 | 下載位置 | 條款（發布者的說明） | 整併後盤數 | 有 20 盤以上的玩家 |
|---|---|---|---:|---:|
| KGS（7 段以上與 4 段以上兩組） | https://u-go.net/gamerecords/ 、https://u-go.net/gamerecords-4d/ | 頁面載明經 KGS 創辦人同意提供；未標示授權 | 1,058,866 | 8,890 |
| Fox（含無貼目對局的子集） | https://github.com/featurecat/go-dataset | 資料庫為 GPL-3.0；伺服器營運方沒有另外的聲明 | 18,906,028 | 281,407 |
| Tygem 9 段對局 | https://github.com/yenw/computer-go-dataset | 未標示授權 | 1,490,758 | 13,579 |

另外下載並整併、但**最終系統沒有使用**的來源：OGS（za3k 2025 collection）、TOM、NNGS、CWI 日本職業棋譜。

### 處理方式

1. **只保留棋步**：整併時只留下棋盤大小、讓子／貼目標記、黑白雙方的棋步與玩家代號。玩家名稱在讀取當下就以 `sha256("<來源>:<名稱>")` 的前 16 碼取代，原名不寫入任何檔案、紀錄或模型。
2. **篩選**：19 路、80～1,500 手、讓子標記 0 或 1；每位玩家至少 20 盤，超過 60 盤者以固定種子抽 60 盤。
3. **與競賽資料不重複**：以 8 種盤面對稱比對，外部棋譜與 100 萬盤競賽棋譜完全相同（或對稱等價）的盤數為 0。
4. **結果**：303,815 位玩家、14,116,063 筆「玩家–對局」資料、11,522,090 盤不重複的棋。家族 C 的 HumanSL 特徵只抽取其中固定的 38,000 位玩家 × 20 盤。

### 用途與界線

* 外部玩家只在訓練編碼器時當作「額外的身分」：每個批次中一部分玩家來自外部資料，和競賽玩家一起計算 GE2E 損失。段位輔助損失只用競賽棋譜。
* 外部資料沒有用於驗證、沒有用於選擇模型，也沒有用來查詢測試題目的來源、對局或答案。
* 競賽資料與外部資料中的玩家都只以匿名代號處理，本專案不嘗試辨識任何真實使用者。

## 3. 其他開源資源

| 資源 | 用途 |
|---|---|
| AI CUP 2026 官方教學程式（https://github.com/AILAB-NDHU/AICup-2026-Tutorial ） | 17 平面的盤面特徵定義與基準網路 |
| PyTorch、NumPy、SciPy、LightGBM、sgfmill、threadpoolctl、py7zr、libarchive-c | 訓練、數值計算、棋譜解析與壓縮檔讀取 |
