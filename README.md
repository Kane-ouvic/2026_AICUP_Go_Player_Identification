# AI CUP 2026 圍棋棋力與風格預測競賽 — 競賽一：從圍棋棋譜集辨識玩家

隊伍：TEAM_11543

Private leaderboard：0.8915750 / Rank 16（Public leaderboard：0.8936906 / Rank 13，共 136 隊）

本專案是 AI CUP 2026 秋季賽「競賽一：從圍棋棋譜集辨識玩家」的完整解法。給定一位玩家的 1～20 盤棋，要在 400～600 位候選人中找出同一位玩家。我們把每一盤棋編碼成「棋風向量」，以語者辨識領域的 PLDA 計分與可學習的模型融合比對候選人，再加上段位證據與「整個題組一起決策」的軟性指派。

![系統架構](images/architecture.png)

上圖（a）為訓練流程，（b）為判讀（推論）流程。

---

## 方法摘要 (Method)

| 階段         | 作法                                                                                                                                                                                                   | 對應程式                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| 1 棋風編碼器 | 三個家族共 94 個模型，全部以 GE2E 損失訓練：**A** 逐手 CNN + 對局 Transformer（23 個）；**B** 凍結的 KataGo HumanSL 主幹特徵 + Transformer（31 個）；**C** 同 B，但每個批次混入外部棋譜的玩家（40 個） | `src/encoders/`、`src/katago/`                                 |
| 2 棋風分數   | 每個模型各自做「依題組調整的 PLDA」（B2），再以非負權重融合（F1）；94 個模型中有 18 個得到非零權重                                                                                                     | `src/scoring/bk_rules.py`、`style_backend.py`                  |
| 3 段位證據   | 微調 HumanSL 得到每盤棋的 10 類段位 log-likelihood，做成段位相容項與配對判斷模型（LightGBM）                                                                                                           | `src/rank_features/`、`src/scoring/xeval_r1b.py`、`r6_eval.py` |
| 4 整題組決策 | 合併分數後，對同一題組的 400 題做軟性指派：多數題目來自不同玩家，所以題目之間會互相競爭候選人                                                                                                          | `src/scoring/soft_assign.py`                                   |
| 5 產生提交檔 | 新題組用以上流程；原題組（400 對 400）用 5 個模型的高斯計分加一對一指派                                                                                                                                | `src/pipeline/run_final.py`                                    |

編碼器的結構（上：家族 A 自行訓練的逐手 CNN；下：家族 B／C 使用的凍結 HumanSL 主幹；右：兩者共用結構的對局層級 Transformer）：

![編碼器](images/encoders.png)

### 成績 (Results)

每一次上傳的 Public 分數（依上傳順序）：

![Public 分數進展](images/public_progress.png)

各步驟在開發題組上的貢獻（開發題組是從訓練資料中保留、未參與訓練的 1,593 位玩家裡，取棋譜足夠的 1,317 位仿照正式新題組建立的 12 個題組；D2 為每題不同玩家、D1 為可重複抽樣）：

![各步驟的貢獻](images/model_ladder.png)

![依題目盤數的消融](images/ablation_by_k.png)

成功與失敗的實驗、以及系統仍然較弱的地方：

![實驗結果](images/experiments_forest.png)

![錯誤分析](images/error_analysis.png)

---

## 專案結構

```
2026_AICUP_Go_Player_Identification/
├── README.md
├── requirements.txt
├── configs/
│   ├── paths.example.json        # 資料與中間產物的位置（複製成 paths.json 後修改）
│   ├── final_system.json         # 最終預測腳本的輸入設定（含合併權重）
│   ├── members.json              # 94 個模型的訓練設定與融合權重
│   └── recipes/p4_old_pools.json # 原題組使用的 5 個模型
├── docs/
│   ├── PIPELINE.md               # 各模組的輸入／輸出與中間檔格式
│   ├── EXTERNAL_DATA.md          # 外部棋譜來源、授權條款與處理方式
│   └── VERIFICATION.md           # 重現性檢查的範圍與結果
├── images/                       # 架構圖與實驗結果圖
├── slurm/                        # Slurm 範例腳本
└── src/
    ├── common/gopaths.py         # 路徑設定
    ├── data/                     # 資料稽核、索引、棋譜前處理、外部棋譜整併
    ├── encoders/                 # 家族 A：CNN + Transformer 編碼器（訓練、嵌入）
    ├── katago/                   # 家族 B／C：HumanSL 特徵抽取與 Transformer 編碼器
    ├── rank_features/            # 微調 HumanSL，產生每盤棋的段位 log-likelihood
    ├── scoring/                  # PLDA 計分、融合、段位相容、配對判斷、軟性指派、開發題組
    └── pipeline/run_final.py     # 從嵌入向量一路算到提交檔
```

---

## 環境配置 (Installation)

實際使用的環境：Red Hat Enterprise Linux 9.6、Python 3.11.17、PyTorch 2.6.0（CUDA 12.4 版）、NVIDIA H200（單張 143 GB）；所有工作以 Slurm 提交。HumanSL 的特徵抽取與微調當時在 Python 3.9.21、PyTorch 2.5.1 下執行。

### 1. 建立 Python 環境

```bash
conda create -n go-player python=3.11 -y
conda activate go-player
```

### 2. 安裝套件

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 3. 取得 KataGo 原始碼與 HumanSL 權重

```bash
export GO_WORK=/path/to/work          # 所有資料與中間產物的根目錄（預設為 <repo>/work，已列入 .gitignore）
mkdir -p $GO_WORK/third_party && cd $GO_WORK/third_party
git clone --branch v1.15.0 --depth 1 https://github.com/lightvector/KataGo.git KataGo-v1.15.0
wget https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt
```

程式只使用 KataGo 的 `python/` 資料夾（盤面邏輯、輸入特徵與 PyTorch 模型定義）。

### 4. 放置資料並設定路徑

```bash
cp configs/paths.example.json configs/paths.json   # 依實際位置修改；相對路徑以 $GO_WORK 為基準
```

- `data/training/`：主辦單位的 `train_*.csv`（10 個檔案）；`data/training-v1.1/`：含 `HD` 標籤的 v1.1 版本
- `data/tests/`：8 個測試 CSV 與 `sample_submission_player_v2.csv`；`data/tests_new/`：只放新題組的 4 個 CSV
- 各項目的說明見 [docs/PIPELINE.md](docs/PIPELINE.md)

---

## 功能使用說明 (Usage)

以下每一步都在 GPU 節點上執行（`slurm/` 內有範例腳本）。指令中的 `$GO_WORK` 即上面設定的根目錄。

### 1. 資料稽核與索引

```bash
python src/data/stage0.py audit $GO_WORK/data/training/train_*.csv \
    --database $GO_WORK/index/audit.sqlite --output $GO_WORK/index/data-audit.json
python src/data/build_index.py $GO_WORK/data/training/train_*.csv \
    --database $GO_WORK/index/game-index.sqlite --manifest-dir $GO_WORK/index/episodes \
    --audit-report $GO_WORK/index/data-audit.json --summary $GO_WORK/index/game-index.json --seed 42
python src/data/audit_overlap.py $GO_WORK/data/training/train_*.csv \
    --index $GO_WORK/index/game-index.sqlite --database $GO_WORK/index/overlap.sqlite --summary $GO_WORK/index/overlap.json
```

- **功能**：檢查 100 萬盤棋譜、建立對局索引，並以玩家為單位切成 meta-train（6,414 人）與 meta-val（1,593 人，完全不參與訓練）；另外檢查兩邊沒有重複或對稱等價的棋譜。
- **輸出**：`index/game-index.sqlite`、`index/episodes/`（驗證用題組）、稽核報告。

### 2. 棋譜前處理

```bash
python src/data/stage1.py preprocess $GO_WORK/data/training/train_*.csv \
    --index $GO_WORK/index/game-index.sqlite --manifest-dir $GO_WORK/index/episodes \
    --index-report $GO_WORK/index/game-index.json --overlap-report $GO_WORK/index/overlap.json \
    --output $GO_WORK/store --workers 12
```

- **功能**：重播每盤棋，存成「棋子存活區間」格式；任一手之前的 17 個盤面平面都可以即時還原。
- **輸出**：`store/`（807,382 盤訓練棋、6,412 位玩家）。

### 3. 外部棋譜（公開資料）

```bash
bash src/data/external/dl.sh <url> <output file>                     # 下載；來源清單見 docs/EXTERNAL_DATA.md
python src/data/external/sgfcons.py run --src kgs --tasks <tasks.json> --out $GO_WORK/external/consolidated/kgs --work <tmp dir>
python src/data/build_ext_store.py --consolidated $GO_WORK/external/consolidated \
    --sources kgs,fox,fox_ha1=fox,tygem --out $GO_WORK/external/ext-store \
    --min-games 20 --max-games 60 --max-ha 1 --workers 64 --overlap-csv $GO_WORK/data/training/train_*.csv
```

- **功能**：把 KGS、Fox、Tygem 的公開棋譜整併成統一格式（玩家名稱一律雜湊，不保留原名），挑出有 20 盤以上的玩家，每人最多取 60 盤，並確認與競賽棋譜沒有重複。
- **輸出**：`external/ext-store/`（303,815 位玩家、14,116,063 筆「玩家–對局」資料）。

### 4. 訓練家族 A：CNN + Transformer 編碼器

```bash
# 基礎模型（E3–E7，種子 42–46；E4、E6、E7 開啟對稱擴增）
python src/encoders/stage2.py train --store $GO_WORK/store --run-dir $GO_WORK/runs/e4 \
    --require-cuda --resume --epochs 30 --seed 43 --symmetry-augment
# 開局偏重裁切與較長的裁切
python src/encoders/train2.py --store $GO_WORK/store --run-dir $GO_WORK/runs/run-p3-open80k96 \
    --seed 62 --symmetry-augment --open-prob 0.8 --k-moves 96 --epochs 30
# 批次中混入外部玩家
python src/encoders/train3.py --store $GO_WORK/store --run-dir $GO_WORK/runs/run-p3-ext50 \
    --seed 70 --symmetry-augment --open-prob 0.8 --k-moves 64 --epochs 30 \
    --ext-store $GO_WORK/external/ext-store --ext-frac 0.5 --ext-loss separate
```

- **功能**：以 GE2E 損失訓練；每個批次 32 位玩家 × 8 盤 × 32～96 手。重新送出同一指令會從 `last.pt` 接續。
- **輸出**：`best_model.pt`（原本的驗證題最佳）、`best_few.pt`（少盤數驗證題最佳，最終系統使用）、`config.json`、`history.json`。
- 每個模型的完整參數在 [configs/members.json](configs/members.json)。單一模型在一張 H200 上約需 10～20 小時。

### 5. 抽取 HumanSL 特徵（家族 B／C 的輸入）

```bash
# 競賽棋譜、開發題組與正式新題組；每張 GPU 一個行程，--rank r --world W 表示第 r／W 份
python src/katago/kg_tokens.py --rank 0 --world 8 --out $GO_WORK/tokens --groups real,harness,train
# 外部棋譜：先固定抽出 38,000 位玩家 × 20 盤，再抽取特徵
python src/katago/kgext_subset.py --out $GO_WORK/ext-tokens/subset --players 38000 --games 20 --seed 20261113
python src/katago/kgext_tokens.py --rank 0 --world 32 --out $GO_WORK/ext-tokens --workers 11
```

- **功能**：以原始（未微調）的 HumanSL 網路對目標玩家的每一手做一次前向計算，存下落子點的主幹向量（384 維）、全盤平均（384 維）與 8 個 policy／value 純量。
- **輸出**：`tokens/{train,harness,real}/`（約 131 GB）、`ext-tokens/ext/`（約 119 GB）。每個資料夾在開始前會先跑一次正確性檢查（`gate.json`）。

### 6. 訓練家族 B／C：HumanSL 特徵 + Transformer

```bash
python src/katago/train_kg.py --tokens $GO_WORK/tokens --run-dir $GO_WORK/kg-runs/kgDr30K96E60R0 --name kgDr30K96E60R0 \
    --dropout 0.3 --k-moves 96 --epochs 60 --rank-weight 0 --seed 97
python src/katago/train_kg2.py --tokens $GO_WORK/tokens --run-dir $GO_WORK/kx-runs/kx50RjE150 --name kx50RjE150 \
    --ext-tokens $GO_WORK/ext-tokens --ext-frac 0.5 --ext-loss joint --dropout 0.3 --k-moves 96 --epochs 150 --seed 130
```

- **功能**：特徵已快取，所以每個 epoch 只要約 0.5 分鐘。訓練結束後會自動用 `best_few.pt` 產生開發題組與正式新題組的嵌入向量。
- **輸出**：`<run>/best_few.pt`、`<run>/harness/shard-0-of-1.npz`、`<run>/real/embeddings_{pub2,priv2}.npz`。

### 7. 建立開發題組並計算嵌入向量

```bash
python src/scoring/xbuild_job.py --out $GO_WORK/harness/build            # pools.json、real_sets.json
python src/encoders/build_xeval.py --out $GO_WORK/harness/xeval --pools $GO_WORK/harness/build/pools.json
python src/encoders/embed_eval.py --evalset $GO_WORK/harness/xeval --models <models.json> \
    --shard 0 --shards 1 --out $GO_WORK/harness/embeddings/ordinary
```

- **功能**：只用 meta-val 玩家仿照正式新題組建立 12 個題組：每組 600 位候選人 × 10 盤、400 題（1／2／3／5 盤各 100 題）。D1（8 組）題目的玩家可重複，D2（4 組）為 400 位不同玩家加 200 位干擾候選人。
- **輸出**：`pools.json`（題組定義）、各模型的嵌入向量 `npz`。

### 8. 段位特徵（微調 HumanSL）

```bash
python src/rank_features/dataprep.py && python src/rank_features/xfit_prep.py     # 玩家分組、對半切成 K1／K2
python src/rank_features/gen_train.py --num-shards 8 --workers 12 --runs 4         # 產生訓練列
python src/rank_features/train_ft.py --config src/rank_features/configs/X1.json --out $GO_WORK/rank_features/runs/X1
python src/rank_features/infer_xfit.py --group expand --tag M1 --model <X1 checkpoint> && python src/rank_features/merge_xfit.py --group expand
python src/rank_features/hsl_real.py --out $GO_WORK/rank_features/real --build $GO_WORK/harness/build
python src/rank_features/hsl_opp.py  --out $GO_WORK/rank_features/real/opp --build $GO_WORK/harness/build
```

- **功能**：把 10 個段位類別對應到 HumanSL 的段位條件輸入後微調 2 個 epoch；玩家對半切成兩份，各訓練一個模型，每盤棋由「沒看過該玩家」的模型計分（交叉擬合）。輸出每盤棋本人著手與對手著手的 10 類 log-likelihood 總和。
- 這一段與本隊的競賽二解法共用程式；它依賴的玩家分組檔格式見 [docs/PIPELINE.md](docs/PIPELINE.md)。

### 9. 訓練段位相容項與配對判斷模型

```bash
python src/scoring/xeval.py     --out $GO_WORK/levers/r1  --build $GO_WORK/harness/build
python src/scoring/xeval_r1b.py --out $GO_WORK/levers/r1b --build $GO_WORK/harness/build --levers $GO_WORK/levers/r1/levers.json
python src/scoring/r6_eval.py   --out $GO_WORK/levers/r6  --build $GO_WORK/harness/build --levers $GO_WORK/levers/r1/levers.json --r1b $GO_WORK/levers/r1b
```

- **輸出**：`levers.json`（只看本人著手的段位頭）、`r1b_head.json`（加入對手著手）、`r6_model.txt`（LightGBM 配對判斷模型，143 維特徵）。訓練用的玩家都不在開發題組裡。

### 10. 正式題組的嵌入向量（家族 A）

```bash
python src/encoders/reopen_predict.py --test-dir $GO_WORK/data/tests --out $GO_WORK/real/old_pools \
    --recipe configs/recipes/p4_old_pools.json --workers 12 --loader-workers 10 --save-embeddings
```

- **功能**：重播測試棋譜並以 recipe 中列出的模型計算嵌入向量（含 8 向對稱平均）。家族 B／C 的嵌入向量已在步驟 6 產生。把各模型的 `embeddings_{pub2,priv2}.npz` 合併到同一個資料夾（`real/merged/`）。

### 11. 最終計分並產生提交檔

```bash
python src/pipeline/run_final.py --config configs/final_system.json --workers 12
```

- **功能**：重新計算所有數字：開發題組上各模型的 PLDA 分數 → 融合權重 → 合併分數 → 軟性指派的校正參數 → 正式新題組的排名 → 原題組的排名 → `submission.csv`，並檢查格式。
- **輸出**：`<out>/submission.csv`、`fusion_weights.json`、`harness_report.json`（開發題組各階段分數）、`real_report.json`。12 核心約需 25 分鐘，不需要 GPU。

---

## 重現性說明 (Reproducibility)

整理成本 repo 之後，我們在同一座叢集上做了下列檢查（細節與限制見 [docs/VERIFICATION.md](docs/VERIFICATION.md)）：

| 檢查                                                                              | 結果                                                                                                  |
| --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `run_final.py` 由快取的嵌入向量重新計算 94 個模型的分數、融合權重、合併分數與指派 | 產生的 `submission.csv` 與實際上傳的檔案**逐位元相同**（sha256 `f2c74399…1176b`，1,600 列差異為 0）   |
| 融合權重與開發題組分數                                                            | 與競賽期間的紀錄完全相同（D1／D2：融合 0.8077／0.8079 → 合併 0.8156／0.8164 → 指派後 0.8159／0.8489） |
| 軟性指派的合成自我測試（`python src/scoring/soft_assign.py selftest`）            | 通過                                                                                                  |
| 訓練腳本試跑（`train_kg2.py`，16 步並輸出嵌入向量）                               | 正常結束                                                                                              |
| 全部模組匯入                                                                      | 通過                                                                                                  |

編碼器的完整訓練、特徵抽取與外部資料整併沒有在整理後重跑；這些腳本是當時使用的程式，只做了路徑替換。重新訓練的權重不會逐位元相同（GPU 浮點運算順序），分數應在種子變異範圍內。

完整重新訓練 94 個模型並抽取外部特徵約需數百個 GPU 小時；`configs/members.json` 標出了在任何一次融合中權重非零的 20 個模型，只訓練這些模型即可得到相同的融合結果。

---

## 參數設定摘要 (Parameters)

- **編碼器 A**：17+1 個輸入平面、6 個殘差區塊 × 128 通道、4 層 Transformer（d=256、8 頭、FF 1024、dropout 0.1）、輸出 256 維；GE2E + 0.3·policy CE + 0.1·rank CE；AdamW 3e-4、weight decay 0.01、warm-up 500 步、cosine decay、bf16 自動混合精度。
- **編碼器 B／C**：輸入 384+384+8 維、4 層 Transformer（d=256，少數為 384）、dropout 0.1～0.5；30～200 epoch × 2,000 步；每批 32～96 位玩家 × 8 盤 × 64～128 手；外部玩家占批次的 25～75%。
- **PLDA（B2）**：白化收縮 0.1；題組外的玩家數 717（開發題組）／1,317（正式題組）。
- **融合（F1）**：94 個非負權重，L-BFGS-B，softmax cross-entropy。
- **合併權重**（題目 1／2／3／5 盤）：段位相容項 0.3／0.1／0／0，配對判斷模型 0.2／0.5／0.3／0.3。
- **軟性指派**：ρ 格點 0.7～0.003；Gibbs 24／64 條鏈、100 次暖身 + 300 次取樣；種子 20261114。

---

## 外部資源 (External resources)

| 資源                                   | 用途                                         | 來源與授權                                            |
| -------------------------------------- | -------------------------------------------- | ----------------------------------------------------- |
| KataGo HumanSL `b18c384nbt-humanv0`    | 家族 B／C 的凍結特徵；微調後提供段位證據     | KataGo v1.15.0 release；KataGo Neural Network License |
| KataGo 原始碼 v1.15.0（`python/`）     | 盤面邏輯、網路輸入特徵、PyTorch 模型定義     | https://github.com/lightvector/KataGo （MIT 式授權）  |
| KGS 棋譜（u-go.net）                   | 外部玩家（訓練時的額外身分）                 | 頁面載明經 KGS 創辦人同意提供                         |
| Fox 棋譜（featurecat/go-dataset）      | 同上                                         | 資料庫本身為 GPL-3.0                                  |
| Tygem 棋譜（yenw/computer-go-dataset） | 同上                                         | 未標示授權                                            |
| AI CUP 2026 官方教學程式               | 盤面特徵與基準網路（`go_stage1/network.py`） | https://github.com/AILAB-NDHU/AICup-2026-Tutorial     |
