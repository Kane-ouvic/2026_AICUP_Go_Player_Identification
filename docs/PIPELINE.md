# 各模組的輸入與輸出

所有腳本的固定輸入位置由 `configs/paths.json` 決定（`src/common/gopaths.py` 讀取；可用環境變數 `GO_PATHS` 指到別的檔案）。相對路徑以 `GO_WORK` 為基準。

## 1. 路徑設定的項目

| 鍵 | 內容 | 由誰產生 |
|---|---|---|
| `train_csv` | 主辦單位的 `train_<段位>.csv`（10 個檔案，共 1,000,000 盤） | 主辦單位 |
| `train_csv_v11` | 同一批棋譜的 v1.1 版本（SGF 內含 `HD` 標籤） | 主辦單位 |
| `tests_all` | 8 個測試 CSV（原題組與新題組的 candidates／test）與 `sample_submission_player_v2.csv` | 主辦單位 |
| `tests_new` | 只含新題組 4 個 CSV 的資料夾 | 從上一項複製 |
| `index_db` | 對局索引（SQLite：每盤的檔名、列號、玩家、meta-train／meta-val 分組） | `data/build_index.py` |
| `store` | 前處理後的訓練棋譜（棋子存活區間格式） | `data/stage1.py preprocess` |
| `ext_consolidated` | 整併後的外部棋譜 `<來源>/part-*.jsonl.gz`（玩家名稱已雜湊） | `data/external/sgfcons.py` |
| `ext_store` | 外部棋譜的 store（格式同 `store`） | `data/build_ext_store.py` |
| `katago_python` | KataGo v1.15.0 的 `python/` 資料夾 | 自行下載 |
| `humansl_ckpt` | `b18c384nbt-humanv0.ckpt` | 自行下載 |
| `harness_pools` | 開發題組定義 `pools.json` | `scoring/xbuild_job.py` |
| `harness_xeval` | 開發題組的棋譜清單（`manifest.json`、`handles.json`） | `encoders/build_xeval.py` |
| `real_ref` | 家族 A 對正式新題組的嵌入向量資料夾；家族 B／C 以它的棋譜順序為準 | `encoders/reopen_predict.py` |
| `rank_work` | 段位特徵的工作資料夾（`data/`、`runs/`、`feats_xfit/`） | `rank_features/*.py` |
| `rank_groups` | 每一組要計算段位特徵的棋譜清單 `<組名>/index/games.json` | 見第 6 節 |
| `t2_store`、`t2_fit_npz`、`t2_fit_map`、`t2_val_script`、`t2_tests` | 與競賽二共用的輸入：競賽二格式的棋譜 store、保留作為驗證的玩家名單 | 競賽二的前處理 |

## 2. 棋譜 store（`store/`、`ext_store/`）

`meta.json` 加上以 `numpy.memmap` 讀取的陣列：每顆棋子一列（落點、顏色、出現的手數、被提走的手數），每盤棋記錄目標玩家的執色、玩家編號與原始位置（`train_3D.csv:17`）。任一手之前的 17 個平面（己方 8 個歷史盤面、對方 8 個、執色）由 `go_stage1.features.windows` 即時還原，與官方教學程式逐位元相同。

## 3. 編碼器的輸出

| 檔案 | 內容 |
|---|---|
| `<run>/config.json` | 完整訓練設定、store 的雜湊值、訓練腳本的雜湊值 |
| `<run>/best_model.pt`／`best_few.pt` | 模型權重（`best_few.pt`：10 盤候選、1／2／3／5 盤題目的驗證分數最佳） |
| `<run>/history.json`、`complete.json` | 每個 epoch 的損失與驗證分數；各權重檔的 sha256 |

驗證用的 300 位玩家從 meta-train 中依種子固定抽出，不參與該模型的訓練；meta-val 玩家在訓練時完全不讀取。

## 4. HumanSL 特徵（`tokens/<組>/r<rank>/`）

| 檔案 | 形狀 | 內容 |
|---|---|---|
| `pt.bin` | (手數, 384) float16 | 落子點的主幹輸出向量 |
| `pool.bin` | (手數, 384) float16 | 主幹輸出的全盤平均 |
| `sc.bin` | (手數, 8) float16 | 該手的 log 機率、機率名次、policy 熵、最大 log 機率、pass 的 log 機率、勝率差、目數、合法點比例 |
| `meta.bin` | (手數, 3) int16 | 手數時間、落點、在整盤中的位置 |
| `games.json`、`done.json` | | 每盤棋的範圍與狀態 |

每盤只取目標玩家的前 256 手（不含 pass）。網路設定：profile `rank_1d`、policy channel 0、FP16、不做對稱平均；貼目依 `HD` 標籤設為 6.5 或 0.5。

## 5. 開發題組與嵌入向量

`pools.json`：`{"pools": [{"name": "D1-0", "design": "D1", "candidates": [{"player", "games", "colors", "label"}, …600 位], "questions": [{"player", "k", "games", "colors", "label"}, …400 題]}, …12 組]}`。棋譜以 `tr:train_<段位>.csv:<列號>` 表示。`real_sets.json` 是正式新題組的同格式描述（題目多一個 `qid`，沒有 `label`）。

嵌入向量：
* 開發題組：`npz`，含 `keys`（棋譜清單）、`valid`、每個模型的 `<模型名>_sym0` 與 `<模型名>_tta`（(盤數, 256)）。多個檔案可以一起給 `run_final.py`，同名陣列以後面的檔案為準。
* 正式題組：`embeddings_{pub,priv,pub2,priv2}.npz`，`keys` 為 `c:<game_id>`（候選人的棋）或 `q:<question_id>:<i>`（題目的第 i 盤）。

## 6. 段位特徵

* `rank_groups/<組>/index/games.json`：`[{"game_key": "tr-<檔案序號>-<列號>", "player_id", "label", "hd", "target_color"}, …]`。我們的分組是：每位訓練玩家依固定種子排列自己的 `HD ∈ {0, 1}` 棋譜，每 20 盤一組，共四組（`expand`、`expand2`、`expand3`、`expand4`）；這份清單由競賽二的資料準備程式產生，任何能寫出相同格式的程式都可以取代。
* `rank_work/feats_xfit/<組>/<game_key>.npz`：`logp`（(手數, 10)，每一手在 10 個段位條件下的 log 機率）與 `is_target`（是否為目標玩家的著手）。每盤棋由沒有看過該玩家的那個微調模型計分。
* 正式新題組：`hsl_real_m1.npz`（`keys`、`ll`：本人著手的 10 類 log-likelihood 總和、`n`：手數）與 `hsl_opp_m1_shard*.npz`（對手著手）。

## 7. 輔助項

| 檔案 | 內容 |
|---|---|
| `levers.json` | 只看本人著手的 naive-Bayes 段位頭（類別偏移 `b`、依盤數的溫度 `tau`、先驗 `pi`） |
| `r1b_head.json` | 加入對手著手證據的段位頭 |
| `r6_model.txt` | LightGBM 配對判斷模型（143 維特徵；每個正例配 10 個負例，共 132,000 組配對，來自 3,000 位不在開發題組中的玩家） |

## 8. 最終計分（`pipeline/run_final.py`）

輸入：`configs/final_system.json` 列出的檔案。計算順序與各項定義：

1. **PLDA 分數（B2）**：對每個模型，以題組自己候選人的組內共變異數做白化（收縮 0.1），在白化空間以題組外的玩家估計玩家間共變異數並對角化；分數為計入候選人盤數 n 與題目盤數 k 的對數概似比。
2. **融合（F1）**：`style = Σ_m w_m · rowz(S_m)`，`w_m ≥ 0`，以 softmax cross-entropy 擬合。開發題組的 D1 題組用「其他 7 個 D1 題組」的權重，D2 用全部 D1；正式題組用全部 12 個題組。
3. **合併**：`S = rowz(style) + λ1(k) · C_R1b + λ2(k) · rowz(V)`；`C_R1b = log Σ_c p_q(c) p_cand(c) / π_c`。
4. **軟性指派**：`p_q(c) = softmax(β_k · S[q, c])`；答案向量的先驗 `∝ ρ^(Q − 用到的不同候選人數)`；`ρ` 以無標籤的邊際概似估計；依後驗邊際機率排名。
5. **原題組**：5 個模型各自的高斯對數概似取平均，Hungarian 演算法決定第一名，其餘依分數。

輸出：`submission.csv`、`fusion_weights.json`、`harness_report.json`、`real_report.json`、`result.json`；逐題的開發題組分數存在 `harness_perq_private.npz`（不含任何測試資料）。
