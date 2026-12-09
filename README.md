# dmtp-hibana-lab

在 [Hibana](https://github.com/sharar-project/hibana)（Qwen4-35B-A3B，單台 DGX Spark／GB10）上實作並量測 **DMTP**
（原生 MTP 頭猜第 1 個 token，DFlash 類區塊草稿器猜第 2–7 個）的實驗紀錄。
English: plan, logs, notes, tools and raw results for implementing and measuring DMTP speculative decoding in Hibana.

## 狀態（隨 `PROGRESS.md` 更新）

W3（MTP 草稿深度 n 掃描，`notes/w3.md`）已跑完：MTP 固定 n=2／3 與 fast 預設持平、n=4 在單請求（c1）低約 11%、8 並行時固定 n=2／3 比預設快約 19%；MTP 與 DFlash2（現役）在 zh＋code 的 aggregate 上差在 ±5% 內、勝負取決於 prompt 類型（zh MTP 快、code DFlash2 快），規則下不宣稱誰快；**DMTP 的速度仍沒有量測**。

P2（實作）完成、正確性窗口 W1 已跑：`HIBANA_PROPOSER=dmtp`（含每個 batch 區間一張的 CUDA graph 版）在 fork 上，Mac CPU
單元測試、真 FlashInfer／真 CUDA graph 的 GPU 測試通過，在真目標上能啟動並生成；L2 一致性（`notes/w1.md`）：DMTP、DFlash2、
MTP 對「不開推測」都是 0/16 逐字相同（這個引擎的已知數值性質），DMTP 的分歧位置分佈與另兩者相近；**teacher-forced 近平手
檢查已在 W2 第一步做了**（`notes/w2.md`）：D1 的近平手比例不低於 C0／C1，但有「分歧但 margin 大」的點（C0／C1 也有，常在同一位置），
依規則閘門停下、W2 在 4 分鐘後還原，**等決定怎麼處理這個閘門**。**DMTP（D1）還沒有速度量測**；報告見 `REPORT.md`（結論先講，限制與未驗證項齊列）。
沒有 D1 的正式數字，這裡不宣稱 DMTP 比 DFlash2 快或慢。已知成本：DMTP 草稿器常駐記憶體 9.5–10 GiB（DFlash2 約 2.3、MTP 約 5.7）。

## 內容

| 路徑 | 內容 |
|---|---|
| `notes/w1.md` | W1 窗口：停／起紀錄、GPU 單元測試、L2 一致性、沒做成的項目 |
| `notes/w2.md` | W2 窗口（被閘門攔下）：停／起紀錄、GPU 測試重跑、近平手檢查結果與解讀、需要決定的事 |
| `notes/w2b-proposal.md` | W2b 提案（尚未授權）：近平手改用 decode 路徑重播、閘門 v2、窗口內容與長度上限、風險 |
| `notes/w3.md` | W3 窗口（MTP 草稿深度 n 掃描）：窗口紀錄、decode tok/s、每位置接受率、記憶體、判定規則結果、未驗證項 |
| `REPORT.md` | **報告**（結論先講、證據分級、限制與未驗證清單；DMTP（D1）沒有速度數據；MTP 對 DFlash2 無勝負、取決於題型；尚未經授權人審閱、不發布） |
| `PLAN.md` | 規劃（可行性、架構、正確性三層定義、記憶體預算、窗口程序、量測矩陣）。公開版已去識別 |
| `PROGRESS.md`, `MODEL_LOG.md` | 進度與每階段使用的模型（含時間，Asia/Taipei） |
| `notes/` | 我們的實測與對照筆記（例如 `mtp-vintage.md`：服務中的 MTP 頭是哪一版） |
| `vendor-notes/` | 對第三方論文、程式、權重卡的**閱讀筆記**（不含第三方原始碼） |
| `tools/` | `bench.py`（只打測試埠，拒絕正式埠）、`compare.py`、`make_prompts.py`、`prompts.jsonl`＋sha256、`extract_mtp.py`（只用 HTTP Range 取 `mtp.*`）、`mtp_vintage.py` |
| `raw/` | 原始 JSON（附 `SHA256SUMS`） |

實作在 fork：<https://github.com/h2ocloud/hibana-dmtp>，分支 `dmtp-proposer`（`hibana/model/dmtp_draft.py`、
`hibana/proposers/dmtp.py`、`docs/dmtp.md`、`tests/unit/test_dmtp_*.py`）。

## 來源與致謝

- 方法：DMTP（arXiv 2611.37561）。
- 引擎：Hibana（Apache-2.0）。
- 區塊草稿器方程式與檢查點契約：`Sylvan820/sglang-dmtp`（SGLang 分支，Apache-2.0），權重 `Piggy12/Qwen4-35B-A3B-dmtp`
  （卡片宣告 Apache-2.0；本 repo 不轉載權重）。
- 目標模型：`Qwen/Qwen4-35B-A3B`。
- 未複製任何無授權專案（例如 llama.cpp 的 DMTP patch）的程式碼。

## 授權與去識別

Apache License 2.0（見 `LICENSE`、`NOTICE`）。公開前每次推送都過一道掃描：不含金鑰、token、內網位址、主機名、帳號、
家目錄路徑；內部服務與腳本名稱以通用說法取代（因此 `PLAN.md` 開頭註明為公開版）。
