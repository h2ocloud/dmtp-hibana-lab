# DMTP 併入 Hibana：實作、驗證與量測報告

> **狀態**：P4 報告，工作者定稿（2026-12-09（三）12:5x，Asia/Taipei）；已審閱，授權發布。涵蓋 P2（實作）、W1（正確性窗口，09:13–09:53）、W2 第一步（近平手檢查，10:17–10:21）、W3（MTP 草稿深度 n 掃描，11:34–12:30）。所有數字都連到 `raw/` 的原始檔（`raw/SHA256SUMS` 可核對）。

證據分級（每個結論都標）：**[A]** 我們實測（原始檔在 repo，可重現）｜**[B]** 推算（由 [A] 的數字組合，假設寫明，不是量測）｜**[C]** 發布者自報（論文、模型卡、官方文件）｜**[D]** 第三方自報｜**[E]** 推論／未驗證。

---

## 0. 結論先講

**2026-12-09（三）維運決策：現役維持 DFlash2；DMTP 因無速度數據，暫不切換。**

**一句話**：DMTP 在 Hibana 上做成了，正確性證據與現役推測器同等級，**但 DMTP（D1）沒有任何速度（tok/s）數據**，所以「DMTP 比 DFlash2 快或慢」目前無從回答；W3 量到的是 MTP 與 DFlash2 的速度——**兩者無勝負，取決於題型**。

1. **做成了** **[A]**：`HIBANA_PROPOSER=dmtp` 在我們的 Hibana fork（`h2ocloud/hibana-dmtp`，分支 `dmtp-proposer`，commit `b95c6c7`）上能用：原生 MTP 頭猜第 1 個 token，Piggy12 的 DFlash 型區塊草稿器猜第 2–7 個，目標一次驗證 8 列；有 eager 參考版與「每個 batch 區間一張 CUDA graph」的版本。Mac CPU 單元測試、Spark 上真 FlashInfer／真 CUDA graph 的 GPU 測試通過；在真目標（現役的無審查 NVFP4 權重）上啟動，生成 16 題 × 2 次 × 256 token 無錯誤。

2. **DMTP（D1）沒有速度數據** **[A: 事實]**。我們沒有在任何窗口量過 D1 的 tok/s：W2 在第一步被正確性閘門停下，W2b 尚未授權；W3 範圍只有 MTP 與 DFlash2。唯一和 D1 速度有關的是 W1 單請求的 tokens/round 與引擎內部每輪計時，據此**推算**每秒 token 數 **[B]**：fast 下 C1（MTP）81、C0（DFlash2，現役）75、D1 70 tok/s；exact 下 C0 58、D1 57、C1 53。推算的 D1/C0 是 0.94（fast）、0.97（exact），低於 PLAN 預先訂的「D1 比 C0 快」門檻（1.05），但**這是推算，不是量測**：W3 實測 c1，C0 81.1（W1 推算 74.9）、MTP 自適應 85.4（推算 81.0），推算低估約 5–8%，排序沒變 **[A 對 B]**，所以 0.94 本身就有 ±5% 以上的不確定。**不能寫「D1 比較慢」，也不能寫「比較快」。**

3. **MTP 對 DFlash2（現役）：無勝負，取決於題型** **[A]**（W3：同窗口、同權重、fast、greedy、思考關；zh 8＋code 6 題；decode tok/s 中位數）：

   | | c1 | c4 | c8 |
   |---|---|---|---|
   | aggregate，DFlash2（C0）／MTP 自適應 | 81.1／85.4 | 189.0／192.0 | 290.4／235.1 |
   | aggregate 比值 MTP 自適應／C0 | 1.054 | 1.016 | 0.809 |
   | 每請求中位數，**zh 題** C0／MTP | 60.4／**76.8** | 36.3／**42.5** | 27.4／27.1 |
   | 每請求中位數，**code 題** C0／MTP | **145.8**／99.5 | **84.5**／59.6 | **67.5**／38.3 |

   zh 題 MTP 快（c1 約 +27%），code 題 DFlash2 快（c1 約 +47%）；兩者在 aggregate 上差在 ±5% 內，規則（PLAN §9：快＝c1 ≥ 1.05 且 c4 ≥ 1.03）下是持平或無結論；8 並行 DFlash2 較好。**所以不寫「MTP 比 DFlash2 快」，也不寫「慢」**；實際工作負載的題型組成決定誰贏。

4. **MTP 草稿深度（W3）** **[A]**：固定 n=2、n=3 與 fast 預設（自適應）在 c1／c4 持平（±2%）；**n=4 在 c1 低約 11%**（對 n=2 −11%、對 n=3 −10%、對預設 −12%；c4 低 3.5–5%，不到規則的「較慢」門檻，所以只寫 c1 的事實）。8 並行時固定 n=2／n=3 比 fast 預設快約 19%（c8 不在判定規則內）。每位置存活率顯示 n≥3 的邊際效益很小（位置 2 約 0.14、位置 3 約 0.04 個 token／輪）**[E 解釋]**。

5. **平均接受長度（tokens/round，含 bonus token）** **[A]**：W1 單請求 16 題：D1 2.59（fast）／2.61（exact），C0 2.45／2.42，C1 2.14／2.20。D1 比 C0 高 6%／8%，但引擎內部每輪計時長 13%／11%（36.8 對 32.6 ms；46.2 對 41.6 ms）。W3（zh＋code）：C0 2.58–2.64、MTP 2.14–2.32。各設定驗證寬度不同，`accepted/proposed` 的分母也不同，**不可互比**；W1 與 W3 的 prompt 集合不同，也不可互比。

6. **正確性：「greedy 下與不開推測逐 token 相同」在這個引擎上對任何推測器都不成立** **[A]**：C0、C1、D1 對不開推測（C3）都是 0/16 題逐字相同，三者兩兩之間也是 0/16；W3 的 5 種設定之間 c1 也是 0/14（同設定重複 14/14 相同）。這是引擎已知的數值性質（目標算術隨列數／驗證寬度／批次形狀改變），不是 DMTP 獨有。
   - W2 teacher-forced 近平手檢查 **[A]**：D1 的近平手比例 0.88（exact）／0.81（fast），不低於 C0（0.81／0.81）與 C1（0.88／0.75）；但有「分歧但 margin 大」的點（exact 7、fast 10，合計 17；各 48 點），C0、C1 也有，且多個設定常在同一 prompt、同一 token 位置選到同一個 token。依規則閘門停下。
   - 判讀 **[E]**：大 margin 點主要來自共用的目標路徑（prefill／decode／寬 verify 三種算術形狀不一致，fast 另有專家預算），不是 D1 的 bug。**未驗證**這個判讀；fast 下 2 個只有 D1 是 suspect 的位置尚未釐清；每格只有 16 個點。
   - 結論：**沒有證據顯示 D1 比現役推測器更偏離不開推測的輸出，但 D1 也沒有被證明「正確」。**

7. **記憶體** **[A]**：推測器常駐記憶體：D1 9.5–10.0 GiB、MTP 5.5–5.8、DFlash2 2.2。引擎的 GPU 記憶體預算是固定的（`max_allocated` 61.7–65.9 GiB），D1 多吃的來自 KV 頁池：W1 fast 的 KV 頁數 D1 2,022,687、C1 2,484,662、C0 2,715,259（D1 比 C0 少約 25%）。拆解（MTP 頭一份、草稿器權重 0.67 GiB、第 4 層全上下文 K/V 池）是 **[E]**，可優化、未做。D1 沒有 FP8 草稿路徑（C0 預設 FP8）。TTFT（W3，短 prompt、前綴快取暖）p50 0.06–0.14 s，各設定沒有差別。

8. **權重配對的事實** **[A]**：現役 checkpoint 的 MTP 頭是 12/4 版（`849378c8`，6 個 tensor 抽樣比對），也就是 Piggy12 訓練時對應的那一版；12/7、12/8 的新頭與它差 24–27%。所以 D1（現役舊頭＋Piggy12）是貼近訓練條件的配對，D2／C2（新頭）是不配對，**尚未量測**。

9. **與發布者／第三方數字的關係**：Piggy12 卡片的接受長度（宏平均 3.55；Alpaca 2.62、MT-Bench 2.84）**[C]** 與我們的 2.6 **不可直接比**（卡片未標溫度、驗證協議與硬體，prompt 集合不同，我們的 target 是量化的無審查權重）。Hibana 官方文件單人 fast DFlash2 95.5 對 MTP 84.6 **[C]**、NVIDIA 論壇 vLLM 101.5 對 71.5 **[D]** 都報 DFlash2 較快；我們 W3 在 code 題同方向、在 zh 題相反（結論 3），prompt 集合與思考開關不同，**不可互比**。

10. **限制（讀以上結論時必須帶著）**——詳 §6：
    - **D1 沒有速度數據**（結論 2）。
    - **題型只有 zh 和 code**：W3 速度只用 zh 8＋code 6 題；**沒有 long prompt**（8k／32k 的 decode 與冷啟 TTFT 都沒量）。結論 3 本身說明結果對題型組成敏感。
    - **只跑 2 個量測 pass**（＋1 個暖機；僅 C0 c8 補到 3 個）：個位數百分比的差距不要解讀。
    - **沒有 C3（不開推測）對照**：不知道各設定相對不開推測快多少；輸出與不開推測的比較只有 W1 的 16 題。
    - **ms／輪是推算值**：報告中的每輪毫秒來自引擎內部計時累計（草稿＋驗證＋接受），不是逐輪牆鐘量測，W3 的整格值還混合不同並行度；由它推出的 tok/s 是 [B]。

11. **下一步（需要授權）**：又一個停機窗 W2b（W3 已用掉授權的第三個窗；`notes/w2b-proposal.md`：近平手改用 decode 路徑重播、新閘門、含 D1 的速度矩陣，上限 3.5 小時）。授權人 11:14 的回覆被解讀為「先不開」，所以停在這裡。**不能寫的話**：「DMTP 比 DFlash2 快／慢」「D1 輸出正確」「MTP 比 DFlash2 快／慢」「n=4 較慢」「新 MTP 頭比舊頭快」——都沒有量測支持。

---

## 1. 背景與問題

- **DMTP**（arXiv 2611.37561《A Better First Token for Block Drafting via MTP》）**[C]**：每輪先由目標模型自己的 MTP 頭提第 1 個 token（T1），再把 T1 與 MTP 的隱藏表示（rank-256 殘差）餵給 DFlash 型區塊草稿器，以雙錨點 `[A, T1, MASK×6]` 並行猜 T2–T7，目標一次驗證。論文數字（Qwen3.6／3.8，**沒有 Qwen4**）：接受長度比 DFlash 高 10.68–28.25%；SGLang 四卡吞吐高 17–24%。
- **Qwen4 的 DMTP 權重**：`Piggy12/Qwen4-35B-A3B-dmtp`（Apache-2.0，684.5 MiB，約 359M 參數；要有雙錨點與殘差，RadixArk 的 DFlash2 草稿不能直接用）。我們固定在 revision `dfa64aae…`，檔案 sha256 `63b3df91…4c6a`，驗過。
- **Hibana**：我們的 fork 在單台 DGX Spark（GB10）上服務 Qwen4-35B-A3B 的無審查 NVFP4 權重，現役推測器是 RadixArk DFlash2（fast：單請求一次猜 9 個，2–4 請求 7 個）。
- **問題**：把 DMTP 做進 Hibana，它在我們的硬體、我們的權重、我們的設定下是否比現役 DFlash2 快、輸出是否一樣正確？

## 2. 實作了什麼（fork 上的 DMTP）

一輪（細節 `docs/dmtp.md`）：MTP 頭從待處理 token A 走一步得 T1 與 `h_mtp`；8 列區塊 `[A, T1, M+1…M+6]`，T1 的嵌入加上 `proj(down_proj(RMSNorm(h_mtp)))`；5 層 hyper-connection 解碼層（第 0–3 層 2048 視窗、第 4 層全上下文，區塊內非因果）；top-16 候選 lattice 的貪婪走法得 T2–T7；目標驗證 `[A, T1…T7]`（驗證寬度 8，與其他推測器共用同一條驗證路徑）；上下文 K/V 來自目標的五個 tap。

| 項目 | 內容 |
|---|---|
| 程式 | `hibana/model/dmtp_draft.py`（草稿器＋selector）、`hibana/proposers/dmtp.py`（proposer）、`dmtp_graphs.py`（每個 batch 區間一張 graph，FlashInfer paged prefill、page size 1）、`mtp.py` 的 `first_step`、factory／settings／preflight／spec_budget／CLI／server 的接線。8 個 DMTP commit（`45af2e3` … `b95c6c7`），相對 fork 的基準（`58eb261`）+2250／−42 行，其中 `hibana/` 約 +824、`tests/` 約 +1173 |
| 測試 | Mac CPU 41 個 DMTP 單元測試（含與獨立參考實作的 oracle 對照、end-to-end identity 測試）；Spark GPU：`tests/gpu/test_dmtp_graphs.py` 9 個（對參考注意力於 2047／2048／2049 視窗邊界、hot-key 視窗邊緣、graph 重播對未擷取版、device lattice 對 host 貪婪走法）；視窗位置做過突變檢查（`window−1`／`+3` 會失敗） |
| 來源與授權 | 演算法依論文與 `Sylvan820/sglang-dmtp`（Apache-2.0）的公開描述重寫，保留署名（`THIRD_PARTY_NOTICES`）；**沒有複製**授權不明的 llama.cpp DMTP patch |
| 已知限制 | 只有 greedy（取樣情形未做 M4）；沒有裝置端的 T1 回饋（M3）；沒有 FP8 草稿路徑；第 4 層 K/V 池與 KV 頁池一樣大（記憶體成本，§4.7） |

## 3. 方法與證據來源

| 項目 | 怎麼量 | 等級 | 檔案 |
|---|---|---|---|
| L1 數值對照 | 真 Piggy12 權重＋隨機目標特徵（CPU），對獨立轉寫的參考實作；float32／bf16；上下文 1–2500 | [A] | `notes/l1-parity.md`、`raw/p2/l1_parity_*.json` |
| MTP 頭版本 | HTTP Range 取三個官方 revision 的 6 個小 tensor（共 30.1 MiB）與現役 checkpoint 逐 tensor 相對 L2 | [A] | `notes/mtp-vintage.md`、`raw/p2/mtp_vintage.json` |
| GPU 測試 | W1／W2 窗口內，`tests/gpu -k "dmtp or dflash2 or mtp"`（90 個） | [A] | `notes/w1.md`§2、`notes/w2.md`§2、`raw/w1/gpu_tests.log`、`raw/w2/gpu_tests_A.log` |
| L2 一致性 | 16 題（zh 8、code 6、long 2）×2 次，greedy、思考關、256 token、每個請求前清前綴快取、一次一個請求；`exact`（`HIBANA_STABLE_NUMERICS=1`）與 `fast` 兩個 profile；C3／C0／C1／D1；token id 比對 | [A] | `notes/w1.md`§3、`raw/w1/` |
| 近平手檢查 | 對 L2 的每個分歧點，spec 0、進程內，prefill「prompt＋共同前綴」，讀下一個 token 的 log-prob（W2；判準：top1–top2 差 < 0.5 nats 或設定的 token 是 top-2 ＝近平手） | [A] | `notes/w2.md`、`raw/w2/near/` |
| 接受長度與每輪時間 | `/get_server_info` 的 `spec_stats` 累計（W1 L2 流程） | [A]（單請求、16 題、無暖機規則） | `raw/w1/*/*/l2.json` |
| 「推算 tok/s」 | tokens/round ÷ round ms | [B]（假設：單請求、每輪時間就是牆鐘時間，不含 prefill 與取樣額外開銷） | 本文 §4.6 |
| W3 速度（C0 與 MTP） | `bench.py`：zh 8＋code 6 題、greedy、思考關、512 token、1 暖機＋2 量測 pass、並行 1／4／8；判定＝aggregate tok/s 中位數（每請求 p50／p95、TTFT 為附） | [A] | `notes/w3.md`、`raw/w3/` |
| 每位置接受率（C0 與 MTP） | `HIBANA_TRACES` 請求 trace，依 pass 起訖時間切出量測 pass | [A] | `raw/w3/traces/`、`raw/w3/w3_table.md` |
| 發布者／第三方數字 | 論文、模型卡、官方文件、論壇 | [C]／[D] | `research/refs.md` 的整理 |

固定條件：同一份權重（現役 checkpoint）、`prompts.jsonl`（sha256 `ab08e8b4…4913`）、測試埠 39321、`--max-batch 8 --context-length 262144`、`HIBANA_SSD=0`、T0、思考關。測試 instance 一次只開一個。

---

## 4. 結果

### 4.1 L1 數值對照（草稿器與 selector 對獨立參考）**[A]**
真 Piggy12 權重、隨機目標特徵、CPU（`notes/l1-parity.md`）。float32 下 Hibana 與參考的最後隱藏狀態逐列最大相對 L2 誤差 8.5e-4／1.1e-3（兩個 seed，上下文最長 2500，含 2048／2049 視窗邊界），selector 的 top-16 集合與貪婪路徑（T2–T7）完全相同、lattice 分數最大差 ≤ 6e-5。PLAN 的門檻「< 1e-3」在 seed 12 以 1.12e-3 略超過——但把**參考本身**的輸入只抖動 6e-8，參考的輸出就變動 9.4e-4／1.4e-3，同量級，所以這個門檻對「隨機輸入＋真權重」本身不可達。bf16 對 float32 的差（1.2–1.3）不是實作誤差：參考在輸入被 bf16 四捨五入時自己就變 0.7–1.0。**限制**：輸入是隨機特徵、詞表頭是 8192 列替身、沒有與 SGLang 本尊對照；bf16 草稿在**真目標特徵**上是否穩定**未驗證**（需要 `--traces` 的一格）。

### 4.2 現役 checkpoint 的 MTP 頭是哪一版 **[A]**
六個 tensor 的相對 L2：四個 norm 與舊版（`849378c8`）位元相同，與 12/7、12/8 的版本差 0.7–6.8%；兩個大矩陣與舊版差 0.7–1.2%（Q8_0 往返），與新版差 24–27%；12/7 與 12/8 兩版相同。→ 現役是舊頭。**限制**：31 個 tensor 只比 6 個（大的專家 tensor 沒比）。

### 4.3 GPU 單元測試 **[A]**
W1：90 個被選中，`10 failed, 19 passed, 7 skipped, 54 errors`；W2（補上測試 unit 缺的 ninja）：`5 failed, 28 passed, 7 skipped, 50 errors`。**沒有任何 DMTP 測試失敗**；Qwen4 的 tap 測試（草稿讀的 attn-input tap 的位置）在 W2 通過。剩下的失敗與錯誤全在別的 target 的測試檔（27B、Flash-Next、Nemotron、Inkling：`unexpected model config`、`KeyError: llm_config` 等，checkpoint 不是 Qwen4），7 個略過是 Flash-Next 草稿不在快取。**沒有在基準 commit 上對照這些別的 target 的失敗。**

### 4.4 L2：與不開推測（C3）的逐 token 一致性 **[A]**

| profile | 設定 | 兩次相同 | 與 C3 逐字相同 | 首個分歧 token（中位數） | 分歧在 token ≤ 1 |
|---|---|---|---|---|---|
| exact | C3（不開推測） | 16/16 | — | — | — |
| exact | C0 DFlash2 | 15/16 | 0/16 | 9.0 | 4 |
| exact | C1 MTP 舊頭 | 16/16 | 0/16 | 7.0 | 4 |
| exact | **D1 DMTP** | 16/16 | 0/16 | 9.5 | 4 |
| fast | C3 | 16/16 | — | — | — |
| fast | C0 | 16/16 | 0/16 | 5.5 | 3 |
| fast | C1 | 16/16 | 0/16 | 5.5 | 2 |
| fast | **D1 DMTP** | 16/16 | 0/16 | 10.0 | 0 |

- 原本訂的門檻「D1 逐題一致數 ≥ min(C0, C1)」形式上成立（0 ≥ 0），但**沒有鑑別力**，W2 起不再當門檻。
- **清前綴快取是必要的**：第一次執行沒清，連 C3 自己也只有 9/16 兩次相同（第二次請求命中前綴快取，走另一條 prefill 路徑，連第一個 token 都會變）；舊資料留作 `exact/*.noflush`。
- 為何會是 0／16：這個引擎的目標算術不是「列數／驗證寬度不變」的（`docs/operations.md#numerical-limits`），所以 greedy 下「開不開推測」本來就不保證逐 token 相同；這不是 DMTP 獨有，現役的 C0 同樣 0/16。

### 4.5 近平手檢查（W2，teacher-forced）**[A]**，判讀 **[E]**
每個分歧點，用 spec 0 重算（prefill「prompt＋共同前綴」）下一個 token 的分佈。近平手：top1–top2 差 < 0.5 nats，或設定選的 token 是 top-2。

| profile | 設定 | 分歧點 | 近平手 | suspect（大 margin） | 近平手比例 | token index 1 的點（其中近平手） |
|---|---|---|---|---|---|---|
| exact | C0 | 16 | 13 | 3 | 0.81 | 4（2） |
| exact | C1 | 16 | 14 | 2 | 0.88 | 4（4） |
| exact | D1 | 16 | 14 | 2 | 0.88 | 4（2） |
| fast | C0 | 16 | 13 | 3 | 0.81 | 3（2） |
| fast | C1 | 16 | 12 | 4 | 0.75 | 2（1） |
| fast | D1 | 16 | 13 | 3 | 0.81 | 0（0） |

- D1 的近平手比例沒有低於 C0／C1，但每格只有 16 點，**這張表分辨不了「D1 與現役一樣」和「D1 稍差」**。
- 大 margin 的點**不是 D1 獨有**：exact 的 7 列落在 4 個位置、其中 3 個位置被不只一個設定撞上，只有 D1 的位置 0 個；fast 的 10 列落在 7 個位置，`zh06` 第 3 個 token 被 C0、C1、D1 三者同時撞上、選了同一個字（比 argmax 低 2.5 nats，而不開推測的 token 就是 argmax），只有 D1 的位置 2 個（`zh03@10`、`zh08@26`），只有 C0 的 1 個、只有 C1 的 2 個。
- **方法限制（重要）**：不開推測（C3）自己的 token 在這個 prefill 分佈裡，exact 有 29／48、fast 有 20／48 個分歧點**不是 argmax**——所以 prefill 重算不是 C3 decode 路徑的忠實替身；在 exact 下，這個檢查有一部分是在量「prefill 與 decode 的算術差」，不是量推測器。
- **index 0 從不分歧**（它是 prefill 取樣的第一個 token）；**index 1 最常分歧**（exact 下三個設定各 4 題，`zh03`、`zh04`、`zh08` 三題三者都在 index 1 分歧）。index 1 是第一個由 decode／verify forward 產生的 token，也就是第一個「算術形狀改變」的位置。假說 **[E]**：這是 index 1 集中的原因；W2b 的 decode 路徑重播可以直接檢驗。
- DECISIONS-P3 的規則：任何「分歧但 margin 大」＝可能是 bug，停下。我照做：W2 在第一步後還原、沒有量速度。

### 4.6 接受長度、每輪時間與「推算 tok/s」（W1 的 `spec_stats`）**[A] 原始量；推算 [B]**

| profile | 設定 | 驗證深度 | tokens/round | accepted/proposed | round ms | 推算 tok/s **[B]** |
|---|---|---|---|---|---|---|
| exact | C0 | 7 | 2.42 | 0.205 | 41.6 | 58.1 |
| exact | C1 | 4 | 2.20 | 0.301 | 41.6 | 52.8 |
| exact | **D1** | 7 | 2.61 | 0.232 | 46.2 | 56.6 |
| fast | C0 | 7／9 | 2.45 | 0.163 | 32.6 | 74.9 |
| fast | C1 | 1–8（自適應） | 2.14 | 0.479 | 26.4 | 81.0 |
| fast | **D1** | 7 | 2.59 | 0.230 | 36.8 | 70.3 |

- 這些累計值來自 L2 的流程（單請求、16 題×2 次、max_tokens 256、每個請求前清快取、沒有暖機規則、沒有多次量測）。**round ms 是引擎內部的計時累計**（`spec_stats.round_ms`＝(草稿＋驗證＋接受)三段的秒數 ÷ 輪數），不是逐輪牆鐘量測，不含 prefill、取樣與排程，所以由它算出的 tok/s 是**推算**。
- **推算 tok/s ＝ tokens/round ÷ round ms**，假設單請求下每輪時間就是牆鐘時間，不含 prefill、取樣與排程的額外開銷。它**不是量測**，只用來預告 W2b 該期待什麼：D1/C0 推算 0.97（exact）、0.94（fast）；C1/C0 推算 0.91（exact）、1.08（fast）。
- tokens/round 是「平均接受長度（含 bonus）」，是 DMTP 論點的直接證據：D1 比 C0 高 8%（exact）／6%（fast）。但每輪時間也長 11%／13%，淨效果（推算）略負。`accepted/proposed` 的分母不同（D1 一輪提 7 個；C0 提 7 或 9 個；C1 fast 自適應平均 2.39 個），**不可互比**。
- **D1 的每位置接受率（T1、T2–T7）未量**：`spec_stats` 只有總和，W3 的 trace 只開在 C0 與 MTP 的格子上（見 §4.8）；需要 W2b 開 D1 的 `--traces`。
- 非正式的單請求牆鐘速度（含 TTFT）：fast 下 code 題中位數 D1 111 對 C0 158 tok/s、zh 題約 56 對 61——**沒有暖機規則與重複，不當結論**；只是和上面的推算同方向（D1 不快）。

### 4.7 記憶體 **[A]**（拆解 **[E]**）
推測器常駐（`persistent`，server log）：fast 下 C0 2.25、C1 5.67、D1 9.52 GiB；exact 下 2.26／5.72／10.03。D1 的常駐包含 MTP 頭那一份（量級同 C1）＋草稿器權重 0.67 GiB＋第 4 層（全上下文）的 K/V 池——該層以目標頁 id 定址，與 KV 頁池一樣大（頁數與目標相同：fast 2,022,687、exact 2,146,696 頁，每頁 2 個 bf16 向量）。池只配常駐請求用得到的頁是可行的優化，**未做**。現役開著時 MemAvailable 約 24–30 GiB、停掉時約 95 GiB；單一 Hibana instance 啟動至少要 30 GiB 可用、權重載入峰值約 56 GiB，所以現役開著時放不下第二個 instance（不是 D1 特有），每次量測都需要停機窗。
引擎的 GPU 記憶體預算固定，所以推測器多吃的會從 KV 頁池扣掉（W1 fast，`/get_server_info`）：

| 設定 | 推測器 `proposer_and_verify` GiB | KV 池 GiB | KV 頁數 | `max_allocated` GiB |
|---|---|---|---|---|
| C0 DFlash2 | 1.13 | 27.51 | 2,715,259 | 61.78 |
| C1 MTP | 6.20 | 25.18 | 2,484,662 | 65.91 |
| **D1 DMTP** | **10.17** | **20.50** | **2,022,687** | 61.74 |

D1 的 KV 池比 C0 少約 25%（W3 的 MTP 各格同量級：5.96–6.26 GiB、KV 頁數 2.40–2.55 M、`max_allocated` 62.4–64.8 GiB；W3 的 C0 為 2.64 M 頁）；這是 D1 的實際成本——同樣的記憶體能容納的上下文變少。W3 窗口內（現役停機）最低 MemAvailable 25.2 GiB；W2 的近平手 unit 曾把 MemAvailable 壓到 2.0 GiB（見 §7）。

---

### 4.8 W3：MTP 草稿深度 n 掃描（與 DMTP 獨立）**[A]**
詳 `notes/w3.md`、`raw/w3/`。同一個窗口（2026-12-09（三）11:34–12:30）、同一份現役權重（MTP 用舊頭）、fast profile、zh 8＋code 6（不含 long）、greedy、思考關、512 token、每格 1 暖機＋2 量測 pass，decode tok/s 中位數（aggregate）：

| 格 | c1 | c4 | c8 |
|---|---|---|---|
| C0（DFlash2，現役） | 81.1 | 189.0 | 290.4 |
| MTP 自適應（fast 預設） | 85.4 | 192.0 | 235.1 |
| MTP 固定 n=2 | 84.9 | 190.5 | 280.4 |
| MTP 固定 n=3 | 83.7 | 193.0 | 281.1 |
| MTP 固定 n=4 | 75.4 | 183.8 | 270.1 |
| C0 重跑（漂移對照） | 80.6 | 188.7 | — |

- n=2／n=3 與自適應在 c1／c4 持平（±2%）；**n=4 在 c1 低約 11%**（對 n=2 0.888、對 n=3 0.900、對預設 0.883；規則上不到「較慢」，因為 c4 只低 3.5–5%）；c8 上固定 n=2／n=3 比自適應快約 19%（c8 不在判定規則內）。
- **MTP 對 DFlash2：無勝負，取決於題型**。c1／c4 的 aggregate 差在 ±5% 內，規則下持平或無結論；c8 DFlash2 較好；每請求 p50 因為 zh 題較多而偏向 MTP——兩個量測不一致，所以不宣稱勝負。分題型：zh 題 MTP 快、code 題 DFlash2 快（見結論 3 的表）。
- 每位置接受率（MTP，T1 約 0.74–0.76，位置 1 約 0.51，位置 2 約 0.36，位置 3 約 0.28–0.35；S2≈0.14、S3≈0.04）顯示 n≥3 的邊際效益小。
- TTFT（短 prompt，前綴快取是暖的）p50 0.06–0.14 s、p95 0.07–0.23 s，各設定之間沒有差別；整窗最低 MemAvailable 25.2 GiB、GPU 最高 74 °C、SM 時脈 2385–2411 MHz（無降頻）。
- 輸出一致性：同設定的兩個量測 pass 之間 14／14 逐字相同；任兩個不同設定之間（5 種設定共 10 對）c1 都是 0／14；同設定 c1 與 c4 之間也是 0／14——和 W1 一致，目標算術不隨驗證寬度／批次形狀不變。因此各設定生成的文字與長度不同，tok/s 的差距含一點內容混合的效應。
- 漂移：C0 在窗口尾端重跑對首次 c1 0.994、c4 0.999，接受統計逐位相同。
- 這是**MTP 與 DFlash2** 的量測，**不是 DMTP**：D1 的速度仍然沒有。

## 5. 不能互比的數字

| 數字 | 為何不能與我們的互比 |
|---|---|
| Piggy12 卡片接受長度（宏平均 3.55；Alpaca 2.62；GSM8K 4.62）**[C]** | 卡片未標溫度、驗證協議、硬體；prompt 集合不同；我們的 target 是量化的無審查權重（卡片的 target 是原版）；我們的集合是 zh 8＋code 6＋long 2、256 token、思考關 |
| 論文（Qwen3.6／3.8，B32 吞吐＋17–24%）**[C]** | 不同模型、4 卡 SGLang |
| RadixArk DFlash2 卡片（GSM8K 5.8）**[C]** | 不同設定（思考、取樣、context） |
| Hibana 官方 95.5／84.6 tok/s（12/5）**[C]** | 18 個 h2h prompt、思考**開**、當時的程式版本不同 |
| NVIDIA 論壇 101.5／71.5 tok/s **[D]** | vLLM、隨機 512→256、另一份 NVFP4 權重、GPU 降頻到 2000 MHz |
| llama.cpp 量化 × MTP 深度矩陣（12/4–12/5，我們自己的先前結果） | llama.cpp、未審查權重、單路；不是 Hibana |
| 我們 W1 的 tokens/round 與 W1 的「推算 tok/s」 | 單請求、16 題、無暖機；D1／C0／C1 的驗證寬度與 proposed 的分母不同 |
| 我們 W3 的 tok/s | 只有 zh 8＋code 6、512 token、greedy、思考關、2 個量測 pass、前綴快取暖；各設定生成的文字不同（長度、內容混合不同）；不含 long 與 D1 |

---

## 6. 限制與沒有驗證到的

### 6.1 直接影響怎麼讀數字的限制

1. **DMTP（D1／D2）沒有速度數據**：任何並行度、任何 profile 的 tok/s 都沒量；W2 的量測部分沒有跑，W3 只量了 C0 與 MTP。報告中與 D1 速度有關的數字只有 W1 的 tokens/round 與推算值（[B]）。
2. **題型只有 zh 和 code，沒有 long prompt**：W3 速度只用 `prompts.jsonl` 的 zh 8＋code 6 題（512 token）；**long 8k／32k 沒跑**，所以長上下文的 decode 與**冷啟** TTFT 沒量（W3 的 TTFT 是短 prompt、前綴快取暖）。沒有數學、工具呼叫、思考開等其他題型。「取決於題型」這個結論本身表示：換題型組成，MTP 對 DFlash2 的 aggregate 比值可能翻轉。
3. **只跑 2 個量測 pass**（＋1 個暖機；只有 C0 c8 因 5% 規則補到 3 個）：沒有信賴區間；c1 每格第 2 個量測 pass 都比第 1 個高約 1–3%（殘餘暖機效應，未驗證），所以個位數百分比的差距（例如 n=2 對 n=3）不要解讀。
4. **沒有 C3（不開推測）對照**：W3 沒有 C3，所以不知道各設定相對不開推測快多少；輸出與不開推測的比較只有 W1 的 16 題（皆 0／16 逐字相同）。W3 各設定生成的文字與長度不同，速度差含內容混合的效應。
5. **ms／輪是推算值**：報告中的每輪毫秒來自引擎內部的計時累計（草稿＋驗證＋接受，不含 prefill、取樣、排程），不是逐輪牆鐘量測；W3 的整格值混合 c1／c4／c8 且各格並行度組成不同（C0b 只有 c1／c4），W1 的值來自單請求、無暖機。以它和 tokens/round 算出的「推算 tok/s」是 [B]，對 C0 與 MTP 比 W3 實測低約 5–8%。

### 6.2 其他沒有驗證到的

1. **D1 的正確性**：沒有「與不開推測逐字相同」（引擎上沒有任何推測器做得到）；近平手檢查只有 prefill 版，有方法限制（§4.5）；D1 獨有的候選點（fast：`zh03@10`、`zh08@26`）未釐清；decode 路徑重播、C3 在不同執行形狀下對自己的一致率（校準）**沒做**。
2. **D1 的每位置接受率**（T1、T2–T7）與 bf16 草稿在真特徵上的穩定性（C0 與 MTP 的每位置接受率已有 W3 的 trace）。
3. **新 MTP 頭（12/7）的 D2／C2**、C0 的 BF16 草稿對照（分開「草稿器」與「精度」；W3 的 C0 用 FP8、MTP 用 bf16，各自 fast 預設，沒隔離）、D1 的深度掃描。
4. **取樣（temperature > 0）**、**思考開**、更長輸出下的行為；**裝置端 T1 回饋**（M3）、DMTP 在 > 32K 上下文。
5. 因果：n=4 為何在 c1 掉那麼多、fast 預設的自適應 MTP 為何在 c8 猜那麼深（懷疑是深度表 `2:7,4:6` 沒列 bucket 8，**推論，沒用改設定的實驗驗證**）、M-n4 的 persistent 記憶體為何比 M-auto 大、M-n4 c1 的 q2 為何偏低——都沒查。
6. 第 4 層 K/V 池縮小的優化與其效果。
7. 別的 target 的 GPU 測試失敗在基準 commit 上是否同樣失敗（沒對照）。
8. `saddestmartiian/…-dmtp`（針對無審查 NVFP4 自蒸餾的第三方草稿）：**沒有下載、沒有評估**（不在預先授權的下載清單內，請求被否決）。
9. 與 SGLang 本尊的輸出對照（沒有多卡與環境）。
10. `HIBANA_TRACES` 在 W3 每格都開（P5 要求）；trace 寫入的額外負擔沒有量，各格相同所以不影響格間比較。

---

## 7. 過程中的失誤與處置（如實記錄）

- **L2 第一輪沒清前綴快取**（W1）：C3 自己只有 9/16 兩次相同；發現後對**自己啟動、核對過 cmdline 的 driver PID** 送了 SIGKILL（不走它的還原 trap），在同一窗口用修好的 runner 續跑（現役與守衛維持停止）。W1 當時規則沒有禁 SIGKILL；DECISIONS-P3 之後禁用，W2 沒有送。舊資料保留為 `*.noflush`。W1 還誤刪了 C0 一份失敗嘗試的 log（在送出任何請求前就失敗，不影響數據）；DECISIONS-P3 之後 log 只增不刪。
- **測試 unit 的 PATH 沒有 venv 的 `bin/`（ninja）**：W1 有 6 個測試因此錯誤、近平手 runner 20 秒內死亡；W2 前修好。
- **W2 近平手 unit 沒設 `HIBANA_HOST_FLOOR_GIB`**：pool 規劃的主機端保留只有 6 GiB（serve 設 22），MemAvailable 一度只剩 2.0 GiB（現役當時是停的，沒有影響到誰）；`near_tie.py` 與窗口腳本已改成 22。
- **不明 GPU 行程 PID 2998448（W1）**：查明是備援探測載入、由本機模型服務啟動並在 30 分鐘 keep-alive 後自行卸載的 runner，不是我啟動的（W2 前以同樣探測重現確認；詳 `PROGRESS.md`）。
- **push 前掃描閘門的漏洞**：掃描只掃了工作樹與 diff，沒掃 commit 的作者欄位；lab repo 已 push 的 3 個 commit 作者名帶了 Mac 全域 git 設定的個人姓名（之後改用 `h2ocloud`＋GitHub noreply）。另有一次把掃描結果用 pipe 接 push、吃掉結束碼而 push 了。**沒有改寫歷史**（force-push 未被授權；舊 SHA 可能已被快取），等授權人決定。
- **去識別不完整（12/9 發現並修正）**：`baseline.json`、`driver.out` 裡備援後端探測結果的鍵名帶著內部服務名，留在公開 repo 的 6 個 raw 檔（w1、w2、w3 各 2 個）。已改成通用名稱 `fallback_backend_direct` 並重算 `raw/SHA256SUMS`（只有這 6 行變、其餘 284 個檔案核對不變）；去識別腳本與禁用詞清單已補上這個詞。**舊 commit 的歷史仍帶舊鍵名**（沒有改寫歷史）。Spark 上的原始檔沒動。
- **W3 的小問題**：量測集縮成 14 題（§6.1）是窗口前依時間預算做的決定，事後看一格只要約 9–10 分鐘；我的事件監看管線一開始有輸出緩衝（只影響我看進度）；`w3_table.py` 第一版把記憶體表對錯格、判定規則一度比 PLAN §9 嚴，都已在公開版修正並以 `raw/w3` 重新產生表格（細節 `notes/w3.md` §7）。
- 其他較小的：notes 內的時間標籤、最高 GPU 溫度（74 °C 而非 62 °C）、記憶體歸因的措辭，都在發現後更正並留在 git 歷史。

---

## 8. 窗口與安全紀錄（Asia/Taipei，2026-12-09（三））

| 窗口 | 停守衛 | 停現役 | 還原 | 長度 | 備註 |
|---|---|---|---|---|---|
| W1 | 09:13:29（PID 1451968，TERM） | 09:13:33（MainPID 1436156） | 09:53:07 → 09:53:45（新 MainPID 3034887、守衛 3035602） | 40 分鐘 | GPU 最高 74 °C；還原後 `/v1/models`、命令列、固定基線 prompt 與停機前逐項相同 |
| W2 | 10:17:04（PID 3035602，TERM，10 秒內結束） | 10:17:16（MainPID 3034887） | 10:20:24 → 10:21:03（新 MainPID 3109456、守衛 3110733） | 4 分鐘 | GPU 最高 70 °C；MemAvailable 最低 2.0 GiB；第一步被閘門攔下 |
| W3 | 11:34:08（PID 3110733，TERM，10 秒內結束） | 11:34:18–20（MainPID 3109456） | 12:29:20 → 12:29:54（新 MainPID 3297514、守衛 3298700）；12:29:56 驗證完 | 55 分 48 秒（上限 90 分鐘） | GPU 最高 74 °C；MemAvailable 最低 25.2 GiB；6 格全部完成，0 錯誤；GPU 行程相對基線：本機模型服務的備援小模型 runner 自行換了一個（未碰） |

停機都只經既有的 `stop_hguard`／`hlive_down`，還原都經既有的開機還原腳本；停前以只讀方式確認閘道的備援（備援後端直打 200、閘道 liveliness 200）；還原後驗 `/v1/models`、現役命令列、固定基線 prompt（T0、思考關、64 token）、守衛 cmdline、39321 無 listen、測試 unit inactive、GPU 行程相對基線無增減（W3 例外：本機模型服務自己卸載重載了備援小模型 runner，我沒有碰）。**沒有碰過閘道、金鑰、其他內部工具、unit 與設定。**

---

## 9. 下一步（都需要授權）

1. **W2b（又一個停機窗；W3 已用掉第三個）**：近平手改用 decode 路徑重播＋閘門 v2，再依優先順序量 C0／D1／C3／C0bf／C1／C2／C3 形狀／C0b；上限 3.5 小時，估計 2.9 小時（`notes/w2b-proposal.md`）。或較短備選（約 1–1.3 小時，只回答「D1 比 C0 快嗎」）。
2. 若 W2b 不開：這份報告的結論停在「做成了、正確性證據與現役推測器同等級但未證明、DMTP 沒有速度數據（C0 與 MTP 已有 W3 的速度）」。
3. 不停機可以先做的：第 4 層 K/V 池縮小的設計（不執行）。`--traces` 解析工具（`tools/trace_stats.py`）已在 W3 用過。
4. W3（MTP 草稿深度 n 掃描）已完成（4.8、`notes/w3.md`），與 DMTP 量測獨立；DMTP 的速度仍是這份報告最大的缺口。

## 10. 重現

- fork：`https://github.com/h2ocloud/hibana-dmtp`，分支 `dmtp-proposer`（`b95c6c7`）；實驗紀錄 repo：`https://github.com/h2ocloud/dmtp-hibana-lab`。
- 原始資料：`raw/w3/`（W3：基線、還原記錄、每格每並行度每 pass 的逐請求結果、request trace（gzip）、窗口 log）、`raw/p2/`（L1、MTP 版本）、`raw/w1/`（W1：基線、GPU 測試 log、L2 原始 JSON、`l2_compare` 與 `divergences.json`、窗口 log、監看 csv）、`raw/w2/`（W2：基線、GPU 測試 log、近平手輸出與閘門結果、窗口 log）；`raw/SHA256SUMS` 可用 `shasum -a 256 -c` 核對。
- 工具：`tools/`（`l2_run.py`、`l2_compare.py`、`near_tie.py`、`near_tie_gate.py`、`near_tie_shared.py`、`bench.py`、`w2_table.py`、`trace_stats.py` 等；`test_near_tie.py`、`test_trace_stats.py` 在 CPU 上自測）。窗口腳本與去識別前的原始檔不公開。
- 名詞：C0＝現役 DFlash2；C1＝舊 MTP 頭（現役權重原樣）；C2＝新 MTP 頭（12/7）；C3＝不開推測；D1＝DMTP＋現役舊頭；D2＝DMTP＋新頭；τ／tokens/round＝每輪平均產出 token 數（含 bonus）。
