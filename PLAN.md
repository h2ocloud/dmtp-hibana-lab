> 公開版：內部名稱（主機、帳號、服務與腳本名）已換成通用說法，其餘內容與原始 PLAN.md 相同（原始檔 sha256 `a6ad2395ef442f91d53fe6bc912932c20afba2d873d34e288d561bc8970d3c22`）。

# PLAN — RES-DMTP-HIBANA-20261209：在 Hibana 實作 `HIBANA_PROPOSER=dmtp`

- 版本：v1（P1 規劃，Claude Opus 5.5），2026-12-09（三）Asia/Taipei
- 依據：`BRIEF.md`（sha256 `fe1a643b…826b`）＋ `BRIEF-ADDENDUM-1.md`（sha256 `7a10f295…d80d`，操作者 12/9（三）07:37 的書面授權）
- 證據標籤：【論文】DMTP 論文／作者自報｜【發布者】權重卡、repo 作者自報｜【第三方】｜【原始碼】我讀了程式碼｜【Spark 唯讀】12/9 07:38–07:5x 唯讀查看｜【推論】我推的、未驗證
- P1 期間沒有：寫實作、下載權重、在 Spark 執行任何服務或運算（只做唯讀查看檔案、記憶體、unit 狀態）。

---

## 0. 結論先講

1. **可做，但比「組合兩個既有 proposer」多一塊：要新寫一個 HC 架構的草稿模型類別。** DMTP＝「MTP 頭一步產 T1 ＋ 平行區塊草稿接續 T2…T7」，目標驗證不動。Hibana 可直接沿用的：MTP adapter（`proposers/mtp.py`：MTP 頭、草稿 KV、接受後回寫）、DFlash2 adapter 的外殼（`proposers/parallel.py`：特徵環、特徵快取、selector 格子 kernel、feedback）、`flashnext/hyper.py` 的 `HyperConnection`、目標的嵌入與 lm_head、驗證器。**不能沿用的**：`model/parallel_draft.py` 的 transformer 本體——`Piggy12/Qwen4-35B-A3B-dmtp` 不是 RadixArk DFlash2 的衍生，而是 4 流 hyper-connection、head_dim 256、FFN 512、注意力輸出門、Gemma norm、部分 MRoPE、非因果區塊、**第 0–3 層滑窗＋第 4 層全上下文注意力**、tap `[0,10,20,30,39]`、連號 mask id（§3）。
2. **權重**：`Piggy12/Qwen4-35B-A3B-dmtp@dfa64aae`（684.5 MiB，Apache-2.0，預先授權可下載）。殘差 adapter＝`proj·down_proj·RMSNorm_w(h_mtp)`（rank 256、**無 SiLU**、標準 RMSNorm gamma）；`h_mtp`＝MTP 層 `hyper_connection_mixer` 的輸出（2048 維）＝Hibana 的 `FlashNextMtpHead.head_input(d)`。區塊 8 列 `[A, T1, 248281…248286]`，**第 1…6 列的輸出預測 T2…T7**（下一格預測，和 Hibana DFlash2「每列預測自己那格」差一格），selector 第一個前驅＝T1。驗證寬度 8（A＋7 個草稿）。
3. **⚠ BRIEF 的正確性目標「greedy 下 dmtp 輸出與不開推測逐 token 相同」在 Hibana 上不保證成立——連現有的 dflash2／mtp 也不保證。** Hibana 官方文件明寫目標算術隨列數（batch、驗證寬度、草稿器）改變，「greedy continuations can change with … verification width or the drafter」，所以他們用「逐題配對品質＋速度」評估，不用逐字相同（`docs/operations.md#numerical-limits`、`docs/evaluation.md`）【原始碼／文件】。我把正確性改成**三層**（§6）：L1 單元測試在「形狀不變」的假目標上**逐 token 相同**（證明演算法無損）；L2 真模型上 dmtp 與 C3／C0／C1 的逐字一致率與第一個分歧點，並用 teacher-forced 重算確認分歧點是近平手；L3 品質配對。**需要派工端／操作者 接受（§14 Q1）。**
4. **Spark：所有載入目標模型的測試都需要停正式 Hibana。** 12/9 07:38【Spark 唯讀】：MemAvailable 26.9 GiB；現役 Hibana 佔 GPU 67.6 GiB；另有 3 個非 Hibana 的 GPU 行程共 16.5 GiB。測試實例載入峰值 56 GiB → **放不下，依附錄授權在真的要跑時停 39301**。Mac 只做 CPU 單元測試與草稿數值對照。
5. **⚠ 停機前必須先處理「守衛會自動回滾」（§8.3，§14 Q2）。** 現役守衛腳本（不是本工作起的）在 現役 unit **非 active 連 3 次（約 6 秒）就跑 `rollback_to_strata.sh`**，把 39301 換成 Strata（再不行換 llama），會和測試搶記憶體、也等於改正式服務；守衛沒有暫停旗標。建議用既有 `llib.sh` 的 `stop_hguard`（核對 cmdline 後 TERM）＋`hlive_down` 停、既有開機還原腳本 還原（同 unit 名／命令列／環境，並重起守衛）——「停守衛」不在附錄明文內，需要確認。
6. **MTP 頭版本會影響 DMTP。** 現役頭是從 OpenUncensored 的 **Q8_0 GGUF 反量化**的舊頭（12/7 之前）【Spark 唯讀：`CONVERSION.json`】；Piggy12（12/4）是對**舊版** BF16 MTP 訓練的（凍結 MTP）。所以 D1＝DMTP＋現役舊頭（最貼近訓練條件）為主格，D2＝DMTP＋1207 新頭為對照。另：Hibana 的 MTP 層用 dense attention，Qwen4 原生 MTP 是 QSA 稀疏注意力＋indexer（SGLang 照原生跑）→ 長上下文時 h_mtp 會有差（§13 R12）。
7. **開源**：`h2ocloud/hibana-dmtp`（GitHub fork of `sharar-project/hibana`，分支 `dmtp-proposer`）＋ `h2ocloud/dmtp-hibana-lab`（PLAN、進度、log、工具、raw、REPORT），都公開、Apache-2.0。可參考的程式只用 Apache-2.0 來源（sglang-dmtp、Hibana 自己）；llama.cpp 的 DMTP patch 所在 repo **沒有授權** → 只讀設計、不抄程式（§11）。
8. **工期粗估**【推論】：P2 實作＋CPU 測試 2.5–4 天（新草稿類別、第 4 層分頁 KV、tap 39、部分 RoPE 是主要工作）；第一次 Spark 窗口（GPU 正確性、eager）約 2 小時；graph／device-accept 化再 1 天；P3 量測窗口約 2.5–3 小時；P4 報告半天。

---

## 1. 讀過什麼（P1）

| 項目 | 位置 | 標籤 |
|---|---|---|
| DMTP 論文全文（arXiv 2611.37561 v2） | `prior/mtp-dflash-test/evidence/dmtp.txt`：§1–§9、附錄 A（serving）、B.2（已發佈權重的 adapter 形式）、E（開源物件） | 【論文】 |
| 既有可行性、三方比較規格、MTP 頭核對、權重清單、Spark 狀態 | `prior/` 下 FEASIBILITY.md、SPEC.md、NOTES.md、INVENTORY.md、state.md | 研究員前作 |
| Hibana 上游 `8969714`（12/6）＋ 現役 fork `a7a4a09`（＝上游 `5cbdb0b`＋3 個自家 commit） | `prior/mtp-dflash-test/src/hibana`、本機 `~/sf-work/hibana-qwen4-20261206/src` | 【原始碼】 |
| 外部參考實作、權重檔頭、授權 | 子 agent 唯讀整理：`research/refs.md`、`research/raw/*.json`；clone 在 `vendor/`（只讀） | 【發布者】【第三方】 |
| Spark 現況 | 07:38–07:5x 唯讀：meminfo、`systemctl --user show/cat`、`nvidia-smi --query`、snapshot `ls`、`mtp.safetensors` 檔頭、守衛／還原腳本內容 | 【Spark 唯讀】 |

---

## 2. DMTP 要點（論文，只列實作會用到的）

- **每輪**（§4、附錄 A.1）：
  1. MTP 拿「最後確定的 token A＋對齊的目標 hidden」跑**一步**，得 h_mtp（產生 T1 時的 pre-logit hidden，不是對 T1 再跑一次 MTP）與 T1。
  2. DFlash 的區塊輸入 `Z = [E(A), E(T1)+Δ, E(MASK)…]`，`Δ = W_up·(…)·RMSNorm(sg(h_mtp))`，rank 256、`W_up` 零初始化；**Δ 只加在 T1 槽**，A 與 MASK 的嵌入、DFlash 的目標特徵 KV 都不動。
  3. 一次平行前向預測 T2…TK（主設定 K=7：MTP 1 個＋DFlash 6 個）。
  4. 目標一次驗證 T1…TK（左到右，第一個拒絕後全丟；greedy＝逐位比對目標 argmax），加上更正／bonus token。
  5. **接受後**才把 MTP 往前推過剛確定的 token，算出下一輪要用的 h_mtp（「decouple prediction from state updates」）。
- **已發佈權重的 adapter 有兩種形式**（附錄 B.2）：27B 版 `Δ = W_up·SiLU(W_down·RMSNorm(h))`；120B 版 `Δ = W_cat·[RMSNorm_e(e); RMSNorm_h(h)]`。**Qwen4 版（Piggy12）兩種都不是**：`proj·down_proj·RMSNorm_w(h)`，線性、無 SiLU（§3.1）。
- **成本**（附錄 A.2，TP4、batch 8）：每輪多 0.40–0.55 ms（+4.5–5.7%），一半是 MTP 層、一半是 T1 的全詞表 LM head；論文建議用 shortlist／量化 head 省後者——**Hibana 已經有**（`HIBANA_DRAFT_HEAD=w2` 的 2-bit shortlist＋FP8 重算，Qwen4 fast 預設開）。
- **限制**：要訓練過的草稿（§5.2）；凍結 MTP 在特定領域可能輸 DFlash 的第一個 token（§8）；論文沒有 Qwen4 數字，也沒有 GB10 數字。
- **論文附錄 A 的 4 個 runtime 最佳化**（MTP KV 分 history／pending／scratch 8 槽、FA3 臨時 page table 做 4096 錨點視窗、T1 準備融合成一個 graph）是 **dense（Qwen3.6-27B）路徑**的設計；sglang-dmtp 的 **Qwen4 路徑不一樣**：MTP KV 只存已確定資料、以目標位置定址；草稿第 0–3 層是 query 為基準的 2049 滑窗、第 4 層全上下文（§3.3）。Hibana 已有對應機制：MTP 草稿 KV 用目標 page id 定址（`model/mtp_layer.py`）、接受後回寫（`MtpProposer.accepted_batch／feedback_device`）、每 slot 的滑窗環（`ParallelProposer`）→ **照 Qwen4 路徑的語意做，不照搬 SGLang 的記憶體結構**。

---

## 3. 參考實作與權重（唯讀子 agent 整理，我抽查核對；全文 `research/refs.md`、原始檔頭 `research/raw/`）

### 3.1 `Piggy12/Qwen4-35B-A3B-dmtp`【發布者】
- 最新 commit `dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe`（2026-12-04（五）21:21 台北），權重上傳於 `d52475ea…`（12/4 12:04 台北）。授權：卡片 metadata `apache-2.0`，**repo 內沒有 LICENSE 檔**。
- `model.safetensors` 717,727,840 B（LFS sha256 `63b3df91…4c6a`），121 個 BF16 tensor、358,857,216 參數；**沒有 embedding、lm_head、mask embedding**（用目標的）。
- config 重點：`architectures ["DFlash2DraftModel"]`（和 RadixArk 同名，**不能用架構名區分**，要看 `dflash_config.mtp_t1_residual` 等欄位）；hidden 2048、FFN 512、5 層、16 q／2 kv heads、head_dim 256；`is_causal false`；`layer_types [sliding×4, full_attention]`、`sliding_window 2049`（HF 含端點；FlashInfer `window_left 2048`，以 query 為基準）；`block_size 8`；`mask_token_id 248280`、`mask_mode consecutive`（實際用 248281…248286）；`target_layer_ids [0,10,20,30,39]`、`feature_source post_next_hc_mix`；`fc 10240→2048`；`hidden_norm`、q/k norm、HC norm 都是 Gemma `(1+w)`；HC `hc_count 4`、`hc_lowrank 256`、`gated_residual_simple`、最後 `hc_mixer`、**沒有 final layernorm**；`use_attn_output_gate true`（sigmoid 門）；MLP 輸出夾 ±1000；RoPE θ 1e7、`partial_rotary_factor 0.25`（64/256 維）、MRoPE `[11,11,10]` interleaved（純文字時等於一維 RoPE）；selector rank 256、top-16；殘差 `mtp_t1_residual_type frozen_t1_lowrank_rmsnorm`、rank 256、norm **不是** zero-centered。
- 卡片自報（溫度、驗證協定、硬體**都沒寫**）：每次驗證接受長度（含 bonus）宏平均 3.5528；GSM8K 4.6154、HumanEval 3.8242、MATH500 4.3418、MBPP 3.8757、AIME24 3.6266、Alpaca 2.6194；長上下文 4.07–4.21。卡片也寫「新移植的公開 runtime 端到端 GPU 驗證仍在進行」。
- 訓練：Megatron-core（`convert_dflash_mcore_to_hf_v2.py`），CPT 資料（agent、VL、長上下文）；**不是**從 RadixArk DFlash2 起始（形狀、tap、mask 全不同）。

### 3.2 與 RadixArk DFlash2（`cb9d9b21`，現役用的）對照【發布者檔頭】
| 類別 | 結果 |
|---|---|
| 名稱＋形狀相同 | `candidate_selector.*`（3 個）、`fc.weight`（語意不同：tap 不同）、`hidden_norm`（DMTP 是 Gemma 1+w）、每層 `attention_conv.*`／`mlp_conv.*` |
| 形狀不同 | q/k/v/o（head_dim 256 vs 128）、MLP（512 vs 6144）、q/k norm |
| 只有 DMTP | 每層 `attn_hc.*`／`mlp_hc.*`、`hc_mixer.*`、`self_attn.output_gate_proj`、`mtp_prefix_conditioner.{norm[2048], down_proj[256,2048], proj[2048,256]}` |
| 只有 RadixArk | `input_layernorm`、`post_attention_layernorm`、`norm.weight` |
- 結論：**`ParallelDraftModel` 擴充也載不了**，要新類別；可重用的是 selector、conv、`fc`→context KV 的路徑、`HyperConnection`（sglang-dmtp 的草稿與 Qwen4 目標用同一個 `GatedResidual` 類別，我在 `vendor/` 的 `models/dflash.py:1126-1138`、`models/qwen4_exp.py:41-47` 核對過）。

### 3.3 `Sylvan820/sglang-dmtp`（Qwen4 路徑只在 fork `main` `b67bb9cb`，12/8；上游 SGLang PR #50270 仍 open，且只含 dense 路徑）【原始碼】
每輪（Qwen4 QSA 路徑，`speculative/dmtp_qsa_worker.py`、`dmtp_graph_tails.py`、`models/dflash.py`）：
1. 區塊 `[A, T1, 248281…248286]`，位置 L…L+7；T1＝`lm_head(h_mtp)` 的 top-16，greedy 取 argmax（點質量）。
2. 嵌入＝**目標的嵌入表**（scale 1.0），第 1 列 `+= proj(down_proj(RMSNorm_w(h_mtp)))`。
3. 草稿前向：`streams = repeat(embeds, 4)` → 5 層 HC decoder（`attn_hc.mix` → conv.prepare → attention〔q/k Gemma norm、部分 RoPE、`o_proj(attn·σ(output_gate_proj(x)))`〕→ conv.finish → `attn_hc.combine`；MLP 同理、夾 ±1000）→ `hc_mixer.mix` → [8, 2048]。context K/V＝每層 `k/v_proj(hidden_norm(fc(concat 5 taps)))`（+k_norm、RoPE），只含 A 之前的位置。
4. **取第 1…6 列**（`hidden[:, 1:1+6]`，我在 `dmtp_qsa_worker.py:510-511`、`dmtp_graph_tails.py:138` 核對）→ 目標 lm_head top-16 → selector 格子，**第一個前驅＝T1** → T2…T7。
5. 目標驗證 8 列；greedy＝最長 argmax 相符前綴＋bonus。
6. 接受後：草稿 context KV 寫入 `accept_len+1` 個確定位置的投影特徵；**MTP 前進 `accept_len+1` 列**（位置 L…L+k、token `[T1…Tk, bonus]`、hidden＝各位置目標的 HC bundle 8192 維），取最後一列的 h_mtp，順便預算下一輪 T1（side stream）。
- `h_mtp`：MTP `logits_processor` 的 pre-hook 抓的輸入＝`hyper_connection_mixer` 輸出（每流 Gemma norm → sigmoid 門 → 平均，**之後沒有 final norm**）。MTP 的輸入 hidden＝目標最後一層的 4 流 HC bundle（8192）——**Hibana 的 MTP 已是這個慣例**。
- MTP KV（Qwen4）：只存已確定資料、每請求私有 mapping、以目標位置定址（pending／scratch 8 格那套是 dense 路徑，Qwen4 不用）。
- **tap 語意**：tap L＝第 L+1 層 `attn_hc.mix` 的輸出（Hibana 的 `attn_input` 慣例對 0/10/20/30 相符）；**tap 39＝目標最後的 `hyper_connection_mixer` 輸出**（＝送進 lm_head 的 hidden）；tap 0 含第 1 層的 PLE 加成。
- 確定性工具：`SGLANG_DMTP_QSA_PARITY_CHECK=1`（graph vs eager 逐位元）；文件自承「Small BF16/MoE routing differences can change long generations」。
- sglang-dmtp 自己的 Qwen4 數字（4×L20X、TP4、BF16，34K 輸入）：接受長度（含 bonus）3.89–4.21、decode 441–481 tok/s【發布者，非 GB10、非我們權重】。

### 3.4 其他實作
- llama.cpp `draft-dmtp`：**找不到公開 fork／分支**。唯一實作是 `IdioticRemi/qwen-rdna3-exp`（`9a9edd53`）的 patch 0021／0023，**repo 沒有授權** → 只讀設計，不抄。設計與 sglang 一致（tap 39＝`head_mix.cur`、`n_swa == 2049`、層 0–3 SWA＋層 4 全注意力、區塊 K/V 用完即丟）。`xsxun/Qwen4-35B-A3B-DMTP-gguf` 卡片自報 GB10＋IQ3_S 目標、一個 greedy 數學題：平均接受長度 5.05（DFlash2 4.38、純 MTP 2.94）【第三方、單一 prompt】。
- `saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp`（`f43e4ad9`，12/8）：架構、config 與 Piggy12 **完全相同**、值經自蒸餾；附 29 個 tensor 的 MTP 覆蓋檔。**目標是 satellitedown 的 NVFP4 Abliterated v2（改 GDN out_proj、FP8 MTP），不是我們的 OpenUncensored 底模** → 不一定較適合我們；預設不下載（§14 Q4）。
- 其他 Apache-2.0 可讀設計的引擎：`satellitedown/qwengine` PR #10（CUDA `dmtp.cu`）、`hxyulin/siphon-engine`（Rust）。
- Hibana 上游 `8969714` 之後沒動；沒有任何 issue／PR 提 DMTP。相關 open PR：#31（MTP QSA-guided drafts）、#39（`HIBANA_DRAFT_VOCAB`）。

---

## 4. Hibana 現況（與 dmtp 相關的部分）

### 4.1 proposer 合約【原始碼：`engine/contracts.py`、`docs/interfaces.md`】
- `proposers/factory.create(proposer, k, model, context, num_pages, …)` 啟動時建**一個** adapter，graph capture 前裝上，之後不能換。`MAX_DEPTHS = {"mtp": 8, "dflash2": 15, "dspark": 7}`。
- adapter 要實作：`ready / ingest_prefill / start / propose / accepted_batch / prepare_release / release / capture_graphs`，宣告 `ProposerRequirements(name, FeatureRequest(final_norm, layers, …), persistent_bytes, greedy_only, max_depth, Capabilities(…))`。
- `FeatureRequest` 可以**同時**要 `final_norm=True`（MTP 用）與 `layers=(…)`（DFlash2 用）——dmtp 兩者聯集即可，驗證時 `VerifiedFeatures.norm` 與 `.layers` 會一起送回。
- 選配能力：`device_feedback`（裝置端接受，`accepted_prepare / feedback_device / accepted_publish`）、`checkpoint_cache`、`stored_payload`（SSD 層）、`short_drafts`（`propose(depth=d)`）、`scored_drafts`、`draft_head`。`check_capabilities` 會檢查宣告與方法相符。
- 驗證器與草稿無關：`[pending, proposal…]` 做 greedy 前綴接受或精確拒絕取樣（`engine/rejection.py`）；greedy 時 proposal 是點質量。

### 4.2 MTP adapter（`proposers/mtp.py`＋`model/flashnext/mtp.py`）
- Qwen4 走 Flash-Next 家族：`FlashNextMtpHead`。輸入是 token x_i 與目標的 hyper stream h_{i−1}（`forward()["norm"]`，寬 hc×H＝4×2048＝8192），輸出 MTP 層的 hyper stream d（8192）；`head_input(d) = mixer.mix(d)[0]`（2048）再進 lm_head／draft head。
- 草稿 KV：BF16，**用目標的 page id 定址**；prefill 與每輪接受後由 `write_kv` 以「目標條件化」的 hidden 回寫（含全接受時的 bonus 輸入）。
- `propose` 從 `pending_token / pending_hidden` 開始逐步跑 depth 步；dmtp 只要**第 1 步**。
- 已有 `device_feedback`、`stored_payload`、`short_drafts`、2-bit draft head（`HIBANA_DRAFT_HEAD=w2`）。專家在載入時轉 FP8（約 0.8 GiB）。

### 4.3 DFlash2 adapter（`proposers/parallel.py`＋`model/parallel_draft.py`）
- `propose`：`tokens = [anchor, MASK×d]`（s＝d+1 列），`forward(...)[:, 1:]` 取 d 列 → `select(hidden, anchor)` 得候選與分數 → greedy 走 `greedy_lattice`。selector 的前驅是 `[anchor, candidates[:, :-1]]`（第一個預測位置的前驅＝anchor）。
- `forward` 第一步 `hidden = self.embed(tokens)`（目標的嵌入表），之後 5 層滑窗注意力（窗 2048）＋conv＋MLP。目標特徵：Qwen4 讀 layers 19–35 的「下一層注意力輸入」（`DRAFT_FEATURES = "attn_input"`），經 `fc` 投影成草稿 context KV，放每 slot 的環。
- Qwen4 預設：`HIBANA_DRAFT_PRECISION=fp8`（草稿 q/o/gate_up/down 轉 FP8）、`HIBANA_DRAFT_HEAD=w2`（selector 讀 2-bit lm_head shortlist、FP8 重算）、`HIBANA_VERIFY_STATE=reconstruct`、fast 開 device acceptance。
- 已有 `device_feedback`、`checkpoint_cache`、`stored_payload`、`short_drafts`、`scored_drafts`、`draft_pages`（超過 2047 token 讀「遠頁」）。

### 4.4 現役 fork 與 Spark【原始碼／Spark 唯讀】
- 現役：`v0.3.0-4-ga7a4a09`＝上游 `5cbdb0b`＋`7fba013`（`tools/qwen4_from_gguf.py`、`HIBANA_SNAPSHOT`、thinking 開關）＋`d1d71bc`（tool call 整數）＋`a7a4a09`（`HIBANA_SNAPSHOT` 進 engine config）。**dmtp 分支以 `a7a4a09` 為底**（要 `HIBANA_SNAPSHOT` 才能吃我們的 GGUF 轉檔）。上游 `8969714`（qwen4 影像輸入）不在現役內。
- 現役 unit 是 **transient unit**（`systemd-run --user --unit=<現役 unit> --collect`，`Restart=no`，`MemoryMax=104G`），由 `live/llib.sh` 的 `hlive_up` 建立。命令列：`python -m hibana serve qwen4 --port 39301 --no-fetch --fast --max-batch 8 --context-length 262144`。
- unit 的 HIBANA 環境（只列鍵與非敏感值）：`HIBANA_PROPOSER=dflash2`、`HIBANA_SNAPSHOT=<snap>/qwen4-35b-a3b-uncensored-nvfp4`、`HIBANA_HF_CACHE=<work>/hf`、`HIBANA_HOST_FLOOR_GIB=22`、`HIBANA_SSD=0`、`HIBANA_VISION=1`、`HIBANA_CONFIG_FILE=<work>/ctl/none.env`、`HIBANA_MODEL_ALIAS`、`HIBANA_RESULTS`、`HIBANA_HOST`。
- **floor＝22 GiB → 現役進程內的記憶體守衛在 MemAvailable < 11 GiB 連 6 秒就 SIGTERM 自己**（`launch/guard.py`：floor/2）；外部守衛 現役守衛腳本 另有 `MemAvailable<10 GiB ×10` 或 `<5 GiB` 就回滾。
- snapshot：GGUF 轉檔（`CONVERSION.json`：主體 Q8_0、MTP Q8_0、mmproj BF16 → 專家 NVFP4、PLE FP8、其餘 BF16）。`mtp.safetensors` 1,717,253,280 B、31 個 `mtp.*` 全 BF16，名稱形狀與官方一致。
- DFlash2 草稿在 `<work>/hf/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2`。Spark 上**沒有** DMTP 權重、沒有 1207 新頭（`find` 只命中一個無關的 triton cache 檔名）。
- 磁碟 1.4 T 可用。GPU 07:38 時 45°C。

---

## 5. dmtp proposer 設計

### 5.1 結構
```
hibana/model/dmtp_draft.py           # 新
  class DmtpDraftModel               # Piggy12 的 HC 草稿：載入、context K/V、5 層 HC decoder、hc_mixer、selector
  class T1Conditioner                # Δ = proj · down_proj · RMSNorm_w(h_mtp)（無 SiLU，標準 gamma，eps 1e-6）
hibana/proposers/dmtp.py             # 新
  class DmtpBlockProposer(ParallelProposer)   # 沿用環、特徵快取、selector kernel、feedback；改 propose／context 寫入
  class DmtpProposer                 # 組合：MtpProposer（既有）＋ DmtpBlockProposer ＋ T1Conditioner
```
- 沿用：`MtpProposer`／`FlashNextMtpHead`（MTP 第 1 步、草稿 KV、接受後回寫、2-bit draft head）、`flashnext/hyper.py::HyperConnection`（`attn_hc`／`mlp_hc`／`hc_mixer` 的 tensor 名稱與 Qwen4 目標相同：`hc_norm`、`input_mix_weight_down/up`、`block_inject_weight`）、`parallel_draft.py` 的 `convolve`／`_prepare_conv`／`_finish_conv`／selector 格子、`kernels/draft_selection.greedy_lattice`、目標嵌入（`embed_ids`）與 lm_head／`ShortlistHead`。
- 新寫：HC decoder 層（注意力含 Gemma q/k norm、**部分 RoPE 64/256 維 neox**、sigmoid 輸出門；MLP SwiGLU 512＋夾 ±1000）、`hidden_norm`（Gemma 1+w）、**第 4 層全上下文注意力的分頁 K/V**、tap 39、區塊佈局與取列規則。
- `req.proposer_state`：`DmtpState(mtp=MtpState, block=DraftState)`；呼叫子件時注入對應子狀態（P2 選侵入最小的方式，commit 說明寫清楚）。

### 5.2 每輪流程（greedy，MVP）
1. **prefill／ingest**：
   - MTP：沿用 `MtpProposer.ingest_prefill`（目標 hyper stream 8192 維 → MTP 草稿 KV；Hibana 慣例「token x_i 配 h_{i−1}」，與 SGLang「row p＝f(hc[p], x_{p+1})」是同一配對）。
   - 區塊：taps＝`layers (0,10,20,30)`（`attn_input` 慣例）＋ **tap 39＝目標 `mixer.mix(norm)[0]`**（proposer 自己用 `final_norm` 的 hyper stream 算；上游沒有這個 tap）→ concat 10240 → `fc` → `hidden_norm`（Gemma）→ 每層 `k/v_proj`＋k_norm＋RoPE：第 0–3 層寫環（窗 2048），**第 4 層寫以目標 page id 定址的 BF16 KvPool**（同 `model/mtp_layer.py` 的機制）。
2. **propose(requests, pages, inputs, depth=d)**，d ≤ 7：
   - (a) MTP 第 1 步：`d1 = head.forward(A, pending_hidden, pos, page)`；**`h_mtp = head.head_input(d1)`**（mixer 後 2048 維）；`T1 = draft_argmax(head, d1)`（w2 shortlist＋FP8 重算的 top-1；greedy 下等於 lm_head argmax，除非 shortlist 漏掉——只影響接受率，不影響正確性）。
   - (b) 區塊固定 8 列（訓練時的形狀；d < 7 也跑 8 列再截斷）：`ids = [A, T1, 248281, …, 248286]`，位置 L…L+7。
   - (c) `emb = E(ids)`（目標嵌入，scale 1.0）；`emb[:, 1] += T1Conditioner(h_mtp)`。
   - (d) 前向：`streams = repeat(emb, 4)` → 5 層（第 0–3 層注意力讀環＋區塊，`window_left 2048`、區塊內非因果；第 4 層讀第 4 層分頁 K/V 的 `[0, L)`＋區塊）→ `hc_mixer` → [B, 8, 2048]。區塊 8 列的 K/V 寫到暫存頁，用完即丟。
   - (e) **取第 1…6 列**（第 i 列預測第 i+1 格）→ `select(hidden[:, 1:7], anchor=T1)` → `greedy_lattice` → T2…T7；截成 d−1 個。
   - (f) 回傳 `Proposal(tokens=[T1, T2…Td])`。d＝1 時只做 (a)。
3. **verify**：不改（`[A, T1…Td]`，greedy 最長前綴＋bonus）。
4. **accepted_batch**：MTP 子件沿用（`features.norm` 回寫已確定 token 的草稿 KV、更新 pending）；區塊子件用 `features.layers`＋`features.norm`（算 tap 39）寫 `count＝accept+1` 個確定位置的環與第 4 層分頁 K/V。兩者都已處理 EOS／預算截斷。
5. **release／prepare_release**：兩邊都呼叫。cache identity 加 `"dmtp"`＋Piggy12 revision，不和 dflash2／mtp 的 payload 共用。

### 5.3 權重、pin 與載入
- `model/qwen4/config.py`：`DRAFT_PINS["dmtp"] = ("Piggy12/Qwen4-35B-A3B-dmtp", "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe")`；載入時驗 `model.safetensors` sha256 `63b3df91…4c6a`。
- 架構名和 RadixArk 一樣是 `DFlash2DraftModel` → `draft_snapshot` 改成檢查 `dflash_config.mtp_t1_residual`（dmtp 必須為 true、dflash2 必須沒有），避免兩種草稿互換。
- 不需要離線轉檔：名稱是 identity，載入時融合 `q|k|v`、`gate|up`。`HIBANA_DRAFT_PRECISION=fp8` 時 q/k/v/o/output_gate/gate_up/down 轉 FP8；selector codebook（254 MB）、conditioner、norm、HC 維持 BF16。
- `--no-fetch`：P2 把權重放進**測試用** `HIBANA_HF_CACHE`（`hub/models--Piggy12--Qwen4-35B-A3B-dmtp/snapshots/dfa64aae…/`）；不放進現役 cache。
- MTP 頭：D1 用現役 snapshot（舊頭）；D2／C2 用 `tools/extract_mtp.py` 以 HTTP Range 取的 1207 新頭（1.599 GiB，預先授權）建的測試 snapshot（符號連結＋改 index）。**P2 先驗現役頭的版本**：用 HTTP Range 各抓官方舊版（`849378c8`）與新版（`e45bb952`）`mtp.fc_hidden.weight`（8 MiB）等 2–3 個小 tensor，和現役頭算相對誤差（現役是 Q8_0 反量化，誤差約 0.3%；離哪一版近就是哪一版）。合計 < 50 MB，不算大型權重下載。

### 5.4 記憶體預算（`cache/spec_budget.py` 加 `dmtp` 分支）【推論，依現有公式與 config】
| 項目 | 估計 |
|---|---|
| MTP 頭（專家 FP8）＋暫存 | ≈ 0.95 GiB |
| DMTP 草稿權重（BF16；FP8 後約 0.45 GiB） | 0.67 GiB |
| 第 0–3 層環：(batch+1)×(2048+8)×4 層×2×2×256×2 B | ≈ 0.15 GiB（batch 8） |
| 特徵窗快取（同 DFlash2：(8+96+2)×2048×2048×2 B） | ≈ 0.83 GiB |
| workspace | 0.13 GiB |
| **固定合計** | **≈ 2.7 GiB**（現役 dflash2 約 1.5–1.9 GiB） |
| **每 token 額外**：MTP 草稿 KV 2 KiB＋第 4 層 K/V 2 KiB | **4 KiB／token**（目標 KV 約 5.8 KB／token：10 層 full attention、2 KV heads×256、NVFP4）→ **同樣記憶體下 KV pool 可容納的 token 數約少 40%** |
- 測試窗口內（正式服務停掉）：可用約 94 GiB −常駐 44 −floor 22 ≈ 28 GiB 給 pool 與草稿 → 8 個請求×262K context 約需 20.5 GB，放得下。
- 選配（M4）：第 4 層 K/V 改 FP8（1 KiB／token）。P2 以 log 的 `proposer: dmtp, persistent … GiB` 與 `/get_server_info` 的 `memory_gib` 實測更新本表。

### 5.5 設定與 CLI 接線（P2 逐一改＋測）
`proposers/factory.py`（`MAX_DEPTHS["dmtp"]=7`、`create` 分支、`draft_snapshot`）、`cache/spec_budget.py`（SpecConfig 驗證、budget 分支含 `page_bytes`）、`launch/settings.py`（`HIBANA_PROPOSER` 允許值；dflash2 特判改成「平行草稿類」；dmtp 只允許 qwen4；MVP 拒絕 `HIBANA_SSD=1`；dmtp 不用 far pages）、`launch/preflight.py`、`cli.py`（`--proposer` choices）、`api/server.py:845`（載目標前先檢查草稿存在）、`engine/accept_graphs.py:66`、`kernels/builds.py`（MTP 的 FP8 decode rows／draft head kernel 在 dmtp 時也要編）、`engine/config.py`、`docs/interfaces.md`、`docs/qwen4.md`、`tests/unit/test_spec_parts.py`。
- 預設：`HIBANA_SPEC=7`、fast `HIBANA_SPEC_DEPTHS=2:7,4:7`、`HIBANA_MOE_BUDGET=24:64`（驗證 8 列，同 DFlash2 的理由）。`proposer_by_profile` 不改（dmtp 只能顯式選）。

### 5.6 分期：先對、再快
| 階段 | 內容 | 能力宣告 |
|---|---|---|
| **M1（MVP）** | eager、reference 運算（torch）、host 接受、greedy | `greedy_only=True`（取樣請求走一般 decode，必然精確）、`short_drafts=True` |
| **M2（graph）** | MTP 一步沿用 `mtp_graphs.DraftGraphs`；T1 尾段（head＋embed＋conditioner）一個 graph；區塊固定 8 列 → **每個 batch bucket 只要一個區塊 graph**（不像 DFlash2 每個 depth 一個）；部分 RoPE、Gemma norm 用既有融合 kernel（目標已有 `rotary_dim`） | 同上 |
| **M3（裝置端接受）** | `accepted_prepare／feedback_device／accepted_publish`＝依序呼叫兩個子件 | `device_feedback=True` |
| M4（選配） | 取樣（T1 law 用 `draft_laws` 16 候選＋尾段 selector law，疊成 sparse q）、SSD 層、圖片請求的 MRoPE 位置、第 4 層 FP8 K/V | `greedy_only=False`、`stored_payload=True` |
- **P3 至少要 M2**；若 M3 完成就用 M3（C0 dflash2 在 fast 有 device acceptance）。報告註明 dmtp 跑哪一期。

### 5.7 與既有程式的共用與衝突
1. `req.proposer_state` 單一欄位（5.1）。
2. `FeatureRequest(final_norm=True, layers=(0,10,20,30))`：驗證路徑 `engine/spec.py:497-501, 532-537, 638-645` 會分別組 `norm` 與 `layers`，**兩者同時要求可行**【原始碼】；device-accept graph 的部分 M3 再確認。
3. **tap 0 的 PLE**：SGLang 的 tap 0 含第 1 層 PLE 加成；P2 讀 `model/flashnext/model.py` 確認 Hibana 的 `attn_input` 擷取點在 PLE 之後，否則修擷取點（只對 dmtp 的 tap）。
4. **取列規則**：Hibana DFlash2「第 j 列預測第 j 格」（`forward(...)[:, 1:]`）；DMTP「第 i 列預測第 i+1 格」（取 1…6）。寫成 `DmtpDraftModel` 自己的規則，不改 DFlash2。
5. 架構名相同（5.3）。
6. far pages（`HIBANA_DRAFT_PAGES`）對 dmtp 關閉：第 0–3 層本來就只看 2048 窗，第 4 層是全上下文。
7. `scored_drafts`（自適應深度）：Qwen4 有 PLE side input，本來就不走 RowBudget；dmtp 不宣告。
8. `HIBANA_MTP_SAMPLE`、`accept_graphs` 的 MTP 取樣決策：只認 `name == "mtp"`，MVP 不受影響。
9. 圖片請求（現役 `HIBANA_VISION=1`）：MVP 草稿位置用一維（純文字時與 MRoPE 相同）；有圖時接受率可能下降，輸出仍由驗證器保證正確。

### 5.8 GB10 風險【推論】
- 每輪比 DFlash2 多一個 MTP 層（Hibana 實測 MTP 一步約 2.5 ms：depth 4 草稿 10 ms／4）＋T1 head（w2 shortlist，小）。但 DMTP 區塊本體比 RadixArk 小（FFN 512 vs 6144），且固定 8 列（DFlash2 fast 單人跑 10 列）。DFlash2 fast 一輪約 21.7–31 ms（`docs/qwen4.md`）。**若 DMTP 的平均接受長度增幅不到約 8–10%，在 GB10 上可能不比 DFlash2 快**——論文的 +4.5% 開銷是 TP4 大卡數字，不適用。這是 P3 要回答的核心。
- 第 4 層全上下文注意力：8 個 query × L 個 key，長上下文（128K+）時成本隨 L 線性增加；DFlash2（全滑窗）沒有這項。P3 的長題（8K／32K）會看到。
- 溫度：12/8 16:05 曾過熱；P3 照 SPEC 82°C 中止、每格之間等 ≤ 65°C。
- 數值：現役 MTP 頭是 Q8_0 反量化，Hibana 的 MTP 層用 dense attention（原生是 QSA 稀疏）→ h_mtp 與訓練時不同 → Δ 可能較差。D1／D2 與 L2 的 T1 接受率會顯示。

---

## 6. 正確性：怎麼定義、怎麼驗

### 6.1 為什麼不能只用「與不開推測逐 token 相同」
- Hibana 文件【原始碼／文件】：「The target's arithmetic depends on execution shape … greedy continuations can change with batch shape, verification width or the drafter … Each configuration is deterministic run to run」（`docs/operations.md#numerical-limits`）；「Bit-identical outputs are not required and not a substitute」（`docs/evaluation.md`）。來源是三個與列數有關的 kernel（GDN gate 的 BF16 GEMM、FP8 輸出投影、gated norm）＋FlashInfer 排程；fast 還有「專家共享」（每 token 留 top-4/8、每請求最多 24 個專家），驗證區塊的列數會改變專家選擇。
- 所以真模型上 C3（spec 0）與 C0（dflash2）本來就可能在某些題目後段分歧。**dmtp 的正確性要以「不比現有 proposer 多分歧、分歧點是數值近平手」來判。**

### 6.2 三層驗證
| 層 | 在哪 | 怎麼做 | 通過條件 |
|---|---|---|---|
| **L1 演算法無損** | Mac CPU（或 4060） | 仿 `tests/unit/test_parallel_draft.py`、`tests/ngram_proposer.py` 的假目標：小型隨機權重、所有運算走 reference（與列數無關）。對 30 組隨機 prompt × depth 1–7 × batch 1/4，跑 spec 0 與 dmtp | **逐 token 完全相同**（這是 BRIEF 原目標在可證明條件下的版本） |
| L1 結構測試 | Mac CPU | (a) 區塊輸入＝`[A, T1, 248281…248286]`（固定 8 列），Δ 只在第 1 列；(b) `proj` 歸零時 Δ＝0、區塊輸入＝純 `E(ids)`；取第 1…6 列、selector 第一個前驅＝T1；(c) d＜7 時仍跑 8 列、只截斷輸出；(d) `accepted_batch` 對 count 1…k+1、EOS 截斷列，MTP 的 `draft_pos` 與區塊環的 `end` 都等於 `committed_len`；(e) settings／CLI／budget 接受 dmtp、拒絕不合法組合；(f) h_mtp 的寬度與 checkpoint adapter 輸入一致 | 全過；既有 `tests/unit` 全部仍過 |
| L1 數值對照 | Mac CPU | 用**真的** Piggy12 權重（下載到 Mac）＋隨機的目標特徵與 h_mtp：Hibana 的 `DmtpDraftModel` 前向（含 T1Conditioner、取第 1…6 列、selector 以 T1 為前驅）vs 測試用純 PyTorch 參考（從 `vendor/sglang-dmtp` 的 `models/dflash.py`、`dmtp_qsa_contract.py`、`layers/hyperconnection.py` 節錄，Apache-2.0，標出處）的 hidden、top-16 與 T2…T7 | 最大相對誤差 < 1e-3（BF16），top-1 一致率 100% |
| **L2 真模型一致性** | Spark 窗口 | `exact` profile＋`HIBANA_STABLE_NUMERICS=1`、greedy、思考關、`max_tokens 256`、`prompts.jsonl` 的 zh＋code 14 題＋2 長題；跑 C3（spec 0）、C0（dflash2）、C1（mtp 舊頭）、D1（dmtp）。再用 fast profile 重跑一次（現役設定）。工具：改寫 `profiling/ab_identity.py`（in-process，輸出 token id）＋ `tools/compare.py`（HTTP 輸出 sha256 與第一個分歧字元） | (1) 每個設定兩次執行逐字相同（可重現）；(2) **D1 對 C3 的逐題一致數 ≥ C0 對 C3 與 C1 對 C3 的較小者**；(3) 對每個 D1≠C3 的題目，在分歧位置用 spec 0 teacher-forced 重算目標 logits，top-1 與 top-2 差 < 0.5（log-prob）或 D1 的 token 正是 top-2 → 判為數值近平手；任何「分歧但 margin 大」＝bug，停下查 |
| L2 接受行為 | Spark 窗口 | `/get_server_info` 的 `spec_stats`（accepted/proposed、emitted/rounds）＋ dmtp 自己的計數：T1 接受率（MTP 第一個）、各位置累積接受 s_i、平均接受長度 τ＝1+E[N]（論文定義，含 bonus） | D1 的 T1 接受率 ≈ C1（mtp）第 1 位的接受率（同一個 MTP 頭、同一個前綴；差 > 3 個百分點要查） |
| **L3 品質** | Spark 窗口（選配） | `tools/evaluate.py --suite quick`（GSM8K、HumanEval、MGSM、needles）D1 vs C0 逐題配對 | 無顯著退步（Hibana 自己的判準） |

- 新增統計：dmtp 要多回報 `t1_proposed / t1_accepted`、各位置接受直方圖 `H_j`（j＝0…k），寫進 `spec_stats`（不改既有欄位，只加 `dmtp` 子物件）。P3 的接受率、平均接受長度都從這裡來。

---

## 7. P2–P4 步驟

### P2（Sonnet）實作
| # | 步驟 | 產出 | 關卡 |
|---|---|---|---|
| 2.0 | 開 `PROGRESS.md`、`MODEL_LOG.md` 加列；在 lab repo 放 PLAN | — | — |
| 2.1 | **GitHub**：`gh repo fork sharar-project/hibana --fork-name hibana-dmtp --clone=false`（公開）；本機 clone 到 `~/sf-work/dmtp-hibana-20261209/hibana-dmtp`；從**現役 fork** `a7a4a09` 開分支 `dmtp-proposer`（把現役 3 個自家 commit 帶上，作者改成 h2ocloud 的 noreply；見 §12） | fork URL、分支 | secret-scan-gate＝0 才 push |
| 2.2 | 建 `h2ocloud/dmtp-hibana-lab`（公開）：README（來源、致謝、授權）、LICENSE（Apache-2.0）、NOTICE、PLAN.md、PROGRESS.md、MODEL_LOG.md、notes/、tools/（bench.py、compare.py、prompts.jsonl＋sha256、extract_mtp.py、make_prompts.py）、`vendor-notes/`（只放我們的閱讀筆記，不放第三方原始碼） | repo URL | 同上 |
| 2.3 | Mac 下載 `Piggy12/Qwen4-35B-A3B-dmtp@dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe` 到 `~/sf-work/dmtp-hibana-20261209/weights/`（684.5 MiB），驗 sha256 `63b3df91…4c6a`；`.gitignore` 排除 weights/。另做 §5.3 的 MTP 頭版本小抽樣（< 50 MB，HTTP Range） | sha256 清單、`notes/mtp-vintage.md` | 預先授權權重只此一份 |
| 2.4 | 實作 §5（M1），先寫 §6 L1 測試再寫程式；順序：`T1Conditioner` → HC decoder 層 → `DmtpDraftModel`（含第 4 層分頁 K/V 的 reference 版）→ `DmtpBlockProposer` → `DmtpProposer` → 設定接線。`uv run pytest tests/unit` 在 Mac（CPU）全過；同時讀 `model/flashnext/model.py` 確認 tap 0 的 PLE 擷取點（§5.7-3） | commits | 既有測試全過 |
| 2.5 | L1 數值對照（真權重、CPU） | `notes/l1-parity.md`＋raw JSON | 門檻見 §6 |
| 2.6 | M2（graph）程式與 CPU 可測部分；GPU 部分寫成 `tests/gpu/test_dmtp_*.py`（graph vs eager 對照、FP8 草稿對照） | commits | — |
| 2.7 | Spark 測試目錄準備（**不停機、不跑模型**）：`~/dmtp-hibana-test/`（clone 分支、`uv sync` 到自己的 venv——**不碰現役 `src/.venv`**；hf cache 用符號連結；Piggy12 權重複製一份；`extract_mtp.py --go` 取 1207 新頭並建測試 snapshot）。記錄磁碟用量 | 測試目錄就緒 | 啟動前：venv 安裝時盯 MemAvailable（>20 GiB），不平行跑重工作 |
| 2.8 | **窗口 W1（正確性）**：§8.3 程序停現役 → GPU 單元測試（`HIBANA_RUN_GPU=1 pytest tests/gpu -k "dmtp or dflash2 or mtp"`）→ 39321 依序起 C3／C0／C1／D1（exact＋STABLE_NUMERICS，再 fast）跑 L2 → 收 raw → 還原現役並驗證 | `raw/w1/`、`notes/w1.md` | 失敗 2 次或任何非預期就還原、notify-done blocked |
| 2.9 | 修 bug 後，M3（device feedback）＋ GPU 測試；如需再開窗口 W1b（盡量和 W2 合併） | commits | — |

### P3（Sonnet）量測
- 窗口 W2，矩陣見 §9。照 `prior/mtp-dflash-test/SPEC.md` §3–§8 的固定條件與中止規則（同權重、同 prompts.jsonl sha256 `ab08e8b4…4913`、T0、思考關、暖機＋2 次量測、差 >5% 加第 3 次、82°C 中止、每格之間等 ≤ 65°C）。
- 每格存：`server_info_ready.json`、log、`c{N}_pass{k}.json`、`summary.json`、`monitor.json`（每 2 秒 MemAvailable、溫度、功耗、SM 時脈）、`spec_stats` 前後差、dmtp 的 `H_j`。
- 記憶體：每格記 log 的 `persistent … GiB`、`/get_server_info` 的 `memory_gib`、`monitor.json` 的最低 MemAvailable（＝峰值占用的反面）、啟動完成時 MemAvailable（＝常駐）。
- `raw/` 全部 `sha256sum > SHA256SUMS`。

### P4（Sonnet）報告
- `REPORT.md`（繁中，結論先講）：證據分級逐項標示（論文／發布者／第三方／我們實測）；tok/s、接受率、平均接受長度、T1 接受率、TTFT、記憶體峰值與常駐、與 spec 0 的逐字一致率與分歧分析；**不能互比的數字**（論文 TP4／SGLang／Qwen3.6、Piggy12 卡片、xsxun GB10＋IQ3_S、第三方 vLLM）列一張表；沒驗證到的項目清單；日期加星期、Asia/Taipei。
- push 到 lab repo（secret scan 0），最後 `notify-done RES-DMTP-HIBANA-20261209 done <lab repo URL>`。

---

## 8. Spark 記憶體與停機窗口

### 8.1 現況（12/9（三）07:38【Spark 唯讀】）
| 項目 | 值 |
|---|---|
| MemTotal | 121.7 GiB |
| MemAvailable（現役在跑） | **26.9 GiB** |
| 現役 Hibana GPU 使用 | 67.6 GiB（PID 1436156） |
| 其他 GPU 行程（非 Hibana） | 3 個，合計 16.5 GiB（4.7＋6.0＋5.7） |
| 現役 floor／進程內守衛門檻 | 22 GiB／**< 11 GiB 連 6 秒自停** |
| 外部守衛門檻 | < 10 GiB ×10 次、< 5 GiB 一次、unit 非 active ×3、health≠200 ×10 → `rollback_to_strata.sh` |
| 磁碟 | 1.4 T 可用 |

### 8.2 能不能在現役開著時於 39321 跑？——**不能**（任何載入 Qwen4 的測試）
- 測試實例需求：權重常駐約 43.7 GiB、載入峰值 56 GiB（`WEIGHT_LOAD_PEAK_BYTES`）；`preflight` 要 24 GiB＋floor（floor 6 → 30 GiB；沿用現役 22 → 46 GiB）。現在只有 26.9 GiB，而且只要再吃掉約 16 GiB，現役就會被自己的守衛停掉。**→ 依附錄授權，W1／W2 停現役。**
- 不需停機可做的：Mac CPU 的 L1 全部、Spark 上的檔案準備（clone、venv、下載 1.6 GiB 新頭、複製 0.7 GiB DMTP 權重）。
- 選配（**預設不做**）：Spark 上只載草稿、不載目標的 GPU 小測試（DMTP 主體＋MTP 頭＋嵌入／lm_head ≈ 4–5 GiB），可在現役開著時跑：MemAvailable 26.9 → 約 22 GiB，仍高於 11 GiB 門檻。但會和正式服務搶 GPU；若 P2 認為值得，先在 PROGRESS 寫明上限（`torch.cuda.set_per_process_memory_fraction`、開跑前 MemAvailable ≥ 22 GiB、低於 16 GiB 立即中止），沒有把握就併入 W1。
- 停機後估計可用：約 92–99 GiB（前作 12/8 數字；本次 26.9＋67.6＋現役主機端 RSS）。測試實例（dmtp 額外約 1 GiB）放得下，且仍留 >20 GiB 給另外 3 個 GPU 行程與系統。

### 8.3 停機窗口程序（W1、W2 共用；附錄條件逐條對應）
**窗口前（不停機）**
1. 唯讀記錄：`systemctl --user show <現役 unit> -p MainPID`、`/proc/<PID>/cmdline`、unit 的 `HIBANA_*` 鍵、`/v1/models`、固定基線 prompt（T0、思考關、max_tokens 64）→ `w*/baseline-chat.json`、MemAvailable、溫度、守衛 PID（`live/guard.pid`）、`TRIGGERED` 檔不存在。全部寫 `PROGRESS.md`（附錄 7）。
2. 閘道 備援（附錄 2）：**不碰金鑰、不改設定**。優先直接對 fallback-model 後端送 `/health` 或 `/v1/models`（後端埠從既有文件唯讀查）；若只能經 閘道 且需要金鑰 → 不做，改 notify-done question。
3. 既有開機還原腳本的 DryRun 模式：確認還原路徑會走 hibana（`current.cfg` 不是 strata-live、沒有 TRIGGERED）。
4. 溫度 ≤ 65°C、非尖峰時段。

**停（附錄 3、4）**——**需要 §14 Q2 的答覆**
- 建議：`bash -c '. ~/hibana-qwen4-20261206/live/llib.sh; stop_hguard; hlive_down'`
  - `stop_hguard`：讀 `live/guard.pid`，**核對 `/proc/PID/cmdline` 含 現役守衛腳本** 才送 TERM（既有函式；`rollback_to_strata.sh` 自己也是這樣先停守衛）。
  - `hlive_down`：DryRun 列出 unit 主行程與命令列、比對路徑＋埠＋行程數，只 `systemctl --user stop <現役 unit>`（既有函式）。
  - 不這樣做的後果：守衛 6 秒後跑 `rollback_to_strata.sh` → 嘗試起 Strata／llama → 搶記憶體、改正式服務。
- 記錄停機時間戳、MemAvailable（應升到約 90+ GiB）。

**測（附錄 1、6）**
- 測試實例：`systemd-run --user --collect --unit hibana-dmtptest`（**不同 unit 名**），`--port 39321 --service hibana-dmtptest`，cwd＝測試 clone，自己的 venv、`HIBANA_HF_CACHE`、`HIBANA_SNAPSHOT`（測試 snapshot）、`HIBANA_RESULTS`（測試目錄）、`HIBANA_SSD=0`、`HF_HUB_OFFLINE=1`、`--no-fetch`；`HIBANA_HOST_FLOOR_GIB` 與現役同（22）。一次只開一個。
- 每格之間：`systemctl --user stop hibana-dmtptest` → 確認 39321 無 listen、`nvidia-smi --query-compute-apps` 沒有本測試 PID 殘留。卡住才 kill 核對過 cmdline（含 `--service hibana-dmtptest`）的確切 PID。
- 溫度：`bench.py --abort-temp 82`；守衛停著時沒有自動開冷氣 → **測試腳本自己每 2 秒看溫度，≥ 82°C 中止並進入還原**，然後 notify-done question（附錄 6）。

**還原（附錄 3、5）**
1. 測試實例已停、39321 無 listen、GPU 無殘留。
2. 既有開機還原腳本（`hlive_up` 用與現在相同的 unit 名、命令列、環境 → 再 `nohup setsid` 起守衛）。它會先等降溫到 65°C（最多 600 秒）。
3. 驗證：`/v1/models` 與停機前相同；基線 prompt 回應與停機前逐字相同；新 MainPID、守衛 PID、MemAvailable 回到約 27 GiB；`check_live_hibana.sh` 通過。全部時間戳（Asia/Taipei）寫 PROGRESS 與窗口日誌。
4. 若還原失敗：不重試超過 2 次；不要讓它走到 Strata 回滾之外的自創步驟；notify-done blocked。

### 8.4 窗口長度估計【推論】
- 每個設定啟動 5–10 分鐘（含 graph capture；Qwen4 沒量過）。W1：4 個設定 × exact＋fast 兩輪 L2（每輪約 5 分鐘）＋GPU 單元測試 15 分鐘 ≈ **1.5–2 小時**。W2：§9 必要 12 格（4 設定 × 3 並行度）＋漂移對照 ≈ **2.5–3 小時**，超過 3.5 小時就砍選配。

---

## 9. 量測矩陣（P3，W2）

固定：現役同權重（GGUF 轉檔 NVFP4）、`prompts.jsonl`（sha256 `ab08e8b4…4913`）、T0、思考關、`--fast --max-batch 8 --context-length 262144`、`HIBANA_SSD=0`、port 39321、暖機＋2 次量測。

| 代號 | 內容 | proposer／MTP 頭 | SPEC／DEPTHS／MOE_BUDGET | 並行 |
|---|---|---|---|---|
| **C3** | 不開推測（分母、輸出參考） | `--spec 0` | 0／–／24:64 | 1,4,8 |
| **C0** | 現役：DFlash2 | dflash2 | 9／2:7,4:7／24:64（fast 預設） | 1,4,8 |
| **C2** | 新 MTP 頭（1207） | mtp／新頭 | 8／2:7,4:6／12:64（fast 預設） | 1,4,8 |
| **D1** | **DMTP＋現役舊頭**（貼近訓練條件） | dmtp／舊頭 | 7／2:7,4:7／24:64 | 1,4,8 |
| C0b | 漂移對照（最後再跑 C0） | dflash2 | 同 C0 | 1,4 |
| D2（選配） | DMTP＋新頭 | dmtp／新頭 | 同 D1 | 1,4,8 |
| D1k（選配） | DMTP 深度掃描（7 是 checkpoint 上限：T1＋6） | dmtp／舊頭 | 5 | 1 |
| C1（選配） | 舊 MTP 頭（現役權重原樣） | mtp／舊頭 | 同 C2 | 1,4 |

- 順序：C0 → D1 → C2 → C3 → C0b（→ 選配）。BRIEF 指定的四方（C3／C0／C2／DMTP）都在必要格。
- DMTP 的 depth 7 是 checkpoint 的上限（T1＋6，區塊固定 8 列），C0 的 9 是 Hibana 對 DFlash2 調過的值；報告寫清楚兩者驗證寬度不同（D1 8 列、C0 單人 10 列）。
- 判讀門檻（實測前訂、不事後改）：D1/C0 c1 中位數 tok/s ≥ 1.05 且 c4 ≥ 1.03 才能說「DMTP 比 DFlash2 快」；0.95–1.05＝持平；< 0.95＝較慢。資料有效性沿用 SPEC §7 V1–V4。
- 平均接受長度（τ，含 bonus）與 T1 接受率是 DMTP 論點的直接證據，**和 tok/s 一起報**，不只報 tok/s。

---

## 10. 開源 repo

| repo | 類型 | 內容 |
|---|---|---|
| `h2ocloud/hibana-dmtp` | GitHub fork of `sharar-project/hibana`（公開） | 分支 `dmtp-proposer`：現役 3 個自家 commit＋dmtp 實作、測試、`docs/dmtp.md`、`docs/qwen4.md` 增補。保留上游 LICENSE／THIRD_PARTY_NOTICES，新增檔頭 `SPDX-License-Identifier: Apache-2.0`，THIRD_PARTY_NOTICES 加 sglang-dmtp（若有借用程式）與 DMTP 論文致謝 |
| `h2ocloud/dmtp-hibana-lab` | 新 repo（公開） | 研究過程：`README.md`（摘要、連到 fork 分支與 commit）、`PLAN.md`、`PROGRESS.md`、`MODEL_LOG.md`、`notes/`（論文筆記、參考實作筆記、窗口日誌）、`tools/`、`raw/`＋`SHA256SUMS`、`REPORT.md`、`LICENSE`（Apache-2.0）、`NOTICE`（論文、sglang-dmtp、Piggy12、RadixArk、Qwen、Hibana 的出處與授權） |

- 不放進 repo：任何權重、`prior/` 原樣（內有內部路徑與基建紀錄，要先去識別才可節錄）、`vendor/` 的第三方 clone（只放連結與 commit SHA）、BRIEF／ADDENDUM 原文（含內部對話編號；PLAN 只轉述授權範圍）。
- commit 作者：`h2ocloud <ID+h2ocloud@users.noreply.github.com>`（ID 用 `gh api user --jq .id` 取）；不用私人信箱。
- 每次 push 前：`secret-scan-gate`（`~/.claude/skills/secret-scan-gate`）結果 0 才 push。

---

## 11. 授權相容性
| 來源 | 授權 | 我們怎麼用 | 義務 |
|---|---|---|---|
| Hibana（`sharar-project/hibana`） | Apache-2.0，「Copyright 2026 The Hibana Authors」 | fork、修改 | 保留 LICENSE、`THIRD_PARTY_NOTICES.md`；修改的檔案註明有改（commit 與檔頭）；新檔 `SPDX-License-Identifier: Apache-2.0` |
| `Sylvan820/sglang-dmtp`（SGLang fork） | Apache-2.0（沿用 SGLang LICENSE；**沒有 NOTICE 檔**） | 讀設計；測試用的純 PyTorch 參考（oracle）可能節錄其 `models/dflash.py`、`dmtp_qsa_contract.py`、`layers/hyperconnection.py` 片段 | 節錄的檔案保留原版權與出處、標明修改；在 Hibana fork 的 `THIRD_PARTY_NOTICES.md` 加一列（Hibana 已有 SGLang 的列，照格式加） |
| SGLang 上游 PR #50270 | Apache-2.0 | 只讀 | — |
| llama.cpp DMTP patch（`IdioticRemi/qwen-rdna3-exp`） | **未宣告授權**（repo `license: null`） | **只讀設計，不複製任何程式碼** | README 只寫「參考其設計」並附連結 |
| `Piggy12/Qwen4-35B-A3B-dmtp` 權重 | Apache-2.0（卡片 metadata；無 LICENSE 檔） | 下載使用、不再散布 | lab repo 不放權重；README／NOTICE 註明來源、commit、授權 |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | Apache-2.0（LICENSE 12/7 才加；pin `cb9d9b21` 當時卡片無授權欄） | 現役使用、C0 對照 | 註明出處 |
| `Qwen/Qwen4-35B-A3B`（含 MTP 頭） | Apache-2.0 | 1207 新頭以 HTTP Range 取 | 註明出處；不散布權重 |
| `OpenUncensored/Qwen4-35B-A3B-Uncensored`（我們底模來源） | Apache-2.0 | 現役權重 | 報告註明來源 |
| DMTP 論文（arXiv 2611.37561） | arXiv 授權（未查是哪一種 CC） | 引用、轉述 | 引用格式；不整段複製全文 |
- 結論：程式部分全是 Apache-2.0 對 Apache-2.0，相容；唯一要避開的是無授權的 llama.cpp patch。lab repo 用 Apache-2.0；`NOTICE` 列出上表所有來源。

---

## 12. 去識別規則（push 前逐條檢查）
- 不得出現：金鑰、token、內網 IP、tailnet 位址、主機名（含 ssh 別名）、使用者名稱、家目錄絕對路徑、LAN 裝置名、冷氣／IR 節點網址、即時通訊／bot 名稱與對話編號。
- 一律改寫：Spark → `spark-host`（GB10）；`/home/<user>` → `/home/user`；Mac 路徑 → `~/work/...`；4060 → `gpu-laptop`；現役服務路徑 → `<live-work>/...`。
- `systemctl`／`ss`／`nvidia-smi` 輸出先過 `sed` 遮罩（IP、`.local` 主機、`/home/…`）。
- raw JSON 只留量測欄位；`server_info` 先剔除 `config` 中的路徑欄位或改寫成 `<path>`。
- 本 PLAN 進 repo 前同樣處理（例如 §4.4 的 `<snap>`、`<work>` 已是佔位寫法）。

---

## 13. 風險與未驗證清單
| # | 風險 | 影響 | 對策 |
|---|---|---|---|
| R1 | Piggy12 是 HC 架構草稿，和 RadixArk DFlash2 不相容（已確認，§3.2） | 要新寫草稿類別，工期最大的一塊 | 重用 HyperConnection／selector／conv；L1 數值對照（對 sglang-dmtp 節錄的參考）把關 |
| R2 | h_mtp 取錯（8192 hyper stream vs 2048 mixer 後） | Δ 錯、接受率掉，但**輸出仍正確**（驗證器把關） | 以 sglang-dmtp 取法為準；L1(f) |
| R3 | Piggy12 用的 MTP 頭版本與我們的不同（且我們的是 Q8_0 反量化） | 接受率比卡片低 | D1／D2 都量；報告註明 |
| R4 | 無審查底模的分佈偏移（Piggy12 對官方 Qwen4 蒸餾） | 接受率比卡片低 | 實測；選配評估 saddestmartiian（需先 question，§14 Q4） |
| R5 | 每輪多一個 MTP 層，GB10 上開銷比例比論文大 | dmtp 可能不比 dflash2 快 | 這正是 P3 要回答的；M2／M3 必做 |
| R6 | 真模型逐字一致率本來就不是 100% | 「與不開推測相同」無法全中 | §6 三層定義；§14 Q1 |
| R7 | 停機窗口內守衛／還原流程出意外 | 正式服務中斷變長 | §8.3；§14 Q2；還原失敗不超過 2 次即 blocked |
| R8 | Spark 測試 venv 的 CUDA 擴充編譯（flashinfer／CuTe JIT）時間與記憶體 | 拖長窗口 | 2.7 先在不停機時編好；第一次啟動的 JIT 留在測試 cache |
| R9 | 過熱 | 中止 | 82°C 中止、等 65°C、守衛停著時自己盯 |
| R10 | 上游 `sharar-project/hibana` 之後有變動 | 合併衝突 | 以現役 `a7a4a09` 為底；報告註明不是對上游 main |
| R11 | GitHub fork 會公開顯示與上游的關係 | — | 預期內；README 寫明非官方 |
| R12 | Hibana 的 MTP 層用 dense attention，Qwen4 原生 MTP 是 QSA 稀疏注意力＋indexer | 長上下文時 h_mtp、T1 與訓練條件不同，接受率下降 | L2 分長短題報 T1 接受率；上游 PR #31（MTP QSA-guided drafts）可參考，不在本次範圍 |
| R13 | tap 0 的 PLE、tap 39（final mixer）擷取點與 SGLang 不同 | 特徵錯位 → 接受率很低（輸出仍正確） | §5.7-3；W1 量 T2 以後的條件接受率，明顯低於卡片（例如 c₂ < 0.5）就先查 tap |
| R14 | 第 4 層全上下文 K/V 每 token 2 KiB，加 MTP 2 KiB | KV pool 可容納 token 數約少 40% | 測試窗口內放得下（§5.4）；M4 選配 FP8 |
| R15 | 參考實作本身「端到端 GPU 驗證仍在進行」（Piggy12 卡片），且只在 TP4 L20X 量過 | 我們沒有「已知正確」的 GPU 對照 | L1 用節錄參考做 CPU 數值對照；L2 用 T1／各位置接受率和卡片、xsxun 的量級交叉檢查 |

---

## 14. 需要派工端／操作者決定的事（本次 notify-done question 的內容）

- **Q1（正確性定義）**：接受 §6 的三層定義嗎？——L1 在可證明條件下「逐 token 相同」；真模型上改判「dmtp 不比現有 dflash2／mtp 多分歧，且分歧點是數值近平手」。理由：Hibana 官方文件明說連現有 proposer 都不保證與 spec 0 逐字相同。**若不接受**：唯一可能接近逐字相同的是 `exact`＋`HIBANA_STABLE_NUMERICS=1`，但仍不保證。
- **Q2（停機時守衛怎麼處理）**：附錄授權「停 現役 unit」，但現役守衛（非本工作起的）會在 unit 停止 6 秒後自動回滾到 Strata。我建議：窗口內用既有 `llib.sh` 的 `stop_hguard`（核對 cmdline 後 TERM 守衛）＋`hlive_down` 停；用既有開機還原腳本（同 unit 名／命令列／環境，並重起守衛）還原。**請確認可以停守衛**；不可以的話，請基建代為停／起，或另給做法。
- **Q3（選配下載）**：要不要另外用 HTTP Range 抓**官方舊版（12/7 之前）BF16 MTP 頭**（約 1.6 GiB，不在預先授權清單）？用途：排除現役頭 Q8_0 反量化對 DMTP 的影響，給 D1 一個乾淨對照。不抓也能完成主目標。
- **Q4（選配下載）**：要不要評估 `saddestmartiian/Qwen4-35B-A3B-Abliterated-v2-dmtp`（684.5 MiB＋MTP 覆蓋檔 102 MiB）？它和 Piggy12 同架構，但蒸餾目標是 satellitedown 的 NVFP4 Abliterated v2，**不是**我們的 OpenUncensored 底模（§3.4）。我的建議：**先不要**，等 D1 結果；若 D1 接受率明顯低於 Piggy12 卡片，再當 A/B 候選。
- 以上 Q2 在 W1 之前一定要有答案；Q1 在 P4 寫結論前要有答案；Q3／Q4 不回覆＝不做。
