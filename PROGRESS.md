# PROGRESS — RES-DMTP-HIBANA-20261209

時間一律 Asia/Taipei。P2 起由 Claude Sonnet 5.5 執行；規則見 ACK.md、DECISIONS-P1.md。

## 停機／啟動紀錄（附錄第 7 條）
（目前無：**至今未停守衛、未停正式 Hibana**，Spark 上只做唯讀查看、複製檔案、CPU 單元測試與下載到自己的測試目錄。窗口程序依 DECISIONS-P2.md。）

## P2
- 08:0x 建 fork `h2ocloud/hibana-dmtp`（公開）；本機 `hibana-dmtp/`，分支 `dmtp-proposer` 從現役 fork `a7a4a09` 起（3 個自家 commit 作者改為 h2ocloud noreply、移除一處產品名註解）；私人 `private/secret_scan.py`（file:line only）對新增行＋commit 訊息＝0 命中，已 push。
- 08:14 下載 `Piggy12/Qwen4-35B-A3B-dmtp@dfa64aae`（717,727,840 B），sha256 `63b3df91…4c6a` 與 PLAN 相符。放 `weights/`（不進 repo）。
- Mac CPU 環境：uv 管理的 Python 3.12 `.venv-cpu`；Hibana 只支援 Linux（`socket.TCP_KEEPIDLE`），在 venv 放 `sitecustomize.py` shim（repo 外）才能在 Mac 收集測試。完整 `tests/unit` 很慢，改成只跑相關檔＋背景整包。
- 08:2x 收到 DECISIONS-P2.md（sha256 相符）：Q2 已決，W1／W2 窗口可暫停守衛（見 ACK.md）。W1 前不再 question；尚未進任何窗口，**至今未停守衛、未停正式 Hibana**。
- 08:2x 寫 `hibana/model/dmtp_draft.py`（M1 純 torch 參考：T1 殘差、8 列區塊、5 層 HC decoder、第 0–3 層 2048 窗／第 4 層全上下文、selector 前驅＝T1）。tap 0 PLE 檢查結論：Hibana 的 `attn_input` 擷取在同層 PLE 加成之後（`model/flashnext/model.py:62-` 先 `hyper += ple` 再 `attn_hc.mix` 並 tap）→ 與 SGLang 一致，PLAN §5.7-3 可關。
- 08:5x 實作 `hibana/proposers/dmtp.py`（M1 eager、greedy-only：MTP `first_step`＋區塊尾；第 0–3 層 2048 環、第 4 層以目標頁 id 定址的池；resume 前綴不草稿＝valid False；無 graph／checkpoint cache）與 `MtpProposer.first_step`。測試 `tests/unit/test_dmtp_draft.py`（對獨立 oracle 的 forward 對照＋突變檢查、T1 殘差、窗口、selector）與 `test_dmtp_proposer.py`（Hibana 真 Scheduler／Executor／SpecDecoder／StateManager＋stub 目標：k=7/4/1 × 1/4 並行，輸出＝精確延續、接受長度 1…8 都出現、context K/V 逐位置對 reference）共 19 個全過；已 push（secret scan 0）。
- 全 tests/unit 在 Mac 上有一個測試卡住（20 分鐘 0% CPU）：已 kill 自己的 pytest PID，改 `-v` 背景跑找出是哪個（log 在 scratchpad）。
- 08:3x 修正全套 unit 測試的比較方式：Mac 上我的分支與基準 commit `a7a4a09` 各跑一次整包（排除一個在兩邊都會卡住的 `test_ssd_tier::test_reattaching_an_inflight_tail_rewrites_deleted_window_objects`），**失敗集合完全相同（112 個，皆為 Mac 缺 CUDA／Linux 專屬）**，通過數 1257 → 1285（+28 個新測試）。Spark 測試 venv 上整包 CPU（`CUDA_VISIBLE_DEVICES=` 空、`nice 19`）：1396 通過、20 跳過、1 失敗（`test_ple_rows::test_gather_matches_the_memory_maps`，缺 ninja；基準 commit 同樣失敗，與本工作無關）。
- 08:3x commit `5b628d5`：把 `HIBANA_PROPOSER=dmtp` 接進 factory／settings／preflight／spec_budget／CLI／server（新 `tests/unit/test_dmtp_wiring.py` 9 個測試；既有 `test_launch_settings.py` 的假 Settings 補一個欄位），`docs/dmtp.md`、THIRD_PARTY_NOTICES 兩列（sglang-dmtp 節錄、Piggy12 權重）。secret-scan＝0，已 push `dmtp-proposer`。
- 08:3x 2.3 MTP 頭版本小抽樣（HTTP Range 共 30.1 MiB，三個官方 revision × 6 個小 tensor）：**現役 Hibana checkpoint 帶的是 12/7 更新前（`849378c8`）的舊頭**——六個 tensor 中四個 norm 與舊版位元相同，兩個大矩陣與舊版相對誤差 0.7–1.2%（Q8_0 往返）、與兩個新版差 24–27%；12/7、12/8 兩個新版在這六個 tensor 上相同。→ D1（現役頭＋Piggy12）是 Piggy12 訓練時的配對，D2／C2（新頭）是不配對。見 lab `notes/mtp-vintage.md`、`raw/p2/mtp_vintage.json`、`tools/mtp_vintage.py`。
- 08:3x 2.7 Spark 測試目錄 `~/dmtp-hibana-test/`（只在自己的目錄，**不碰現役 venv 與 unit**）：clone 的分支（rsync）、自己的 `.venv`（`uv sync --frozen`，裝時 MemAvailable 27 GiB 不變）、Piggy12 權重複製一份並驗 sha256 `63b3df91…4c6a`、`hf/hub` 以符號連結接現役的 DFlash2 草稿快取（唯讀）、預先授權的 1207 新頭（1.599 GiB，`extract_mtp.py --go`，tensor-bytes sha256 `2d77f082…1e9f`）與測試用 snapshot（符號連結＋改 index；**不含**舊的 `mtp.safetensors`，避免目錄掃描把兩顆頭都算進預算）。測試目錄合計約 9.8 GiB；磁碟剩 1.4 TiB。
- 08:4x 2.5 L1 數值對照（真 Piggy12 權重、隨機特徵、CPU）：float32 下 Hibana 與獨立參考的隱藏狀態逐列最大相對 L2 誤差 8.5e-4／1.1e-3（兩個 seed，上下文最長 2500，含 2048／2049 視窗邊界）；selector 的 top-16 集合、分數（≤ 6e-5）、貪婪路徑 T2–T7 完全相同。PLAN 的「< 1e-3」在 seed 12 以 1.12e-3 略超過，但把參考輸入只抖動 6e-8 就會讓參考自己的輸出變動 9.4e-4／1.4e-3——差距在捨入雜訊下限內；bf16 對 float32 的數字（1.2–1.3）無意義（參考自己在 bf16 輸入四捨五入下就變 0.7–1.0）。詳見 lab `notes/l1-parity.md`。要在 W1 用真實目標特徵再看 bf16 草稿的穩定度。

