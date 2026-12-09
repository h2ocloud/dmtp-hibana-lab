#!/usr/bin/env python3
"""Deterministic fixed prompt set for the MTP-vs-DFlash2 test -> prompts.jsonl (+ .sha256). stdlib only.
Categories: zh (Traditional Chinese chat, 8), code (6), long (2: ~8K and ~32K tokens; token counts are only ESTIMATED here,
the real prompt_tokens is logged by bench.py).  --with-128k adds one ~128K-token prompt (optional cell)."""
import hashlib, json, random, sys

ZH = [
 "請用繁體中文，向一位完全沒有程式背景的長輩解釋什麼是「推測解碼」，用生活中的比喻，約 400 字。",
 "幫我寫一封給客戶的道歉信：因為機房冷氣故障，昨天下午 4 點到 4 點 20 分 AI 服務暫停。語氣誠懇、不卑不亢，約 300 字。",
 "請比較「先猜後驗」式的加速（例如 MTP、DFlash）和「縮小模型」式的加速（例如量化）各自的優缺點，用條列加一段結論。",
 "我想在台北市區找一個週末半日行程，主題是咖啡與舊書店，請給我 5 個步驟的建議路線與每站停留時間，並說明為什麼這樣排。",
 "請把下面這段話改寫成適合公司內部公告的正式語氣：「各位同事，下週三機房要停電維護，所以測試機都會關掉，要用的人先自己備份，不要來問我為什麼沒通知。」",
 "請用繁體中文寫一段 300 字左右的短篇故事開頭：主角是一位在深夜機房值班的工程師，他聽見一台已經關機的伺服器發出聲音。",
 "解釋「記憶體頻寬瓶頸」為什麼會讓大型語言模型在單用戶解碼時跑不快，並說明 MoE 模型為什麼比同等大小的稠密模型快。約 350 字。",
 "請列出辦理企業內部資安稽核前，IT 部門應準備的 10 項文件或證據，每項一句話說明用途。",
]
CODE = [
 "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals, with type hints, a docstring, and 5 pytest tests. Output code only.",
 "Write a SQL query (PostgreSQL) that returns, for each customer, their top 3 orders by amount in the last 90 days, with ties broken by order_id. Schema: customers(id,name), orders(id,customer_id,amount,created_at). Explain the query in 5 lines.",
 "Implement an LRU cache in Rust with O(1) get/put using only the standard library (HashMap + a doubly linked list via indices). Include a short main() demo.",
 "Write a bash script that tails a log file, counts HTTP status codes per minute from lines like '2026-12-09T07:00:01+08:00 GET /v1/models 200 12ms', and prints a table every 60 seconds. Include comments.",
 "Write a TypeScript function `debounce<T extends (...a:any[])=>void>(fn:T, ms:number, opts?:{leading?:boolean})` with correct typing, cancel() and flush(), plus 4 jest tests.",
 "Explain and then fix the bug: `def avg(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)`. Show the corrected code and 3 unit tests.",
]
WORDS_ZH = "系統 服務 記憶體 頻寬 模型 推論 延遲 吞吐 排程 快取 節點 設定 日誌 告警 備援 負載 溫度 風扇 機房 稽核 憑證 版本 部署 回滾 監控 容量 預算 報表 流程 權限 網路 儲存 容器 資料庫 索引 查詢 壓縮 傳輸 驗證 測試 效能 瓶頸 調校 優化 事故 復原 通知 維護".split()
WORDS_EN = "scheduler allocator checkpoint throughput latency replica shard gateway ledger manifest rollout canary quota retry timeout backlog cluster tenant policy schema index payload stream buffer cursor handshake".split()

def filler(rng, n_chars):
    out, n = [], 0
    while n < n_chars:
        k = rng.randint(6, 12)
        if rng.random() < 0.7:
            s = "".join(rng.choice(WORDS_ZH) for _ in range(k)) + "。"
        else:
            s = " ".join(rng.choice(WORDS_EN) for _ in range(k)) + ". "
        out.append(s); n += len(s)
    return "".join(out)

def long_prompt(seed, n_chars, needle_pos):
    rng = random.Random(seed)
    body = filler(rng, n_chars)
    needle = f"【機密備忘錄 #{seed}】本次維護窗口的唯一授權代碼是 K{seed}-{rng.randint(100000,999999)}，由值班主管於 12 月 9 日簽發。"
    p = int(len(body) * needle_pos)
    doc = body[:p] + "\n" + needle + "\n" + body[p:]
    code = needle.split("是 ")[1].split("，")[0]
    q = "\n\n---\n以上是一份很長的內部文件。請先找出其中的「機密備忘錄」，回答它記載的授權代碼是什麼、由誰簽發，然後用繁體中文寫 150 字摘要說明這份文件整體在講什麼。"
    return doc + q, code

def main():
    rows = []
    for i, p in enumerate(ZH): rows.append(dict(id=f"zh{i+1:02d}", cat="zh", max_tokens=512, prompt=p))
    for i, p in enumerate(CODE): rows.append(dict(id=f"code{i+1:02d}", cat="code", max_tokens=512, prompt=p))
    # chars-per-token is only a rough estimate (~2.7 for this zh/en filler; NOT measured against Qwen4's tokenizer).
    # bench.py logs the real prompt_tokens; if long08k/long32k land outside +-20% of 8K/32K, rerun with --cpt X.
    cpt = float(sys.argv[sys.argv.index("--cpt") + 1]) if "--cpt" in sys.argv else 2.7
    specs = [("long08k", 8000, 11, 0.62), ("long32k", 32000, 12, 0.35)]
    if "--with-128k" in sys.argv: specs.append(("long128k", 128000, 13, 0.5))
    for pid, toks, seed, pos in specs:
        text, code = long_prompt(seed, int(toks * cpt), pos)
        rows.append(dict(id=pid, cat="long", max_tokens=256, prompt=text, expect_substr=code))
    out = "prompts.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    open(out + ".sha256", "w").write(f"{h}  {out}\n")
    print(len(rows), "prompts; sha256", h)

if __name__ == "__main__": main()
