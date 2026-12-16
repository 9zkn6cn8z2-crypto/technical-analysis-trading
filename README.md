# 台股量化程式交易與 AI 診斷系統 (S1–S4)

一套結合 **多策略回測驗證、盤前預篩、永豐 Shioaji 即時 Tick 串流、尾盤收盤確認、盤後風控結算與 Gemini AI 圖文診斷** 的台股量化交易系統。

---

## 一、系統核心架構

```text
main.py (排程與 CLI 入口)
├── core/db_updater.py        # 每日 14:30 自動更新全市場還原日 K 資料庫 (live_static_db.pkl)
├── core/screener.py          # 08:30 盤前預篩漏斗 + 0050 大盤季線濾網 + 多策略共振標註
├── core/intraday_sniper.py   # 09:00~13:25 永豐 Shioaji 即時 Tick 狙擊 (斷線自動退回 TWSE MIS)
├── core/risk_manager.py      # 盤中硬停損、盤後 5MA 移動鎖利與交易日時間停損、0.4% 稅費淨報酬結算
├── core/stock_analyst.py     # 全維度技術指標、S1~S4 成熟度評估與四維度量化評分基底
├── core/notifier.py          # K 線圖分層繪製、LINE Bot 圖文直傳與 Gemini AI 診斷引擎
└── strategies/               # 與 Optimizer 100% 雙向對齊之生產策略模組 (s1~s4)
```

---

## 二、四大核心策略與無未來函數回測績效

> 樣本母體：含下市/未下市完整台股母體（2,071 檔），扣除單趟/來回交易稅費 `FEE_TAX_PCT = 0.4%`，嚴格排除 ZigZag 未來函數與重疊持倉偏差，大盤濾網為 `0050 > 60MA`。

| 策略代號 | 策略名稱 | 核心邏輯 | 回測筆數 | 勝率 (WR) | 單筆淨期望值 (EV) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **S1** | 回後買上漲 | 多頭結構 N 字回檔守穩低點，帶量實體紅 K 重站 5MA | 1,275 | 39.14% | **+1.75%** |
| **S2** | 絕對淨空創高 | 120 日大底頸線沉澱後帶量突破，上方淨空且距年高 10% 內 | 1,520 | 40.13% | **+2.81%** |
| **S3** | 達瓦斯主升箱 | 8%～25% 達瓦斯箱體沉澱 >= 6 天，站穩季線爆量突破箱頂 | 1,387 | 39.22% | **+2.70%** |
| **S4** | 母子線極致壓縮 | 7%～20% 長母 K 內壓縮 4～8 天後，帶量長紅突破母 K 高點 | 1,322 | 38.73% | **+2.67%** |

---

## 三、環境安裝與 API 金鑰設定

1. **安裝套件**：
   ```bash
   pip install -r requirements.txt
   ```
2. **設定環境變數（建議寫入 `~/.zshrc`，切勿將金鑰寫進程式碼）**：
   ```bash
   export LINE_CHANNEL_ACCESS_TOKEN="your_line_token"
   export LINE_CHANNEL_SECRET="your_line_secret"
   export GEMINI_API_KEY="your_gemini_api_key"
   export SHIOAJI_API_KEY="your_shioaji_api_key"
   export SHIOAJI_SECRET_KEY="your_shioaji_secret_key"
   ```
   永豐電子憑證 `Sinopac.pfx` 請置於專案根目錄（已由 `.gitignore` 排除）。

---

## 四、常用指令說明

| 指令 | 用途 |
| :--- | :--- |
| `python3 main.py --daemon` | 啟動全日自動排程（08:30 預篩 ➜ 盤中狙擊 ➜ 13:20 全市場快照 ➜ 13:25 提醒 ➜ 13:32 定案入庫 ➜ 13:40 結算 ➜ 14:30 更新 DB） |
| `python3 main.py --run-screen` | 手動執行一次盤前預篩與 LINE 推播 |
| `python3 main.py --run-fullscan` | 手動執行 13:20 全市場 Shioaji `snapshots()` 實戰掃描（可加 `--bypass-market` / `--line`） |
| `python3 main.py --run-sniper` | 手動執行一次盤中即時報價與持倉停損巡檢 |
| `python3 main.py --run-auction` | 手動執行尾盤確認掃描 |
| `python3 main.py --run-settle` | 手動執行盤後持倉結算（扣 0.4% 稅費）與風控摘要 |
| `python3 main.py --run-stats` | 統計實盤累積勝率、淨期望值、分策略表現與同期 `0050` 大盤對比 |
| `python3 main.py --run-webhook` | 啟動 LINE 免費回覆 Webhook 伺服器（支援 `/stats`、`/status`、`/help`） |
| `python3 main.py --update-db` | 手動更新全市場還原日 K 資料庫 (`data/live_static_db.pkl`) |
| `python3 main.py --run-ai 2330` | 產出指定個股之 K 線診斷圖與 Gemini AI 評分報告 |
| `python3 main.py --run-ai 2330 --date 2026-10-14` | 指定歷史日期回放 AI 圖文診斷 |
| `python3 main.py --run-ai 2480 --line` | 產出圖文診斷並直接內嵌圖片推播至 LINE 聊天室 |
| `python3 verify_parity.py` | 驗證生產模組與回測 Optimizer 100.0% 逐日買點對齊 |
