#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
過去 1 年「影子重播對齊測試 (1-Year Shadow Replay)」
使用 data/live_static_db.pkl 最大可用歷史 (扣除前 125 日暖機，約 ~230 個交易日 ≈ 1 年)：
1. 每日套用 T-1 動態流動性門檻 min(昨日p80, 60日均)
2. 逐日對比：事後回測 Ground Truth vs 13:32 全市場快照 (漏抓 / 多抓)
3. 檢驗 08:30 盤前預篩對「當日漲停觸發股」的提前召回率
"""

import os
import sys
import json
import time
import pickle
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from core.screener import adjust_df_by_reference_price, screen_ticker, calc_twse_limit_up, apply_dynamic_turnover
from strategies.base import calculate_base_indicators
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal

OUT_FILE = os.path.join(config.DATA_DIR, "shadow_replay_1y.json")


def main():
    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)

    df_0050 = local_db[config.MARKET_TICKER].copy()
    df_0050["MA20"] = df_0050["Close"].rolling(20).mean()
    df_0050["MA60"] = df_0050["Close"].rolling(config.MARKET_FILTER_MA).mean()
    all_dates = [pd.Timestamp(d).normalize() for d in df_0050.index]

    # 預先為每檔個股計算指標與正規化日期索引，大幅加速 1 年重播
    prepared = {}
    daily_tv: dict = {}
    for tk, raw_df in local_db.items():
        if tk == config.MARKET_TICKER or raw_df is None or len(raw_df) < 130:
            continue
        base_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in raw_df.columns]
        clean_df = raw_df[base_cols].copy()
        clean_df.index = clean_df.index.normalize()
        ind_df = calculate_base_indicators(clean_df).dropna()
        if len(ind_df) < 125:
            continue
        date_pos = {d: idx for idx, d in enumerate(ind_df.index)}
        raw_pos = {d: idx for idx, d in enumerate(clean_df.index)}
        prepared[tk] = {"clean": clean_df, "ind": ind_df, "date_pos": date_pos, "raw_pos": raw_pos}
        tv20 = (ind_df["Close"] * ind_df["Vol_MA20"]).values
        for d_idx, tv in zip(ind_df.index, tv20):
            if tv > 0:
                daily_tv.setdefault(d_idx, []).append(float(tv))

    # 計算每日 T-1 平滑動態流動性門檻
    p80_by_day = {}
    for d in all_dates:
        vals = daily_tv.get(d, [])
        p80_by_day[d] = max(30_000_000.0, float(np.percentile(vals, 80))) if len(vals) >= 20 else float(config.MIN_TURNOVER)
    p80_list = [p80_by_day[d] for d in all_dates]
    dyn_t1_by_day = {}
    for i, d in enumerate(all_dates):
        ref_i = max(0, i - 1)
        w = p80_list[max(0, ref_i - 59) : ref_i + 1]
        dyn_t1_by_day[d] = round(min(p80_list[ref_i], float(np.mean(w))), 2)

    # 取扣除暖機後的所有日期 (約 ~220~240 交易日)
    test_days = [d for d in all_dates[125:]]
    print("=" * 82)
    print(f"🕵️ 啟動過去 1 年影子重播對齊測試 ({test_days[0].strftime('%Y-%m-%d')} ~ {test_days[-1].strftime('%Y-%m-%d')}，共 {len(test_days)} 交易日)")
    print(f"📦 有效標的平均數：{len(prepared)} 檔")
    print("=" * 82, flush=True)

    total_gt = 0
    total_live = 0
    total_missed = 0
    total_extra = 0
    total_lu_signals = 0
    total_lu_pm_hits = 0
    missed_lu_details = []

    for d_idx, day_ts in enumerate(test_days, 1):
        day_str = day_ts.strftime("%Y-%m-%d")
        row0 = df_0050.loc[df_0050.index.normalize() == day_ts].iloc[-1]
        c0, ma20, ma60 = float(row0["Close"]), float(row0["MA20"]), float(row0["MA60"])
        regime = "BULL" if c0 >= ma60 else ("REBOUND" if c0 >= ma20 else "BEAR")

        th_val = dyn_t1_by_day[day_ts]
        apply_dynamic_turnover(th_val)

        gt_signals = set()
        live_signals = set()
        limit_up_gt = set()
        premarket_wl = set()

        for tk, item in prepared.items():
            pos = item["date_pos"].get(day_ts)
            if pos is None or pos < 120:
                continue
            ind_df = item["ind"]
            # 快速過濾：非漲停且收<=20MA/60MA 直接略過
            c_i = float(ind_df["Close"].iloc[pos])
            ma20_i = float(ind_df["MA20"].iloc[pos])
            ma60_i = float(ind_df["MA60"].iloc[pos])
            if c_i <= ma20_i or c_i <= ma60_i:
                continue

            sub_gt = ind_df.iloc[: pos + 1]
            gt_raw = []
            for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                sig = fn(sub_gt)
                if sig:
                    gt_raw.append(sig.strategy_id)

            if gt_raw:
                allowed = gt_raw if regime == "BULL" else ([s for s in gt_raw if s in ("S2", "S3")] if regime == "REBOUND" else [])
                for sid in allowed:
                    gt_signals.add((tk, sid))
                if allowed:
                    prev_c = float(ind_df["Close"].iloc[pos - 1])
                    d_high = float(ind_df["High"].iloc[pos])
                    if prev_c > 0 and ((c_i - prev_c) / prev_c >= 0.095 or c_i >= calc_twse_limit_up(prev_c) - 1e-6) and abs(c_i - d_high) < 1e-6:
                        limit_up_gt.add(tk)
                        # 檢查 08:30 預篩是否提前抓到 (傳入原始 clean_df 歷史，避免重複 dropna 截斷)
                        r_pos_pm = item["raw_pos"].get(day_ts)
                        if r_pos_pm is not None and r_pos_pm >= 120 and screen_ticker(item["clean"].iloc[:r_pos_pm]):
                            premarket_wl.add(tk)

            # 模擬 13:32 快照（非空頭時執行）
            if regime != "BEAR":
                r_pos = item["raw_pos"].get(day_ts)
                if r_pos is not None and r_pos >= 120:
                    clean_df = item["clean"]
                    hist = clean_df.iloc[:r_pos]
                    row_d = clean_df.iloc[r_pos]
                    ref_p = float(hist["Close"].iloc[-1])
                    hist_adj, _ = adjust_df_by_reference_price(hist, ref_p)
                    est_ma60 = float(hist_adj["Close"].tail(60).mean())
                    est_vma20 = float(hist_adj["Volume"].tail(20).mean())
                    if c_i >= est_ma60 * 0.90 and (est_vma20 * c_i) >= 3_000_000:
                        today_bar = pd.DataFrame({
                            "Open": [float(row_d["Open"])],
                            "High": [float(row_d["High"])],
                            "Low": [float(row_d["Low"])],
                            "Close": [c_i],
                            "Volume": [float(row_d["Volume"])],
                        }, index=[day_ts])
                        live_df = calculate_base_indicators(pd.concat([hist_adj, today_bar])).dropna()
                        if len(live_df) >= 120:
                            live_raw = []
                            for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                                sig = fn(live_df)
                                if sig:
                                    live_raw.append(sig.strategy_id)
                            if live_raw:
                                allowed_l = live_raw if regime == "BULL" else [s for s in live_raw if s in ("S2", "S3")]
                                for sid in allowed_l:
                                    live_signals.add((tk, sid))

        missed = gt_signals - live_signals
        extra = live_signals - gt_signals
        lu_hits = limit_up_gt & premarket_wl
        lu_missed = limit_up_gt - premarket_wl
        for m_tk in sorted(lu_missed):
            missed_lu_details.append({"date": day_str, "ticker": m_tk})

        total_gt += len(gt_signals)
        total_live += len(live_signals)
        total_missed += len(missed)
        total_extra += len(extra)
        total_lu_signals += len(limit_up_gt)
        total_lu_pm_hits += len(lu_hits)

        if d_idx % 40 == 0 or d_idx == len(test_days):
            print(f"   [{d_idx}/{len(test_days)}] 至 {day_str}：回測={total_gt} vs 13:32={total_live} | 漏={total_missed} 多={total_extra} | 08:30漲停召回={total_lu_pm_hits}/{total_lu_signals}", flush=True)

    recall_pct = round((total_lu_pm_hits / total_lu_signals * 100.0), 2) if total_lu_signals > 0 else 100.0
    summary = {
        "period": f"{test_days[0].strftime('%Y-%m-%d')} ~ {test_days[-1].strftime('%Y-%m-%d')}",
        "trading_days": len(test_days),
        "total_gt": total_gt,
        "total_live_1332": total_live,
        "total_missed": total_missed,
        "total_extra": total_extra,
        "lu_total": total_lu_signals,
        "lu_premarket_hits": total_lu_pm_hits,
        "lu_recall_pct": recall_pct,
        "missed_lu_details": missed_lu_details,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 82)
    print(f"✅ 1年影子重播完成 ({summary['period']}，{summary['trading_days']} 交易日，耗時 {summary['elapsed_sec']}s)")
    print(f"   • 回測訊號: {total_gt} 筆 vs 實盤13:32: {total_live} 筆 | 漏抓: {total_missed} | 多抓: {total_extra}")
    print(f"   • 08:30 盤前漲停召回: {total_lu_pm_hits}/{total_lu_signals} ({recall_pct}%)")
    if missed_lu_details:
        print(f"   • 08:30 未召回漲停明細: {missed_lu_details[:10]}")


if __name__ == "__main__":
    main()
