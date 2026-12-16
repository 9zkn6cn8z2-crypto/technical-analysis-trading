#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
近 10 個交易日「影子重播對齊測試 (Shadow Replay)」
逐日模擬 08:30 盤前預篩 + 0050 三段式動態濾網 + 13:32 全市場快照掃描，
並與事後完整 K 線回測基準進行 100% 逐檔逐策略對齊比對（不消耗 LINE 額度）。
"""

import os
import sys
import json
import time
import pickle
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from core.screener import adjust_df_by_reference_price, screen_ticker, calc_twse_limit_up, fetch_stock_names
from strategies.base import calculate_base_indicators
from strategies.s1_pullback import check_s1_signal
from strategies.s2_breakout import check_s2_signal
from strategies.s3_box import check_s3_signal
from strategies.s4_master_candle import check_s4_signal


def get_regime_for_day(df_0050: pd.DataFrame, day_ts: pd.Timestamp) -> tuple:
    sub = df_0050[df_0050.index.normalize() <= day_ts]
    c = float(sub["Close"].iloc[-1])
    ma20 = float(sub["Close"].tail(20).mean())
    ma60 = float(sub["Close"].tail(config.MARKET_FILTER_MA).mean())
    if c >= ma60:
        return "BULL", c, ma20, ma60
    if c >= ma20:
        return "REBOUND", c, ma20, ma60
    return "BEAR", c, ma20, ma60


def run_shadow_replay(num_days: int = 10):
    t0 = time.time()
    with open(config.STATIC_DB_FILE, "rb") as f:
        local_db = pickle.load(f)

    names_map = fetch_stock_names()
    df_0050 = local_db[config.MARKET_TICKER]
    test_days = [pd.Timestamp(d).normalize() for d in df_0050.index[-num_days:]]
    daily_records = []

    print("=" * 82)
    print(f"🕵️ 啟動近 {num_days} 個交易日影子重播對齊測試 ({test_days[0].strftime('%Y-%m-%d')} ~ {test_days[-1].strftime('%Y-%m-%d')})")
    print(f"📦 母體資料庫標的數：{len(local_db)} 檔")
    print("=" * 82)

    total_gt = 0
    total_live_1332 = 0
    total_missed_1332 = 0
    total_extra_1332 = 0
    total_lu_signals = 0
    total_lu_premarket_hits = 0

    for day_ts in test_days:
        day_str = day_ts.strftime("%Y-%m-%d")
        regime, c0, ma20, ma60 = get_regime_for_day(df_0050, day_ts)

        gt_signals = set()       # (tk, strat_id)
        live_signals = set()     # (tk, strat_id)
        limit_up_gt = set()      # tk
        premarket_wl = set()     # tk

        for tk, raw_df in local_db.items():
            if tk == config.MARKET_TICKER or raw_df is None or len(raw_df) < 120:
                continue

            norm_idx = raw_df.index.normalize()
            if day_ts not in norm_idx:
                continue

            df_up_to_d = raw_df[norm_idx <= day_ts]
            hist = raw_df[norm_idx < day_ts]
            if len(df_up_to_d) < 120 or len(hist) < 120:
                continue

            base_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in raw_df.columns]

            # 1) 事後回測 Ground Truth
            gt_df = calculate_base_indicators(df_up_to_d[base_cols]).dropna()
            if len(gt_df) < 120:
                continue

            gt_raw_sigs = []
            for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                sig = fn(gt_df)
                if sig:
                    gt_raw_sigs.append(sig.strategy_id)

            if gt_raw_sigs:
                if regime == "BULL":
                    allowed_gt = gt_raw_sigs
                elif regime == "REBOUND":
                    allowed_gt = [s for s in gt_raw_sigs if s in ("S2", "S3")]
                else:
                    allowed_gt = []

                for sid in allowed_gt:
                    gt_signals.add((tk, sid))

                if allowed_gt:
                    prev_c = float(hist["Close"].iloc[-1])
                    d_close = float(df_up_to_d["Close"].iloc[-1])
                    d_high = float(df_up_to_d["High"].iloc[-1])
                    if prev_c > 0 and ((d_close - prev_c) / prev_c >= 0.095 or d_close >= calc_twse_limit_up(prev_c) - 1e-6) and abs(d_close - d_high) < 1e-6:
                        limit_up_gt.add(tk)

            # 2) 模擬 08:30 盤前預篩 (對所有當日觸發標的檢查是否提前入選預篩名單)
            if (tk, "S1") in gt_signals or (tk, "S2") in gt_signals or (tk, "S3") in gt_signals or (tk, "S4") in gt_signals:
                pm_df = calculate_base_indicators(hist[base_cols]).dropna()
                if len(pm_df) >= 120:
                    pm_sigs = screen_ticker(pm_df)
                    if pm_sigs:
                        premarket_wl.add(tk)

            # 3) 模擬 13:32 全市場快照掃描 (exact main.py logic)
            if regime == "BEAR":
                continue

            row_d = df_up_to_d.iloc[-1]
            ref_p = float(hist["Close"].iloc[-1])
            hist_adj, _ = adjust_df_by_reference_price(hist[base_cols], ref_p)

            d_price = float(row_d["Close"])
            est_ma60 = float(hist_adj["Close"].tail(60).mean())
            est_vma20 = float(hist_adj["Volume"].tail(20).mean())
            if d_price < est_ma60 * 0.90 or (est_vma20 * d_price) < 3_000_000:
                continue

            today_bar = pd.DataFrame({
                "Open": [float(row_d["Open"])],
                "High": [float(row_d["High"])],
                "Low": [float(row_d["Low"])],
                "Close": [d_price],
                "Volume": [float(row_d["Volume"])],
            }, index=[day_ts])
            live_df = calculate_base_indicators(pd.concat([hist_adj, today_bar])).dropna()
            if len(live_df) < 120:
                continue

            live_raw_sigs = []
            for fn in (check_s1_signal, check_s2_signal, check_s3_signal, check_s4_signal):
                sig = fn(live_df)
                if sig:
                    live_raw_sigs.append(sig.strategy_id)

            if live_raw_sigs:
                allowed_live = live_raw_sigs if regime == "BULL" else [s for s in live_raw_sigs if s in ("S2", "S3")]
                for sid in allowed_live:
                    live_signals.add((tk, sid))

        missed = gt_signals - live_signals
        extra = live_signals - gt_signals
        lu_hits = len(limit_up_gt & premarket_wl)

        total_gt += len(gt_signals)
        total_live_1332 += len(live_signals)
        total_missed_1332 += len(missed)
        total_extra_1332 += len(extra)
        total_lu_signals += len(limit_up_gt)
        total_lu_premarket_hits += lu_hits

        lu_note = f"{lu_hits}/{len(limit_up_gt)}" if limit_up_gt else "0/0"
        sig_by_tk = {}
        for tk, sid in sorted(live_signals):
            sig_by_tk.setdefault(tk, []).append(sid)
        signals_detail = []
        pm_all_hits = []
        pm_all_misses = []
        for tk, sids in sig_by_tk.items():
            row_tk = df_up_to_d_map_close = local_db[tk]
            d_row = row_tk[row_tk.index.normalize() == day_ts].iloc[-1]
            p_row = row_tk[row_tk.index.normalize() < day_ts].iloc[-1]
            pct = (float(d_row["Close"]) - float(p_row["Close"])) / float(p_row["Close"]) * 100.0
            label = f"{tk.split('.')[0]} {names_map.get(tk, tk)} ({'+'.join(sids)}, {pct:+.1f}%)"
            signals_detail.append(label)
            short_nm = f"{tk.split('.')[0]} {names_map.get(tk, tk)}"
            if tk in premarket_wl:
                pm_all_hits.append(short_nm)
            else:
                pm_all_misses.append(short_nm)

        daily_records.append({
            "date": day_str,
            "regime": regime,
            "c0050": round(c0, 2),
            "stock_count": len(sig_by_tk),
            "gt": len(gt_signals),
            "live": len(live_signals),
            "missed": len(missed),
            "extra": len(extra),
            "lu_pm": lu_note,
            "signals_detail": signals_detail,
            "lu_hit_list": pm_all_hits,
            "lu_miss_list": pm_all_misses,
        })

        print(
            f"{day_str} | {regime:<7} (0050:${c0:6.2f}) | "
            f"回測:{len(gt_signals):2d} vs 實盤13:32:{len(live_signals):2d} | "
            f"漏:{len(missed)} 多:{len(extra)} | 08:30漲停召回:{lu_note}"
        )
        if missed:
            print(f"   ⚠️ 漏抓明細: {sorted(missed)}")
        if extra:
            print(f"   ⚠️ 多抓明細: {sorted(extra)}")

    elapsed = time.time() - t0
    print("=" * 82)
    print(
        f"📊 總結 ({num_days}日): 回測訊號 {total_gt} 筆 | 實盤13:32 {total_live_1332} 筆 | "
        f"漏抓 {total_missed_1332} | 多抓 {total_extra_1332} | "
        f"08:30漲停召回 {total_lu_premarket_hits}/{total_lu_signals} | 耗時 {elapsed:.1f}s"
    )
    out_path = os.path.join(config.DATA_DIR, "shadow_replay_latest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(daily_records, f, ensure_ascii=False, indent=2)

    assert total_missed_1332 == 0 and total_extra_1332 == 0, "13:32 parity mismatch!"
    print("SHADOW_REPLAY_10D_100PCT_PARITY")


if __name__ == "__main__":
    run_shadow_replay(10)
