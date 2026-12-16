import os
import json
import math
import pickle
import datetime
from typing import Dict, List, Optional, Tuple
import pandas as pd
import requests

from config import (
    STATIC_DB_FILE,
    WATCHLIST_FILE,
    MARKET_TICKER,
    MARKET_FILTER_MA,
    BYPASS_MARKET_FILTER
)
from strategies.base import (
    StrategySignal,
    calc_twse_limit_up,
    extract_atr_zigzag_points,
    calculate_base_indicators,
    build_virtual_limit_up_df,
)
from strategies.s1_pullback import check_s1_virtual_limit_up, check_s1_signal
from strategies.s2_breakout import check_s2_virtual_limit_up, check_s2_signal
from strategies.s3_box import check_s3_virtual_limit_up, check_s3_signal
from strategies.s4_master_candle import check_s4_virtual_limit_up, check_s4_signal

_STOCK_NAMES_CACHE = {}

def fetch_stock_names() -> Dict[str, str]:
    """向證交所與櫃買中心官方 OpenAPI 取得股票中文名稱快取"""
    global _STOCK_NAMES_CACHE
    if _STOCK_NAMES_CACHE:
        return _STOCK_NAMES_CACHE

    names = {}
    headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}

    # 1. 上市股票
    try:
        res = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            headers=headers,
            timeout=8
        )
        if res.status_code == 200:
            for item in res.json():
                code = str(item.get('Code', '')).strip()
                if len(code) == 4 and code.isdigit():
                    names[f"{code}.TW"] = str(item.get('Name', '')).strip()
    except Exception:
        pass

    # 2. 上櫃股票
    try:
        res = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
            headers=headers,
            timeout=8,
            verify=False
        )
        if res.status_code == 200:
            for item in res.json():
                code = str(item.get('SecuritiesCompanyCode', '')).strip()
                if len(code) == 4 and code.isdigit():
                    names[f"{code}.TWO"] = str(item.get('CompanyName', '')).strip()
    except Exception:
        pass

    _STOCK_NAMES_CACHE = names
    return names

def determine_resonance_tag(strategy_ids: List[str]) -> Tuple[str, int]:
    """
    判定多策略重疊共振標籤與優先權權重
    回傳: (標籤字串, 優先度數字越小越優先)
    """
    ids_set = set(strategy_ids)
    count = len(ids_set)

    # 4 重共振
    if count >= 4:
        return ("👑【四大金剛 全策略大共振】", 1)

    # 3 重共振
    if count == 3:
        tag_str = "+".join(sorted(list(ids_set)))
        return (f"⭐【三重共振 {tag_str}】", 2)

    # 2 重共振
    if count == 2:
        if 'S1' in ids_set and 'S2' in ids_set:
            return ("🔥【雙重共振 S1拉回+S2創高】", 3)
        elif 'S2' in ids_set and 'S4' in ids_set:
            return ("🌟【雙重共振 S2創高+S4母子】", 4)
        elif 'S1' in ids_set and 'S3' in ids_set:
            return ("⚡【雙重共振 S1拉回+S3箱體】", 4)
        else:
            tag_str = "+".join(sorted(list(ids_set)))
            return (f"✨【雙重共振 {tag_str}】", 5)

    # 單一策略
    single = list(ids_set)[0] if ids_set else ""
    if single == 'S1':
        return ("🎯【S1 拉回淨空】", 10)
    elif single == 'S2':
        return ("🚀【S2 絕對淨空創高】", 10)
    elif single == 'S3':
        return ("💰【S3 達瓦斯箱體】", 10)
    elif single == 'S4':
        return ("📦【S4 母子線壓縮】", 10)
    return ("📌【潛力標的】", 20)

def screen_ticker(df: pd.DataFrame) -> List[StrategySignal]:
    """對單一股票執行四大策略盤前虛擬漲停預篩"""
    if df is None or len(df) < 120:
        return []

    df = calculate_base_indicators(df).dropna()
    if len(df) < 120:
        return []

    fp_all = extract_atr_zigzag_points(df, atr_multiplier=1.2)
    zz_highs = [p[2] for p in fp_all if p[0] == 'H']

    raw_matches: List[StrategySignal] = []

    # 測試 S1 虛擬漲停 (使用無未來函數近 120 根歷史視窗切片，不傳入全表 fp_all)
    s1_sig = check_s1_virtual_limit_up(df)
    if s1_sig:
        raw_matches.append(s1_sig)

    # 測試 S2 虛擬漲停
    s2_sig = check_s2_virtual_limit_up(df, zz_highs)
    if s2_sig:
        raw_matches.append(s2_sig)

    # 測試 S3 虛擬漲停
    s3_sig = check_s3_virtual_limit_up(df)
    if s3_sig:
        raw_matches.append(s3_sig)

    # 測試 S4 虛擬漲停
    s4_sig = check_s4_virtual_limit_up(df)
    if s4_sig:
        raw_matches.append(s4_sig)

    if not raw_matches:
        return []

    # 回測邏輯終審關卡：S1~S4 一律接上今日虛擬漲停 K 棒跑對應之回測買點函式
    sim_df = build_virtual_limit_up_df(df)
    bt_checks = {
        'S1': check_s1_signal,
        'S2': check_s2_signal,
        'S3': check_s3_signal,
        'S4': check_s4_signal,
    }
    matches: List[StrategySignal] = [
        sig for sig in raw_matches
        if bt_checks[sig.strategy_id](sim_df) is not None
    ]
    return matches

def adjust_df_by_reference_price(df: pd.DataFrame, ref_price: float) -> Tuple[pd.DataFrame, bool]:
    """
    比對今日官方平盤參考價與資料庫昨收：
    若因除權息/減資導致差距 > 0.1%，將歷史 OHLC 同乘 (ref_price / Close[-1]) 做對齊縮放。
    """
    if df is None or len(df) == 0 or ref_price <= 0:
        return df, False
    prev_raw = float(df['Raw_Close'].iloc[-1]) if 'Raw_Close' in df.columns and pd.notna(df['Raw_Close'].iloc[-1]) else float(df['Close'].iloc[-1])
    last_adj = float(df['Close'].iloc[-1])
    if prev_raw <= 0 or last_adj <= 0:
        return df, False

    diff_pct = abs(ref_price - prev_raw) / prev_raw
    if diff_pct <= 0.001:
        return df, False

    scale = ref_price / last_adj
    adj_df = df.copy()
    for col in ('Open', 'High', 'Low', 'Close'):
        if col in adj_df.columns:
            adj_df[col] = adj_df[col] * scale
    return adj_df, True


def compute_dynamic_min_turnover(local_db: dict, fallback: Optional[float] = None) -> float:
    """
    計算 T-1 零未來函數動態流動性門檻：
    取全市場 20 日均成交值前 20% (80 分位) 與近 60 日均線之較低值，下限 3,000 萬。
    """
    import numpy as np
    import config
    if fallback is None:
        fallback = config.MIN_TURNOVER
    if not local_db:
        return float(fallback)
    daily_vals: Dict[str, List[float]] = {}
    for tk, df in local_db.items():
        if tk == MARKET_TICKER or df is None or len(df) < 25:
            continue
        try:
            tail = df.tail(85)
            vma20 = tail['Volume'].rolling(20).mean()
            tv20 = (tail['Close'] * vma20).dropna().tail(60)
            for dt_idx, val in tv20.items():
                if val > 0:
                    daily_vals.setdefault(str(dt_idx)[:10], []).append(float(val))
        except Exception:
            continue
    if not daily_vals:
        return float(fallback)
    dates_sorted = sorted(daily_vals.keys())[-60:]
    p80s = []
    for ds in dates_sorted:
        vals = daily_vals[ds]
        if len(vals) >= 20:
            p80s.append(max(30_000_000.0, float(np.percentile(vals, 80))))
    if not p80s:
        return float(fallback)
    return round(min(p80s[-1], float(np.mean(p80s))), 2)


def apply_dynamic_turnover(val: float) -> float:
    """同步套用動態成交值門檻至 config 與 S1~S4 策略模組"""
    import config
    import strategies.s1_pullback as s1_mod
    import strategies.s2_breakout as s2_mod
    import strategies.s3_box as s3_mod
    import strategies.s4_master_candle as s4_mod
    v = float(val)
    config.MIN_TURNOVER = v
    globals()['MIN_TURNOVER'] = v
    s1_mod.MIN_TURNOVER = v
    s2_mod.MIN_TURNOVER = v
    s2_mod.S2_CONFIG['MIN_TURNOVER'] = v
    s3_mod.MIN_TURNOVER = v
    s4_mod.MIN_TURNOVER = v
    return v


def run_premarket_screener(bypass_market: Optional[bool] = None) -> Tuple[dict, str]:
    """
    盤前預篩漏斗總調度
    回傳: (watchlist_dict, line_push_summary_text)
    """
    bypass = bypass_market if bypass_market is not None else BYPASS_MARKET_FILTER

    print("==========================================================================")
    print("🌅 【盤前預篩漏斗】S1 ~ S4 最終確認版 (台股精準 Tick 漲停與共振標註)")
    print("==========================================================================")

    if not os.path.exists(STATIC_DB_FILE):
        err_msg = f"❌ 找不到靜態母體資料庫: {STATIC_DB_FILE}，請確認資料庫已建立！"
        print(err_msg)
        return {}, err_msg

    try:
        with open(STATIC_DB_FILE, 'rb') as f:
            local_db = pickle.load(f)
    except Exception as e:
        err_msg = f"❌ 讀取 {STATIC_DB_FILE} 失敗: {e}"
        print(err_msg)
        return {}, err_msg

    names_map = fetch_stock_names()
    sample_df = local_db.get(MARKET_TICKER, next(iter(local_db.values())))
    latest_db_date = sample_df.index[-1].strftime('%Y-%m-%d')
    print(f"📦 1. 成功載入母體資料庫：共 {len(local_db)} 檔 (基準資料日：{latest_db_date})")
    dyn_tv = apply_dynamic_turnover(compute_dynamic_min_turnover(local_db))
    print(f"💧 [動態流動性門檻 T-1] min(昨日p80, 60日均) = ${dyn_tv/1e8:.2f} 億")

    # 檢查三段式大盤氣象濾網：
    # 1) 0050 >= 60MA：多頭軌道（S1~S4 全開，即使 < 20MA 也不停火）
    # 2) 20MA <= 0050 < 60MA：反彈軌道（僅開放 S2/S3 進場，S1/S4 僅列出供參考）
    # 3) 0050 < 60MA 且 0050 < 20MA：空頭警戒（全面停火）
    regime = 'BULL'
    c_0050, ma20_0050, ma60_0050 = 0.0, 0.0, 0.0
    if MARKET_TICKER in local_db:
        df_m = local_db[MARKET_TICKER]
        c_0050 = float(df_m['Close'].iloc[-1])
        ma20_0050 = float(df_m['Close'].rolling(20).mean().iloc[-1])
        ma60_0050 = float(df_m['Close'].rolling(MARKET_FILTER_MA).mean().iloc[-1])
        if c_0050 >= ma60_0050:
            regime = 'BULL'
            status_txt = "🟢 多頭軌道 (站上60MA季線，S1~S4全開)"
        elif c_0050 >= ma20_0050:
            regime = 'REBOUND'
            status_txt = "🟡 反彈軌道 (20MA <= 0050 < 60MA，僅開放 S2/S3 進場，S1/S4 僅列出)"
        else:
            regime = 'BEAR'
            status_txt = "🔴 空頭警戒 (0050 同時跌破 60MA 與 20MA)"
        print(f"🌍 2. 大盤氣象檢測 (0050)：收盤 ${c_0050:.2f} | 20MA ${ma20_0050:.2f} | 60MA ${ma60_0050:.2f} ➜ {status_txt}")

    if regime == 'BEAR' and not bypass:
        print(
            f"⚠️ 【大盤昨收空頭警戒】0050 收盤 ${c_0050:.2f} 位於 60MA (${ma60_0050:.2f}) 與 20MA (${ma20_0050:.2f}) 之下！\n"
            f"   仍將保留完整觀察名單供盤中動態監控：預設靜音買點，若盤中站回 20MA 將自動解鎖 S2/S3，站回 60MA 則全開。"
        )

    if regime != 'BULL' and bypass:
        print("⚠️ 【演練模式開啟】已開啟 bypass_market_filter，全策略繼續掃描全市場...")

    # 抓今日官方平盤參考價進行除權息對齊
    from core.intraday_sniper import fetch_today_reference_prices
    target_tickers = [tk for tk in local_db.keys() if tk != MARKET_TICKER]
    ref_map = fetch_today_reference_prices(target_tickers)
    adj_count = 0

    # 遍歷母體標的
    watchlist = {}
    excluded_rebound_lines = []
    for tk, df in local_db.items():
        if tk == MARKET_TICKER or len(df) < 120:
            continue
        df, was_adj = adjust_df_by_reference_price(df, ref_map.get(tk, 0.0))
        if was_adj:
            adj_count += 1
            if adj_count <= 5:
                print(f"🔧 [除權息平盤校正] {tk} 已對齊今日參考價 ${ref_map[tk]:.2f}")

        signals = screen_ticker(df)
        if signals:
            if regime == 'REBOUND' and not bypass:
                excluded_sigs = [s for s in signals if s.strategy_id not in ('S2', 'S3')]
                if excluded_sigs and not any(s.strategy_id in ('S2', 'S3') for s in signals):
                    t_c_ex = float(df['Close'].iloc[-1])
                    ex_desc = " + ".join(f"⚠️[{s.strategy_id}負EV]" for s in excluded_sigs)
                    excluded_rebound_lines.append(f"  • {tk:<10} {names_map.get(tk, tk):<8} | 現價 ${t_c_ex:7.2f} | {ex_desc} (需盤中站上60MA才解鎖)")

            t_close = float(df['Close'].iloc[-1])
            exact_lu = calc_twse_limit_up(t_close)
            strategy_ids = [s.strategy_id for s in signals]
            resonance_tag, rank_weight = determine_resonance_tag(strategy_ids)

            # 停損價取各策略中最嚴謹 (最高) 的防守線
            max_sl = max([s.stop_loss for s in signals])

            watchlist[tk] = {
                'ticker': tk,
                'name': names_map.get(tk, tk),
                'base_date': latest_db_date,
                'today_close': round(t_close, 2),
                'est_limit_up': exact_lu,
                'resonance_tag': resonance_tag,
                'rank_weight': rank_weight,
                'stop_loss': max_sl,
                'strategies': [
                    {
                        'id': s.strategy_id,
                        'name': s.strategy_name,
                        'label': s.label,
                        'stop_loss': s.stop_loss,
                        'reason': s.reason
                    }
                    for s in signals
                ]
            }

    if excluded_rebound_lines:
        print(f"\n⚠️ 【反彈軌道備用名單 (S1/S4，僅當 0050 盤中站上 60MA 才自動解鎖進場)】（共 {len(excluded_rebound_lines)} 檔）")
        for ln in excluded_rebound_lines:
            print(ln)

    # 依優先度排序 (多重共振優先，再來照代號排序)
    sorted_items = sorted(
        watchlist.items(),
        key=lambda item: (item[1]['rank_weight'], item[0])
    )
    sorted_watchlist = {k: v for k, v in sorted_items}

    # 寫入觀察清單 JSON
    with open(WATCHLIST_FILE, 'w', encoding='utf-8') as f:
        json.dump(sorted_watchlist, f, ensure_ascii=False, indent=4)

    # 組裝 LINE 推播訊息
    regime_note = ""
    if not bypass and regime == 'BEAR':
        regime_note = f"🔴 昨收空頭警戒(0050:${c_0050:.2f}<20MA:${ma20_0050:.2f})：盤中預設靜音，站回均線自動解鎖\n"
    elif not bypass and regime == 'REBOUND':
        regime_note = f"🟡 昨收反彈軌道(20MA<=0050<60MA)：盤中僅開放 S2/S3，站上60MA自動全開\n"

    lines = [
        f"🌅 【盤前/盤中精選觀察名單】",
        f"基準日: {latest_db_date} | 共 {len(sorted_watchlist)} 檔入選",
        f"{regime_note}今日攻上精準漲停價即觸發買點：",
        "════════════════════"
    ]

    for tk, info in sorted_watchlist.items():
        lines.append(
            f"{info['resonance_tag']}\n"
            f"[{tk[:4]}] {info['name']} | 現價:${info['today_close']} ➜ 漲停:${info['est_limit_up']}\n"
            f"防禦停損線: ${info['stop_loss']:.2f}\n"
            f"────────────────────"
        )

    summary_text = "\n".join(lines)
    print(f"\n✅ 篩選完成！共 {len(sorted_watchlist)} 檔寫入 {WATCHLIST_FILE}")
    print(summary_text)

    return sorted_watchlist, summary_text
