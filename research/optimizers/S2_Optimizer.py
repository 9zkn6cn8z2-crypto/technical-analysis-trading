import pandas as pd
import numpy as np
import multiprocessing as mp
import time
import os

# =====================================================================
# 🏆 S2 絕對淨空狙擊 (創高突破) - 最終確認版 (V2)
# =====================================================================
# 適用環境：10 萬台幣/筆 (嚴守 5% 硬停損法則)
# 核心戰略：季線多頭、均線多排、實體長紅帶量突破半年大底
# =====================================================================

CONFIG = {
    # 🌍 大盤與流動性
    'MARKET_FILTER_MA': 60,      # 大盤濾網：0050 必須站上 60MA 季線
    'MIN_TURNOVER': 150_000_000, # 當日成交值下限：1.5億
    'MA60_DIST_MAX': 0.45,       # 距季線極限：45% (避開末升段噴出股)
    
    # 📈 個股型態與K線純度 (Phase 3 對照組驗證)
    'TREND_STRICT_MA': True,     # 均線多排：MA5 > MA10 > MA20
    'MIN_ATR_PCT': 0.018,        # 最低波動率限制
    'UPPER_SHADOW_MAX': 0.40,    # 上影線最多佔K棒長度 40%
    'BODY_PCT_MIN': 0.025,       # 實體紅K至少 2.5% 厚度
    
    # 📐 底層幾何學 (Phase 2 冠軍)
    'LOOKBACK_DAYS': 120,        # 尋找半年大底 (120天)
    'MIN_CONSOLIDATION': 5,      # 突破前至少沉澱 5 天
    'NECK_ZONE_PCT': 0.03,       # 頸線誤差區間 3%
    'MIN_PROFIT_ROOM': 0.04,     # 上方至少有 4% 的萬里無雲空間
    
    # 🔥 動能點火 (Phase 1 冠軍)
    'CORE_THRESHOLD': 0.055,     # 強勢突破基準：5.5%
    'MIN_VOL_MULT': 2.5,         # 爆發量：2.5 倍均量
    'MAX_FROM_HIGH': 0.10,       # 距離一年最高點 10% 以內 (超級強勢股)
    
    # 🛡️ 終極防禦與鎖利 (Phase 3 冠軍)
    'HARD_STOP_PCT': 0.05,       # ⚓ 神聖錨點：5% 硬停損
    'ATR_STOP_MULT': 1.0,        # 頸線動態防守 (實務上極少觸發，被5%覆蓋)
    'TIME_STOP_DAYS': 8,         # 買進後 8 天不漲即撤退
    'TP_TRIGGER_PCT': 0.10,      # 帳面獲利達 10% 即啟動 5MA 緊逼鎖利
    'FEE_TAX_PCT': 0.4           # 單趟手續費與稅
}

def extract_atr_zigzag_points(hist, atr_multiplier=1.2, left_bars=2, right_bars=2):
    n_bars = len(hist)
    raw_pivots = []
    hist_high, hist_low = hist['High'].values, hist['Low'].values
    hist_close, hist_open = hist['Close'].values, hist['Open'].values
    atr_vals = hist['ATR'].values

    for i in range(left_bars, n_bars - right_bars):
        high_i = float(hist_high[i])
        low_i = float(hist_low[i])
        is_pivot_high = (high_i == float(hist_high[i - left_bars : i + right_bars + 1].max()))
        is_pivot_low = (low_i == float(hist_low[i - left_bars : i + right_bars + 1].min()))
        if is_pivot_high and is_pivot_low:
            if float(hist_close[i]) >= float(hist_open[i]): raw_pivots.append(('H', high_i, i))
            else: raw_pivots.append(('L', low_i, i))
        else:
            if is_pivot_high: raw_pivots.append(('H', high_i, i))
            if is_pivot_low: raw_pivots.append(('L', low_i, i))
            
    if not raw_pivots: return []
    filtered_points = [raw_pivots[0]]
    for p in raw_pivots[1:]:
        last_type, last_price, last_idx = filtered_points[-1]
        curr_type, curr_price, curr_idx = p
        min_swing = float(atr_vals[curr_idx]) * atr_multiplier
        if curr_type == last_type:
            if (curr_type == 'H' and curr_price >= last_price) or (curr_type == 'L' and curr_price <= last_price):
                filtered_points[-1] = p  
        else:
            if abs(curr_price - last_price) >= min_swing:
                filtered_points.append(p)
    return [p[2] for p in filtered_points if p[0] == 'H']

def process_ticker_final(args):
    ticker, df, market_dict = args
    
    close_arr, open_arr = df['Close'].values, df['Open'].values
    high_arr, low_arr = df['High'].values, df['Low'].values
    vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
    ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
    ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
    vol_ma5_arr, vol_ma20_arr = df['Vol_MA5'].values, df['Vol_MA20'].values
    adj_arr = df['Adj_Factor'].values if 'Adj_Factor' in df.columns else np.ones(len(df))
    high250_arr = df['High_250'].values
    
    dates = df.index.values
    years = pd.to_datetime(dates).year.values
    
    final_trades = []
    last_exit_idx = -1
    
    for i in range(250, len(df)):
        if i <= last_exit_idx: continue
        if years[i] < 2020: continue
        t_date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
        
        # 🛡️ 大盤濾網
        mkt_ma_param = CONFIG['MARKET_FILTER_MA']
        if mkt_ma_param > 0 and market_dict is not None:
            if t_date_str in market_dict:
                m_c, m_ma = market_dict[t_date_str]
                if m_c < m_ma: continue
            else: continue
            
        t_o, t_h, t_l, t_c = open_arr[i], high_arr[i], low_arr[i], close_arr[i]
        y_c = close_arr[i-1]
        
        # 🛡️ 基礎條件與位階 (以 Close / Adj_Factor 還原當日真實股價計算成交值)
        raw_c = t_c / adj_arr[i] if adj_arr[i] > 0 else t_c
        if (vol_arr[i] * raw_c) < CONFIG['MIN_TURNOVER']: continue
        if (high250_arr[i] - t_c) / high250_arr[i] > CONFIG['MAX_FROM_HIGH']: continue
        if t_c < ma60_arr[i] or (t_c - ma60_arr[i]) / ma60_arr[i] > CONFIG['MA60_DIST_MAX']: continue
        if (vol_ma20_arr[i] * raw_c) < 150_000_000: continue
        if (atr_arr[i] / t_c) < CONFIG['MIN_ATR_PCT']: continue
        
        # 🛡️ 均線多頭排列
        if CONFIG['TREND_STRICT_MA']:
            if not (ma5_arr[i] > ma10_arr[i] and ma10_arr[i] > ma20_arr[i]): continue
            
        is_locked_up = ((t_h - t_c)/t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o)/t_o < 0.001) and ((t_h - t_l)/t_l < 0.001)
        if is_locked_up: continue
        if not (ma20_arr[i] > ma60_arr[i]): continue

        # 先檢查不依賴 ZigZag 的 K 線與量能濾網，加速並確保 100% 因果計算
        vol_m = vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
        is_limit_up = ((t_h - t_c)/t_c < 0.001) and (t_c >= y_c * 1.085)
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
        upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len
        if not is_limit_up:
            if (vol_m < CONFIG['MIN_VOL_MULT'] or
                t_c <= t_o or
                body_pct < CONFIG['BODY_PCT_MIN'] or
                upper_shadow_ratio > CONFIG['UPPER_SHADOW_MAX']):
                continue

        # ==========================================
        # 型態尋找：尋找頸線 (100% 無未來函數，僅使用 df[:i+1])
        # ==========================================
        zz_highs = extract_atr_zigzag_points(df.iloc[:i+1], atr_multiplier=1.2)
        valid_highs = [h for h in zz_highs if h <= i - 2 and (i - h) <= CONFIG['LOOKBACK_DAYS']]
        final_neckline, final_idx = None, None
        
        for h_idx in reversed(valid_highs):
            if (high_arr[h_idx] * (1 + CONFIG['CORE_THRESHOLD'])) >= y_c:
                final_neckline, final_idx = high_arr[h_idx], h_idx
                break
        if not final_neckline: continue
        
        zone_lower = 1.0 - CONFIG['NECK_ZONE_PCT']
        zone_upper = 1.0 + CONFIG['NECK_ZONE_PCT']
        zone_highs = [final_idx] 
        for h_idx in reversed([h for h in valid_highs if h < final_idx]):
            h_price = high_arr[h_idx]
            if (final_neckline * zone_lower) <= h_price <= (final_neckline * zone_upper):
                if final_idx > h_idx + 1 and close_arr[h_idx+1 : final_idx].max() > h_price: break
                zone_highs.append(h_idx)
        if len(zone_highs) > 1:
            final_idx = min(zone_highs)
            final_neckline = max([high_arr[h] for h in zone_highs])
        
        if (i - final_idx - 1) < CONFIG['MIN_CONSOLIDATION']: continue
        if close_arr[final_idx+1 : i].max() >= (final_neckline * (1 + CONFIG['CORE_THRESHOLD'])): continue
        if t_c <= final_neckline: continue
        
        # 確認上方空間
        min_profit_room = 99.0
        for h in valid_highs:
            p_price = high_arr[h] 
            if p_price > final_neckline:
                if i > h + 1 and close_arr[h+1:i].max() > p_price: continue
                if p_price > t_c: min_profit_room = min(min_profit_room, (p_price - t_c) / t_c)
        if min_profit_room < CONFIG['MIN_PROFIT_ROOM']: continue

        # ==========================================
        # 突破與純度判定
        # ==========================================
        brk_pct = (t_c - final_neckline) / final_neckline
        vol_m = vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
        is_limit_up = ((t_h - t_c)/t_c < 0.001) and (t_c >= y_c * 1.085)
        
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
        upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len
        
        # ⚠️ 嚴格紅 K 濾網
        if not is_limit_up:
            if (brk_pct < CONFIG['CORE_THRESHOLD'] or 
                vol_m < CONFIG['MIN_VOL_MULT'] or
                t_c <= t_o or 
                body_pct < CONFIG['BODY_PCT_MIN'] or
                upper_shadow_ratio > CONFIG['UPPER_SHADOW_MAX']): 
                continue
                
        # ---------- 🛡️ 進入持倉防禦階段 ----------
        buy_price = t_c
        hard_stop = buy_price * (1 - CONFIG['HARD_STOP_PCT'])
        neckline_stop = final_neckline - (atr_arr[i] * CONFIG['ATR_STOP_MULT'])
        initial_stop = max(hard_stop, neckline_stop)
        
        highest_held = buy_price
        exit_triggered = False
        exit_price = 0
        exit_idx = i
        exit_reason = "持有到最後"
        
        for j in range(i+1, len(df)):
            j_o, j_h, j_l, j_c = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
            j_prev_c = close_arr[j-1]
            seq = "L_then_H" if j_c > j_o else ("H_then_L" if j_c < j_o else ("L_then_H" if (j_h - j_c) <= (j_c - j_l) else "H_then_L"))
            is_limit_down_close = ((j_h - j_o) / j_o < 0.001) and ((j_h - j_l) / j_l < 0.001) and (j_c <= j_prev_c * 0.91)
            
            if is_limit_down_close: continue 
                
            if seq == "L_then_H":
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破停損"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破停損"
                highest_held = max(highest_held, j_h)
            else:
                highest_held = max(highest_held, j_h)
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破停損"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破停損"

            if not exit_triggered:
                max_paper = (highest_held - buy_price) / buy_price
                if max_paper >= CONFIG['TP_TRIGGER_PCT'] and j_c < ma5_arr[j]:
                    exit_triggered, exit_price, exit_reason = True, j_c, "獲利達標破5MA"
                elif (j - i) >= CONFIG['TIME_STOP_DAYS'] and max_paper < 0.04:
                    exit_triggered, exit_price, exit_reason = True, j_c, "時間停損"
                elif j_c < neckline_stop:
                    exit_triggered, exit_price, exit_reason = True, j_c, "跌破頸線(收盤確認)"

            if exit_triggered:
                exit_idx = j
                break
            
        if not exit_triggered:
            exit_idx = len(df) - 1
            exit_price = close_arr[-1]
            
        last_exit_idx = exit_idx
        ret_pct = ((exit_price - buy_price) / buy_price * 100) - CONFIG['FEE_TAX_PCT']
        final_trades.append({
            'Ticker': ticker,
            'EntryDate': str(t_date_str),
            'ExitDate': pd.to_datetime(dates[exit_idx]).strftime('%Y-%m-%d'),
            'BuyPrice': round(buy_price, 2),
            'ExitPrice': round(exit_price, 2),
            'Return': round(ret_pct, 2),
            'ExitReason': exit_reason
        })
            
    return final_trades

def main():
    print("==================================================")
    print("🚀 啟動 S2 絕對淨空狙擊 - 最終確認版 (嚴守 5% 停損)")
    print("==================================================")
    print("📦 1. 讀取純淨還原資料庫: twse_clean_data_adj.pkl ...")
    try:
        df_all = pd.read_pickle('twse_clean_data_adj.pkl')
        if 'Date' in df_all.columns:
            df_all['Date'] = pd.to_datetime(df_all['Date'])
            df_all.set_index('Date', inplace=True)
    except Exception as e:
        print("❌ 找不到 twse_clean_data_adj.pkl")
        return
        
    market_dict = None
    tickers = df_all['Ticker'].unique()
    
    if '0050' in tickers:
        df_mkt = df_all[df_all['Ticker'] == '0050'].copy()
        df_mkt.sort_index(inplace=True)
        df_mkt['MA60'] = df_mkt['Close'].rolling(window=60).mean()
        df_mkt.dropna(inplace=True)
        market_dict = {idx.strftime('%Y-%m-%d'): (c, m60) for idx, c, m60 in zip(df_mkt.index, df_mkt['Close'], df_mkt['MA60'])}
        print("✅ 2. 大盤氣象局 (0050 站上 60MA 季線) 載入成功！")
    
    print("⚙️ 3. 預算技術指標 ...")
    df_dict = {}
    
    def calculate_indicators(df):
        df['MA5'] = df['Close'].rolling(window=5).mean()
        df['MA10'] = df['Close'].rolling(window=10).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA60'] = df['Close'].rolling(window=60).mean()
        df['Vol_MA5'] = df['Volume'].rolling(window=5).mean()
        df['Vol_MA20'] = df['Volume'].rolling(window=20).mean()
        df['High_250'] = df['High'].rolling(window=250).max()
        tr = pd.concat([df['High'] - df['Low'], np.abs(df['High'] - df['Close'].shift(1)), np.abs(df['Low'] - df['Close'].shift(1))], axis=1).max(axis=1)
        df['ATR'] = tr.rolling(window=14).mean()
        return df.dropna()
        
    for ticker in tickers:
        df = df_all[df_all['Ticker'] == ticker].copy()
        df.sort_index(inplace=True)
        if len(df) < 250: continue
        df = calculate_indicators(df)
        df_dict[ticker] = df

    print("\n🔥 4. 開始執行 S2 最終版全市場演算 ...")
    start_time = time.time()
    
    pool_tasks = [(tk, df, market_dict) for tk, df in df_dict.items()]
    all_trades = []
    
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for i, trades in enumerate(pool.imap_unordered(process_ticker_final, pool_tasks, chunksize=20)):
            if trades: all_trades.extend(trades)
            if (i+1) % 100 == 0:
                print(f"  > 掃描進度: {i+1}/{len(pool_tasks)}", end="\r")
                
    df_res = pd.DataFrame(all_trades)
    print(f"\n✅ 運算完成！耗時: {time.time() - start_time:.1f} 秒")
    
    if len(df_res) == 0:
        print("⚠️ 找不到任何符合條件的交易。")
        return
        
    df_res = df_res.sort_values(['EntryDate', 'Ticker']).reset_index(drop=True)
    
    tc = len(df_res)
    returns_arr = df_res['Return'].values
    wins = returns_arr[returns_arr > 0]
    win_rate = len(wins) / tc * 100 if tc > 0 else 0
    ev = returns_arr.mean() if tc > 0 else 0
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = returns_arr[returns_arr <= 0].mean() if len(returns_arr) - len(wins) > 0 else 0
    
    print("\n" + "="*60)
    print("🏆 S2 絕對淨空狙擊 (最終確認版) 總結報告")
    print("="*60)
    print(f"總交易次數 : {tc} 次")
    print(f"勝率 (WR)  : {win_rate:.2f} %")
    print(f"期望值 (EV) : {ev:.2f} %")
    print(f"平均獲利   : {avg_win:.2f} %")
    print(f"平均虧損   : {avg_loss:.2f} %")
    print("="*60)
    
    df_res.to_csv("S2_Final_Trades.csv", index=False, encoding='utf-8-sig')
    print("💾 完整黃金交易明細已存為 S2_Final_Trades.csv (準備進入 S4 資金對撞機)")

if __name__ == "__main__":
    main()