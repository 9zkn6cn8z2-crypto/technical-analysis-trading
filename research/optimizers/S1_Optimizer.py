import pandas as pd
import numpy as np
import multiprocessing as mp
import time

# =====================================================================
# 🏆 S1 拉回淨空狙擊 - 無未來函數最終定案版 (Trades: 1,275 | EV: +2.04%)
# =====================================================================

CONFIG = {
    # 🌍 大盤與流動性防線
    'MARKET_FILTER_MA': 60,      # 大盤 0050 站上 60MA 季線
    'MIN_PRICE': 10.0,           # 股價下限：10 元
    'MIN_TURNOVER': 150_000_000, # 20日均成交值下限：1.5 億
    'MIN_ATR_PCT': 0.018,        # 最低波動率限制：1.8%
    'FEE_TAX_PCT': 0.4,          # 來回手續費 + 證交稅
    
    # 📐 Phase 1 定案結構基因
    'MA_ALIGN_MODE': 'Strict',   # 嚴格均線多排：MA5 > MA10 > MA20
    'ZIGZAG_ATR_MULT': 1.2,      # 當日截斷視窗 ZigZag (1.2 倍 ATR)
    'STRUCTURE_PCT': 1.005,      # N字高點與低點墊高至少 0.5%
    'H2_RECENT_DAYS': 15,        # 前高 H2 必須在 15 天內
    'H2_VOL_MAX': 1.6,           # 前高爆量上限 1.6 倍 (嚴防主力出貨)
    'MA20_BIAS_MAX': 0.15,       # 發動當日離月線乖離不超過 15%
    
    # 🔥 Phase 2 定案點火基因
    'MIN_VOL_MULT': 0.8,         # 反彈發動量 >= 0.8 倍 5日均量
    'MAX_PULLBACK_DAYS': 3,      # 洗盤創低後 3 天內必須發動反彈
    'BODY_PCT_MIN': 0.015,       # 點火紅K實體最小漲幅 1.5%
    'UPPER_SHADOW_MAX': 0.35,    # 上影線比例 <= 35%
    
    # 🛡️ Phase 3 定案停損與移動鎖利基因
    'HARD_STOP_PCT': 0.05,       # 5.0% 最大硬停損錨點
    'ATR_STOP_MULT': 0.5,        # 跌破洗盤低點後再讓 0.5 倍 ATR
    'TP_TRIGGER_PCT': 0.10,      # 帳面獲利達 10% 啟動 5MA 移動停利
    'TIME_STOP_DAYS': 20,        # 抱單耐心極限 20 天
    'TIME_STOP_PCT': 0.02        # 20 天獲利未達 2% 時間停損
}

def extract_zigzag_no_lookahead(high_sub, low_sub, close_sub, open_sub, atr_sub, offset, atr_multiplier=1.2, left_bars=2, right_bars=2):
    """嚴格基於截至當日(i)的歷史視窗計算 ZigZag，100% 杜絕未來函數"""
    n_bars = len(high_sub)
    raw_pivots = []
    for k in range(left_bars, n_bars - right_bars):
        h_k, l_k = high_sub[k], low_sub[k]
        w_h = high_sub[k - left_bars : k + right_bars + 1]
        is_ph = (h_k >= w_h[0] and h_k >= w_h[-1] and h_k == w_h.max())
        w_l = low_sub[k - left_bars : k + right_bars + 1]
        is_pl = (l_k <= w_l[0] and l_k <= w_l[-1] and l_k == w_l.min())
        
        if is_ph and is_pl:
            raw_pivots.append(('H', h_k, offset + k) if close_sub[k] >= open_sub[k] else ('L', l_k, offset + k))
        else:
            if is_ph: raw_pivots.append(('H', h_k, offset + k))
            if is_pl: raw_pivots.append(('L', l_k, offset + k))
            
    if not raw_pivots: return []
    filtered = [raw_pivots[0]]
    for p in raw_pivots[1:]:
        l_type, l_price, l_idx = filtered[-1]
        c_type, c_price, c_idx = p
        min_swing = atr_sub[c_idx - offset] * atr_multiplier
        if c_type == l_type:
            if (c_type == 'H' and c_price >= l_price) or (c_type == 'L' and c_price <= l_price):
                filtered[-1] = p
        else:
            if abs(c_price - l_price) >= min_swing:
                filtered.append(p)
    return filtered

def process_ticker_s1_final(args):
    ticker, df, market_dict = args
    
    close_arr, open_arr = df['Close'].values, df['Open'].values
    high_arr, low_arr = df['High'].values, df['Low'].values
    vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
    ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
    ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
    vol_ma5_arr = df['Vol_MA5'].values
    vol_ma20_arr = df['Vol_MA20'].values
    adj_arr = df['Adj_Factor'].values if 'Adj_Factor' in df.columns else np.ones(len(df))
    raw_close_arr = np.where(adj_arr > 0, close_arr / adj_arr, close_arr)
    
    date_strs = df['DateStr'].values
    years = df['Year'].values
    final_trades = []
    last_exit_idx = -1
    
    cond = (
        (years >= 2020) &
        ((vol_ma20_arr * raw_close_arr) >= CONFIG['MIN_TURNOVER']) &
        ((atr_arr / close_arr) >= CONFIG['MIN_ATR_PCT']) &
        (close_arr >= ma60_arr) &
        (ma5_arr > ma10_arr) & (ma10_arr > ma20_arr) &
        (((close_arr - ma20_arr) / ma20_arr) <= CONFIG['MA20_BIAS_MAX']) &
        (close_arr > open_arr) & (close_arr > ma5_arr)
    )
    cand_indices = np.where(cond)[0]
    cand_indices = cand_indices[cand_indices >= 120]
    
    for i in cand_indices:
        if i <= last_exit_idx: continue
        t_o, t_h, t_l, t_c, t_v = open_arr[i], high_arr[i], low_arr[i], close_arr[i], vol_arr[i]
        y_c, y_h, y_ma5 = close_arr[i - 1], high_arr[i - 1], ma5_arr[i - 1]
        
        if not (t_c > y_h and y_c <= y_ma5): continue
        
        t_date_str = date_strs[i]
        if market_dict is not None:
            m_info = market_dict.get(t_date_str)
            if m_info is None or m_info[0] < m_info[1]: continue
            
        is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
        is_locked_up = is_limit_up and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
        if is_locked_up: continue
        
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o
        upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len
        vol_m = t_v / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
        if not is_limit_up and (
            body_pct < CONFIG['BODY_PCT_MIN'] or 
            upper_shadow_ratio > CONFIG['UPPER_SHADOW_MAX'] or 
            vol_m < CONFIG['MIN_VOL_MULT']
        ):
            continue
            
        offset = i - 120
        pivots = extract_zigzag_no_lookahead(
            high_arr[offset : i + 1], low_arr[offset : i + 1],
            close_arr[offset : i + 1], open_arr[offset : i + 1],
            atr_arr[offset : i + 1], offset, atr_multiplier=CONFIG['ZIGZAG_ATR_MULT']
        )
        highs = [p for p in pivots if p[0] == 'H']
        lows = [p for p in pivots if p[0] == 'L']
        if len(highs) < 2: continue
        
        h1, h2 = highs[-2][1], highs[-1][1]
        h2_idx = highs[-1][2]
        if i <= h2_idx + 1 or (i - 1 - h2_idx) > CONFIG['H2_RECENT_DAYS']: continue
        
        dip_slice = low_arr[h2_idx : i]
        dip_low = float(dip_slice.min())
        dip_idx = h2_idx + int(dip_slice.argmin())
        
        valid_lows = [p for p in lows if p[2] < h2_idx]
        last_l = valid_lows[-1][1] if valid_lows else float(low_arr[max(0, h2_idx - 60) : h2_idx].min())
        
        struct_pct = CONFIG['STRUCTURE_PCT']
        if h2 < h1 * struct_pct or dip_low < last_l * struct_pct: continue
        if (close_arr[h2_idx + 1 : i] < ma20_arr[h2_idx + 1 : i]).any(): continue
        
        h2_vol_m = vol_arr[h2_idx] / vol_ma5_arr[h2_idx] if vol_ma5_arr[h2_idx] > 0 else 0
        if h2_vol_m >= CONFIG['H2_VOL_MAX']: continue
        if (i - 1 - dip_idx) > CONFIG['MAX_PULLBACK_DAYS']: continue
        
        buy_price = t_c
        initial_stop = max(buy_price * (1 - CONFIG['HARD_STOP_PCT']), dip_low - (atr_arr[i] * CONFIG['ATR_STOP_MULT']))
        
        highest_held = buy_price
        exit_triggered = False
        exit_price = 0.0
        exit_reason = "持有到最後"
        exit_idx = len(df) - 1
        
        for j in range(i + 1, len(df)):
            j_o, j_h, j_l, j_c = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
            j_prev_c = close_arr[j - 1]
            
            if ((j_h - j_o) / j_o < 0.001) and ((j_h - j_l) / j_l < 0.001) and (j_c <= j_prev_c * 0.91):
                continue
                
            seq = "L_then_H" if j_c > j_o else ("H_then_L" if j_c < j_o else ("L_then_H" if (j_h - j_c) <= (j_c - j_l) else "H_then_L"))
            
            if seq == "L_then_H":
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破底線停損"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破底線停損"
                highest_held = max(highest_held, j_h)
            else:
                highest_held = max(highest_held, j_h)
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破底線停損"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破底線停損"
                
            if not exit_triggered:
                max_paper = (highest_held - buy_price) / buy_price
                if max_paper >= CONFIG['TP_TRIGGER_PCT'] and j_c < ma5_arr[j]:
                    exit_triggered, exit_price, exit_reason = True, j_c, "獲利達標破5MA"
                elif (j - i) >= CONFIG['TIME_STOP_DAYS'] and max_paper < CONFIG['TIME_STOP_PCT']:
                    exit_triggered, exit_price, exit_reason = True, j_c, "時間停損"
                    
            if exit_triggered:
                exit_idx = j
                break
                
        if not exit_triggered:
            exit_price = close_arr[-1]
            
        last_exit_idx = exit_idx
        ret_pct = ((exit_price - buy_price) / buy_price * 100) - CONFIG['FEE_TAX_PCT']
        final_trades.append({
            'Strategy': 'S1_Pullback',
            'Ticker': ticker,
            'EntryDate': str(t_date_str),
            'ExitDate': str(date_strs[exit_idx]),
            'HoldDays': int(exit_idx - i),
            'BuyPrice': round(float(buy_price), 2),
            'ExitPrice': round(float(exit_price), 2),
            'Return': round(float(ret_pct), 2),
            'ExitReason': exit_reason
        })
        
    return final_trades

def main():
    print("==========================================================================")
    print("🏆 啟動 S1 拉回淨空狙擊 - 無未來函數最終定案版")
    print("==========================================================================")
    t0 = time.time()
    df_all = pd.read_pickle('twse_clean_data_adj.pkl')
    if 'Date' in df_all.columns:
        df_all['Date'] = pd.to_datetime(df_all['Date'])
        df_all.set_index('Date', inplace=True)
        
    df_all = df_all.sort_index()
    df_all['DateStr'] = df_all.index.strftime('%Y-%m-%d')
    df_all['Year'] = df_all.index.year
    
    market_dict = None
    df_dict = {}
    for tk, df in df_all.groupby('Ticker', sort=False):
        if tk == '0050':
            df_mkt = df.copy()
            df_mkt['MA60'] = df_mkt['Close'].rolling(window=60).mean()
            df_mkt.dropna(inplace=True)
            market_dict = dict(zip(df_mkt['DateStr'], zip(df_mkt['Close'], df_mkt['MA60'])))
            
        if len(df) < 200: continue
        d = df.copy()
        d['MA5'] = d['Close'].rolling(window=5).mean()
        d['MA10'] = d['Close'].rolling(window=10).mean()
        d['MA20'] = d['Close'].rolling(window=20).mean()
        d['MA60'] = d['Close'].rolling(window=60).mean()
        d['Vol_MA5'] = d['Volume'].rolling(window=5).mean()
        d['Vol_MA20'] = d['Volume'].rolling(window=20).mean()
        tr = pd.concat([d['High'] - d['Low'], np.abs(d['High'] - d['Close'].shift(1)), np.abs(d['Low'] - d['Close'].shift(1))], axis=1).max(axis=1)
        d['ATR'] = tr.rolling(window=14).mean()
        d.dropna(inplace=True)
        if len(d) > 120:
            df_dict[tk] = d
            
    tasks = [(tk, df, market_dict) for tk, df in df_dict.items()]
    all_trades = []
    
    start_t = time.time()
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for trades in pool.imap_unordered(process_ticker_s1_final, tasks, chunksize=30):
            if trades: all_trades.extend(trades)
            
    df_res = pd.DataFrame(all_trades).sort_values(['EntryDate', 'Ticker']).reset_index(drop=True)
    tc = len(df_res)
    wins = df_res[df_res['Return'] > 0]['Return']
    losses = df_res[df_res['Return'] <= 0]['Return']
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() < 0 else 99.0
    
    print(f"✅ 運算完成！耗時: {time.time() - start_t:.1f} 秒\n")
    print("=" * 65)
    print("🏆 S1 拉回淨空狙擊 (無未來函數定案版) 總結報告")
    print("=" * 65)
    print(f"總交易次數   : {tc} 次")
    print(f"勝率 (WR)    : {len(wins) / tc * 100:.2f} %")
    print(f"期望值 (EV)  : {df_res['Return'].mean():.2f} %")
    print(f"累積總報酬   : {df_res['Return'].sum():.1f} %")
    print(f"獲利因子(PF) : {pf:.2f}")
    print(f"平均獲利     : {wins.mean():.2f} % | 平均虧損: {losses.mean():.2f} %")
    print(f"平均持有天數 : {df_res['HoldDays'].mean():.1f} 天")
    print("-" * 65)
    print("📅 歷年績效分布：")
    df_res['Year'] = df_res['EntryDate'].str[:4]
    yr_grp = df_res.groupby('Year').agg(
        Trades=('Return', 'count'),
        WinRate=('Return', lambda x: round((x > 0).mean() * 100, 2)),
        EV=('Return', lambda x: round(x.mean(), 2)),
        TotalRet=('Return', lambda x: round(x.sum(), 1))
    )
    print(yr_grp.to_string())
    print("-" * 65)
    print("🚪 出場原因統計：")
    rs_grp = df_res.groupby('ExitReason').agg(
        Count=('Return', 'count'),
        Pct=('Return', lambda x: round(len(x) / tc * 100, 1)),
        AvgRet=('Return', lambda x: round(x.mean(), 2))
    )
    print(rs_grp.to_string())
    print("=" * 65)
    
    df_res.to_csv("S1_Final_Unbiased_Trades.csv", index=False, encoding='utf-8-sig')
    print("💾 完整無偏差交易明細已存為 S1_Final_Unbiased_Trades.csv")

if __name__ == "__main__":
    main()
