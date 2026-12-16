import pandas as pd
import numpy as np
import multiprocessing as mp
import time

# =====================================================================
# 🏆 S3 達瓦斯箱體突破 - 最終定案版 (無偏差版：1319次 / EV 2.74% / WR 39.35%)
# =====================================================================

CONFIG = {
    # 🌍 基礎流動性與波動防線 (與 S1/S2/S4 完全對齊)
    'MARKET_FILTER_MA': 60,         # 大盤 0050 > 60MA
    'MIN_PRICE': 10.0,              # 股價下限：10 元
    'MIN_TURNOVER': 150_000_000,    # 20日均成交值下限：1.5 億
    'MIN_ATR_PCT': 0.018,           # 最低波動率限制：1.8%
    
    # 🏆 Phase 1 冠軍箱體結構參數
    'BOX_AGE_MIN': 6,               # 箱體沉澱至少 6 天
    'MIN_HEIGHT_PCT': 0.08,         # 箱體震幅下限 8%
    'MAX_HEIGHT_PCT': 0.25,         # 箱體震幅上限 25%
    'MAX_ENTRY_PCT': 0.11,          # 突破當日允許超出箱頂上限 11%
    
    # 🔥 Phase 2 冠軍點火參數 (B3.5_V2.0)
    'MIN_BREAK_PCT': 0.035,         # 實體收盤突破箱頂 3.5%
    'VOL_MIN': 2.0,                 # 爆量倍數 >= 2.0 倍
    'UP_SHADOW_MAX': 1.0,           # 上影線不限
    'TREND_FILTER': 1,              # C > 60MA 且 MA20 > MA60
    
    # 🛡️ Phase 3 冠軍防禦與鎖利參數
    'TOP_SL_PCT': 0.04,             # 假突破防禦：跌破箱頂 4%
    'HARD_SL_PCT': 0.05,            # 絕對硬停損錨點：5%
    'MA_START_PCT': 0.10,           # 帳面獲利達 10% 啟動移動停利
    'EXIT_MA': 5,                   # 跌破 5MA 出場
    'TIME_STOP_DAYS': 999,          # 時間停損不設限 (由箱頂4%防禦與5%硬停損主導)
    'TIME_STOP_PCT': 0.02,
    'FEE_TAX_PCT': 0.4              # 單趟手續費與證交稅 0.4%
}

def calculate_indicators(df):
    df = df.copy()
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean()
    df['Vol_MA20'] = df['Volume'].rolling(window=20).mean()
    tr = pd.concat([
        df['High'] - df['Low'],
        np.abs(df['High'] - df['Close'].shift(1)),
        np.abs(df['Low'] - df['Close'].shift(1))
    ], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(window=14).mean()
    return df.dropna()

def process_ticker_final(args):
    ticker, df, market_dict = args
    
    open_arr, high_arr = df['Open'].values, df['High'].values
    low_arr, close_arr = df['Low'].values, df['Close'].values
    vol_arr, atr_arr = df['Volume'].values, df['ATR'].values
    ma5_arr, ma20_arr, ma60_arr = df['MA5'].values, df['MA20'].values, df['MA60'].values
    vol_ma5_arr, vol_ma20_arr = df['Vol_MA5'].values, df['Vol_MA20'].values
    adj_arr = df['Adj_Factor'].values if 'Adj_Factor' in df.columns else np.ones(len(df))
    
    dates = df.index.values
    years = pd.to_datetime(dates).year.values
    final_trades = []
    
    state = 'SEARCH_TOP'
    top, bottom = 0.0, float('inf')
    days_below_top, days_above_bottom = 0, 0
    top_idx = 0
    
    i = 1
    while i < len(df):
        h, l, c, o = high_arr[i], low_arr[i], close_arr[i], open_arr[i]
        y_c = close_arr[i - 1]
        
        if state == 'SEARCH_TOP':
            if h > top: top, top_idx, days_below_top = h, i, 0
            else:
                days_below_top += 1
                if days_below_top >= 3: state, bottom, days_above_bottom = 'SEARCH_BOTTOM', l, 0
        elif state == 'SEARCH_BOTTOM':
            if h > top: state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
            elif l < bottom: bottom, days_above_bottom = l, 0
            else:
                days_above_bottom += 1
                if days_above_bottom >= 3:
                    if CONFIG['MIN_HEIGHT_PCT'] <= (top - bottom) / bottom <= CONFIG['MAX_HEIGHT_PCT']: state = 'HOLDING'
                    else: state, top, top_idx, days_below_top = 'SEARCH_TOP', h, i, 0
        elif state == 'HOLDING':
            if c < bottom:
                state, top, days_below_top, i = 'SEARCH_TOP', 0.0, 0, i + 1
                continue
            
            if years[i] >= 2020 and c > top and y_c <= top:
                if (i - top_idx) >= CONFIG['BOX_AGE_MIN'] and c <= top * (1 + CONFIG['MAX_ENTRY_PCT']):
                    t_date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
                    is_valid = True
                    
                    raw_c = c / adj_arr[i] if adj_arr[i] > 0 else c
                    if (vol_ma20_arr[i] * raw_c) < CONFIG['MIN_TURNOVER']: is_valid = False
                    if (atr_arr[i] / c) < CONFIG['MIN_ATR_PCT']: is_valid = False
                    
                    if is_valid and market_dict is not None:
                        if t_date_str in market_dict:
                            m_c, m_ma60 = market_dict[t_date_str]
                            if m_c < m_ma60: is_valid = False
                        else: is_valid = False
                        
                    is_limit_up = ((h - c) / c < 0.001) and (c >= y_c * 1.085)
                    is_locked_up = is_limit_up and ((h - o) / o < 0.001) and ((h - l) / l < 0.001)
                    if is_locked_up: is_valid = False
                    
                    if is_valid and not is_limit_up:
                        if not (c >= top * (1 + CONFIG['MIN_BREAK_PCT'])): is_valid = False
                        if c <= o: is_valid = False
                        if (vol_arr[i] / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0) < CONFIG['VOL_MIN']: is_valid = False
                        
                    if not (c > ma60_arr[i] and ma20_arr[i] > ma60_arr[i]): is_valid = False
                    
                    if is_valid:
                        buy_price = c
                        initial_stop = max(buy_price * (1 - CONFIG['HARD_SL_PCT']), top * (1 - CONFIG['TOP_SL_PCT']))
                        highest_held = buy_price
                        exit_triggered = False
                        exit_price = 0.0
                        exit_idx = len(df) - 1
                        exit_reason = "持有到最後"
                        
                        for j in range(i + 1, len(df)):
                            j_o, j_h, j_l, j_c = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
                            j_prev_c = close_arr[j - 1]
                            
                            # 跌停鎖死無法賣出防呆
                            if ((j_h - j_o) / j_o < 0.001) and ((j_h - j_l) / j_l < 0.001) and (j_c <= j_prev_c * 0.91):
                                continue
                                
                            seq = "L_then_H" if j_c > j_o else ("H_then_L" if j_c < j_o else ("L_then_H" if (j_h - j_c) <= (j_c - j_l) else "H_then_L"))
                            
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
                                if max_paper >= CONFIG['MA_START_PCT'] and j_c < ma5_arr[j]:
                                    exit_triggered, exit_price, exit_reason = True, j_c, "獲利達標破5MA"
                                elif (j - i) >= CONFIG['TIME_STOP_DAYS'] and max_paper < CONFIG['TIME_STOP_PCT']:
                                    exit_triggered, exit_price, exit_reason = True, j_c, "時間停損"
                                    
                            if exit_triggered:
                                exit_idx = j
                                break
                                
                        if not exit_triggered:
                            exit_price = close_arr[-1]
                            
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
                        i = exit_idx
                        
                state, top, days_below_top = 'SEARCH_TOP', 0.0, 0
        i += 1
        
    return final_trades

def main():
    print("==================================================")
    print("🚀 啟動 S3 達瓦斯箱體突破 - 最終定案版")
    print("==================================================")
    df_all = pd.read_pickle('twse_clean_data_adj.pkl')
    if 'Date' in df_all.columns:
        df_all['Date'] = pd.to_datetime(df_all['Date'])
        df_all.set_index('Date', inplace=True)
        
    tickers = df_all['Ticker'].unique()
    market_dict = None
    if '0050' in tickers:
        df_mkt = df_all[df_all['Ticker'] == '0050'].copy().sort_index()
        df_mkt['MA60'] = df_mkt['Close'].rolling(window=60).mean()
        df_mkt.dropna(inplace=True)
        market_dict = {idx.strftime('%Y-%m-%d'): (c, m60) for idx, c, m60 in zip(df_mkt.index, df_mkt['Close'], df_mkt['MA60'])}
        
    df_dict = {}
    for tk in tickers:
        df_tk = df_all[df_all['Ticker'] == tk].copy().sort_index()
        if len(df_tk) >= 100:
            df_dict[tk] = calculate_indicators(df_tk)
            
    start_t = time.time()
    tasks = [(tk, df, market_dict) for tk, df in df_dict.items()]
    all_trades = []
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for trades in pool.imap_unordered(process_ticker_final, tasks, chunksize=20):
            if trades: all_trades.extend(trades)
            
    df_res = pd.DataFrame(all_trades).sort_values(['EntryDate', 'Ticker']).reset_index(drop=True)
    tc = len(df_res)
    rets = df_res['Return'].values
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() < 0 else 99.0
    
    print(f"✅ 運算完成！耗時: {time.time() - start_t:.1f} 秒")
    print("=" * 60)
    print(f"總交易次數 : {tc} 次")
    print(f"勝率 (WR)  : {len(wins)/tc*100:.2f} %")
    print(f"期望值 (EV): {rets.mean():.2f} %")
    print(f"累積總報酬 : {rets.sum():.1f} %")
    print(f"獲利因子   : {pf:.2f}")
    print(f"平均獲利   : {wins.mean():.2f} %")
    print(f"平均虧損   : {losses.mean():.2f} %")
    print("=" * 60)
    
    df_res.to_csv("S3_Final_Trades.csv", index=False, encoding='utf-8-sig')
    print("💾 已匯出最終無偏差交易明細：S3_Final_Trades.csv")

if __name__ == "__main__":
    main()
