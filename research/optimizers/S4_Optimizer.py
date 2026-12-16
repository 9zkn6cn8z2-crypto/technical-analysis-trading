import pandas as pd
import numpy as np
import multiprocessing as mp
import time

# =====================================================================
# 🏆 S4 母子線壓縮突破 (Master Candle Breakout) - 最終確認版
# =====================================================================
# 核心戰略：長波動母K表態 -> 4~8天母子線壓縮(允許單日黃牌) -> 均線多排爆量突破 -> 5%硬停損 / 9%破5MA停利 / 5天時間停損
# =====================================================================

CONFIG = {
    # 🌍 大盤與流動性 (基礎防線，對齊 S1~S3)
    'MARKET_FILTER_MA': 60,      # 大盤 0050 站上 60MA 季線
    'MIN_PRICE': 10.0,           # 股價下限：10 元
    'MIN_TURNOVER': 150_000_000, # 20日均成交值下限：1.5 億
    'MIN_ATR_PCT': 0.018,        # 最低波動率限制：1.8%
    'FEE_TAX_PCT': 0.4,          # 單趟手續費與證交稅合計 (0.4%)
    
    # 📐 母子線壓縮結構 (Phase 1 冠軍)
    'MIN_CONSOL_DAYS': 4,        # 最短壓縮天數：4 天
    'MAX_CONSOL_DAYS': 8,        # 最長壓縮天數：8 天
    'MASTER_MIN_RANGE': 0.07,    # 母 K 最小振幅：7%
    'MASTER_MAX_RANGE': 0.20,    # 母 K 最大振幅：20% (過濾過度失控妖股)
    'BODY_TOL_PCT': 0.005,       # 子 K 實體包容誤差：0.5%
    'WICK_OUT_PCT': 0.06,        # 子 K 極限影線超出母 K 邊界限制：6%
    'ALLOW_YELLOW_CARD': True,   # 允許單日收盤微幅出界 (連續兩日則淘汰)
    
    # 🔥 動能點火與K線純度 (Phase 2 冠軍)
    'BREAKOUT_PCT': 0.015,       # 收盤突破母 K 高點至少 1.5%
    'MIN_VOL_MULT': 1.5,         # 突破當日成交量 >= 1.5 倍 5日均量
    'BODY_PCT_MIN': 0.04,        # 突破紅 K 實體至少 4.0% 厚度
    'UPPER_SHADOW_MAX': 0.25,    # 上影線最多佔整根 K 棒 25%
    'TREND_STRICT_MA': True,     # 強制均線多頭排列 (MA5 > MA10 > MA20)
    
    # 🛡️ 終極防禦與鎖利 (Phase 3 最終定案)
    'HARD_STOP_PCT': 0.05,       # ⚓ 神聖錨點：5% 硬停損 (與母 K 低點取較高者)
    'TP_TRIGGER_PCT': 0.09,      # 帳面獲利達 9% 啟動 5MA 緊逼鎖利
    'EXIT_MA': 5,                # 移動停利防守均線：5MA
    'TIME_STOP_DAYS': 5,         # 買進後 5 天未脫離成本即時間停損
    'TIME_STOP_PCT': 0.02        # 時間停損要求底線 (2%)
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
    ma5_arr, ma10_arr = df['MA5'].values, df['MA10'].values
    ma20_arr, ma60_arr = df['MA20'].values, df['MA60'].values
    vol_ma5_arr, vol_ma20_arr = df['Vol_MA5'].values, df['Vol_MA20'].values
    adj_arr = df['Adj_Factor'].values if 'Adj_Factor' in df.columns else np.ones(len(df))
    
    dates = df.index.values
    years = pd.to_datetime(dates).year.values
    
    min_d = CONFIG['MIN_CONSOL_DAYS']
    max_d = CONFIG['MAX_CONSOL_DAYS']
    min_rng = CONFIG['MASTER_MIN_RANGE']
    max_rng = CONFIG['MASTER_MAX_RANGE']
    body_tol = CONFIG['BODY_TOL_PCT']
    wick_out = CONFIG['WICK_OUT_PCT']
    allow_yc = CONFIG['ALLOW_YELLOW_CARD']
    brk_pct = CONFIG['BREAKOUT_PCT']
    
    final_trades = []
    last_exit_idx = -1
    
    for i in range(60, len(df)):
        if i <= last_exit_idx: continue
        if years[i] < 2020: continue
        t_date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d')
        
        t_o, t_h, t_l, t_c, t_v = open_arr[i], high_arr[i], low_arr[i], close_arr[i], vol_arr[i]
        y_c = close_arr[i - 1]
        
        # 🛡️ 基礎環境與流動性濾網 (以 Close / Adj_Factor 還原當日真實股價計算成交值)
        raw_c = t_c / adj_arr[i] if adj_arr[i] > 0 else t_c
        if (vol_ma20_arr[i] * raw_c) < CONFIG['MIN_TURNOVER']: continue
        if (atr_arr[i] / t_c) < CONFIG['MIN_ATR_PCT'] or t_c < ma60_arr[i]: continue
        
        if CONFIG['TREND_STRICT_MA']:
            if not (ma5_arr[i] > ma10_arr[i] > ma20_arr[i]): continue
            
        # 🌍 大盤濾網
        mkt_ma_param = CONFIG['MARKET_FILTER_MA']
        if mkt_ma_param > 0 and market_dict is not None:
            if t_date_str in market_dict:
                m_c, m_ma60 = market_dict[t_date_str]
                if m_c < m_ma60: continue
            else: continue
            
        # 🚫 排除開盤一字漲停鎖死 (實盤買不到)
        is_locked_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085) and ((t_h - t_o) / t_o < 0.001) and ((t_h - t_l) / t_l < 0.001)
        if is_locked_up: continue
        
        # 🔥 動能點火與 K 線純度判定 (盤中攻上漲停享有豁免優待)
        is_limit_up = ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085)
        vol_m = t_v / vol_ma5_arr[i] if vol_ma5_arr[i] > 0 else 0
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o if t_c > t_o else 0
        upper_shadow_ratio = (t_h - max(t_c, t_o)) / k_len
        
        if not is_limit_up:
            if (t_c <= t_o or 
                vol_m < CONFIG['MIN_VOL_MULT'] or 
                body_pct < CONFIG['BODY_PCT_MIN'] or 
                upper_shadow_ratio > CONFIG['UPPER_SHADOW_MAX']):
                continue
                
        # 📐 尋找符合母子線壓縮結構的母 K
        matched_master = None
        start_k = max(0, i - max_d - 1)
        for m_idx in range(start_k, i - min_d):
            m_h, m_l = high_arr[m_idx], low_arr[m_idx]
            if m_l <= 0: continue
            
            m_range = (m_h - m_l) / m_l
            if m_range < min_rng or m_range > max_rng: continue
            
            breakout_req = m_h * (1.0 + brk_pct)
            if y_c >= breakout_req or t_c < breakout_req: continue
            
            # 影線極限邊界檢查
            if (high_arr[m_idx + 1 : i].max() - m_h) / m_h > wick_out: continue
            if (m_l - low_arr[m_idx + 1 : i].min()) / m_l > wick_out: continue
            
            # 實體包容誤差與黃牌容錯檢查
            tol_h = m_h * (1.0 + body_tol)
            tol_l = m_l * (1.0 - body_tol)
            valid_inside = True
            yellow_card = False
            for j in range(m_idx + 1, i):
                c_bh = max(open_arr[j], close_arr[j])
                c_bl = min(open_arr[j], close_arr[j])
                if (c_bh > tol_h) or (c_bl < tol_l):
                    if not allow_yc:
                        valid_inside = False
                        break
                    if yellow_card:
                        valid_inside = False
                        break
                    yellow_card = True
                else:
                    yellow_card = False
                    
            if valid_inside:
                matched_master = (m_idx, m_h, m_l)
                break
                
        if matched_master is None: continue
        m_idx, m_h, m_l = matched_master
        
        # 🛡️ 進入持倉防禦階段
        buy_price = t_c
        initial_stop = max(buy_price * (1 - CONFIG['HARD_STOP_PCT']), m_l)
        ma_exit_arr = ma5_arr if CONFIG['EXIT_MA'] == 5 else ma10_arr
        
        highest_held = buy_price
        exit_triggered = False
        exit_price = 0.0
        exit_idx = i
        exit_reason = "持有到最後"
        
        for j in range(i + 1, len(df)):
            j_o, j_h, j_l, j_c = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
            j_prev_c = close_arr[j - 1]
            
            # 跌停鎖死無法賣出防呆
            if ((j_h - j_o) / j_o < 0.001) and ((j_h - j_l) / j_l < 0.001) and (j_c <= j_prev_c * 0.91):
                continue
                
            seq = "L_then_H" if j_c > j_o else ("H_then_L" if j_c < j_o else ("L_then_H" if (j_h - j_c) <= (j_c - j_l) else "H_then_L"))
            
            if seq == "L_then_H":
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破停損線"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破停損線"
                highest_held = max(highest_held, j_h)
            else:
                highest_held = max(highest_held, j_h)
                if j_o <= initial_stop: exit_triggered, exit_price, exit_reason = True, j_o, "破停損線"
                elif j_l <= initial_stop: exit_triggered, exit_price, exit_reason = True, initial_stop, "破停損線"
                
            if not exit_triggered:
                max_paper = (highest_held - buy_price) / buy_price
                if max_paper >= CONFIG['TP_TRIGGER_PCT'] and j_c < ma_exit_arr[j]:
                    exit_triggered, exit_price, exit_reason = True, j_c, f"獲利達標破{CONFIG['EXIT_MA']}MA"
                elif (j - i) >= CONFIG['TIME_STOP_DAYS'] and max_paper < CONFIG['TIME_STOP_PCT']:
                    exit_triggered, exit_price, exit_reason = True, j_c, "時間停損"
                    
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
            'ExitReason': exit_reason,
            'ConsolDays': i - m_idx - 1
        })
        
    return final_trades

def main():
    print("==================================================")
    print("🚀 啟動 S4 母子線壓縮突破 - 最終確認版")
    print("==================================================")
    print("📦 1. 讀取純淨還原資料庫: twse_clean_data_adj.pkl ...")
    try:
        df_all = pd.read_pickle('twse_clean_data_adj.pkl')
        if 'Date' in df_all.columns:
            df_all['Date'] = pd.to_datetime(df_all['Date'])
            df_all.set_index('Date', inplace=True)
    except Exception as e:
        print(f"❌ 讀取失敗: {e}")
        return
        
    market_dict = None
    tickers = df_all['Ticker'].unique()
    
    if '0050' in tickers:
        df_mkt = df_all[df_all['Ticker'] == '0050'].copy().sort_index()
        df_mkt['MA60'] = df_mkt['Close'].rolling(window=60).mean()
        df_mkt.dropna(inplace=True)
        market_dict = {idx.strftime('%Y-%m-%d'): (c, m60) for idx, c, m60 in zip(df_mkt.index, df_mkt['Close'], df_mkt['MA60'])}
        print("✅ 2. 大盤氣象局 (0050 站上 60MA 季線) 載入成功！")
        
    print("⚙️ 3. 預算全市場技術指標 ...")
    df_dict = {}
    for ticker in tickers:
        df = df_all[df_all['Ticker'] == ticker].copy().sort_index()
        if len(df) < 100: continue
        df_dict[ticker] = calculate_indicators(df)
        
    print("\n🔥 4. 開始執行 S4 最終版全市場演算 ...")
    start_time = time.time()
    
    pool_tasks = [(tk, df, market_dict) for tk, df in df_dict.items()]
    all_trades = []
    
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for i, trades in enumerate(pool.imap_unordered(process_ticker_final, pool_tasks, chunksize=20)):
            if trades: all_trades.extend(trades)
            if (i + 1) % 100 == 0:
                print(f"  > 掃描進度: {i + 1}/{len(pool_tasks)}", end="\r")
                
    df_res = pd.DataFrame(all_trades)
    print(f"\n✅ 運算完成！耗時: {time.time() - start_time:.1f} 秒")
    
    if len(df_res) == 0:
        print("⚠️ 找不到任何符合條件的交易。")
        return
        
    df_res = df_res.sort_values(['EntryDate', 'Ticker']).reset_index(drop=True)
    
    tc = len(df_res)
    returns_arr = df_res['Return'].values
    wins = returns_arr[returns_arr > 0]
    losses = returns_arr[returns_arr <= 0]
    
    win_rate = len(wins) / tc * 100 if tc > 0 else 0
    ev = returns_arr.mean() if tc > 0 else 0
    tot_ret = returns_arr.sum()
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() < 0 else 99.0
    
    print("\n" + "="*60)
    print("🏆 S4 母子線壓縮突破 (最終確認版) 總結報告")
    print("="*60)
    print(f"總交易次數  : {tc} 次")
    print(f"勝率 (WR)   : {win_rate:.2f} %")
    print(f"期望值 (EV) : {ev:.2f} %")
    print(f"累積總報酬  : {tot_ret:.1f} %")
    print(f"獲利因子(PF): {pf:.2f}")
    print(f"平均獲利    : {avg_win:.2f} %")
    print(f"平均虧損    : {avg_loss:.2f} %")
    print("="*60)
    
    df_res.to_csv("S4_Final_Trades.csv", index=False, encoding='utf-8-sig')
    print("💾 完整黃金交易明細已存為 S4_Final_Trades.csv")

if __name__ == "__main__":
    main()
