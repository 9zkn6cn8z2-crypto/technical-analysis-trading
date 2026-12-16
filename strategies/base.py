import math
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import pandas as pd
import numpy as np

@dataclass
class StrategySignal:
    strategy_id: str             # 'S1', 'S2', 'S3', 'S4'
    strategy_name: str           # 'S1_拉回淨空'
    label: str                   # 'S1拉回'
    entry_price: float           # 建議進場價 (或試算漲停價)
    stop_loss: float             # 初始防禦停損價 (如 5% 硬停損或結構點)
    hard_stop_pct: float         # 硬停損趴數 (通常 0.05)
    tp_trigger_pct: float        # 移動鎖利門檻 (例如 0.10)
    exit_ma: int                 # 移動鎖利守護均線 (5 或 10)
    time_stop_days: int          # 時間停損耐心天數 (20, 8, 5, 或 0 表示無)
    time_stop_pct: float         # 時間停損底線 (例如 0.02)
    reason: str                  # 買進型態說明
    is_virtual_limit_up: bool = False  # 是否為盤前模擬漲停觸發

def calculate_base_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """計算四大策略所需的基礎均線與 ATR 指標"""
    df = df.copy()
    if 'Close' not in df.columns or len(df) < 5:
        return df

    # 均線群
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA60'] = df['Close'].rolling(60).mean()

    # 均量群
    df['Vol_MA5'] = df['Volume'].rolling(5).mean()
    df['Vol_MA20'] = df['Volume'].rolling(20).mean()

    # ATR (14日真實波動區間)
    if 'ATR' not in df.columns:
        prev_close = df['Close'].shift(1)
        tr1 = df['High'] - df['Low']
        tr2 = (df['High'] - prev_close).abs()
        tr3 = (df['Low'] - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df['ATR'] = tr.rolling(14).mean()

    return df

def extract_atr_zigzag_points(
    hist: pd.DataFrame,
    atr_multiplier: float = 1.2,
    left_bars: int = 2,
    right_bars: int = 2
) -> List[Tuple[str, float, int]]:
    """
    精確 ATR ZigZag 轉折點探測器 (對齊 S1/S2 Optimizer 最終版)
    回傳: [('H' or 'L', 價格, bar_index), ...]
    """
    n_bars = len(hist)
    if n_bars < (left_bars + right_bars + 1):
        return []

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
            if float(hist_close[i]) >= float(hist_open[i]):
                raw_pivots.append(('H', high_i, i))
            else:
                raw_pivots.append(('L', low_i, i))
        else:
            if is_pivot_high:
                raw_pivots.append(('H', high_i, i))
            if is_pivot_low:
                raw_pivots.append(('L', low_i, i))

    if not raw_pivots:
        return []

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
    return filtered_points

def calc_twse_limit_up(ref_price: float) -> float:
    """
    依據台灣證券交易所與櫃買中心法定升降單位 (Tick Size) 精準計算明日真實漲停價
    """
    if ref_price <= 0:
        return 0.0

    raw_up = round(ref_price * 1.10, 4)

    def get_tick(p):
        if p < 10: return 0.01
        elif p < 50: return 0.05
        elif p < 100: return 0.10
        elif p < 500: return 0.50
        elif p < 1000: return 1.00
        else: return 5.00

    tick = get_tick(raw_up)
    steps = math.floor(round(raw_up / tick, 6))
    limit_up = round(steps * tick, 2)

    if limit_up > round(ref_price * 1.10, 4):
        limit_up = round(limit_up - tick, 2)
    return limit_up


def sim_today_mas(close_arr: np.ndarray, i: int, est_lu: float) -> Tuple[float, float, float, float]:
    """模擬今日攻上漲停價 est_lu 後的虛擬 5MA / 10MA / 20MA / 60MA"""
    ma5 = (float(close_arr[max(0, i - 3):i + 1].sum()) + est_lu) / min(5, i + 2)
    ma10 = (float(close_arr[max(0, i - 8):i + 1].sum()) + est_lu) / min(10, i + 2)
    ma20 = (float(close_arr[max(0, i - 18):i + 1].sum()) + est_lu) / min(20, i + 2)
    ma60 = (float(close_arr[max(0, i - 58):i + 1].sum()) + est_lu) / min(60, i + 2)
    return ma5, ma10, ma20, ma60


def build_virtual_limit_up_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    接上一根「今日收盤攻上漲停價」的虛擬 K 棒並重算最後一列指標，
    保留完整歷史長度（避免重複 dropna 誤刪前 59 根），供 S1~S4 盤前預篩做回測邏輯終審。
    """
    from config import MIN_TURNOVER
    prev_c = float(df['Close'].iloc[-1])
    est_lu = calc_twse_limit_up(prev_c)
    last_vol = float(df['Volume'].iloc[-1])
    vol_ma5 = float(df['Vol_MA5'].iloc[-1]) if 'Vol_MA5' in df.columns and pd.notna(df['Vol_MA5'].iloc[-1]) else last_vol
    # 確保已通過預篩 0.70x 成交額緩衝的個股，在虛擬爆量情境下能跨過 1.0x MIN_TURNOVER 檢查（+0.1% 避免浮點誤差）
    min_vol_for_turnover = max(0.0, ((MIN_TURNOVER / max(est_lu, 1.0)) * 20.0 - float(df['Volume'].tail(19).sum())) * 1.001)
    sim_vol = max(vol_ma5 * 3.0, last_vol * 2.0, min_vol_for_turnover, 1.0)

    base_cols = [c for c in ('Open', 'High', 'Low', 'Close', 'Volume') if c in df.columns]
    v_row = pd.DataFrame([{
        'Open': prev_c,
        'High': est_lu,
        'Low': prev_c,
        'Close': est_lu,
        'Volume': sim_vol,
    }], index=[df.index[-1] + pd.Timedelta(days=1)])

    required_cols = ('MA5', 'MA10', 'MA20', 'MA60', 'Vol_MA5', 'Vol_MA20', 'ATR')
    if all(col in df.columns for col in required_cols):
        # 僅用最近 70 根計算今日虛擬 K 棒的均線與 ATR，保留 df 完整長度不丟失
        tail_calc = calculate_base_indicators(pd.concat([df.tail(70)[base_cols], v_row])).iloc[-1:]
        out_cols = [c for c in df.columns if c in tail_calc.columns]
        return pd.concat([df[out_cols], tail_calc[out_cols]])

    return calculate_base_indicators(pd.concat([df[base_cols], v_row])).dropna()
