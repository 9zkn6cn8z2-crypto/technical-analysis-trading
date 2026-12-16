#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
獨立測試腳本：測試 S2 / S3 / S4 在「完全排除當日收盤漲停（13:25 尾盤可買進）」下，
適度放寬非漲停突破紅 K 門檻的勝率與期望值表現。
（完全不修改現有策略或 Optimizer 檔案）
"""

import time
import multiprocessing as mp
import numpy as np
import pandas as pd


def extract_zz_highs_causal(high_sub, low_sub, close_sub, open_sub, atr_sub, offset, atr_multiplier=1.2):
    n_bars = len(high_sub)
    raw_pivots = []
    for k in range(2, n_bars - 2):
        h_k, l_k = high_sub[k], low_sub[k]
        w_h = high_sub[k - 2 : k + 3]
        w_l = low_sub[k - 2 : k + 3]
        is_ph = (h_k == w_h.max())
        is_pl = (l_k == w_l.min())
        if is_ph and is_pl:
            raw_pivots.append(('H', h_k, offset + k) if close_sub[k] >= open_sub[k] else ('L', l_k, offset + k))
        else:
            if is_ph: raw_pivots.append(('H', h_k, offset + k))
            if is_pl: raw_pivots.append(('L', l_k, offset + k))
    if not raw_pivots:
        return []
    filtered = [raw_pivots[0]]
    for p in raw_pivots[1:]:
        lt, lp, _ = filtered[-1]
        ct, cp, ci = p
        ms = atr_sub[ci - offset] * atr_multiplier
        if ct == lt:
            if (ct == 'H' and cp >= lp) or (ct == 'L' and cp <= lp):
                filtered[-1] = p
        else:
            if abs(cp - lp) >= ms:
                filtered.append(p)
    return [p[2] for p in filtered if p[0] == 'H']


def run_exit_sim(i, buy_price, initial_stop, open_arr, high_arr, low_arr, close_arr, ma5_arr, tp_trig, time_stop_days, time_stop_pct, extra_stop=None):
    highest_held = buy_price
    exit_triggered = False
    exit_price = close_arr[-1]
    exit_idx = len(close_arr) - 1

    for j in range(i + 1, len(close_arr)):
        j_o, j_h, j_l, j_c = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
        j_prev_c = close_arr[j - 1]
        if ((j_h - j_o) / j_o < 0.001) and ((j_h - j_l) / j_l < 0.001) and (j_c <= j_prev_c * 0.91):
            continue
        seq = "L_then_H" if j_c > j_o else ("H_then_L" if j_c < j_o else ("L_then_H" if (j_h - j_c) <= (j_c - j_l) else "H_then_L"))
        if seq == "L_then_H":
            if j_o <= initial_stop: exit_triggered, exit_price = True, j_o
            elif j_l <= initial_stop: exit_triggered, exit_price = True, initial_stop
            highest_held = max(highest_held, j_h)
        else:
            highest_held = max(highest_held, j_h)
            if j_o <= initial_stop: exit_triggered, exit_price = True, j_o
            elif j_l <= initial_stop: exit_triggered, exit_price = True, initial_stop

        if not exit_triggered:
            max_paper = (highest_held - buy_price) / buy_price
            if max_paper >= tp_trig and j_c < ma5_arr[j]:
                exit_triggered, exit_price = True, j_c
            elif time_stop_days < 900 and (j - i) >= time_stop_days and max_paper < time_stop_pct:
                exit_triggered, exit_price = True, j_c
            elif extra_stop is not None and j_c < extra_stop:
                exit_triggered, exit_price = True, j_c

        if exit_triggered:
            exit_idx = j
            break

    ret_pct = ((exit_price - buy_price) / buy_price * 100.0) - 0.4
    return exit_idx, ret_pct


def worker_s2(args):
    tk, df, market_dict, variants = args
    o_arr, h_arr, l_arr, c_arr = df['Open'].values, df['High'].values, df['Low'].values, df['Close'].values
    v_arr, a_arr = df['Volume'].values, df['ATR'].values
    m5, m10, m20, m60 = df['MA5'].values, df['MA10'].values, df['MA20'].values, df['MA60'].values
    vm5, vm20 = df['Vol_MA5'].values, df['Vol_MA20'].values
    h250 = df['High_250'].values
    adj = df['Adj_Factor'].values
    d_strs = df['DateStr'].values
    yrs = df['Year'].values

    results = {name: [] for name, *_ in variants}
    last_exits = {name: -1 for name, *_ in variants}

    for i in range(250, len(df)):
        if yrs[i] < 2020: continue
        m_info = market_dict.get(d_strs[i])
        if not m_info or m_info[0] < m_info[1]: continue

        t_o, t_h, t_l, t_c, t_v = o_arr[i], h_arr[i], l_arr[i], c_arr[i], v_arr[i]
        y_c = c_arr[i - 1]
        # 排除所有漲停收盤（純測非漲停）
        if ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085): continue
        if t_c <= t_o: continue

        raw_c = t_c / adj[i] if adj[i] > 0 else t_c
        if (t_v * raw_c) < 150_000_000 or (vm20[i] * raw_c) < 150_000_000: continue
        if (h250[i] - t_c) / h250[i] > 0.10: continue
        if t_c < m60[i] or (t_c - m60[i]) / m60[i] > 0.45: continue
        if (a_arr[i] / t_c) < 0.018: continue
        if not (m5[i] > m10[i] > m20[i] > m60[i]): continue

        vol_m = t_v / vm5[i] if vm5[i] > 0 else 0
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o
        up_sh = (t_h - max(t_c, t_o)) / k_len

        # 預先過濾最寬鬆門檻，過了才算 ZigZag
        min_vol_req = min(v[2] for v in variants)
        min_body_req = min(v[3] for v in variants)
        max_sh_req = max(v[4] for v in variants)
        if vol_m < min_vol_req or body_pct < min_body_req or up_sh > max_sh_req:
            continue

        offset = max(0, i - 180)
        zz_highs = extract_zz_highs_causal(h_arr[offset:i+1], l_arr[offset:i+1], c_arr[offset:i+1], o_arr[offset:i+1], a_arr[offset:i+1], offset)
        valid_highs = [h for h in zz_highs if h <= i - 2 and (i - h) <= 120]
        if not valid_highs: continue

        for name, core_th, vol_req, body_req, sh_req in variants:
            if i <= last_exits[name]: continue
            if vol_m < vol_req or body_pct < body_req or up_sh > sh_req: continue

            final_nk, final_idx = None, None
            for h_idx in reversed(valid_highs):
                if (h_arr[h_idx] * (1 + core_th)) >= y_c:
                    final_nk, final_idx = h_arr[h_idx], h_idx
                    break
            if not final_nk: continue

            zone_highs = [final_idx]
            for h_idx in reversed([h for h in valid_highs if h < final_idx]):
                hp = h_arr[h_idx]
                if (final_nk * 0.97) <= hp <= (final_nk * 1.03):
                    if final_idx > h_idx + 1 and c_arr[h_idx+1:final_idx].max() > hp: break
                    zone_highs.append(h_idx)
            if len(zone_highs) > 1:
                final_idx = min(zone_highs)
                final_nk = max(h_arr[h] for h in zone_highs)

            if (i - final_idx - 1) < 5: continue
            if c_arr[final_idx+1:i].max() >= (final_nk * (1 + core_th)): continue
            if t_c <= final_nk: continue
            if (t_c - final_nk) / final_nk < core_th: continue

            min_room = 99.0
            for h in valid_highs:
                pp = h_arr[h]
                if pp > final_nk:
                    if i > h + 1 and c_arr[h+1:i].max() > pp: continue
                    if pp > t_c: min_room = min(min_room, (pp - t_c) / t_c)
            if min_room < 0.04: continue

            nk_stop = final_nk - a_arr[i]
            init_stop = max(t_c * 0.95, nk_stop)
            ex_idx, ret = run_exit_sim(i, t_c, init_stop, o_arr, h_arr, l_arr, c_arr, m5, 0.10, 8, 0.04, extra_stop=nk_stop)
            last_exits[name] = ex_idx
            results[name].append(ret)

    return results


def worker_s3(args):
    tk, df, market_dict, variants = args
    o_arr, h_arr, l_arr, c_arr = df['Open'].values, df['High'].values, df['Low'].values, df['Close'].values
    v_arr, a_arr = df['Volume'].values, df['ATR'].values
    m5, m20, m60 = df['MA5'].values, df['MA20'].values, df['MA60'].values
    vm5, vm20 = df['Vol_MA5'].values, df['Vol_MA20'].values
    adj = df['Adj_Factor'].values
    d_strs = df['DateStr'].values
    yrs = df['Year'].values

    results = {}
    for name, min_brk, vol_min in variants:
        state, top, bottom, dbt, dab, top_idx = 'SEARCH_TOP', 0.0, float('inf'), 0, 0, 0
        rets = []
        i = 1
        while i < len(df):
            h, l, c, o = h_arr[i], l_arr[i], c_arr[i], o_arr[i]
            y_c = c_arr[i - 1]
            if state == 'SEARCH_TOP':
                if h > top: top, top_idx, dbt = h, i, 0
                else:
                    dbt += 1
                    if dbt >= 3: state, bottom, dab = 'SEARCH_BOTTOM', l, 0
            elif state == 'SEARCH_BOTTOM':
                if h > top: state, top, top_idx, dbt = 'SEARCH_TOP', h, i, 0
                elif l < bottom: bottom, dab = l, 0
                else:
                    dab += 1
                    if dab >= 3:
                        if 0.08 <= (top - bottom) / bottom <= 0.25: state = 'HOLDING'
                        else: state, top, top_idx, dbt = 'SEARCH_TOP', h, i, 0
            elif state == 'HOLDING':
                if c < bottom:
                    state, top, dbt, i = 'SEARCH_TOP', 0.0, 0, i + 1
                    continue
                if yrs[i] >= 2020 and c > top and y_c <= top:
                    is_lu = ((h - c) / c < 0.001) and (c >= y_c * 1.085)
                    if not is_lu and (i - top_idx) >= 6 and c <= top * 1.11:
                        m_info = market_dict.get(d_strs[i])
                        raw_c = c / adj[i] if adj[i] > 0 else c
                        vol_m = v_arr[i] / vm5[i] if vm5[i] > 0 else 0
                        if (m_info and m_info[0] >= m_info[1] and
                            (vm20[i] * raw_c) >= 150_000_000 and (a_arr[i] / c) >= 0.018 and
                            c > m60[i] and m20[i] > m60[i] and c > o and
                            c >= top * (1 + min_brk) and vol_m >= vol_min):
                            init_stop = max(c * 0.95, top * 0.96)
                            ex_idx, ret = run_exit_sim(i, c, init_stop, o_arr, h_arr, l_arr, c_arr, m5, 0.10, 999, 0.02)
                            rets.append(ret)
                            i = ex_idx
                    state, top, dbt = 'SEARCH_TOP', 0.0, 0
            i += 1
        results[name] = rets
    return results


def worker_s4(args):
    tk, df, market_dict, variants = args
    o_arr, h_arr, l_arr, c_arr = df['Open'].values, df['High'].values, df['Low'].values, df['Close'].values
    v_arr, a_arr = df['Volume'].values, df['ATR'].values
    m5, m10, m20, m60 = df['MA5'].values, df['MA10'].values, df['MA20'].values, df['MA60'].values
    vm5, vm20 = df['Vol_MA5'].values, df['Vol_MA20'].values
    adj = df['Adj_Factor'].values
    d_strs = df['DateStr'].values
    yrs = df['Year'].values

    results = {name: [] for name, *_ in variants}
    last_exits = {name: -1 for name, *_ in variants}

    for i in range(60, len(df)):
        if yrs[i] < 2020: continue
        t_o, t_h, t_l, t_c, t_v = o_arr[i], h_arr[i], l_arr[i], c_arr[i], v_arr[i]
        y_c = c_arr[i - 1]
        if ((t_h - t_c) / t_c < 0.001) and (t_c >= y_c * 1.085): continue
        if t_c <= t_o: continue

        m_info = market_dict.get(d_strs[i])
        if not m_info or m_info[0] < m_info[1]: continue
        raw_c = t_c / adj[i] if adj[i] > 0 else t_c
        if (vm20[i] * raw_c) < 150_000_000 or (a_arr[i] / t_c) < 0.018 or t_c < m60[i]: continue
        if not (m5[i] > m10[i] > m20[i]): continue

        vol_m = t_v / vm5[i] if vm5[i] > 0 else 0
        k_len = (t_h - t_l) + 0.0001
        body_pct = (t_c - t_o) / t_o
        up_sh = (t_h - max(t_c, t_o)) / k_len

        for name, brk_pct, vol_req, body_req, sh_req in variants:
            if i <= last_exits[name]: continue
            if vol_m < vol_req or body_pct < body_req or up_sh > sh_req: continue

            matched = None
            for m_idx in range(max(0, i - 9), i - 4):
                mh, ml = h_arr[m_idx], l_arr[m_idx]
                if ml <= 0: continue
                mrng = (mh - ml) / ml
                if mrng < 0.07 or mrng > 0.20: continue
                breq = mh * (1.0 + brk_pct)
                if y_c >= breq or t_c < breq: continue
                if (h_arr[m_idx+1:i].max() - mh) / mh > 0.06: continue
                if (ml - l_arr[m_idx+1:i].min()) / ml > 0.06: continue

                tol_h, tol_l = mh * 1.005, ml * 0.995
                ok, yc = True, False
                for k in range(m_idx + 1, i):
                    bh, bl = max(o_arr[k], c_arr[k]), min(o_arr[k], c_arr[k])
                    if bh > tol_h or bl < tol_l:
                        if yc: ok = False; break
                        yc = True
                    else:
                        yc = False
                if ok:
                    matched = (m_idx, mh, ml)
                    break

            if matched:
                init_stop = max(t_c * 0.95, matched[2])
                ex_idx, ret = run_exit_sim(i, t_c, init_stop, o_arr, h_arr, l_arr, c_arr, m5, 0.09, 5, 0.02)
                last_exits[name] = ex_idx
                results[name].append(ret)

    return results


def summarize(title, agg_dict):
    print(f"\n{'='*72}\n🧪 {title} (純非漲停・無未來函數・0重疊・含下市股)\n{'='*72}")
    for name, rets in agg_dict.items():
        arr = np.array(rets)
        if len(arr) == 0:
            print(f"  {name:34s} | 0 筆")
            continue
        wr = (arr > 0).mean() * 100
        ev = arr.mean()
        w = arr[arr > 0]
        l = arr[arr <= 0]
        pf = abs(w.sum() / l.sum()) if len(l) > 0 and l.sum() < 0 else 99.0
        print(f"  {name:34s} | {len(arr):4d} 筆 | WR {wr:5.2f}% | EV {ev:+5.2f}% | PF {pf:4.2f}")


def main():
    t0 = time.time()
    df_all = pd.read_pickle("backup/twse_clean_data_adj.pkl")
    df_all["Date"] = pd.to_datetime(df_all["Date"])
    df_all = df_all.set_index("Date").sort_index()
    df_all["DateStr"] = df_all.index.strftime("%Y-%m-%d")
    df_all["Year"] = df_all.index.year

    market_dict = {}
    df_dict = {}
    for tk, df in df_all.groupby("Ticker", sort=False):
        if tk == "0050":
            dm = df.copy()
            dm["MA60"] = dm["Close"].rolling(60).mean()
            dm.dropna(inplace=True)
            market_dict = dict(zip(dm["DateStr"], zip(dm["Close"], dm["MA60"])))
        if len(df) < 200: continue
        d = df.copy()
        d["MA5"] = d["Close"].rolling(5).mean()
        d["MA10"] = d["Close"].rolling(10).mean()
        d["MA20"] = d["Close"].rolling(20).mean()
        d["MA60"] = d["Close"].rolling(60).mean()
        d["Vol_MA5"] = d["Volume"].rolling(5).mean()
        d["Vol_MA20"] = d["Volume"].rolling(20).mean()
        d["High_250"] = d["High"].rolling(250).max()
        tr = pd.concat([d["High"]-d["Low"], (d["High"]-d["Close"].shift(1)).abs(), (d["Low"]-d["Close"].shift(1)).abs()], axis=1).max(axis=1)
        d["ATR"] = tr.rolling(14).mean()
        d.dropna(inplace=True)
        if len(d) >= 250:
            df_dict[tk] = d

    s2_vars = [
        ("S2 原門檻(5.5%/2.5x/2.5%實體)", 0.055, 2.5, 0.025, 0.40),
        ("S2 放寬A(3.5%/2.0x/2.0%實體)", 0.035, 2.0, 0.020, 0.40),
        ("S2 放寬B(2.0%/1.8x/1.5%實體)", 0.020, 1.8, 0.015, 0.40),
    ]
    s3_vars = [
        ("S3 原門檻(3.5%/2.0x)", 0.035, 2.0),
        ("S3 放寬A(2.0%/1.8x)", 0.020, 1.8),
        ("S3 放寬B(1.0%/1.5x)", 0.010, 1.5),
    ]
    s4_vars = [
        ("S4 原門檻(1.5%/1.5x/4.0%實體/25%影)", 0.015, 1.5, 0.040, 0.25),
        ("S4 放寬A(1.5%/1.5x/2.5%實體/35%影)", 0.015, 1.5, 0.025, 0.35),
        ("S4 放寬B(1.0%/1.3x/1.5%實體/35%影)", 0.010, 1.3, 0.015, 0.35),
    ]

    with mp.Pool(mp.cpu_count()) as pool:
        s2_agg = {v[0]: [] for v in s2_vars}
        for res in pool.imap_unordered(worker_s2, [(tk, df, market_dict, s2_vars) for tk, df in df_dict.items()], chunksize=25):
            for k, v in res.items(): s2_agg[k].extend(v)

        s3_agg = {v[0]: [] for v in s3_vars}
        for res in pool.imap_unordered(worker_s3, [(tk, df, market_dict, s3_vars) for tk, df in df_dict.items()], chunksize=25):
            for k, v in res.items(): s3_agg[k].extend(v)

        s4_agg = {v[0]: [] for v in s4_vars}
        for res in pool.imap_unordered(worker_s4, [(tk, df, market_dict, s4_vars) for tk, df in df_dict.items()], chunksize=25):
            for k, v in res.items(): s4_agg[k].extend(v)

    summarize("S2 創高突破 (純非漲停組)", s2_agg)
    summarize("S3 達瓦斯箱 (純非漲停組)", s3_agg)
    summarize("S4 母子壓縮 (純非漲停組)", s4_agg)
    print(f"\n⏱️ 實驗總耗時: {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
