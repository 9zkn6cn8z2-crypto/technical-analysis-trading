import os
import json
import time
import uuid
import pickle
import threading
from typing import List, Optional, Tuple
import requests
import numpy as np
import pandas as pd
import PIL.Image
from scipy.interpolate import make_interp_spline

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from google import genai
from linebot import LineBotApi
from linebot.models import TextSendMessage, ImageSendMessage

from config import (
    LINE_CHANNEL_ACCESS_TOKEN,
    GEMINI_API_KEY,
    STATIC_DIR,
    SUBSCRIBERS_FILE,
    STATIC_DB_FILE,
    MARKET_TICKER,
    MARKET_FILTER_MA,
    S1_CONFIG,
    S2_CONFIG,
    S3_CONFIG,
    S4_CONFIG
)
from strategies.base import calculate_base_indicators, extract_atr_zigzag_points

# 初始化 LINE SDK
line_bot_api = LineBotApi(LINE_CHANNEL_ACCESS_TOKEN) if LINE_CHANNEL_ACCESS_TOKEN else None

# 設定中文字型 (優先使用筆畫飽滿清晰的冬青黑體繁體 W6；Render Linux 環境下載靜態 NotoSansTC.otf Medium 避免 Variable Font 過細)
_font_families = ['Hiragino Sans TC W6', 'PingFang TC', 'Heiti TC', 'STHeiti', 'Arial Unicode MS', 'Noto Sans CJK TC', 'sans-serif']
try:
    from matplotlib import font_manager as _fm
    from config import BASE_DIR as _BASE_DIR
    for _fn in ('NotoSansTC.otf', 'NotoSansTC.ttf'):
        _noto_path = os.path.join(_BASE_DIR, 'fonts', _fn)
        if os.path.exists(_noto_path) and os.path.getsize(_noto_path) > 100_000:
            _fm.fontManager.addfont(_noto_path)
            _noto_name = _fm.FontProperties(fname=_noto_path).get_name()
            _font_families.insert(0, _noto_name)
            break
except Exception:
    pass
plt.rcParams['font.sans-serif'] = _font_families
plt.rcParams['axes.unicode_minus'] = False

# =====================================================================
# 📲 第一部分：LINE 廣播與推播模組
# =====================================================================

def load_subscribers() -> List[str]:
    """讀取親友與群組訂閱者清單"""
    if not os.path.exists(SUBSCRIBERS_FILE):
        return []
    try:
        with open(SUBSCRIBERS_FILE, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except Exception as e:
        print(f"⚠️ 讀取訂閱者失敗: {e}")
        return []

def _truncate_line_text(text: str, limit: int = 4900) -> str:
    """確保推播/回覆文字符合 LINE 5000 字上限且不為純空白。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit - 18] + "\n...(內容過長已截斷)"


def send_line_broadcast(msg_text: str):
    """
    廣播文字訊息給所有訂閱者
    """
    from core.runtime_control import load_runtime_control
    if load_runtime_control().get("mute_line_broadcast"):
        print("🔕 [LINE 推播靜音模式] 已依戰情室開關略過本次 LINE 推播")
        return

    cleaned_msg = _truncate_line_text(msg_text)
    if not line_bot_api or not cleaned_msg:
        print("ℹ️ [LINE 推播略過] 未設定 Token 或訊息為空")
        return

    subscribers = load_subscribers()
    if not subscribers:
        print("ℹ️ [LINE 推播略過] 目前尚無訂閱者 (subscribers.txt 為空)")
        return

    text_msg = TextSendMessage(text=cleaned_msg)
    for uid in subscribers:
        try:
            line_bot_api.push_message(uid, text_msg)
        except Exception as e:
            print(f"⚠️ 推播至 {uid} 失敗: {e}")

def send_line_image_broadcast(image_url: str, preview_url: Optional[str] = None):
    """
    推播圖片給所有訂閱者 (需公開可存取之網址，如 ngrok 或 static url)
    """
    if not line_bot_api or not image_url:
        return

    subscribers = load_subscribers()
    prev = preview_url or image_url
    img_msg = ImageSendMessage(original_content_url=image_url, preview_image_url=prev)

    for uid in subscribers:
        try:
            line_bot_api.push_message(uid, img_msg)
        except Exception as e:
            print(f"⚠️ 圖片推播至 {uid} 失敗: {e}")


def upload_image_to_catbox(image_path: str) -> Optional[str]:
    """將本機圖片上傳取得公開 HTTPS 直連網址（優先 catbox.moe，失敗退回 litterbox 72h）"""
    if not image_path or not os.path.exists(image_path):
        return None
    import requests
    upload_targets = [
        ("https://catbox.moe/user/api.php", {"reqtype": "fileupload"}),
        ("https://litterbox.catbox.moe/resources/internals/api.php", {"reqtype": "fileupload", "time": "72h"}),
    ]
    for api_url, form_data in upload_targets:
        try:
            with open(image_path, "rb") as fp:
                res = requests.post(api_url, data=form_data, files={"fileToUpload": fp}, timeout=15)
            txt = res.text.strip()
            if res.status_code == 200 and txt.startswith("https://"):
                return txt
        except Exception:
            continue
    return None


def send_line_local_image(image_path: str) -> bool:
    """
    將本機圖片自動上傳取得公開 HTTPS 直連網址後，直接內嵌推播至 LINE 聊天室（免跳轉頁面）
    """
    if not line_bot_api or not image_path or not os.path.exists(image_path):
        return False

    image_url = upload_image_to_catbox(image_path)
    if not image_url:
        print("⚠️ [LINE 圖片推播失敗] 無法取得公開 HTTPS 圖片網址")
        return False

    send_line_image_broadcast(image_url)
    print(f"📲 已推播 K 線圖至 LINE 聊天室 ({image_url})")
    return True

# =====================================================================
# 🎨 第二部分：K 線走勢與買點診斷繪圖區 (未來想改線圖樣式可在此微調)
# =====================================================================

def _draw_s2_curve(ax, curve_points: list, curve_shape: str, start_x: int, color: str = '#0ea5e9', linewidth: float = 2.0, alpha: float = 0.9, label: Optional[str] = None, zorder: int = 4):
    """繪製 S2 回檔連結線：碗形使用 scipy spline 平滑曲線，W型/V型使用折線"""
    visible_pts = [(p[0], p[1]) for p in curve_points if p[0] >= start_x - 5]
    if len(visible_pts) < 2:
        return

    # 依 x 座標嚴格遞增去重
    dedup = {}
    for x, y in visible_pts:
        dedup[x] = y
    xs = np.array(sorted(dedup.keys()), dtype=float)
    ys = np.array([dedup[int(x)] for x in xs], dtype=float)

    if len(xs) < 2:
        return

    if curve_shape == 'bowl' and len(xs) >= 3:
        try:
            k = min(3, len(xs) - 1)
            xs_smooth = np.linspace(xs[0], xs[-1], 120)
            spline = make_interp_spline(xs, ys, k=k)
            ys_smooth = spline(xs_smooth)
            ax.plot(xs_smooth, ys_smooth, color=color, linewidth=linewidth, alpha=alpha, label=label, zorder=zorder)
            return
        except Exception:
            pass

    ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha, label=label, zorder=zorder)


_PLOT_LOCK = threading.Lock()


def plot_stock_chart(
    df: pd.DataFrame,
    full_ticker: str,
    stock_name: str,
    stop_loss_price: Optional[float] = None,
    entry_price: Optional[float] = None,
    strategy_label: str = "",
    key_levels: Optional[dict] = None,
    unique: bool = False,
) -> str:
    """
    繪製個股診斷 K 線圖：
    - 保留 5MA/10MA/20MA/60MA
    - 成交量副圖 + 5 日均量線
    - 標出最新一日 K 棒收盤價格
    - 永久移除進場基準線（藍點線）
    - 停損線僅在 Category A（今日是買點）時繪製
    - 方案 B 分層繪圖（S1/S2/S3/S4 專屬圖層）
    """
    with _PLOT_LOCK:
        return _plot_stock_chart_locked(
            df=df, full_ticker=full_ticker, stock_name=stock_name,
            stop_loss_price=stop_loss_price, entry_price=entry_price,
            strategy_label=strategy_label, key_levels=key_levels, unique=unique,
        )


def _plot_stock_chart_locked(
    df: pd.DataFrame,
    full_ticker: str,
    stock_name: str,
    stop_loss_price: Optional[float] = None,
    entry_price: Optional[float] = None,
    strategy_label: str = "",
    key_levels: Optional[dict] = None,
    unique: bool = False,
) -> str:
    df = calculate_base_indicators(df).copy()
    if 'x_idx' not in df.columns:
        df['x_idx'] = range(len(df))
    if 'Vol_MA5' not in df.columns:
        df['Vol_MA5'] = df['Volume'].rolling(window=5, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(15, 9),
        gridspec_kw={'height_ratios': [5, 1.2]},
        sharex=True
    )
    fig.subplots_adjust(hspace=0.06)

    up = df[df['Close'] > df['Open']]
    down = df[df['Close'] < df['Open']]
    flat = df[df['Close'] == df['Open']]
    width = 0.6

    # 1. 主圖 K 線 (紅漲綠跌)
    ax1.vlines(
        df['x_idx'], df['Low'], df['High'],
        color=df.apply(lambda x: '#e02424' if x['Close'] >= x['Open'] else '#047857', axis=1),
        linewidth=1.4
    )
    ax1.bar(up['x_idx'], up['Close'] - up['Open'], width, bottom=up['Open'], color='#e02424')
    ax1.bar(down['x_idx'], down['Open'] - down['Close'], width, bottom=down['Close'], color='#047857')
    if not flat.empty:
        ax1.hlines(flat['Close'], flat['x_idx'] - width / 2, flat['x_idx'] + width / 2, color='black', linewidth=1.4)

    # 2. 均線群 (5MA藍, 10MA橘, 20MA紫, 60MA綠)，圖例附帶今日最新均線數值
    ma5_val = float(df['MA5'].iloc[-1])
    ma10_val = float(df['MA10'].iloc[-1])
    ma20_val = float(df['MA20'].iloc[-1])
    ma60_val = float(df['MA60'].iloc[-1])
    ax1.plot(df['x_idx'], df['MA5'], label=f'5MA: {ma5_val:.2f}', color='#2563eb', linewidth=1.5)
    ax1.plot(df['x_idx'], df['MA10'], label=f'10MA: {ma10_val:.2f}', color='#f59e0b', linewidth=1.5)
    ax1.plot(df['x_idx'], df['MA20'], label=f'20MA: {ma20_val:.2f}', color='#9333ea', linewidth=1.5)
    ax1.plot(df['x_idx'], df['MA60'], label=f'60MA: {ma60_val:.2f}', color='#16a34a', linestyle='--', linewidth=1.5)

    # 3. 方案 B：主次分層共振繪圖
    p_id = key_levels.get('primary_strategy_id', 'S1').upper() if key_levels else ''
    s_id = key_levels.get('secondary_strategy_id', '').upper() if key_levels else ''
    category = key_levels.get('category', 'A') if key_levels else 'C'

    last_idx = len(df) - 1
    start_x = max(0, len(df) - 45)
    if key_levels and (p_id == 'S2' or s_id == 'S2'):
        nh_idx_raw = key_levels.get('nearest_high_above_idx') if key_levels.get('nearest_high_above') else key_levels.get('prior_high_idx')
        if nh_idx_raw is not None:
            start_x = min(start_x, max(0, int(nh_idx_raw) - 10))
        nl = key_levels.get('neckline_low')
        curve_pts = key_levels.get('s2_curve_points', [])
        if nl and curve_pts:
            low_pts = [p[0] for p in curve_pts if abs(p[1] - nl) < 1e-4]
            if low_pts:
                start_x = min(start_x, max(0, int(low_pts[0]) - 8))
        start_x = max(start_x, max(0, len(df) - 120))
    if key_levels and (p_id == 'S3' or s_id == 'S3') and key_levels.get('box_start_idx') is not None:
        start_x = min(start_x, max(0, int(key_levels['box_start_idx']) - 5))
        start_x = max(start_x, max(0, len(df) - 90))
    visible_bars = max(1, last_idx - start_x + 1)
    end_x = last_idx + max(3.2, visible_bars * 0.075)
    last_close = float(df['Close'].iloc[-1])

    _label_bbox = dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.82)

    if key_levels:
        # -------------------------------------------------------------
        # 層級 A：第二配角（次要共振輔助背景，保留清晰可讀標註）
        # -------------------------------------------------------------
        if s_id and s_id != p_id:
            if s_id == 'S1':
                zigzag_pivots = key_levels.get('zigzag_pivots', [])
                visible_pivots = [p for p in zigzag_pivots if p[2] >= start_x - 3]
                if len(visible_pivots) >= 2:
                    zx = [p[2] for p in visible_pivots]
                    zy = [p[1] for p in visible_pivots]
                    ax1.plot(zx, zy, color='#eab308', linewidth=1.5, linestyle='--', alpha=0.85, label='S1 轉折線(次)', zorder=5)
                for p in key_levels.get('last_2_highs', []):
                    if p[2] >= start_x:
                        ax1.scatter(p[2], p[1], color='#dc2626', s=28, alpha=0.85, zorder=5)
                        ax1.text(p[2], p[1] * 1.005, f"H: {p[1]:.2f}", color='#b91c1c', ha='center', va='bottom', fontsize=8.5, fontweight='bold', bbox=_label_bbox, zorder=6)
                for p in key_levels.get('last_2_lows', []):
                    if p[2] >= start_x:
                        ax1.scatter(p[2], p[1], color='#059669', s=28, alpha=0.85, zorder=5)
                        ax1.text(p[2], p[1] * 0.995, f"L: {p[1]:.2f}", color='#047857', ha='center', va='top', fontsize=8.5, fontweight='bold', bbox=_label_bbox, zorder=6)
                if key_levels.get('prior_low') and key_levels['prior_low'] > 0:
                    pl = key_levels['prior_low']
                    pl_matches = [p[2] for p in key_levels.get('last_2_lows', []) if abs(p[1] - pl) < 1e-4]
                    pl_x = max(start_x, pl_matches[-1]) if pl_matches else start_x
                    ax1.hlines(pl, xmin=pl_x, xmax=last_idx + 1.0, color='#10b981', linestyle=':', linewidth=1.5, alpha=0.85, label=f'前低支撐: ${pl:.2f}(次)', zorder=3)
                    if pl_x <= last_idx - 6:
                        ax1.text(last_idx + 0.4, pl, f"前低支撐: {pl:.2f}", color='#047857', ha='right', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)
                    else:
                        ax1.text(pl_x - 0.8, pl, f"前低支撐: {pl:.2f}", color='#047857', ha='right', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            elif s_id == 'S2' and (key_levels.get('nearest_high_above') or key_levels.get('prior_high')):
                ph = key_levels.get('nearest_high_above') or key_levels.get('prior_high')
                ph_idx_raw = key_levels.get('nearest_high_above_idx') if key_levels.get('nearest_high_above') else key_levels.get('prior_high_idx')
                ph_x = max(start_x, int(ph_idx_raw)) if ph_idx_raw is not None else start_x
                ax1.hlines(ph, xmin=ph_x, xmax=last_idx + 1.0, color='#ef4444', linestyle=':', linewidth=1.3, alpha=0.8, label=f'前高: ${ph:.2f}(次)', zorder=2)
                if ph_x <= last_idx - 5:
                    ax1.text(ph_x + 0.6, ph, f"前高: {ph:.2f}", color='#b91c1c', ha='left', va='bottom', fontsize=8.5, fontweight='bold', bbox=_label_bbox, zorder=6)
                else:
                    ax1.text(ph_x, ph * 1.003, f"前高: {ph:.2f}", color='#b91c1c', ha='right', va='bottom', fontsize=8.5, fontweight='bold', bbox=_label_bbox, zorder=6)

            elif s_id == 'S3' and key_levels.get('box_top') and key_levels.get('box_bottom'):
                bt, bb = key_levels['box_top'], key_levels['box_bottom']
                b_start = max(start_x, key_levels.get('box_start_idx', len(df) - 25))
                ax1.hlines(bt, xmin=b_start, xmax=last_idx, color='#7c3aed', linestyle='--', linewidth=1.3, alpha=0.75, label=f'S3 箱體(次): ${bb:.2f}~${bt:.2f}', zorder=2)
                ax1.hlines(bb, xmin=b_start, xmax=last_idx, color='#7c3aed', linestyle='--', linewidth=1.3, alpha=0.75, zorder=2)
                ax1.fill_between(range(b_start, last_idx + 1), bb, bt, color='#7c3aed', alpha=0.14, zorder=1)

            elif s_id == 'S4' and key_levels.get('mother_high') and key_levels.get('mother_low'):
                mh, ml = key_levels['mother_high'], key_levels['mother_low']
                m_idx = max(start_x, key_levels.get('mother_idx', last_idx - 6))
                ax1.hlines(mh, xmin=m_idx, xmax=last_idx, color='#ea580c', linestyle='--', linewidth=1.3, alpha=0.75, label=f'S4 母K(次): ${ml:.2f}~${mh:.2f}', zorder=2)
                ax1.hlines(ml, xmin=m_idx, xmax=last_idx, color='#ea580c', linestyle='--', linewidth=1.3, alpha=0.75, zorder=2)
                ax1.fill_between(range(m_idx, last_idx + 1), ml, mh, color='#ea580c', alpha=0.12, zorder=1)

        # -------------------------------------------------------------
        # 層級 B：第一主角（主要型態高亮清晰呈現）
        # -------------------------------------------------------------
        if p_id == 'S1':
            # S1：黃色 ZigZag 轉折線 (畫到最新 K 棒) + 波段高低點標價 + 前低支撐線
            zigzag_pivots = key_levels.get('zigzag_pivots', [])
            visible_pivots = [p for p in zigzag_pivots if p[2] >= start_x - 3]
            if len(visible_pivots) >= 2:
                zx = [p[2] for p in visible_pivots]
                zy = [p[1] for p in visible_pivots]
                ax1.plot(zx, zy, color='#facc15', linewidth=2.0, linestyle='-', label='S1 轉折線', zorder=4)

            for p in key_levels.get('last_2_highs', []):
                if p[2] >= start_x:
                    ax1.scatter(p[2], p[1], color='#ef4444', s=38, zorder=5)
                    ax1.text(p[2], p[1] * 1.006, f"H: {p[1]:.2f}", color='#dc2626', ha='center', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            for p in key_levels.get('last_2_lows', []):
                if p[2] >= start_x:
                    ax1.scatter(p[2], p[1], color='#10b981', s=38, zorder=5)
                    ax1.text(p[2], p[1] * 0.994, f"L: {p[1]:.2f}", color='#059669', ha='center', va='top', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            if key_levels.get('prior_low') and key_levels['prior_low'] > 0:
                pl = key_levels['prior_low']
                pl_matches = [p[2] for p in key_levels.get('last_2_lows', []) if abs(p[1] - pl) < 1e-4]
                pl_x = max(start_x, pl_matches[-1]) if pl_matches else start_x
                ax1.hlines(pl, xmin=pl_x, xmax=last_idx + 1.0, color='#10b981', linestyle='--', linewidth=1.4, label=f'前低支撐: ${pl:.2f}', zorder=3)
                if pl_x <= last_idx - 6:
                    ax1.text(pl_x + 0.6, pl, f"前低支撐: {pl:.2f}", color='#059669', ha='left', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)
                else:
                    ax1.text(pl_x, pl, f"前低支撐: {pl:.2f}", color='#059669', ha='right', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

        elif p_id == 'S2':
            # S2：回檔連結線 (碗形樣條曲線 / W型V型折線，畫到最新 K 棒) + 上方最近 60日前高 + 重要價格 + 今日買點畫突破頸線
            curve_pts = key_levels.get('s2_curve_points', [])
            curve_shape = key_levels.get('s2_curve_shape', 'V')
            if curve_pts:
                shape_label = {'bowl': 'S2 碗形回檔', 'W': 'S2 W型回檔', 'V': 'S2 V型回檔'}.get(curve_shape, 'S2 回檔線')
                _draw_s2_curve(ax1, curve_pts, curve_shape, start_x, color='#0ea5e9', linewidth=2.0, label=shape_label, zorder=4)

            if key_levels.get('neckline_low') and key_levels['neckline_low'] > 0 and len(curve_pts) >= 3:
                nl = key_levels['neckline_low']
                # 標示回檔低點價格（僅對齊實際曲線上存在之最低轉折點，避免懸空誤標）
                low_pts = [p for p in curve_pts if abs(p[1] - nl) < 1e-4]
                if not low_pts:
                    min_pt = min(curve_pts[1:-1], key=lambda p: p[1])
                    nl_x, nl_val = min_pt[0], min_pt[1]
                else:
                    nl_x, nl_val = low_pts[0][0], nl
                if nl_x >= start_x:
                    ax1.scatter(nl_x, nl_val, color='#0ea5e9', s=38, zorder=5)
                    ax1.text(nl_x, nl_val * 0.993, f"回檔低: {nl_val:.2f}", color='#0369a1', ha='center', va='top', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            # 近 N 日前高水平線 (從該轉折高點起往右延伸，不橫跨左側無關 K 棒)
            nh = key_levels.get('nearest_high_above') or key_levels.get('prior_high')
            if nh and nh > 0:
                nh_idx_raw = key_levels.get('nearest_high_above_idx') if key_levels.get('nearest_high_above') else key_levels.get('prior_high_idx')
                nh_x = max(start_x, int(nh_idx_raw)) if nh_idx_raw is not None else start_x
                ax1.hlines(nh, xmin=nh_x, xmax=last_idx + 1.0, color='#dc2626', linestyle='--', linewidth=1.6, label=f'前高: ${nh:.2f}', zorder=4)
                if nh_x <= last_idx - 5:
                    ax1.text(nh_x + 0.8, nh, f"前高: {nh:.2f}", color='#b91c1c', ha='left', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)
                else:
                    ax1.text(nh_x - 0.6, nh, f"前高: {nh:.2f}", color='#b91c1c', ha='right', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            # 若今日是買點 (Category A)，畫出突破頸線
            if category == 'A' and key_levels.get('neckline') and key_levels['neckline'] > 0:
                nk = key_levels['neckline']
                ax1.hlines(nk, xmin=start_x, xmax=last_idx + 1.0, color='#f97316', linestyle='-', linewidth=1.6, label=f'突破頸線: ${nk:.2f}', zorder=4)
                ax1.text(start_x + 0.5, nk, f" 突破頸線: {nk:.2f}", color='#c2410c', va='top', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

        elif p_id == 'S3':
            # S3：達瓦斯箱體大色塊陰影 + 轉折線 (畫到最新 K 棒) + 高低點標價
            if key_levels.get('box_top') and key_levels.get('box_bottom'):
                bt, bb = key_levels['box_top'], key_levels['box_bottom']
                b_start = max(start_x, key_levels.get('box_start_idx', len(df) - 25))
                ax1.hlines(bt, xmin=b_start, xmax=last_idx, color='#6d28d9', linestyle='-', linewidth=1.8, label=f'箱頂: ${bt:.2f}', zorder=3)
                ax1.hlines(bb, xmin=b_start, xmax=last_idx, color='#6d28d9', linestyle='-', linewidth=1.8, label=f'箱底: ${bb:.2f}', zorder=3)
                ax1.fill_between(range(b_start, last_idx + 1), bb, bt, color='#7c3aed', alpha=0.22, zorder=2)
                ax1.text(b_start + 0.5, bt, f" 箱頂: {bt:.2f}", color='#6d28d9', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)
                ax1.text(b_start + 0.5, bb, f" 箱底: {bb:.2f}", color='#6d28d9', va='top', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

            zigzag_pivots = key_levels.get('zigzag_pivots', [])
            visible_pivots = [p for p in zigzag_pivots if p[2] >= start_x - 3]
            if len(visible_pivots) >= 2:
                zx = [p[2] for p in visible_pivots]
                zy = [p[1] for p in visible_pivots]
                ax1.plot(zx, zy, color='#facc15', linewidth=1.8, linestyle='-', label='S3 轉折線', zorder=4)
                skip_prices = [x for x in (key_levels.get('box_top'), key_levels.get('box_bottom'), key_levels.get('nearest_high_above')) if x]
                if s_id != 'S1':
                    for p in visible_pivots[-4:]:
                        if p[2] >= start_x and p[0] in ('H', 'L'):
                            if any(abs(p[1] - sp) / sp < 0.002 for sp in skip_prices):
                                continue
                            va = 'bottom' if p[0] == 'H' else 'top'
                            mult = 1.005 if p[0] == 'H' else 0.995
                            col = '#ef4444' if p[0] == 'H' else '#10b981'
                            ax1.text(p[2], p[1] * mult, f"{p[1]:.2f}", color=col, ha='center', va=va, fontsize=8.5, fontweight='bold', bbox=_label_bbox, zorder=6)

        elif p_id == 'S4':
            # S4：母K 高低點平行向右延伸色塊 + 高低點標價格
            if key_levels.get('mother_high') and key_levels.get('mother_low'):
                mh, ml = key_levels['mother_high'], key_levels['mother_low']
                m_idx = max(start_x, key_levels.get('mother_idx', last_idx - 6))
                ax1.hlines(mh, xmin=m_idx, xmax=last_idx, color='#ea580c', linestyle='--', linewidth=1.6, label=f'母K高: ${mh:.2f}', zorder=3)
                ax1.hlines(ml, xmin=m_idx, xmax=last_idx, color='#ea580c', linestyle='--', linewidth=1.6, label=f'母K低: ${ml:.2f}', zorder=3)
                ax1.fill_between(range(m_idx, last_idx + 1), ml, mh, color='#ea580c', alpha=0.18, zorder=2)
                ax1.text(m_idx - 0.5, mh, f"母K高: {mh:.2f} ", color='#c2410c', ha='right', va='bottom', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)
                ax1.text(m_idx - 0.5, ml, f"母K低: {ml:.2f} ", color='#c2410c', ha='right', va='top', fontsize=9, fontweight='bold', bbox=_label_bbox, zorder=6)

    # 4. 停損線（只有 Category A 今日是買點才畫）＆ 最新一日 K 棒收盤價格標註
    if category == 'A' and stop_loss_price and stop_loss_price > 0:
        ax1.hlines(
            stop_loss_price, xmin=start_x, xmax=last_idx + 1.0,
            color='#dc2626', linestyle='-.', linewidth=1.6,
            label=f'停損: ${stop_loss_price:.2f}', zorder=4
        )
        ax1.text(last_idx + 1.1, stop_loss_price, f"停損 {stop_loss_price:.2f}", color='#dc2626', va='center', fontsize=9, fontweight='bold')

    # 最新一日 K 棒收盤價格標註（白色圓角小標籤）
    ax1.text(
        last_idx + 0.6, last_close, f"收 {last_close:.2f}",
        color='#111827', va='center', ha='left', fontsize=9, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#fef08a', edgecolor='#ca8a04', alpha=0.92),
        zorder=6
    )

    ax1.legend(loc='upper left', ncol=6, fontsize=9, framealpha=0.85)
    ax1.grid(True, alpha=0.25)

    # 5. 副圖 成交量 + 5 日均量線
    ax2.bar(up['x_idx'], up['Volume'], width, color='#e02424', alpha=0.75)
    ax2.bar(down['x_idx'], down['Volume'], width, color='#047857', alpha=0.75)
    ax2.plot(df['x_idx'], df['Vol_MA5'], color='#f97316', linewidth=1.4, label='5日均量')
    ax2.legend(loc='upper left', fontsize=8, framealpha=0.75)
    ax2.grid(True, alpha=0.25)

    # 6. 縮放視角 (最近 45 根 K 棒，右側留白確保最新 K 棒與價格標籤清晰)
    ax1.set_xlim(start_x - 0.8, end_x)
    sub_df = df.iloc[start_x:]
    y_min = sub_df['Low'].min() * 0.96
    y_max = sub_df['High'].max() * 1.04
    if p_id == 'S2' and key_levels:
        nh = key_levels.get('nearest_high_above') or key_levels.get('prior_high')
        if nh:
            y_max = max(y_max, nh * 1.02)
    if category == 'A' and stop_loss_price and stop_loss_price > 0:
        y_min = min(y_min, stop_loss_price * 0.98)
    ax1.set_ylim(y_min, y_max)

    # X 軸日期標籤 (保證最新一根 K 棒日期顯示在軸上)
    step = max(1, len(sub_df) // 9)
    tick_indices = list(range(start_x, last_idx, step))
    if last_idx not in tick_indices:
        if tick_indices and (last_idx - tick_indices[-1]) < (step // 2):
            tick_indices[-1] = last_idx
        else:
            tick_indices.append(last_idx)

    ax2.set_xticks(tick_indices)
    ax2.set_xticklabels([df.index[i].strftime('%m-%d') for i in tick_indices], rotation=45, fontsize=9)

    pattern_names = {
        'S1': 'S1 回後買上漲',
        'S2': 'S2 絕對創高突破',
        'S3': 'S3 達瓦斯主升箱體',
        'S4': 'S4 母子線極致壓縮'
    }
    p_name = pattern_names.get(p_id, p_id) if p_id else '純均線走勢'
    title_text = f"{stock_name} ({full_ticker}) - 【{p_name}】"
    if s_id and s_id != p_id:
        s_name = pattern_names.get(s_id, s_id)[:2]
        title_text += f" + {s_name}共振"
    title_text += " 技術診斷圖"
    ax1.set_title(title_text, fontsize=14, fontweight='bold', pad=10)

    if unique:
        # 清理 1 小時前的暫存診斷圖，避免 static 目錄無限累積
        try:
            cutoff = time.time() - 3600
            for fn in os.listdir(STATIC_DIR):
                if "_chart_" in fn and fn.endswith(".png"):
                    fp = os.path.join(STATIC_DIR, fn)
                    if os.path.getmtime(fp) < cutoff:
                        os.remove(fp)
        except Exception:
            pass
        image_path = os.path.join(STATIC_DIR, f"{full_ticker}_chart_{uuid.uuid4().hex[:8]}.png")
    else:
        image_path = os.path.join(STATIC_DIR, f"{full_ticker}_chart.png")
    plt.savefig(image_path, bbox_inches='tight', dpi=100)
    plt.close(fig)

    return image_path

# =====================================================================
# 🧠 第三部分：Google Gemini AI 點評引擎 (未來想改 AI Prompt 可在此微調)
# =====================================================================

_MARKET_REGIME_CACHE: dict = {}


def _get_market_regime_context(target_date: Optional[str] = None) -> dict:
    """取得 0050 大盤氣象 (BULL / REBOUND / BEAR) 供 AI 評分與風控提示使用。"""
    mtime = 0.0
    if os.path.exists(STATIC_DB_FILE):
        try:
            mtime = os.path.getmtime(STATIC_DB_FILE)
        except Exception:
            mtime = 0.0

    ttl_bucket = int(time.time() // 600) if target_date is None else 0
    cache_key = (mtime, target_date or 'latest', ttl_bucket)
    if cache_key in _MARKET_REGIME_CACHE:
        return _MARKET_REGIME_CACHE[cache_key]

    try:
        df_m = None
        if os.path.exists(STATIC_DB_FILE):
            with open(STATIC_DB_FILE, 'rb') as f:
                local_db = pickle.load(f)
            df_m = local_db.get(MARKET_TICKER)

        # Render 雲端環境無大型 tw_stock_db.pkl，或盤中需要即時大盤狀態時，改由 yfinance 抓 0050.TW
        if (df_m is None or df_m.empty) or (target_date is None and not os.path.exists(STATIC_DB_FILE)):
            import yfinance as yf
            df_m = yf.Ticker(MARKET_TICKER).history(period='6mo', auto_adjust=False)

        if df_m is None or df_m.empty:
            return {'regime': 'UNKNOWN', 'close': 0.0, 'ma20': 0.0, 'ma60': 0.0, 'desc': '無 0050 歷史資料'}
        if target_date:
            df_m = df_m[df_m.index <= target_date]
        if len(df_m) < MARKET_FILTER_MA:
            return {'regime': 'UNKNOWN', 'close': 0.0, 'ma20': 0.0, 'ma60': 0.0, 'desc': '0050 資料不足'}

        c_m = float(df_m['Close'].iloc[-1])
        ma20_m = float(df_m['Close'].rolling(20).mean().iloc[-1])
        ma60_m = float(df_m['Close'].rolling(MARKET_FILTER_MA).mean().iloc[-1])
        if c_m >= ma60_m:
            regime = 'BULL'
            desc = f"🟢 多頭軌道 (0050 ${c_m:.2f} >= 60MA ${ma60_m:.2f}，S1~S4 全開)"
        elif c_m >= ma20_m:
            regime = 'REBOUND'
            desc = f"🟡 反彈軌道 (20MA ${ma20_m:.2f} <= 0050 ${c_m:.2f} < 60MA ${ma60_m:.2f}，僅開放 S2/S3，S1/S4 負 EV 排除)"
        else:
            regime = 'BEAR'
            desc = f"🔴 空頭警戒 (0050 ${c_m:.2f} < 20MA ${ma20_m:.2f} 且 < 60MA ${ma60_m:.2f}，系統風控全面停火靜音)"
        ctx = {'regime': regime, 'close': c_m, 'ma20': ma20_m, 'ma60': ma60_m, 'desc': desc}
        _MARKET_REGIME_CACHE.clear()
        _MARKET_REGIME_CACHE[cache_key] = ctx
        return ctx
    except Exception:
        return {'regime': 'UNKNOWN', 'close': 0.0, 'ma20': 0.0, 'ma60': 0.0, 'desc': '大盤資料讀取異常'}


def _compute_quant_base_score(analysis_data: dict, market_ctx: Optional[dict] = None) -> int:
    """
    四維度累加 + 大盤氣象濾網計算個股客觀量化基準分 (1~100)：
    1. 趨勢與均線位階 (0~30)
    2. S1~S4 策略型態階段 (0~35)
    3. 技術動能共振 (0~20)
    4. 基本面體質 (0~15)
    5. 大盤 0050 氣象懲罰與上限 (BEAR 扣分且上限 60；REBOUND 僅 S2/S3 允許高分)
    """
    df = analysis_data.get('df')
    if df is None or len(df) == 0:
        return 50

    today = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else today

    def _f(row, col, default=0.0):
        val = row.get(col, default)
        return default if pd.isna(val) else float(val)

    c = _f(today, 'Close', float(analysis_data.get('today_close', 0.0)))
    ma5 = _f(today, 'MA5', c)
    ma10 = _f(today, 'MA10', c)
    ma20 = _f(today, 'MA20', c)
    ma60 = _f(today, 'MA60', c)

    # 1. 趨勢與均線位階 (0~30)
    trend_score = 0
    if c > ma60:
        trend_score += 12
    if ma20 > ma60:
        trend_score += 5
    if c > ma20:
        trend_score += 5
    if ma5 > ma10 > ma20:
        trend_score += 5
    if c > ma5:
        trend_score += 3

    # 2. S1~S4 策略型態 (0~35)
    cat = analysis_data.get('category', 'C')
    primary = analysis_data.get('primary_pattern') or {}
    maturity = float(primary.get('maturity_score', 0.0))
    if cat == 'A':
        pattern_score = 30 + min(5, max(0, int((maturity - 100.0) * 0.25)))
    elif cat == 'B':
        pattern_score = 18 + min(7, max(0, int((maturity - 50.0) * 0.14)))
    else:
        pattern_score = min(8, max(0, int(maturity * 0.16)))

    # 3. 技術動能共振 (0~20)
    k = _f(today, 'K', 50.0)
    d = _f(today, 'D', 50.0)
    kd_score = 0
    if k > d:
        kd_score = 5 if k < 80 else 3
    elif k > 50:
        kd_score = 1
    if 50 < k < 80:
        kd_score += 1

    rsi = _f(today, 'RSI', 50.0)
    if 60 <= rsi < 80:
        rsi_score = 6
    elif 50 <= rsi < 60 or rsi >= 80:
        rsi_score = 4
    elif 40 <= rsi < 50:
        rsi_score = 2
    else:
        rsi_score = 0

    dif = _f(today, 'DIF', 0.0)
    hist = _f(today, 'MACD_Hist', 0.0)
    prev_hist = _f(prev, 'MACD_Hist', 0.0)
    if dif > 0 and hist > 0:
        macd_score = 5 if hist >= prev_hist else 4
    elif dif <= 0 and hist > 0:
        macd_score = 3
    elif dif > 0:
        macd_score = 2
    else:
        macd_score = 1 if hist > prev_hist else 0

    vol = _f(today, 'Volume', 0.0)
    vol_ma5 = _f(today, 'Vol_MA5', 0.0)
    vol_ratio = (vol / vol_ma5) if vol_ma5 > 0 else 1.0
    prev_c = _f(prev, 'Close', c)
    extra_score = 0
    if vol_ratio >= 1.2 and c >= prev_c:
        extra_score += 2
    elif vol_ratio >= 0.8:
        extra_score += 1
    bb_pctb = _f(today, 'BB_PctB', 0.5)
    if 0.5 <= bb_pctb <= 0.95:
        extra_score += 1

    mom_score = kd_score + rsi_score + macd_score + extra_score

    # 4. 基本面體質 (0~15)
    fund = analysis_data.get('fundamentals') or {}
    eps = fund.get('eps')
    pe = fund.get('pe_ratio')
    yoy = fund.get('revenue_yoy')
    if eps is None and pe is None and yoy is None:
        fund_score = 7
    else:
        eps_pts = 2 if eps is None else (5 if eps > 5 else (4 if eps > 2 else (3 if eps > 0 else 0)))
        pe_pts = 2 if pe is None else (5 if 0 < pe <= 20 else (4 if 20 < pe <= 35 else (2 if 35 < pe <= 60 else 1)))
        yoy_pts = 2 if yoy is None else (5 if yoy >= 0.20 else (4 if yoy >= 0.05 else (3 if yoy >= 0.0 else (1 if yoy >= -0.10 else 0))))
        fund_score = eps_pts + pe_pts + yoy_pts

    total = trend_score + pattern_score + mom_score + fund_score

    # 5. 大盤 0050 氣象動態調整 (避免空頭警戒下仍給出 90+ 誤導追價)
    if market_ctx:
        regime = market_ctx.get('regime', 'UNKNOWN')
        strat_ids = {s.get('strategy_id') for s in analysis_data.get('all_strategies', []) if s.get('is_match') or s.get('is_close')}
        if not strat_ids and primary.get('strategy_id'):
            strat_ids = {primary.get('strategy_id')}
        if regime == 'BEAR':
            total = min(60, total - 25)
        elif regime == 'REBOUND':
            if strat_ids & {'S2', 'S3'}:
                total = min(85, total - 8)
            else:
                total = min(65, total - 20)

    return int(max(1, min(100, total)))


def _build_ai_data_context(analysis_data: dict, c_p: float, market_ctx: Optional[dict] = None) -> str:
    """彙整所有策略與個股技術/基本面數據（ATR、頸線、ZigZag、箱體、母K、指標、基本面）供 AI 診斷使用"""
    primary = analysis_data.get('primary_pattern') or {}
    secondary = analysis_data.get('secondary_pattern')
    atr_val = analysis_data.get('atr', 0.0)
    stop_line = analysis_data.get('recommended_stop', c_p * 0.95)
    stop_pct = ((c_p - stop_line) / c_p * 100.0) if c_p > 0 else 5.0

    strat_lines = []
    for s in analysis_data.get('all_strategies', []):
        strat_lines.append(f"• {s['strategy_name']} (成熟度 {s.get('maturity_score', 0):.1f}): {s['status_text']}")
    strat_block = "\n".join(strat_lines)

    # 萃取關鍵價位結構
    struct_parts = [f"ATR(14): ${atr_val:.2f}"]
    for s in analysis_data.get('all_strategies', []):
        sid = s.get('strategy_id')
        if sid == 'S1':
            if s.get('prior_low'):
                struct_parts.append(f"S1 前低支撐: ${s['prior_low']:.2f}")
            h_pts = [f"${p[1]:.2f}" for p in s.get('last_2_highs', [])]
            l_pts = [f"${p[1]:.2f}" for p in s.get('last_2_lows', [])]
            if h_pts or l_pts:
                struct_parts.append(f"ZigZag 近期轉折 高點[{', '.join(h_pts)}] / 低點[{', '.join(l_pts)}]")
        elif sid == 'S2':
            if s.get('prior_high'):
                near_hi = s.get('nearest_high_above')
                near_str = f" / 上方最近轉折壓力(近高): ${near_hi:.2f}" if near_hi and near_hi < s['prior_high'] * 0.995 else ""
                struct_parts.append(f"S2 近{S2_CONFIG['LOOKBACK_DAYS']}日淨空前高: ${s['prior_high']:.2f} (距離 {s.get('dist_to_high_pct', 0):+.1f}%){near_str}")
            if s.get('neckline'):
                struct_parts.append(f"S2 頸線: ${s['neckline']:.2f} / 回檔低點: ${s.get('neckline_low', 0):.2f} (型態: {s.get('s2_curve_shape', 'N/A')})")
        elif sid == 'S3':
            if s.get('box_top') and s.get('box_bottom'):
                struct_parts.append(f"S3 箱體: 箱頂 ${s['box_top']:.2f} / 箱底 ${s['box_bottom']:.2f} (振幅 {s.get('box_height_pct', 0):.1f}%, 箱內位階 {s.get('position_in_box_pct', 0):.0f}%)")
        elif sid == 'S4' and s.get('has_mother'):
            brk_target = s['mother_high'] * (1.0 + S4_CONFIG['BREAKOUT_PCT'])
            struct_parts.append(
                f"S4 母K區間: ${s['mother_low']:.2f}~${s['mother_high']:.2f} "
                f"(目前已壓縮 {s.get('compression_days', 0)} 天, 位階 {s.get('pos_in_mother_pct', 0):.0f}%, "
                f"有效壓縮窗 {S4_CONFIG['MIN_CONSOL_DAYS']}~{S4_CONFIG['MAX_CONSOL_DAYS']} 天, "
                f"正式買點目標價須收盤 >= ${brk_target:.2f} 即高於母K高點 {S4_CONFIG['BREAKOUT_PCT']*100:.1f}%)"
            )

    p_id = primary.get('strategy_id', '')
    rule_hints = {
        'S1': f"S1 正式買點標準：多排(5>10>20且>60MA)、前日<=5MA、創低後 {S1_CONFIG['MAX_PULLBACK_DAYS']} 天內以實體>={S1_CONFIG['BODY_PCT_MIN']*100:.1f}%紅K過昨高並帶量(>={S1_CONFIG['MIN_VOL_MULT']}x 5日均量)站上5MA。",
        'S2': f"S2 正式買點標準：多排且距年高10%內、突破頸線 >= {S2_CONFIG['CORE_THRESHOLD']*100:.1f}%、爆量 >= {S2_CONFIG['MIN_VOL_MULT']}x 5日均量、實體 >= {S2_CONFIG['BODY_PCT_MIN']*100:.1f}%（漲停豁免）。",
        'S3': f"S3 正式買點標準：箱體沉澱 >= {S3_CONFIG['BOX_AGE_MIN']} 天、C>60MA且20MA>60MA、收盤突破箱頂 >= {S3_CONFIG['MIN_BREAK_PCT']*100:.1f}%、爆量 >= {S3_CONFIG['VOL_MIN']}x（漲停豁免）。",
        'S4': f"S4 正式買點標準：母K壓縮需維持在 {S4_CONFIG['MIN_CONSOL_DAYS']}~{S4_CONFIG['MAX_CONSOL_DAYS']} 天內（超過 {S4_CONFIG['MAX_CONSOL_DAYS']} 天過期），需均線多排(5>10>20且>60MA)，並以實體 >= {S4_CONFIG['BODY_PCT_MIN']*100:.1f}%、量能 >= {S4_CONFIG['MIN_VOL_MULT']}x、上影線 <= {S4_CONFIG['UPPER_SHADOW_MAX']*100:.0f}% 突破母K高點 +{S4_CONFIG['BREAKOUT_PCT']*100:.1f}%（漲停豁免）。"
    }
    if p_id in rule_hints:
        struct_parts.append(rule_hints[p_id])

    struct_block = "\n".join(f"• {p}" for p in struct_parts)

    ind = analysis_data.get('indicators', {})
    ind_block = (
        f"• KD: {ind.get('kd', 'N/A')}\n"
        f"• RSI: {ind.get('rsi', 'N/A')}\n"
        f"• MACD: {ind.get('macd', 'N/A')}\n"
        f"• {ind.get('pct_b', 'N/A')}"
    )

    fund = analysis_data.get('fundamentals', {})
    fund_parts = []
    if fund.get('eps') is not None: fund_parts.append(f"EPS: ${fund['eps']:.2f}")
    if fund.get('pe_ratio') is not None: fund_parts.append(f"本益比: {fund['pe_ratio']:.1f}倍")
    if fund.get('revenue_yoy') is not None: fund_parts.append(f"營收年增率: {fund['revenue_yoy']*100:+.1f}%")
    fund_str = " | ".join(fund_parts) if fund_parts else "暫無近期財報即時數據"

    sec_text = f" | 次要共振: {secondary['strategy_name']}" if secondary else ""
    cat = analysis_data.get('category', 'C')
    price_line = f"參考買進/收盤價: ${c_p:.2f} | 對齊回測停損價: ${stop_line:.2f} (停損幅度 {stop_pct:.1f}%)" if cat == 'A' else f"今日收盤價: ${c_p:.2f}"

    market_line = ""
    if market_ctx and market_ctx.get('regime') != 'UNKNOWN':
        market_line = f"【大盤系統氣象 (0050)】：{market_ctx['desc']}\n"

    return (
        f"{market_line}"
        f"主要型態: {primary.get('strategy_name', '無')} (成熟度 {primary.get('maturity_score', 0):.1f}){sec_text}\n"
        f"{price_line}\n\n"
        f"【四大量化策略評估】：\n{strat_block}\n\n"
        f"【關鍵技術結構數據】：\n{struct_block}\n\n"
        f"【進階技術指標 (回測未考量之交叉驗證)】：\n{ind_block}\n\n"
        f"【基本面參考】：\n• {fund_str}"
    )


def generate_ai_insight(
    ticker: str,
    stock_name: str,
    df: pd.DataFrame,
    strategy_summary: str,
    image_path: Optional[str] = None,
    analysis_data: Optional[dict] = None
) -> str:
    """
    呼叫 Google Gemini API 產出冷酷頂級交易員的專業分析短評
    依三種情況 (Category A: 今日買點 / B: 準備買點 / C: 空頭或不符合) 輸出對應格式
    """
    today = df.iloc[-1]
    c_p = float(today['Close'])
    vol_ratio = (float(today['Volume']) / float(today['Vol_MA5'])) if today.get('Vol_MA5', 0) > 0 else 1.0

    if analysis_data:
        category = analysis_data.get('category', 'C')
        primary = analysis_data.get('primary_pattern') or {}
        p_name = primary.get('strategy_name', '無')
        stop_line = analysis_data.get('recommended_stop', round(c_p * 0.95, 2))
        stop_pct = ((c_p - stop_line) / c_p * 100.0) if c_p > 0 else 5.0
        df_last_dt = str(df.index[-1])[:10] if len(df) > 0 else None
        market_ctx = _get_market_regime_context(target_date=df_last_dt)
        data_context = _build_ai_data_context(analysis_data, c_p, market_ctx=market_ctx)

        short_tk = ticker.split('.')[0]
        base_score = _compute_quant_base_score(analysis_data, market_ctx=market_ctx)
        score_min, score_max = max(1, base_score - 5), min(100, base_score + 5)
        regime_rule = ""
        if market_ctx.get('regime') == 'BEAR':
            regime_rule = (
                "\n【大盤風控紀律（極重要）】：目前大盤 0050 同時跌破 20MA 與 60MA，處於空頭警戒全面停火狀態。"
                "請務必在【技術面交叉驗證】與【總評語】明確提醒：雖然個股自身型態強勢，但受限於大盤破線系統性風險，依風控紀律應空手觀望、不建議追買。"
            )
        elif market_ctx.get('regime') == 'REBOUND':
            regime_rule = (
                "\n【大盤風控紀律】：目前大盤 0050 位於反彈軌道 (20MA <= 0050 < 60MA)，僅 S2/S3 具正期望值，S1/S4 僅供觀察不建議進場，請在總評語中明確點出此大盤位階限制。"
            )
        score_rule = (
            f"【評分錨點規定】：本股客觀量化基準分為 {base_score} 分（已納入大盤 0050 氣象位階權重）。"
            f"報告中的【綜合評分】必須以 {base_score} 分為基準，僅可依圖表型態品質與風險細節在 {score_min}～{score_max} 分之間微調（±5 分內），"
            f"且嚴禁在報告內提及「基準分」或任何打分公式。{regime_rule}"
        )
        if category == 'C':
            chart_guide = (
                "【圖文對照要求】：請直接結合附帶的 K 線診斷圖撰寫分析，在內文中明確引用圖上畫出的視覺元素——"
                "包含均線顏色（5MA藍線、10MA橘線、20MA紫線、60MA綠虛線）與下方成交量副圖（5日均量橘線）。"
                "（注意：本圖為純均線K線圖，未繪製 S1~S4 策略色塊或轉折標註線，切勿在文中提及不存在的圖形色塊或線條。）"
            )
        else:
            chart_guide = (
                "【圖文對照要求】：請直接結合附帶的 K 線診斷圖撰寫分析，在內文中明確引用圖上畫出的視覺元素——"
                "例如均線顏色（5MA藍線、10MA橘線、20MA紫線、60MA綠虛線）、下方成交量副圖與5日均量橘線，"
                "以及主型態專屬標註（S1黃色轉折線/高低點/前低支撐綠虛線、S2藍色回檔曲線/前高紅虛線、S3紫色達瓦斯箱體陰影、S4右側橘色母K框）。"
            )
        common_header = (
            f"你是一位專業客觀的量化研究員。請直接從下方數據標題開始輸出，**嚴禁撰寫任何開場白或人物口頭禪**。\n"
            f"目標股票：{stock_name} ({short_tk})\n"
            f"當前收盤價：${c_p:.2f} ({analysis_data.get('pct_chg', 0.0):+.2f}%)\n\n"
            f"{data_context}\n\n"
            f"{chart_guide}\n"
            f"{score_rule}\n\n"
        )

        if category == 'A':
            prompt = common_header + f"""
本股今日已觸發【情況 A：今日是買點】（主策略：{p_name}）。
請嚴格依照以下格式直接輸出（第一行必須是 📌 開頭標題，評分只需給出最終 1-100 分數，不需解釋打分公式）：

📌 {stock_name} ({short_tk})｜收盤 ${c_p:.2f}｜{p_name}（今日買點）

【買進須知】
• 策略：{p_name}
• 買進價格：${c_p:.2f}
• 停損價：${stop_line:.2f}
• 停損幅度：{stop_pct:.1f}%

【技術面交叉驗證】
（對照圖上的均線顏色、型態標註與下方成交量副圖，並大幅著重深入剖析 KD、RSI、MACD 柱狀體、布林通道的多空訊號，明確表達「認同買點」或「提醒反駁買點風險」）

【基本面參考】
（針對 EPS、本益比、營收年增率簡評是否提供支撐或存有估值風險）

【綜合評分】：XX / 100
【總評語】：（一句話精煉總結操作態度與關鍵防守點）
"""
        elif category == 'B':
            prompt = common_header + f"""
本股目前屬於【情況 B：準備是買點】（主策略：{p_name}）。
請嚴格遵守以下規則與輸出格式：
1. **第一行必須直接從 `📌` 標題開始，絕對不要有任何前導開場白。**
2. **不要提及或計算任何停損價**（因尚未觸發買點）。
3. **切勿自行推算「實體紅K漲幅對應的預估收盤價數字」**（因隔日開盤價尚未確定），只需說明條件本身；另外「上影線比例」是指佔**整根 K 棒長度 (High-Low)** 的比例。
4. 評分只需給出最終 1-100 分數，不需解釋打分公式。

📌 {stock_name} ({short_tk})｜收盤 ${c_p:.2f}｜{p_name}（觀察中）

【距買點條件】
（對照圖上該策略的標註色塊/線條，清楚列出距離正式買點還須滿足的價格、時間窗口、量能、K線實體與均線結構條件）

【技術面評估】
（結合圖上均線顏色斜率與下方成交量/5日均量橘線，並**大幅著重深入展開**分析 KD、RSI、MACD 柱狀體方向與零軸位置、布林通道，客觀評估近期轉強突破的機率與動能風險）

【基本面參考】
（針對 EPS、本益比、營收年增率簡評）

【綜合評分】：XX / 100
【總評語】：（一句話精煉總結目前該觀望還是積極等待突破）
"""
        else:
            prompt = common_header + f"""
本股目前屬於【情況 C：空頭或不符合任一型態】。
請嚴格遵守以下規則與輸出格式：
1. **第一行必須直接從 `📌` 標題開始，絕對不要有任何前導開場白。**
2. **不要提及或計算任何停損價**（因不符合買點）。
3. 評分只需給出最終 1-100 分數，不需解釋打分公式。

📌 {stock_name} ({short_tk})｜收盤 ${c_p:.2f}｜不符合買進型態

【目前型態狀態】
（簡短說明目前為何不符合 S1~S4 任一型態，以及主要趨勢或均線壓力所在）

【技術面分析】
（請**大幅著重並深入展開**分析 KD、RSI、MACD、布林通道與均線結構，完整解析目前多空動能與下檔風險）

【基本面參考】
（針對 EPS、本益比、營收年增率簡評）

【綜合評分】：XX / 100
【總評語】：（一句話精煉總結操作建議與後續重新觀察的關鍵訊號）
"""
    else:
        # 盤後結算簡單 Prompt
        prompt = f"""
你是一位冷酷、一針見血、重視風控與期望值的頂級量化對沖基金交易員。
目標股票：{stock_name} ({ticker})
觸發訊號：{strategy_summary}
當前收盤價：${c_p:.2f} | 今日預估成交量倍數：{vol_ratio:.1f} 倍均量

請仔細觀察附帶的技術 K 線診斷圖（包含均線多排走勢與成交量放大）：
請依序完成以下分析，文字必須流暢專業，切勿使用籠統廢話：
1. 【型態審視】：評估目前的均線排列與突破/拉回洗盤結構是否扎實。
2. 【量能與籌碼】：分析點火動能是否足以支撐後續續航力，還是有隔日沖倒貨風險。
3. 【綜合評分】：XX / 100（根據結構與風險給出 1-100 主觀評分，不需解釋公式）。
"""

    if not GEMINI_API_KEY:
        mctx = _get_market_regime_context(target_date=str(df.index[-1])[:10] if len(df) > 0 else None)
        return _generate_local_fallback_insight(stock_name, ticker, c_p, analysis_data, market_ctx=mctx)

    contents = [prompt]
    if image_path and os.path.exists(image_path):
        with PIL.Image.open(image_path) as img:
            contents.append(img.copy())

    candidate_models = [
        'gemini-flash-latest',
        'gemini-3-flash-preview',
        'gemini-3.8-flash',
        'gemini-3.1-flash-lite'
    ]
    last_err = None
    client = genai.Client(api_key=GEMINI_API_KEY, http_options={'timeout': 15000})
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

    deadline = time.monotonic() + 22.0
    for model_name in candidate_models:
        remaining = deadline - time.monotonic()
        if remaining <= 2.0:
            last_err = TimeoutError("Gemini AI 總耗時超過 22 秒上限（避免 LINE reply_token 過期）")
            break
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(client.models.generate_content, model=model_name, contents=contents)
                response = fut.result(timeout=min(15.0, remaining))
            if response and response.text and response.text.strip():
                return response.text.strip()
        except FuturesTimeoutError:
            last_err = TimeoutError(f"{model_name} 回應逾時")
            continue
        except Exception as e:
            last_err = e
            continue

    mctx = _get_market_regime_context(target_date=str(df.index[-1])[:10] if len(df) > 0 else None)
    return _generate_local_fallback_insight(stock_name, ticker, c_p, analysis_data, error=str(last_err), market_ctx=mctx)


def _generate_local_fallback_insight(
    stock_name: str,
    ticker: str,
    c_p: float,
    analysis_data: Optional[dict],
    error: Optional[str] = None,
    market_ctx: Optional[dict] = None,
) -> str:
    """離線或 API 異常時之結構化本地分析輸出（完全對齊 A/B/C 三種報告格式）"""
    if not analysis_data:
        return f"⚠️ 目前無法連線至 Gemini AI: {error or '未設定金鑰'}"

    cat = analysis_data.get('category', 'C')
    primary = analysis_data.get('primary_pattern') or {}
    p_name = primary.get('strategy_name', '無')
    p_id = primary.get('strategy_id', '')
    stop_line = analysis_data.get('recommended_stop', round(c_p * 0.95, 2))
    stop_pct = ((c_p - stop_line) / c_p * 100.0) if c_p > 0 else 5.0

    ind = analysis_data.get('indicators', {})
    fund = analysis_data.get('fundamentals', {})
    fund_parts = []
    if fund.get('eps') is not None: fund_parts.append(f"EPS ${fund['eps']:.2f}")
    if fund.get('pe_ratio') is not None: fund_parts.append(f"本益比 {fund['pe_ratio']:.1f}倍")
    if fund.get('revenue_yoy') is not None: fund_parts.append(f"營收YoY {fund['revenue_yoy']*100:+.1f}%")
    fund_str = " | ".join(fund_parts) if fund_parts else "暫無近期財報即時數據"

    # 使用四維度客觀量化基準分（與線上 Gemini 評分錨點完全一致，含大盤氣象扣分）
    if market_ctx is None:
        df_fb = analysis_data.get('df')
        t_dt = str(df_fb.index[-1])[:10] if df_fb is not None and len(df_fb) > 0 else None
        market_ctx = _get_market_regime_context(target_date=t_dt)
    score = _compute_quant_base_score(analysis_data, market_ctx=market_ctx)

    lines = []
    if cat == 'A':
        lines.extend([
            f"📌 {stock_name} ({ticker[:4]})｜收盤 ${c_p:.2f}｜{p_name}（今日買點）",
            "",
            "【買進須知】",
            f"• 策略：{p_name}",
            f"• 買進價格：${c_p:.2f}",
            f"• 停損價：${stop_line:.2f}",
            f"• 停損幅度：{stop_pct:.1f}%",
            "",
            "【技術面交叉驗證】",
            f"• 策略狀態：{primary.get('status_text', '')}",
            f"• KD：{ind.get('kd', 'N/A')}",
            f"• RSI：{ind.get('rsi', 'N/A')}",
            f"• MACD：{ind.get('macd', 'N/A')}",
            f"• 布林通道：{ind.get('pct_b', 'N/A')}",
            "",
            "【基本面參考】",
            f"• {fund_str}",
            "",
            f"【綜合評分】：{score} / 100"
        ])
    elif cat == 'B':
        hint_map = {
            'S1': f"需等待回檔量縮守穩前低 ${primary.get('prior_low', 0):.2f} 後，放量重新站上 5MA (${primary.get('ma5', 0):.2f}) 轉強發動。",
            'S2': f"需等待帶量一舉突破近 60 日前高/頸線 ${primary.get('prior_high', 0):.2f}，確認上方完全淨空。",
            'S3': f"需等待箱體沉澱完畢並放量突破箱頂 ${primary.get('box_top', 0):.2f}，啟動主升段。",
            'S4': (
                f"目前已壓縮 {primary.get('compression_days', 0)} 天（有效窗 {S4_CONFIG['MIN_CONSOL_DAYS']}~{S4_CONFIG['MAX_CONSOL_DAYS']} 天），"
                f"需均線多排(5>10>20且>60MA)，並帶量(>={S4_CONFIG['MIN_VOL_MULT']}x)長紅突破母K高點+{S4_CONFIG['BREAKOUT_PCT']*100:.1f}% "
                f"(${primary.get('mother_high', 0)*(1+S4_CONFIG['BREAKOUT_PCT']):.2f})。"
            )
        }
        cond_text = hint_map.get(p_id, primary.get('status_text', '等待放量突破關鍵壓力位'))
        lines.extend([
            f"📌 {stock_name} ({ticker[:4]})｜收盤 ${c_p:.2f}｜{p_name}（觀察中）",
            "",
            "【距買點條件】",
            f"• {cond_text}",
            "",
            "【技術面評估】",
            f"• KD：{ind.get('kd', 'N/A')}",
            f"• RSI：{ind.get('rsi', 'N/A')}",
            f"• MACD：{ind.get('macd', 'N/A')}",
            f"• 布林通道：{ind.get('pct_b', 'N/A')}",
            "",
            "【基本面參考】",
            f"• {fund_str}",
            "",
            f"【綜合評分】：{score} / 100"
        ])
    else:
        lines.extend([
            f"📌 {stock_name} ({ticker[:4]})｜收盤 ${c_p:.2f}｜不符合買進型態",
            "",
            "【目前型態狀態】",
            f"• {primary.get('status_text', '目前均線結構或波段型態尚未達到 S1~S4 進場標準，建議持續觀望。')}",
            "",
            "【技術面分析】",
            f"• KD：{ind.get('kd', 'N/A')}",
            f"• RSI：{ind.get('rsi', 'N/A')}",
            f"• MACD：{ind.get('macd', 'N/A')}",
            f"• 布林通道：{ind.get('pct_b', 'N/A')}",
            "",
            "【基本面參考】",
            f"• {fund_str}",
            "",
            f"【綜合評分】：{score} / 100"
        ])

    if error:
        err_short = str(error).split('\n')[0][:120]
        lines.append(f"\n*(註: Gemini AI 連線異常 [{err_short}]，以上為本地量化診斷輸出)*")

    return "\n".join(lines)
