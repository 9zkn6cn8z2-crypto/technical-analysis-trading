import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

# =====================================================================
# 🌐 專案路徑設定 (Path Configurations)
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

STATIC_DB_FILE = os.path.join(DATA_DIR, "live_static_db.pkl")
WATCHLIST_FILE = os.path.join(DATA_DIR, "today_watchlist.json")
TODAY_CLOSE_SIGNALS_FILE = os.path.join(DATA_DIR, "today_close_signals.json")
HISTORY_FILE = os.path.join(DATA_DIR, "picks_history.json")
MY_TRADES_FILE = os.path.join(DATA_DIR, "my_trades.json")
SUBSCRIBERS_FILE = os.path.join(DATA_DIR, "subscribers.txt")
SUB_INDUSTRY_FILE = os.path.join(DATA_DIR, "sub_industry_map.json")
LATEST_SCAN_FILE = os.path.join(BASE_DIR, "latest_scan.txt")
INTRADAY_ALERTS_FILE = os.path.join(BASE_DIR, "intraday_alerts.txt")
DAILY_AUDIT_LOG_FILE = os.path.join(DATA_DIR, "daily_audit_log.json")

# =====================================================================
# 🔑 API 金鑰設定 (API Keys)
# =====================================================================
LINE_CHANNEL_ACCESS_TOKEN = os.getenv('LINE_CHANNEL_ACCESS_TOKEN', '')
LINE_CHANNEL_SECRET = os.getenv('LINE_CHANNEL_SECRET', '')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
SHIOAJI_API_KEY = os.getenv('SHIOAJI_API_KEY', '')
SHIOAJI_SECRET_KEY = os.getenv('SHIOAJI_SECRET_KEY', '')
SHIOAJI_CA_PATH = os.getenv('SHIOAJI_CA_PATH', os.path.join(BASE_DIR, 'Sinopac.pfx'))
DASHBOARD_ADMIN_PIN = os.getenv('DASHBOARD_ADMIN_PIN', '')

# =====================================================================
# 🌍 全市場基礎濾網 (Global Market & Liquidity Filters)
# =====================================================================
MARKET_TICKER = '0050.TW'
MARKET_FILTER_MA = 60          # 0050 必須站上 60MA 季線
BYPASS_MARKET_FILTER = False   # True=演練模式(略過大盤濾網) / False=實盤模式嚴格風控
MIN_TURNOVER = 150_000_000     # 20日均成交值下限 (1.5億元，確保高流動性)
MIN_ATR_PCT = 0.018            # 最小波動率門檻 (1.8%)
FEE_TAX_PCT = 0.004            # 單趟手續費與證交稅預估 (0.4%)

# =====================================================================
# 🎯 四大策略獨立參數 (Strategy Configurations - Optimizers 最終確認版)
# =====================================================================

# S1: 拉回淨空狙擊 (Pullback in uptrend / Zigzag / N-pattern - 無未來函數定案版)
S1_CONFIG = {
    'NAME': 'S1_拉回淨空',
    'STRUCTURE_PCT': 1.005,      # N字高點與低點墊高至少 0.5%
    'H2_RECENT_DAYS': 15,        # 前高 H2 必須在 15 天內
    'H2_VOL_MAX': 1.6,           # 前高爆量不得超過 1.6 倍均量 (防出貨)
    'MA20_BIAS_MAX': 0.15,       # 反彈發動時，距離月線乖離不得超過 15%
    'MAX_PULLBACK_DAYS': 3,      # 創低後 3 天內必須發動反彈
    'MIN_VOL_MULT': 0.8,         # 反彈發動日成交量 >= 0.8 倍 5日均量
    'UPPER_SHADOW_MAX': 0.35,    # 上影線容忍上限 35%
    'BODY_PCT_MIN': 0.015,       # 實體紅K至少 1.5%
    'HARD_STOP_PCT': 0.05,       # ⚓ 5% 硬停損
    'ATR_STOP_MULT': 0.5,        # 跌破洗盤低點讓 0.5 ATR
    'TP_TRIGGER_PCT': 0.10,      # 帳面獲利達 10% 啟動移動鎖利
    'EXIT_MA': 5,                # 跌破 5MA 出場
    'TIME_STOP_DAYS': 20,        # 最長持有天數 20 天
    'TIME_STOP_PCT': 0.02        # 時間停損門檻 (未脫離成本 2% 撤退)
}

# S2: 絕對淨空狙擊 (創高突破 120 天半年底)
S2_CONFIG = {
    'NAME': 'S2_絕對淨空',
    'LOOKBACK_DAYS': 120,        # 120 天半年大底
    'MIN_CONSOLIDATION': 5,      # 突破前至少沉澱 5 天
    'NECK_ZONE_PCT': 0.03,       # 頸線誤差 3%
    'MIN_PROFIT_ROOM': 0.04,     # 上方淨空空間 >= 4%
    'CORE_THRESHOLD': 0.055,     # 強勢突破基準 5.5%
    'MIN_VOL_MULT': 2.5,         # 爆發量 2.5 倍均量
    'MAX_FROM_HIGH': 0.10,       # 距離一年最高點 10% 以內
    'MA60_DIST_MAX': 0.45,       # 距季線極限 45% (避開末升段噴出)
    'UPPER_SHADOW_MAX': 0.40,    # 上影線上限 40%
    'BODY_PCT_MIN': 0.025,       # 實體紅K至少 2.5%
    'MIN_ATR_PCT': 0.018,        # 最低波動率限制 1.8%
    'MIN_TURNOVER': 150_000_000, # 當日成交值下限 1.5 億
    'HARD_STOP_PCT': 0.05,       # ⚓ 5% 硬停損
    'TP_TRIGGER_PCT': 0.10,      # 帳面獲利達 10% 啟動移動鎖利
    'EXIT_MA': 5,                # 跌破 5MA 出場
    'TIME_STOP_DAYS': 8,         # 買進後 8 天不漲即撤退
    'TIME_STOP_PCT': 0.00
}

# S3: 達瓦斯主升段純淨狙擊 (Box Breakout - 無偏差定案版)
S3_CONFIG = {
    'NAME': 'S3_達瓦斯箱體',
    'BOX_AGE_MIN': 6,            # 箱體沉澱至少 6 天
    'MIN_HEIGHT_PCT': 0.08,      # 箱高下限 8%
    'MAX_HEIGHT_PCT': 0.25,      # 箱高上限 25%
    'MIN_BREAK_PCT': 0.035,      # 收盤突破箱頂至少 3.5%
    'MAX_ENTRY_PCT': 0.11,       # 防追高：收盤不可超過箱頂 11%
    'VOL_MIN': 2.0,              # 爆量：成交量 >= 5日均量 2.0 倍
    'TOP_SL_PCT': 0.04,          # 假突破防禦：跌破箱頂 4%
    'HARD_SL_PCT': 0.05,         # 絕對停損：進場價 5%
    'TP_TRIGGER_PCT': 0.10,      # 帳面獲利達 10% 啟動移動鎖利
    'EXIT_MA': 5                 # 跌破 5MA 出場
}

# S4: 母子線壓縮突破 (Master Candle Breakout)
S4_CONFIG = {
    'NAME': 'S4_母子壓縮',
    'MIN_CONSOL_DAYS': 4,        # 4~8 天母子線壓縮
    'MAX_CONSOL_DAYS': 8,
    'MASTER_MIN_RANGE': 0.07,    # 母K最小振幅 7%
    'MASTER_MAX_RANGE': 0.20,    # 母K最大振幅 20%
    'BODY_TOL_PCT': 0.005,       # 子K實體容忍誤差 0.5%
    'WICK_OUT_PCT': 0.06,        # 子K影線超出母K上限 6%
    'ALLOW_YELLOW_CARD': True,   # 允許單日黃牌
    'BREAKOUT_PCT': 0.015,       # 突破母K高點至少 1.5%
    'MIN_VOL_MULT': 1.5,         # 突破日成交量 >= 1.5 倍 5日均量
    'BODY_PCT_MIN': 0.04,        # 突破紅K實體至少 4.0%
    'UPPER_SHADOW_MAX': 0.25,    # 上影線最多 25%
    'HARD_STOP_PCT': 0.05,       # ⚓ 5% 硬停損
    'TP_TRIGGER_PCT': 0.09,      # 帳面獲利達 9% 啟動移動鎖利
    'EXIT_MA': 5,                # 跌破 5MA 出場
    'TIME_STOP_DAYS': 5,         # 5天未脫離成本即撤退
    'TIME_STOP_PCT': 0.02
}

# =====================================================================
# ⚡ 盤中即時狙擊 (Intraday Sniper Settings)
# =====================================================================
NEAR_LIMIT_PCT = 7.5             # 快漲停衝刺警報門檻 (+7.5%)
POLL_INTERVAL_SEC = 3            # 每 3 秒輪詢一次證交所 MIS 即時報價
