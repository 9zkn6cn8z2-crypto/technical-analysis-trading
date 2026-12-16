import os
import json
import time
import pickle
import datetime
import threading
from typing import Dict, List, Optional, Tuple
import requests

from config import (
    WATCHLIST_FILE,
    INTRADAY_ALERTS_FILE,
    NEAR_LIMIT_PCT,
    POLL_INTERVAL_SEC,
    SHIOAJI_API_KEY,
    SHIOAJI_SECRET_KEY,
    SHIOAJI_CA_PATH,
    MARKET_TICKER,
    MARKET_FILTER_MA,
    STATIC_DB_FILE,
    BYPASS_MARKET_FILTER,
)
from core.risk_manager import check_active_holdings

# 警報已觸發去重集合 (含本地持久化，同日重啟不重複推播)
_NOTIFIED_ALERTS = set()
_NOTIFIED_DATE = ""
_ALERT_DEDUP_FILE = os.path.join(os.path.dirname(INTRADAY_ALERTS_FILE), "notified_alerts_today.json")

# 0050 歷史收盤快取 (避免每 3 秒重讀 43MB pickle)
_MARKET_HISTORY_CACHE: Dict[str, object] = {'date': '', 'mtime': 0.0, 'closes': []}
_LAST_REGIME_LOG: Optional[str] = None


def load_today_notified_alerts() -> set:
    """讀取今日已發送的盤中警示 key（跨日自動清空）"""
    global _NOTIFIED_ALERTS, _NOTIFIED_DATE
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    if _NOTIFIED_DATE != today_str:
        _NOTIFIED_ALERTS = set()
        _NOTIFIED_DATE = today_str
        if os.path.exists(_ALERT_DEDUP_FILE):
            try:
                with open(_ALERT_DEDUP_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if data.get('date') == today_str:
                    _NOTIFIED_ALERTS = set(data.get('keys', []))
            except Exception:
                pass
    return _NOTIFIED_ALERTS


def save_today_notified_alerts(keys: Optional[set] = None):
    """將今日已發送的盤中警示 key 寫入本地 JSON，避免同日重啟重複推播"""
    global _NOTIFIED_ALERTS, _NOTIFIED_DATE
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    if keys is not None:
        _NOTIFIED_ALERTS.update(keys)
    _NOTIFIED_DATE = today_str
    try:
        os.makedirs(os.path.dirname(_ALERT_DEDUP_FILE), exist_ok=True)
        with open(_ALERT_DEDUP_FILE, 'w', encoding='utf-8') as f:
            json.dump({'date': today_str, 'keys': sorted(_NOTIFIED_ALERTS)}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class ShioajiStreamManager:
    """
    永豐 Shioaji 即時 Tick + 五檔 BidAsk WebSocket 串流管理器
    - 延遲 < 0.1 秒，即時追蹤成交價與委賣一檔 (best_ask)
    - 若未設定 API Key 或登入失敗，安全降級為 False（由 TWSE MIS 接手）
    """
    def __init__(self):
        self.api = None
        self.connected = False
        self.subscribed_codes = set()
        self.quotes: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._code_to_ticker: Dict[str, str] = {}
        self._last_event_ts = 0.0
        self._last_reconnect_ts = 0.0

    def connect(self) -> bool:
        if self.connected and self.api is not None:
            return True
        if not SHIOAJI_API_KEY or not SHIOAJI_SECRET_KEY:
            return False
        try:
            import shioaji as sj
            api = sj.Shioaji(simulation=False)
            api.login(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)

            @api.on_tick_stk_v1()
            def _on_tick(exchange, tick):
                if getattr(tick, 'simtrade', 0):
                    return
                code = str(getattr(tick, 'code', ''))
                full_tk = self._code_to_ticker.get(code)
                if not full_tk:
                    return
                with self._lock:
                    self._last_event_ts = time.monotonic()
                    q = self.quotes.setdefault(full_tk, {
                        'ticker': full_tk, 'price': 0.0, 'open': 0.0, 'high': 0.0,
                        'low': 0.0, 'ref_price': 0.0, 'limit_up': 0.0,
                        'best_ask': 0.0, 'best_ask_vol': 0, 'has_bidask': False,
                        'volume': 0, 'time': ''
                    })
                    c_p = float(getattr(tick, 'close', 0.0))
                    if c_p > 0:
                        q['price'] = c_p
                        if q['open'] <= 0:
                            q['open'] = c_p
                        q['high'] = max(q['high'], c_p) if q['high'] > 0 else c_p
                        q['low'] = min(q['low'], c_p) if q['low'] > 0 else c_p
                    q['volume'] = int(getattr(tick, 'total_volume', q['volume']))
                    q['time'] = str(getattr(tick, 'datetime', ''))

            @api.on_bidask_stk_v1()
            def _on_bidask(exchange, bidask):
                code = str(getattr(bidask, 'code', ''))
                full_tk = self._code_to_ticker.get(code)
                if not full_tk:
                    return
                ask_prices = getattr(bidask, 'ask_price', [])
                ask_vols = getattr(bidask, 'ask_volume', [])
                best_ask = float(ask_prices[0]) if ask_prices and float(ask_prices[0]) > 0 else 0.0
                best_ask_vol = int(ask_vols[0]) if ask_vols else 0
                with self._lock:
                    self._last_event_ts = time.monotonic()
                    q = self.quotes.setdefault(full_tk, {
                        'ticker': full_tk, 'price': 0.0, 'open': 0.0, 'high': 0.0,
                        'low': 0.0, 'ref_price': 0.0, 'limit_up': 0.0,
                        'best_ask': 0.0, 'best_ask_vol': 0, 'has_bidask': False,
                        'volume': 0, 'time': ''
                    })
                    q['best_ask'] = best_ask
                    q['best_ask_vol'] = best_ask_vol
                    q['has_bidask'] = True

            self.api = api
            self.connected = True
            self._last_event_ts = time.monotonic()
            return True
        except Exception as e:
            print(f"⚠️ Shioaji 串流登入失敗，自動切換為 TWSE MIS 備援: {e}")
            self.connected = False
            return False

    def is_stream_stale(self, max_idle_sec: float = 45.0) -> bool:
        """盤中偵測 Shioaji 串流是否久未收到任何 Tick/BidAsk (含 0050 在內超過 max_idle_sec 無更新視為斷線)。"""
        if not self.connected or self.api is None or not self.subscribed_codes:
            return False
        if self._last_event_ts <= 0:
            return False
        now = datetime.datetime.now()
        in_market = (now.hour in (9, 10, 11, 12) or (now.hour == 13 and now.minute < 25))
        if not in_market:
            return False
        return (time.monotonic() - self._last_event_ts) > max_idle_sec

    def reconnect(self, cooldown_sec: float = 15.0) -> bool:
        """安全登出舊連線並重新登入 Shioaji；若失敗則維持 disconnected 交由 TWSE MIS 備援。"""
        now_m = time.monotonic()
        if (now_m - self._last_reconnect_ts) < cooldown_sec:
            return False
        self._last_reconnect_ts = now_m

        old_api = self.api
        with self._lock:
            self.api = None
            self.connected = False
            self.subscribed_codes.clear()
            self._code_to_ticker.clear()
            self.quotes.clear()

        if old_api is not None:
            try:
                old_api.logout()
            except Exception:
                pass

        return self.connect()

    def sync_subscriptions(self, watchlist: Dict[str, dict]):
        if not self.connected or self.api is None:
            return
        today_str = datetime.date.today().strftime('%Y-%m-%d')
        if getattr(self, '_subscribed_date', '') != today_str:
            with self._lock:
                self.subscribed_codes.clear()
                self._code_to_ticker.clear()
                self.quotes.clear()
                self._subscribed_date = today_str

        import shioaji as sj
        new_contracts = []
        new_code_map = {}

        for tk, info in watchlist.items():
            code = tk.split('.')[0]
            self._code_to_ticker[code] = tk
            if code in self.subscribed_codes:
                continue
            try:
                contract = self.api.Contracts.Stocks[code]
                if contract is None:
                    continue
                ref_p = float(getattr(contract, 'reference', 0.0)) or float(info.get('today_close', 0.0))
                limit_up = float(getattr(contract, 'limit_up', 0.0)) or float(info.get('est_limit_up', 0.0))
                with self._lock:
                    self.quotes.setdefault(tk, {
                        'ticker': tk, 'price': ref_p, 'open': 0.0, 'high': 0.0,
                        'low': 0.0, 'ref_price': ref_p, 'limit_up': limit_up,
                        'best_ask': 0.0, 'best_ask_vol': 0, 'has_bidask': False,
                        'volume': 0, 'time': ''
                    })
                self.api.quote.subscribe(contract, quote_type=sj.constant.QuoteType.Tick, version=sj.constant.QuoteVersion.v1)
                self.api.quote.subscribe(contract, quote_type=sj.constant.QuoteType.BidAsk, version=sj.constant.QuoteVersion.v1)
                self.subscribed_codes.add(code)
                new_contracts.append(contract)
                new_code_map[code] = tk
            except Exception:
                continue

        # 剛訂閱時立刻拉取一次快照，消除開盤/剛啟動時尚未有新 Tick 的空白期
        if new_contracts:
            try:
                snaps = self.api.snapshots(new_contracts)
                self._last_event_ts = time.monotonic()
                with self._lock:
                    for s in snaps:
                        tk = new_code_map.get(str(getattr(s, 'code', '')))
                        if not tk or tk not in self.quotes:
                            continue
                        q = self.quotes[tk]
                        c_p = float(getattr(s, 'close', 0.0))
                        if c_p > 0:
                            q['price'] = c_p
                            q['open'] = float(getattr(s, 'open', c_p)) or c_p
                            q['high'] = float(getattr(s, 'high', c_p)) or c_p
                            q['low'] = float(getattr(s, 'low', c_p)) or c_p
                        sell_p = float(getattr(s, 'sell_price', 0.0))
                        sell_v = int(getattr(s, 'sell_volume', 0))
                        q['best_ask'] = sell_p if sell_p > 0 else 0.0
                        q['best_ask_vol'] = sell_v
                        q['has_bidask'] = True
                        q['volume'] = int(getattr(s, 'total_volume', q['volume']))
            except Exception:
                pass

    def get_quotes(self) -> Dict[str, dict]:
        with self._lock:
            return {k: v.copy() for k, v in self.quotes.items() if v.get('price', 0) > 0}


_SHIOAJI_MANAGER = ShioajiStreamManager()


def _fetch_shioaji_snapshots_raw(tickers: List[str]) -> Dict[str, dict]:
    """
    內部共用：透過永豐 Shioaji snapshots() 批次取得全市場即時快照（約 2~4 秒）
    回傳每個 ticker 的 price, open, high, low, volume(張), ref_price
    """
    result: Dict[str, dict] = {}
    if not tickers or not (SHIOAJI_API_KEY and SHIOAJI_SECRET_KEY):
        return result

    api = _SHIOAJI_MANAGER.api
    own_session = False
    try:
        import shioaji as sj
        if api is None:
            api = sj.Shioaji(simulation=False)
            api.login(api_key=SHIOAJI_API_KEY, secret_key=SHIOAJI_SECRET_KEY)
            own_session = True

        contracts = []
        code_to_tk = {}
        contract_refs = {}
        for tk in tickers:
            code = tk.split('.')[0]
            try:
                c_obj = api.Contracts.Stocks[code]
                if c_obj is not None:
                    contracts.append(c_obj)
                    c_code = str(getattr(c_obj, 'code', code))
                    code_to_tk[c_code] = tk
                    contract_refs[tk] = float(getattr(c_obj, 'reference', 0.0) or 0.0)
            except Exception:
                continue

        batch_sz = 300
        for start in range(0, len(contracts), batch_sz):
            batch = contracts[start:start + batch_sz]
            try:
                snaps = api.snapshots(batch)
                for s in snaps:
                    tk = code_to_tk.get(str(getattr(s, 'code', '')))
                    if not tk:
                        continue
                    c_p = float(getattr(s, 'close', 0.0) or 0.0)
                    o_p = float(getattr(s, 'open', 0.0) or 0.0) or c_p
                    h_p = float(getattr(s, 'high', 0.0) or 0.0) or c_p
                    l_p = float(getattr(s, 'low', 0.0) or 0.0) or c_p
                    vol = int(getattr(s, 'total_volume', 0) or 0)
                    ref_p = float(getattr(s, 'reference_price', 0.0) or 0.0) or contract_refs.get(tk, 0.0)
                    result[tk] = {
                        'price': c_p,
                        'open': o_p,
                        'high': h_p,
                        'low': l_p,
                        'volume': vol,
                        'ref_price': ref_p,
                    }
            except Exception:
                continue
    except Exception:
        pass
    finally:
        if own_session and api is not None:
            try:
                api.logout()
            except Exception:
                pass

    return result


def fetch_today_reference_prices(tickers: List[str]) -> Dict[str, float]:
    """
    取得全市場今日開盤平盤參考價（用於除權息/減資即時縮放對齊）
    優先使用永豐 Shioaji snapshots() 批次查詢 reference_price，未取到者退回 TWSE MIS (y 欄位)。
    """
    ref_map: Dict[str, float] = {}
    if not tickers:
        return ref_map

    snaps = _fetch_shioaji_snapshots_raw(tickers)
    for tk, q in snaps.items():
        if q.get('ref_price', 0.0) > 0:
            ref_map[tk] = q['ref_price']

    missing = [tk for tk in tickers if tk not in ref_map]
    if missing:
        try:
            mis_q = fetch_twse_mis_quotes(missing)
            for tk, q in mis_q.items():
                ref_p = float(q.get('ref_price', 0.0) or q.get('yesterday_close', 0.0) or 0.0)
                if ref_p > 0:
                    ref_map[tk] = ref_p
        except Exception:
            pass

    return ref_map


def fetch_full_market_snapshots(tickers: List[str]) -> Dict[str, dict]:
    """
    13:20 / 13:32 全市場即時快照抓取（供直接重跑 S1~S4 回測邏輯）
    優先使用永豐 Shioaji snapshots()，缺漏或無成交價者退回 TWSE MIS 補齊。
    """
    if not tickers:
        return {}

    quotes: Dict[str, dict] = {}
    snaps = _fetch_shioaji_snapshots_raw(tickers)
    for tk, q in snaps.items():
        if q.get('price', 0.0) > 0:
            quotes[tk] = q

    missing = [tk for tk in tickers if tk not in quotes]
    if missing:
        try:
            mis_q = fetch_twse_mis_quotes(missing)
            for tk, q in mis_q.items():
                if q.get('price', 0.0) > 0:
                    quotes[tk] = {
                        'price': q['price'],
                        'open': q.get('open', q['price']) or q['price'],
                        'high': q.get('high', q['price']) or q['price'],
                        'low': q.get('low', q['price']) or q['price'],
                        'volume': int(q.get('volume', 0) or 0),
                        'ref_price': float(q.get('ref_price', 0.0) or q.get('yesterday_close', 0.0) or 0.0),
                    }
        except Exception:
            pass

    return quotes

def fetch_twse_mis_quotes(tickers: List[str]) -> Dict[str, dict]:
    """
    零延遲抓取證交所/櫃買中心官方 MIS 即時報價
    包含：即時成交價 z、官方平盤參考價 y、官方漲停價 u、五檔委買賣
    """
    if not tickers:
        return {}

    ex_ch = []
    for tk in tickers:
        code = tk.split('.')[0]
        prefix = "otc" if tk.endswith(".TWO") else "tse"
        ex_ch.append(f"{prefix}_{code}.tw")

    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }
    quotes = {}
    batch_size = 40
    for start in range(0, len(ex_ch), batch_size):
        batch = ex_ch[start:start + batch_size]
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={'|'.join(batch)}&json=1&delay=0"
        try:
            res = requests.get(url, headers=headers, timeout=4)
            if res.status_code != 200:
                continue

            data = res.json()
            for item in data.get('msgArray', []):
                try:
                    code = item.get('c')
                    if not code:
                        continue
                    suffix = ".TWO" if item.get('ex') == 'otc' else ".TW"
                    full_tk = f"{code}{suffix}"

                    z_str = item.get('z', '-')
                    o_str = item.get('o', '-')
                    h_str = item.get('h', '-')
                    l_str = item.get('l', '-')
                    y_str = item.get('y', '0')
                    u_str = item.get('u', '0')
                    v_str = item.get('v', '0')

                    a_list = item.get('a', '').split('_')
                    best_ask = float(a_list[0]) if a_list and a_list[0] not in ['', '-'] else 0.0
                    f_list = item.get('f', '').split('_')
                    best_ask_vol = int(f_list[0]) if f_list and f_list[0].isdigit() else 0

                    # 僅使用真實成交價 z，未成交股 (z == '-') 設為 0.0 避免以未成交委買價誤報
                    curr_p = float(z_str) if z_str not in ('', '-') else 0.0
                    ref_p = float(y_str) if y_str not in ('', '-') else 0.0
                    limit_up = float(u_str) if u_str not in ('', '-') else 0.0

                    quotes[full_tk] = {
                        'ticker': full_tk,
                        'price': curr_p,
                        'open': float(o_str) if o_str not in ('', '-') else curr_p,
                        'high': float(h_str) if h_str not in ('', '-') else curr_p,
                        'low': float(l_str) if l_str not in ('', '-') else curr_p,
                        'ref_price': ref_p,          # 官方平盤價 (自動處理除權息)
                        'limit_up': limit_up,        # 官方精準漲停價
                        'best_ask': best_ask,        # 委賣一檔價 (0表示買盤鎖死)
                        'best_ask_vol': best_ask_vol,
                        'has_bidask': True,
                        'volume': int(v_str) if str(v_str).isdigit() else 0,
                        'date': item.get('d', ''),
                        'time': item.get('t', '')
                    }
                except Exception:
                    continue
        except Exception:
            continue

    return quotes

def _load_market_prev_closes() -> List[float]:
    """快取讀取 0050 昨日以前歷史收盤序列 (含 mtime 與換日自動更新)。"""
    today_str = datetime.date.today().strftime('%Y-%m-%d')
    if not os.path.exists(STATIC_DB_FILE):
        return []
    try:
        mtime = os.path.getmtime(STATIC_DB_FILE)
    except Exception:
        mtime = 0.0

    if (
        _MARKET_HISTORY_CACHE.get('date') == today_str
        and _MARKET_HISTORY_CACHE.get('mtime') == mtime
        and _MARKET_HISTORY_CACHE.get('closes')
    ):
        return _MARKET_HISTORY_CACHE['closes']  # type: ignore[return-value]

    try:
        with open(STATIC_DB_FILE, 'rb') as f:
            local_db = pickle.load(f)
        df_m = local_db.get(MARKET_TICKER)
        if df_m is None or df_m.empty:
            return []
        last_dt = str(df_m.index[-1])[:10]
        closes_series = df_m['Close'].iloc[:-1] if last_dt == today_str else df_m['Close']
        closes = [float(x) for x in closes_series.tail(max(MARKET_FILTER_MA, 20) + 5).tolist()]
        _MARKET_HISTORY_CACHE['date'] = today_str
        _MARKET_HISTORY_CACHE['mtime'] = mtime
        _MARKET_HISTORY_CACHE['closes'] = closes
        return closes
    except Exception:
        return []


def _get_live_market_regime(quotes: Dict[str, dict]) -> Tuple[str, float, float, float]:
    """
    依 0050 即時價動態計算當下 20MA / 60MA，回傳三段式市場氣象：
    - 'BULL': 0050 >= 60MA (S1~S4 全開)
    - 'REBOUND': 20MA <= 0050 < 60MA (僅開放 S2/S3)
    - 'BEAR': 0050 < 20MA 且 < 60MA (全部買點靜音)
    """
    q_m = quotes.get(MARKET_TICKER) or {}
    curr_p = float(q_m.get('price', 0.0) or 0.0)
    prev_closes = _load_market_prev_closes()

    if curr_p <= 0:
        if len(prev_closes) >= MARKET_FILTER_MA:
            curr_p = prev_closes[-1]
            series = prev_closes
        else:
            return 'BEAR', 0.0, 0.0, 0.0
    else:
        series = prev_closes + [curr_p]

    if len(series) < MARKET_FILTER_MA:
        return 'BULL', curr_p, 0.0, 0.0

    ma20 = sum(series[-20:]) / 20.0
    ma60 = sum(series[-MARKET_FILTER_MA:]) / float(MARKET_FILTER_MA)
    if curr_p >= ma60:
        return 'BULL', curr_p, ma20, ma60
    if curr_p >= ma20:
        return 'REBOUND', curr_p, ma20, ma60
    return 'BEAR', curr_p, ma20, ma60


def check_sniper_signals(
    quotes: Dict[str, dict],
    watchlist: Dict[str, dict],
    regime: Optional[str] = None,
) -> List[str]:
    """
    盤中狙擊掃描核心：
    0. 依即時 0050 市場氣象動態濾網 (BULL全開 / REBOUND限S2,S3 / BEAR全面靜音且不消耗去重名額)
    1. 排除開盤一字線鎖死 (實盤買不到)
    2. 偵測 +7.5% 衝刺區 (搶先卡位)
    3. 偵測漲停表態點火
    """
    global _NOTIFIED_ALERTS
    load_today_notified_alerts()

    from core.runtime_control import load_runtime_control
    rt_cfg = load_runtime_control()
    if rt_cfg.get("trading_paused"):
        return []

    bypass_filter = bool(BYPASS_MARKET_FILTER or rt_cfg.get("bypass_market_filter", False))
    near_limit_pct = float(rt_cfg.get("near_limit_pct", NEAR_LIMIT_PCT))

    if bypass_filter:
        live_regime = 'BULL'
    else:
        live_regime = regime if regime is not None else _get_live_market_regime(quotes)[0]

    if live_regime == 'BEAR':
        return []

    alerts = []
    added_new = False

    for tk, q in quotes.items():
        if tk not in watchlist:
            continue

        info = watchlist[tk]
        if live_regime == 'REBOUND':
            strat_ids = {s.get('id') for s in info.get('strategies', []) if isinstance(s, dict)}
            if not (strat_ids & {'S2', 'S3'}):
                continue
        curr_p = q['price']
        ref_p = q['ref_price']
        limit_up = q['limit_up'] if q['limit_up'] > 0 else info.get('est_limit_up', curr_p * 1.1)

        if ref_p <= 0 or curr_p <= 0:
            continue

        # 計算今日即時真實漲幅
        gain_pct = ((curr_p - ref_p) / ref_p) * 100.0

        # 🚫 排除開盤一字線漲停鎖死 (開盤=最高=最低=現價=漲停，排隊也買不到)
        is_locked_at_open = (
            abs(q['open'] - limit_up) < 0.01 and
            abs(q['high'] - limit_up) < 0.01 and
            abs(q['low'] - limit_up) < 0.01 and
            abs(curr_p - limit_up) < 0.01
        )
        if is_locked_at_open:
            continue

        res_tag = info.get('resonance_tag', '')
        name = info.get('name', tk)
        sl = info.get('stop_loss', curr_p * 0.95)
        best_ask = float(q.get('best_ask', 0.0))
        best_ask_vol = int(q.get('best_ask_vol', 0))
        has_bidask = bool(q.get('has_bidask', True))
        is_ask_locked = (best_ask <= 0.0 and has_bidask)

        # 🎯 條件 A：已觸及或攻上漲停 (且非一字線)
        if curr_p >= limit_up:
            if is_ask_locked:
                alert_key = f"{tk}_LIMIT_LOCKED"
                if alert_key not in _NOTIFIED_ALERTS:
                    _NOTIFIED_ALERTS.add(alert_key)
                    added_new = True
                    alerts.append(
                        f"🔒 【漲停已鎖死・委賣歸零】[{tk[:4]}] {name}\n"
                        f"{res_tag}\n"
                        f"現價已鎖定官方漲停價: ${curr_p:.2f} (+{gain_pct:.1f}%)\n"
                        f"⚠️ 目前委賣掛零，直接市價/漲停單需排隊，請勿誤以為可立即成交。"
                    )
            else:
                alert_key = f"{tk}_LIMIT_OPEN"
                if alert_key not in _NOTIFIED_ALERTS:
                    _NOTIFIED_ALERTS.add(alert_key)
                    added_new = True
                    alerts.append(
                        f"🔥 【觸及漲停買點確認・尚未鎖死】[{tk[:4]}] {name}\n"
                        f"{res_tag}\n"
                        f"現價: ${curr_p:.2f} (+{gain_pct:.1f}%) | 委賣一檔: ${best_ask:.2f} ({best_ask_vol}張)\n"
                        f"防禦停損線: ${sl:.2f}\n"
                        f"⚡ 委賣尚有單量可立即搶進！"
                    )

        # ⚡ 條件 B：快漲停衝刺區 (+7.5% ~ 漲停前，且未鎖死)
        elif gain_pct >= near_limit_pct and curr_p < limit_up and not is_ask_locked:
            alert_key = f"{tk}_NEAR_LIMIT"
            if alert_key not in _NOTIFIED_ALERTS:
                _NOTIFIED_ALERTS.add(alert_key)
                added_new = True
                alerts.append(
                    f"⚡ 【快漲停衝刺預警】[{tk[:4]}] {name}\n"
                    f"{res_tag}\n"
                    f"現價: ${curr_p:.2f} (漲幅: +{gain_pct:.1f}%) ➜ 官方漲停: ${limit_up:.2f}\n"
                    f"委賣一檔: ${best_ask:.2f} ({best_ask_vol}張) | 防禦停損線: ${sl:.2f}\n"
                    f"👉 距漲停僅差一步，進入最後買盤點火衝刺區！"
                )

    if added_new:
        save_today_notified_alerts()
    return alerts

def poll_intraday_sniper_once() -> Tuple[List[str], List[str]]:
    """
    執行單次盤中狙擊掃描：
    1. 過濾 09:00 前盤前試撮（避免 08:30~08:59 試撮假漲停誤報）
    2. 優先使用永豐 Shioaji WebSocket 即時串流報價 (<0.1s 延遲)
    3. 若未設定 Shioaji 金鑰或未連線，自動無縫回退 TWSE MIS 即時報價
    回傳: (買點衝刺警報清單, 持倉風控警報清單)
    """
    if datetime.datetime.now().hour < 9:
        return [], []

    if not os.path.exists(WATCHLIST_FILE):
        return [], []

    try:
        file_date = datetime.date.fromtimestamp(os.path.getmtime(WATCHLIST_FILE))
        if file_date != datetime.date.today():
            return [], []
        with open(WATCHLIST_FILE, 'r', encoding='utf-8') as f:
            watchlist = json.load(f)
    except Exception:
        return [], []

    if not watchlist:
        return [], []

    global _LAST_REGIME_LOG
    tickers = list(watchlist.keys())
    if MARKET_TICKER not in tickers:
        tickers.append(MARKET_TICKER)

    quotes = {}
    if _SHIOAJI_MANAGER.is_stream_stale(max_idle_sec=45.0):
        print("⚠️ 【Shioaji 串流逾時無回應】嘗試自動斷線重連...")
        _SHIOAJI_MANAGER.reconnect()

    if _SHIOAJI_MANAGER.connect():
        sub_targets = {**watchlist, MARKET_TICKER: {'ticker': MARKET_TICKER}}
        _SHIOAJI_MANAGER.sync_subscriptions(sub_targets)
        quotes = _SHIOAJI_MANAGER.get_quotes()
        if quotes and MARKET_TICKER not in quotes:
            quotes.update(fetch_twse_mis_quotes([MARKET_TICKER]))

    if not quotes:
        quotes = fetch_twse_mis_quotes(tickers)
    if not quotes:
        return [], []

    from core.runtime_control import load_runtime_control
    rt_cfg = load_runtime_control()
    if rt_cfg.get("bypass_market_filter", False) or BYPASS_MARKET_FILTER:
        live_regime = 'BULL'
    else:
        live_regime, c_0050, ma20_0050, ma60_0050 = _get_live_market_regime(quotes)
        if _LAST_REGIME_LOG != live_regime:
            _LAST_REGIME_LOG = live_regime
            regime_desc = {
                'BULL': '🟢 多頭軌道 (S1~S4 全開)',
                'REBOUND': '🟡 反彈軌道 (僅開放 S2/S3，S1/S4 靜音)',
                'BEAR': '🔴 空頭警戒 (買點全面靜音，僅監控持股停損)',
            }.get(live_regime, live_regime)
            print(
                f"🔄 【盤中大盤氣象切換】0050 即時 ${c_0050:.2f} | "
                f"20MA ${ma20_0050:.2f} | 60MA ${ma60_0050:.2f} ➜ {regime_desc}"
            )

    # 1. 檢查觀察名單的漲停衝刺
    sniper_alerts = check_sniper_signals(quotes, watchlist, regime=live_regime)

    # 2. 同步檢查持有中部位的停損/移動鎖利
    holding_alerts = check_active_holdings(intraday_quotes=quotes)

    # 寫入警報檔案供查看
    all_alerts = sniper_alerts + holding_alerts
    if all_alerts:
        msg_str = "⚡ 盤中即時監控警報\n════════════════════\n" + "\n────────────────────\n".join(all_alerts)
        try:
            with open(INTRADAY_ALERTS_FILE, 'w', encoding='utf-8') as f:
                f.write(msg_str)
        except Exception:
            pass

    return sniper_alerts, holding_alerts

# =====================================================================
# 🔌 預留永豐 Shioaji 自動下單擴充接口 (Extension Interface)
# =====================================================================
def place_shioaji_order(ticker: str, action: str, price: float, quantity: int = 1):
    """
    永豐 Shioaji 委託下單介面 (預留)
    未來當需要實盤全自動下單時，載入 Sinopac.pfx 與憑證即可直接呼叫
    """
    # 待未來開啟全自動下單時實作
    pass
