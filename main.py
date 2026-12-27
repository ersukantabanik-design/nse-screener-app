import base64
import datetime
import io
import math
import os
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import flet as ft
import matplotlib
import numpy as np
import pandas as pd
import requests
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image as PILImage

matplotlib.use("Agg")

# ==============================================================================
# 1. NSE INDEX & EQUITY UNIVERSES + FAST SESSION / CACHE
# ==============================================================================
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

YF_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    )
}

UNIVERSE_URLS = {
    "NIFTY 50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "NIFTY 100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "NIFTY MIDCAP 150": "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "NIFTY SMALLCAP 250": "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    "NIFTY 500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "NIFTY 750": "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "ALL NSE": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
}

UNIVERSE_CACHE: dict[str, list[str]] = {}
OHLCV_CACHE: dict[tuple[str, str, str], pd.DataFrame] = {}
_CACHE_LOCK = threading.Lock()
_UI_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()

INDICES_LIST = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"]

MAJOR_FNO_STOCKS = [
    "ADANIENT", "AMBUJACEM", "ASHOKLEY", "AUBANK", "AXISBANK",
    "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE", "BANDHANBNK", "BANKBARODA",
    "BANKINDIA", "BHARTIARTL", "BPCL", "BHEL", "COALINDIA",
    "DLF", "HDFCBANK", "HINDALCO", "HINDPETRO", "HINDUNILVR",
    "ICICIBANK", "INDIANB", "INDIGO", "INDUSINDBK", "INFY",
    "IOC", "ITC", "KOTAKBANK", "LICHSGFIN", "LICI",
    "M&M", "MARUTI", "NTPC", "NYKAA", "ONGC",
    "RELIANCE", "SBIN", "TATAPOWER", "TATASTEEL", "TCS",
    "TMPV", "UNIONBANK",
]

ALL_ARTICLE_FNO_SYMBOLS = INDICES_LIST + MAJOR_FNO_STOCKS

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
    "NIFTYNXT50": "^NSMIDCP",
}

LOOKBACK_BARS = {
    "1M (20D)": 20,
    "3M (63D)": 63,
    "6M (126D)": 126,
    "1Y (252D)": 252,
}


def get_yf_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update(YF_HEADERS)
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def to_yf_ticker(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym in INDEX_YF_MAP:
        return INDEX_YF_MAP[sym]
    if sym.endswith(".NS") or sym.startswith("^"):
        return sym
    return f"{sym}.NS"


def fmt_oi(val: float) -> str:
    val = float(val or 0)
    if val >= 1e7:
        return f"{val / 1e7:.2f}Cr"
    if val >= 1e5:
        return f"{val / 1e5:.1f}L"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{val:.0f}"


def get_default_export_dir() -> str:
    candidates = [
        "/storage/emulated/0/Download/NSE_Trending_OI",
        os.path.join(os.path.expanduser("~"), "Downloads", "NSE_Trending_OI"),
        os.path.join(os.getcwd(), "NSE_Trending_OI"),
    ]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            test_file = os.path.join(path, ".write_test")
            with open(test_file, "w") as f:
                f.write("ok")
            os.remove(test_file)
            return path
        except Exception:
            continue
    return os.getcwd()


def fetch_universe_symbols(universe_name: str, custom_text: str = "") -> list[str]:
    if universe_name == "CUSTOM":
        syms = [s.strip().upper() for s in re.split(r"[,\s\n]+", custom_text) if s.strip()]
        return list(dict.fromkeys(syms))

    if universe_name in UNIVERSE_CACHE:
        return UNIVERSE_CACHE[universe_name]

    url = UNIVERSE_URLS[universe_name]
    resp = requests.get(url, headers=NSE_HEADERS, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.BytesIO(resp.content))
    df.columns = [str(c).strip().upper() for c in df.columns]

    sym_col = next((c for c in df.columns if c in ("SYMBOL", "TCKRSYMB")), df.columns[0])
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip().str.upper() == "EQ"]

    symbols = df[sym_col].dropna().astype(str).str.strip().str.upper().tolist()
    symbols = [s for s in symbols if s and s != "NAN"]
    UNIVERSE_CACHE[universe_name] = symbols
    return symbols


# ==============================================================================
# 2. TECHNICAL INDICATORS + LONG/SHORT PRICE ACTION SWING ENGINE
# ==============================================================================
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()


def analyze_swing_price_action(symbol: str, df_1d: pd.DataFrame = None, df_1w: pd.DataFrame = None, force_dir: str = None) -> dict:
    if df_1d is None:
        df_1d = fetch_ohlcv(symbol, "1d", "2y")
    if df_1w is None:
        df_1w = fetch_ohlcv(symbol, "1wk", "5y")
    if df_1d.empty or len(df_1d) < 35:
        return {}

    close = df_1d["Close"]
    high = df_1d["High"]
    low = df_1d["Low"]
    open_p = df_1d["Open"]
    vol = df_1d["Volume"]

    ltp = float(close.iloc[-1])
    atr_14 = float(compute_atr(df_1d, 14).iloc[-1])
    sup_20 = float(low.iloc[-21:-1].min()) if len(low) >= 22 else float(low.min())
    res_20 = float(high.iloc[-21:-1].max()) if len(high) >= 22 else float(high.max())
    res_60 = float(high.iloc[-61:-1].max()) if len(high) >= 62 else float(high.max())
    sup_60 = float(low.iloc[-61:-1].min()) if len(low) >= 62 else float(low.min())

    e22 = float(close.ewm(span=22, adjust=False).mean().iloc[-1])
    e50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    rsi_d = float(compute_rsi(close, 14).iloc[-1])
    rsi_w = float(compute_rsi(df_1w["Close"], 14).iloc[-1]) if len(df_1w) >= 16 else 50.0

    avg_vol = float(vol.iloc[-21:-1].mean()) if len(vol) >= 22 else float(vol.mean())
    vol_ratio = (float(vol.iloc[-1]) / avg_vol) if avg_vol > 0 else 1.0
    vol_spike = bool(vol_ratio >= 1.5)

    h_now, h_prev = float(high.tail(10).max()), float(high.iloc[-20:-10].max())
    l_now, l_prev = float(low.tail(10).min()), float(low.iloc[-20:-10].min())
    is_hh_hl = bool((h_now > h_prev) and (l_now > l_prev))
    is_lh_ll = bool((h_now < h_prev) and (l_now < l_prev))

    c_rng = float(high.iloc[-1] - low.iloc[-1])
    body = abs(float(close.iloc[-1] - open_p.iloc[-1]))
    u_wick = float(high.iloc[-1] - max(close.iloc[-1], open_p.iloc[-1]))
    l_wick = float(min(close.iloc[-1], open_p.iloc[-1]) - low.iloc[-1])
    u_wick_ratio = (u_wick / c_rng) if c_rng > 0 else 0.0
    l_wick_ratio = (l_wick / c_rng) if c_rng > 0 else 0.0

    bull_pats, bear_pats = [], []
    if c_rng > 0:
        if (l_wick > 2 * body) and (u_wick < body * 0.5):
            bull_pats.append("Hammer")
        if (u_wick > 2 * body) and (l_wick < body * 0.5):
            bear_pats.append("ShootingStar")
        if (close.iloc[-1] > open_p.iloc[-1]) and (close.iloc[-2] < open_p.iloc[-2]) and \
           (close.iloc[-1] >= open_p.iloc[-2]) and (open_p.iloc[-1] <= close.iloc[-2]):
            bull_pats.append("BullEngulf")
        if (close.iloc[-1] < open_p.iloc[-1]) and (close.iloc[-2] > open_p.iloc[-2]) and \
           (close.iloc[-1] <= open_p.iloc[-2]) and (open_p.iloc[-1] >= close.iloc[-2]):
            bear_pats.append("BearEngulf")
        if (body / c_rng) >= 0.76:
            if close.iloc[-1] > open_p.iloc[-1]:
                bull_pats.append("BullMarubozu")
            else:
                bear_pats.append("BearMarubozu")
        if (high.iloc[-1] < high.iloc[-2]) and (low.iloc[-1] > low.iloc[-2]):
            bull_pats.append("InsideBar")
            bear_pats.append("InsideBar")

    long_checks = {
        "structure": is_hh_hl,
        "zone": bool((ltp <= sup_20 * 1.05) or (ltp > res_60)),
        "mtf": bool(rsi_d >= 55 and rsi_w >= 55),
        "candle": len(bull_pats) > 0,
        "breakout": bool((ltp > res_60 or close.iloc[-1] > open_p.iloc[-1]) and u_wick_ratio < 0.35),
        "volume": vol_spike,
        "ema_rsi": bool(ltp > e22 > e50 and rsi_d >= 58),
        "rr_check": True,
    }
    weights = {"structure": 15, "zone": 15, "mtf": 15, "candle": 10, "breakout": 15, "volume": 10, "ema_rsi": 10, "rr_check": 10}
    long_score = sum(weights[k] for k, v in long_checks.items() if v)

    short_checks = {
        "structure": is_lh_ll,
        "zone": bool((ltp >= res_20 * 0.95) or (ltp < sup_60)),
        "mtf": bool(rsi_d <= 45 and rsi_w <= 45),
        "candle": len(bear_pats) > 0,
        "breakout": bool((ltp < sup_60 or close.iloc[-1] < open_p.iloc[-1]) and l_wick_ratio < 0.35),
        "volume": vol_spike,
        "ema_rsi": bool(ltp < e22 < e50 and rsi_d <= 42),
        "rr_check": True,
    }
    short_score = sum(weights[k] for k, v in short_checks.items() if v)

    if force_dir == "LONG":
        direction = "LONG"
    elif force_dir == "SHORT":
        direction = "SHORT"
    else:
        direction = "LONG" if long_score >= short_score else "SHORT"

    if direction == "LONG":
        score = long_score
        checks = long_checks
        patterns = bull_pats
        fakeout_risk = bool(u_wick_ratio >= 0.45)
        swing_ref = sup_20 if sup_20 < ltp else (ltp - 1.5 * atr_14)
        sl = round(swing_ref - 0.5 * atr_14, 2)
        risk = max(ltp - sl, atr_14 * 0.5, 0.5)
        t1 = round(ltp + risk, 2)
        t2 = round(ltp + 2 * risk, 2)
        t3 = round(ltp + 3 * risk, 2)
    else:
        score = short_score
        checks = short_checks
        patterns = bear_pats
        fakeout_risk = bool(l_wick_ratio >= 0.45)
        swing_ref = res_20 if res_20 > ltp else (ltp + 1.5 * atr_14)
        sl = round(swing_ref + 0.5 * atr_14, 2)
        risk = max(sl - ltp, atr_14 * 0.5, 0.5)
        t1 = round(ltp - risk, 2)
        t2 = round(ltp - 2 * risk, 2)
        t3 = round(ltp - 3 * risk, 2)

    grade = "A+" if score >= 80 else ("B" if score >= 60 else "Weak")

    return {
        "symbol": symbol,
        "direction": direction,
        "score": score,
        "grade": grade,
        "ltp": round(ltp, 2),
        "entry": round(ltp, 2),
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "swing_ref": round(swing_ref, 2),
        "support": round(sup_20, 2),
        "resistance": round(res_60, 2),
        "atr": round(atr_14, 2),
        "rsi_d": round(rsi_d, 1),
        "rsi_w": round(rsi_w, 1),
        "vol_ratio": round(vol_ratio, 2),
        "patterns": patterns,
        "fakeout_risk": fakeout_risk,
        "checks": checks,
    }


def compute_fno_tech_bias(symbol: str) -> tuple[str, str]:
    df_1d = fetch_ohlcv(symbol, "1d", "2y")
    if df_1d.empty or len(df_1d) < 55:
        return "NEUTRAL", "Insufficient 1D data"

    close = df_1d["Close"]
    c = float(close.iloc[-1])
    e22 = float(close.ewm(span=22, adjust=False).mean().iloc[-1])
    e50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    e200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if len(close) >= 200 else e50
    rsi = float(compute_rsi(close, 14).iloc[-1])

    if c > e22 and c > e50 and rsi >= 52:
        ema_tag = ">22/50/200" if c > e200 else ">22/50"
        return "BULLISH", f"1D RSI {rsi:.1f} | {ema_tag}"
    if c < e22 and c < e50 and rsi <= 48:
        ema_tag = "<22/50/200" if c < e200 else "<22/50"
        return "BEARISH", f"1D RSI {rsi:.1f} | {ema_tag}"
    return "NEUTRAL", f"1D RSI {rsi:.1f} | Mixed EMAs"


def evaluate_flexible_rules(symbol: str, cfg: dict) -> tuple[bool, str, dict]:
    df_1d = fetch_ohlcv(symbol, "1d", "2y")
    if df_1d.empty or len(df_1d) < 35:
        return False, "", {}

    close = df_1d["Close"]
    high = df_1d["High"]
    low = df_1d["Low"]
    vol = df_1d["Volume"]
    c = float(close.iloc[-1])

    swing_mode = cfg.get("swing_mode", "BOTH")
    force_dir = "LONG" if swing_mode == "LONG" else ("SHORT" if swing_mode == "SHORT" else None)
    pa = analyze_swing_price_action(symbol, df_1d=df_1d, force_dir=force_dir)
    if not pa:
        return False, "", {}

    if cfg.get("chk_pa_swing", False):
        min_sc = int(cfg.get("pa_min_score", 60))
        if pa["score"] < min_sc:
            return False, "", {}
    if cfg.get("chk_pa_candle", False) and not pa["patterns"]:
        return False, "", {}
    if cfg.get("chk_no_fakeout", False) and pa["fakeout_risk"]:
        return False, "", {}

    rule_results = []
    tags = [f"{pa['direction']} ({pa['score']}% {pa['grade']})"]
    if pa["patterns"]:
        tags.append(pa["patterns"][0])

    for ema_item in cfg["emas"]:
        if not ema_item["enabled"]:
            continue
        p = max(2, int(ema_item["period"]))
        ema_val = float(close.ewm(span=p, adjust=False).mean().iloc[-1])
        cond = ema_item["cond"]
        ok = (c > ema_val) if cond == "Above" else (c < ema_val)
        rule_results.append(ok)
        if ok:
            tags.append(f"{'>' if cond == 'Above' else '<'}EMA{p}")

    lb = cfg["lookback_bars"]
    if len(df_1d) > lb + 1:
        prev_high = float(high.iloc[-(lb + 1) : -1].max())
        prev_low = float(low.iloc[-(lb + 1) : -1].min())
    else:
        prev_high = float(high.iloc[:-1].max())
        prev_low = float(low.iloc[:-1].min())

    if cfg["chk_breakout"]:
        ok = c > prev_high
        rule_results.append(ok)
        if ok:
            tags.append(f"BO({lb}D)")

    if cfg["chk_about_bo"]:
        ok = (prev_high * 0.98 <= c <= prev_high)
        rule_results.append(ok)
        if ok:
            tags.append(f"NearBO({lb}D)")

    if cfg["chk_tight_consol"]:
        rng_pct = ((prev_high - prev_low) / prev_low * 100) if prev_low > 0 else 999
        ok = (rng_pct <= 15.0) and (c >= prev_low + 0.65 * (prev_high - prev_low))
        rule_results.append(ok)
        if ok:
            tags.append(f"Consol({rng_pct:.1f}%)")

    if cfg["chk_breakdown"]:
        ok = c < prev_low
        rule_results.append(ok)
        if ok:
            tags.append(f"BD({lb}D)")

    if cfg["chk_about_bd"]:
        ok = (prev_low <= c <= prev_low * 1.02)
        rule_results.append(ok)
        if ok:
            tags.append(f"NearBD({lb}D)")

    if cfg["chk_hh_hl"] and len(df_1d) >= 20:
        ok = pa["checks"]["structure"]
        rule_results.append(ok)
        if ok:
            tags.append("HH/HL" if pa["direction"] == "LONG" else "LH/LL")

    if cfg["chk_vol_spike"]:
        v_period = max(2, int(cfg["vol_period"]))
        v_mult = float(cfg["vol_mult"])
        v_avg = float(vol.iloc[-(v_period + 1) : -1].mean()) if len(vol) > v_period else float(vol.mean())
        v_now = float(vol.iloc[-1])
        ok = (v_avg > 0) and (v_now >= v_mult * v_avg)
        rule_results.append(ok)
        if ok:
            tags.append(f"Vol {v_now / v_avg:.1f}x")

    if rule_results:
        passed_core = all(rule_results) if cfg["match_mode"] == "ALL" else any(rule_results)
        if not passed_core:
            return False, "", {}

    rsi_tags = []
    tf_map = [
        ("1H", "60m", "30d", cfg["rsi_1h"]),
        ("1D", "1d", "2y", cfg["rsi_1d"]),
        ("1W", "1wk", "5y", cfg["rsi_1w"]),
        ("1M", "1mo", "15y", cfg["rsi_1m"]),
    ]
    for label, interval, period, rcfg in tf_map:
        if not rcfg["enabled"]:
            continue
        df_tf = df_1d if label == "1D" else fetch_ohlcv(symbol, interval, period)
        if df_tf.empty or len(df_tf) < 16:
            return False, "", {}
        val = float(compute_rsi(df_tf["Close"], 14).iloc[-1])
        if not (rcfg["min"] <= val <= rcfg["max"]):
            return False, "", {}
        rsi_tags.append(f"{label} RSI {val:.1f}")

    summary = " • ".join(tags + rsi_tags)
    return True, summary, pa


# ==============================================================================
# 3. SMART MONEY OI REPORT FETCHER & UNIVERSAL 4-FORMAT PARSER
# ==============================================================================
def extract_op_csv_from_zip(zip_bytes: bytes):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_files = [info for info in zf.infolist() if info.filename.lower().endswith(".csv")]
        if not csv_files:
            return None, None
        preferred = [
            f for f in csv_files
            if os.path.basename(f.filename).lower().startswith(("bhavcopy_nse_fo", "op"))
        ]
        target = max(preferred or csv_files, key=lambda x: x.file_size)
        return zf.read(target.filename), os.path.basename(target.filename)


def fetch_latest_nse_op_bytes(max_lookback_days: int = 7):
    session = requests.Session()
    session.headers.update(NSE_HEADERS)
    today = datetime.date.today()

    for delta in range(max_lookback_days):
        dt = today - datetime.timedelta(days=delta)
        if dt.weekday() >= 5:
            continue
        yyyymmdd = dt.strftime("%Y%m%d")
        ddmmyyyy = dt.strftime("%d%m%Y")
        urls = [
            f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip",
            f"https://nsearchives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
            f"https://archives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
        ]
        for url in urls:
            try:
                resp = session.get(url, timeout=18)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    csv_bytes, fname = extract_op_csv_from_zip(resp.content)
                    if csv_bytes:
                        return csv_bytes, ddmmyyyy, fname
            except Exception:
                continue

    raise RuntimeError(
        "Auto-fetch blocked on this network. Download 'F&O - UDiFF Bhavcopy' or Option Chain CSV, then tap Upload OI ZIP/CSV."
    )


def _parse_nse_option_chain_csv(csv_bytes: bytes, source_name: str = ""):
    text = csv_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if len(lines) < 3 or ("CALLS" not in lines[0].upper() and "STRIKE" not in lines[1].upper()):
        return None

    sym = "NIFTY"
    m_sym = re.search(r"option-chain-[A-Z]+-([A-Z0-9&\-]+?)-", source_name, re.IGNORECASE)
    if m_sym:
        sym = m_sym.group(1).upper()
    elif "BANKNIFTY" in source_name.upper():
        sym = "BANKNIFTY"

    df = pd.read_csv(io.StringIO("\n".join(lines[1:])))
    cols = [str(c).strip().upper() for c in df.columns]
    if "STRIKE" not in cols:
        return None

    strike_idx = cols.index("STRIKE")
    ce_oi_idx = next((i for i in range(strike_idx) if cols[i] == "OI"), None)
    pe_oi_idx = next((i for i in range(len(cols) - 1, strike_idx, -1) if cols[i] == "OI"), None)
    ce_chg_idx = next((i for i in range(strike_idx) if "CHNG IN OI" in cols[i]), None)
    pe_chg_idx = next((i for i in range(len(cols) - 1, strike_idx, -1) if "CHNG IN OI" in cols[i]), None)
    if ce_oi_idx is None or pe_oi_idx is None:
        return None

    def to_num(val):
        s = str(val).replace(",", "").strip()
        return float(s) if s not in ("", "-", "NAN", "None") else 0.0

    rows = []
    exp_dt = pd.Timestamp.today().normalize()
    for _, r in df.iterrows():
        strike_val = to_num(r.iloc[strike_idx])
        if strike_val <= 0:
            continue
        ce_oi = to_num(r.iloc[ce_oi_idx])
        pe_oi = to_num(r.iloc[pe_oi_idx])
        ce_chg = to_num(r.iloc[ce_chg_idx]) if ce_chg_idx is not None else 0.0
        pe_chg = to_num(r.iloc[pe_chg_idx]) if pe_chg_idx is not None else 0.0
        inst = "OPTIDX" if sym in INDICES_LIST else "OPTSTK"
        if ce_oi > 0 or ce_chg != 0:
            rows.append({"INSTRUMENT": inst, "SYMBOL": sym, "EXPIRY": exp_dt, "OPT_TYPE": "CE", "STRIKE": strike_val, "OI_LOTS": ce_oi, "CHG_OI": ce_chg})
        if pe_oi > 0 or pe_chg != 0:
            rows.append({"INSTRUMENT": inst, "SYMBOL": sym, "EXPIRY": exp_dt, "OPT_TYPE": "PE", "STRIKE": strike_val, "OI_LOTS": pe_oi, "CHG_OI": pe_chg})
    return pd.DataFrame(rows)


def parse_op_csv_to_clean_df(csv_bytes: bytes, source_name: str = "") -> pd.DataFrame:
    oc_df = _parse_nse_option_chain_csv(csv_bytes, source_name)
    if oc_df is not None and not oc_df.empty:
        clean_df = oc_df
    else:
        df = pd.read_csv(io.BytesIO(csv_bytes))
        df.columns = [str(c).strip().upper() for c in df.columns]
        col0 = df.columns[0]

        if "CONTRACT" in col0 or df[col0].astype(str).str.contains("OPTIDX|OPTSTK", case=False, na=False).any():
            if len(df) > 1:
                df = df.iloc[:-1].copy()
            oi_col = df.columns[9] if len(df.columns) > 9 else next((c for c in df.columns if "OI" in c), df.columns[-1])
            chg_col = next((c for c in df.columns if "CHG" in c and "OI" in c), None)
            pattern = re.compile(
                r"^(OPTIDX|OPTSTK)\s*([A-Z0-9&\-]+?)\s*(\d{2}-[A-Z]{3}-\d{4})\s*(CE|PE)\s*([\d\.]+)$",
                re.IGNORECASE,
            )
            rows = []
            for _, row in df.iterrows():
                raw = str(row[col0]).strip().upper().replace(" ", "")
                m = pattern.match(raw)
                if not m:
                    continue
                inst, sym, exp_str, opt_type, strike_str = m.groups()
                try:
                    oi_val = float(str(row[oi_col]).replace(",", "").strip())
                    chg_val = float(str(row[chg_col]).replace(",", "").strip()) if chg_col else 0.0
                    strike_val = float(strike_str)
                    exp_dt = pd.to_datetime(exp_str, format="%d-%b-%Y", errors="coerce")
                except Exception:
                    continue
                rows.append({"INSTRUMENT": inst, "SYMBOL": sym, "EXPIRY": exp_dt, "OPT_TYPE": opt_type, "STRIKE": strike_val, "OI_LOTS": oi_val, "CHG_OI": chg_val})
            clean_df = pd.DataFrame(rows)
        else:
            inst_col = next((c for c in df.columns if c in ("FININSTRMTP", "INSTRUMENT")), None)
            sym_col = next((c for c in df.columns if c in ("TCKRSYMB", "SYMBOL")), None)
            exp_col = next((c for c in df.columns if c in ("XPRYDT", "EXPIRY_DT")), None)
            opt_col = next((c for c in df.columns if c in ("OPTNTP", "OPTION_TYP")), None)
            strk_col = next((c for c in df.columns if c in ("STRKPRIC", "STRIKE_PR")), None)
            oi_col = next((c for c in df.columns if c in ("OPNINTRST", "OPEN_INT", "OI_NO_CON")), None)
            chg_col = next((c for c in df.columns if c in ("CHNGINOPNINTRST", "CHG_IN_OI", "CHNG_IN_OI")), None)

            if not all([sym_col, exp_col, opt_col, strk_col, oi_col]):
                raise ValueError(f"Unrecognized CSV columns: {', '.join(df.columns[:8])}")

            clean_df = pd.DataFrame(
                {
                    "INSTRUMENT": df[inst_col].astype(str).str.strip().str.upper() if inst_col else "OPT",
                    "SYMBOL": df[sym_col].astype(str).str.strip().str.upper(),
                    "EXPIRY": pd.to_datetime(df[exp_col], errors="coerce"),
                    "OPT_TYPE": df[opt_col].astype(str).str.strip().str.upper(),
                    "STRIKE": pd.to_numeric(df[strk_col], errors="coerce"),
                    "OI_LOTS": pd.to_numeric(df[oi_col], errors="coerce"),
                    "CHG_OI": pd.to_numeric(df[chg_col], errors="coerce").fillna(0) if chg_col else 0.0,
                }
            )
            clean_df = clean_df[clean_df["OPT_TYPE"].isin(["CE", "PE"])].dropna(subset=["EXPIRY", "STRIKE", "OI_LOTS"])

    if clean_df.empty:
        raise ValueError("No valid Call/Put (CE/PE) option rows found in the file.")

    clean_df["INST_ORDER"] = clean_df["INSTRUMENT"].apply(lambda x: 0 if ("IDX" in x or x == "IDO") else 1)
    clean_df["OPT_ORDER"] = clean_df["OPT_TYPE"].apply(lambda x: 0 if x == "CE" else 1)
    return clean_df.sort_values(
        by=["INST_ORDER", "SYMBOL", "OPT_ORDER", "OI_LOTS"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def build_oi_summary_from_clean(clean_df: pd.DataFrame, target_symbols: list[str], selected_expiry: str = "Earliest (Auto)") -> pd.DataFrame:
    if clean_df.empty:
        return pd.DataFrame()

    unique_syms = clean_df["SYMBOL"].unique().tolist()
    if len(unique_syms) == 1 and unique_syms[0] not in [s.upper() for s in target_symbols]:
        target_symbols = unique_syms + target_symbols

    summary_rows = []
    for sym in [s.upper() for s in target_symbols]:
        sub = clean_df[clean_df["SYMBOL"] == sym]
        if sub.empty:
            continue

        if selected_expiry and selected_expiry != "Earliest (Auto)":
            exp_sub = sub[sub["EXPIRY"].dt.strftime("%d-%b-%Y") == selected_expiry]
            exp_label = selected_expiry
            if exp_sub.empty:
                continue
        else:
            earliest_exp = sub["EXPIRY"].min()
            exp_sub = sub[sub["EXPIRY"] == earliest_exp]
            exp_label = earliest_exp.strftime("%d-%b-%Y") if pd.notnull(earliest_exp) else "-"

        ce_sub = exp_sub[exp_sub["OPT_TYPE"] == "CE"].sort_values("OI_LOTS", ascending=False)
        pe_sub = exp_sub[exp_sub["OPT_TYPE"] == "PE"].sort_values("OI_LOTS", ascending=False)

        max_ce_strike = float(ce_sub.iloc[0]["STRIKE"]) if not ce_sub.empty else None
        max_ce_oi = int(ce_sub.iloc[0]["OI_LOTS"]) if not ce_sub.empty else 0
        max_pe_strike = float(pe_sub.iloc[0]["STRIKE"]) if not pe_sub.empty else None
        max_pe_oi = int(pe_sub.iloc[0]["OI_LOTS"]) if not pe_sub.empty else 0
        pcr = round(max_pe_oi / max_ce_oi, 2) if max_ce_oi > 0 else 0.0
        bias = "Bullish Floor" if pcr > 1.15 else ("Bearish Cap" if pcr < 0.85 else "Range-Bound")

        summary_rows.append(
            {
                "SYMBOL": sym,
                "TYPE": "INDEX" if sym in INDICES_LIST else "STOCK",
                "EXPIRY": exp_label,
                "MAX_CE_STRIKE": max_ce_strike,
                "MAX_CE_OI": max_ce_oi,
                "MAX_PE_STRIKE": max_pe_strike,
                "MAX_PE_OI": max_pe_oi,
                "PCR_WALL": pcr,
                "BIAS": bias,
            }
        )
    return pd.DataFrame(summary_rows)


# ==============================================================================
# 4. THREAD-SAFE CRISP CHART ENGINE (LEFT-SIDE ENTRY / SL / TARGETS)
# ==============================================================================
def fetch_ohlcv(symbol: str, interval: str, period: str, use_cache: bool = True) -> pd.DataFrame:
    ticker = to_yf_ticker(symbol)
    cache_key = (ticker, interval, period)
    if use_cache:
        with _CACHE_LOCK:
            cached = OHLCV_CACHE.get(cache_key)
            if cached is not None:
                return cached

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": period, "interval": interval}
    try:
        resp = get_yf_session().get(url, params=params, timeout=12)
        resp.raise_for_status()
        result = resp.json()["chart"]["result"][0]
        timestamps = result.get("timestamp", [])
        quote = result["indicators"]["quote"][0]
        if not timestamps:
            return pd.DataFrame()
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(timestamps, unit="s"),
                "Open": quote.get("open", []),
                "High": quote.get("high", []),
                "Low": quote.get("low", []),
                "Close": quote.get("close", []),
                "Volume": quote.get("volume", []),
            }
        )
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
        df = df.set_index("Date")
        if use_cache:
            with _CACHE_LOCK:
                if len(OHLCV_CACHE) > 400:
                    OHLCV_CACHE.clear()
                OHLCV_CACHE[cache_key] = df
        return df
    except Exception:
        return pd.DataFrame()


def plot_tf_panel(
    ax_p,
    ax_v,
    df: pd.DataFrame,
    title: str,
    max_bars: int = 120,
    ce_wall=None,
    pe_wall=None,
    ce_oi_val=0,
    pe_oi_val=0,
    oi_profile_df: pd.DataFrame = None,
    ema_periods=(22, 50, 200),
    show_ema=True,
    show_sr=True,
    trade_levels: dict = None,
    dark_mode=True,
):
    bg = "#0f172a" if dark_mode else "#ffffff"
    fg = "#e2e8f0" if dark_mode else "#0f172a"
    grid_c = "#1e293b" if dark_mode else "#e2e8f0"
    up_c, dn_c = "#22c55e", "#ef4444"

    ax_p.set_facecolor(bg)
    ax_v.set_facecolor(bg)

    if df.empty:
        ax_p.text(0.5, 0.5, f"{title}: No data", color=fg, ha="center", va="center", transform=ax_p.transAxes)
        ax_p.set_xticks([])
        ax_v.set_xticks([])
        return

    df_full_close = df["Close"]
    df = df.tail(max_bars).reset_index()
    n = len(df)
    x = np.arange(n)
    o, h, l, c, v = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values, df["Volume"].values

    body_w = 0.66 if n <= 135 else 0.58
    wick_w = 1.05 if n <= 135 else 0.90
    for i in range(n):
        col = up_c if c[i] >= o[i] else dn_c
        ax_p.plot([i, i], [l[i], h[i]], color=col, linewidth=wick_w, zorder=2)
        bh = max(abs(c[i] - o[i]), (h[i] - l[i]) * 0.025 + 1e-6)
        ax_p.add_patch(Rectangle((i - body_w / 2, min(o[i], c[i])), body_w, bh, facecolor=col, edgecolor=col, linewidth=0.4, zorder=3))

    if show_ema:
        ema_colors = ["#38bdf8", "#f59e0b", "#c084fc"]
        for p, col_e in zip(ema_periods, ema_colors):
            if p >= 2 and len(df_full_close) >= min(p, 20):
                e_vals = df_full_close.ewm(span=p, adjust=False).mean().tail(n).values
                ax_p.plot(x, e_vals, color=col_e, linewidth=1.3, label=f"EMA {p}", zorder=4)

    if show_sr and n >= 10:
        sr_win = min(n, 60)
        res_lvl = float(np.max(h[-sr_win:]))
        sup_lvl = float(np.min(l[-sr_win:]))
        ax_p.axhline(res_lvl, color="#fb7185", linestyle="--", linewidth=1.1, alpha=0.8, zorder=4)
        ax_p.axhline(sup_lvl, color="#34d399", linestyle="--", linewidth=1.1, alpha=0.8, zorder=4)
        if not trade_levels:
            ax_p.text(-1.0, res_lvl, f" R: {res_lvl:,.1f} ", color="#ffffff", backgroundcolor="#e11d48", fontsize=7.5, fontweight="bold", ha="left", va="top", zorder=6)
            ax_p.text(-1.0, sup_lvl, f" S: {sup_lvl:,.1f} ", color="#ffffff", backgroundcolor="#059669", fontsize=7.5, fontweight="bold", ha="left", va="bottom", zorder=6)

    # Plot Entry, Stop-Loss & Targets on the LEFT side so right-side candles stay 100% clear
    if trade_levels:
        ent, sl, t1, t2, t3 = trade_levels["entry"], trade_levels["sl"], trade_levels["t1"], trade_levels["t2"], trade_levels["t3"]
        d_tag = trade_levels["direction"]

        cur_ymin, cur_ymax = ax_p.get_ylim()
        new_ymin = min(cur_ymin, sl, t2) * 0.994
        new_ymax = max(cur_ymax, sl, t2) * 1.006
        ax_p.set_ylim(new_ymin, new_ymax)

        x_left = -1.2
        ax_p.axhline(ent, color="#38bdf8", linestyle="-", linewidth=1.3, alpha=0.9, zorder=5)
        ax_p.text(x_left, ent, f" {d_tag} ENT: {ent:,.1f} ", color="#0f172a", backgroundcolor="#38bdf8", fontsize=7.6, fontweight="bold", ha="left", va="center", zorder=7)

        ax_p.axhline(sl, color="#ef4444", linestyle="-", linewidth=1.5, alpha=0.95, zorder=5)
        ax_p.text(x_left, sl, f" SL: {sl:,.1f} ", color="#ffffff", backgroundcolor="#dc2626", fontsize=7.6, fontweight="bold", ha="left", va="center", zorder=7)

        ax_p.axhline(t1, color="#f59e0b", linestyle=":", linewidth=1.2, alpha=0.9, zorder=5)
        ax_p.text(x_left, t1, f" T1(1:1): {t1:,.1f} ", color="#0f172a", backgroundcolor="#fbbf24", fontsize=7.3, fontweight="bold", ha="left", va="center", zorder=7)

        ax_p.axhline(t2, color="#22c55e", linestyle="--", linewidth=1.4, alpha=0.95, zorder=5)
        ax_p.text(x_left, t2, f" T2(1:2): {t2:,.1f} ", color="#ffffff", backgroundcolor="#16a34a", fontsize=7.6, fontweight="bold", ha="left", va="center", zorder=7)

        if new_ymin <= t3 <= new_ymax:
            ax_p.axhline(t3, color="#10b981", linestyle=":", linewidth=1.1, alpha=0.85, zorder=5)
            ax_p.text(x_left, t3, f" T3(1:3): {t3:,.1f} ", color="#ffffff", backgroundcolor="#047857", fontsize=7.1, fontweight="bold", ha="left", va="center", zorder=7)

    y_min, y_max = ax_p.get_ylim()
    if oi_profile_df is not None and not oi_profile_df.empty:
        vis_oi = oi_profile_df[(oi_profile_df["STRIKE"] >= y_min) & (oi_profile_df["STRIKE"] <= y_max)].copy()
        if not vis_oi.empty:
            max_oi = max(float(vis_oi["OI_LOTS"].max()), 1.0)
            bar_h = (y_max - y_min) * 0.016
            max_bar_w = max(n * 0.22, 8.0)

            ce_vis = vis_oi[vis_oi["OPT_TYPE"] == "CE"].sort_values("OI_LOTS", ascending=False)
            pe_vis = vis_oi[vis_oi["OPT_TYPE"] == "PE"].sort_values("OI_LOTS", ascending=False)
            top_ce_strikes = set(ce_vis.head(3)["STRIKE"].tolist())
            top_pe_strikes = set(pe_vis.head(3)["STRIKE"].tolist())

            for _, row in ce_vis.iterrows():
                st, oi_v = float(row["STRIKE"]), float(row["OI_LOTS"])
                bw = (oi_v / max_oi) * max_bar_w
                ax_p.barh(st + bar_h * 0.45, bw, height=bar_h, left=-1, color="#ef4444", alpha=0.45, zorder=1)
                if st in top_ce_strikes and st != ce_wall:
                    ax_p.text(-0.6 + bw, st + bar_h * 0.45, f" CE {fmt_oi(oi_v)}", color="#fca5a5", fontsize=7.0, va="center", ha="left", zorder=5)

            for _, row in pe_vis.iterrows():
                st, oi_v = float(row["STRIKE"]), float(row["OI_LOTS"])
                bw = (oi_v / max_oi) * max_bar_w
                ax_p.barh(st - bar_h * 0.45, bw, height=bar_h, left=-1, color="#22c55e", alpha=0.45, zorder=1)
                if st in top_pe_strikes and st != pe_wall:
                    ax_p.text(-0.6 + bw, st - bar_h * 0.45, f" PE {fmt_oi(oi_v)}", color="#86efac", fontsize=7.0, va="center", ha="left", zorder=5)

    if ce_wall and ce_wall > 0:
        ax_p.axhline(ce_wall, color="#f43f5e", linestyle=":", linewidth=1.6, zorder=5)
        ce_lbl = f" MAX CE: {ce_wall:,.0f} ({fmt_oi(ce_oi_val)}) " if ce_oi_val else f" MAX CE: {ce_wall:,.0f} "
        ax_p.text(0, ce_wall, ce_lbl, color="#ffffff", backgroundcolor="#be123c", fontsize=8.0, fontweight="bold", ha="left", va="bottom", zorder=6)
    if pe_wall and pe_wall > 0:
        ax_p.axhline(pe_wall, color="#10b981", linestyle=":", linewidth=1.6, zorder=5)
        pe_lbl = f" MAX PE: {pe_wall:,.0f} ({fmt_oi(pe_oi_val)}) " if pe_oi_val else f" MAX PE: {pe_wall:,.0f} "
        ax_p.text(0, pe_wall, pe_lbl, color="#ffffff", backgroundcolor="#047857", fontsize=8.0, fontweight="bold", ha="left", va="top", zorder=6)

    ax_p.set_title(f"{title}  |  LTP: {c[-1]:,.2f}", color=fg, fontsize=10.5, fontweight="bold", loc="left", pad=4)
    ax_p.grid(True, color=grid_c, linewidth=0.5, alpha=0.8)
    ax_p.tick_params(colors=fg, labelsize=8.5)
    ax_p.yaxis.tick_right()
    ax_p.set_xlim(-1.5, n + 2.5)
    ax_p.set_xticklabels([])

    v_cols = [up_c if c[i] >= o[i] else dn_c for i in range(n)]
    if np.nanmax(v) > 0:
        ax_v.bar(x, v, width=body_w, color=v_cols, alpha=0.84, zorder=2)
        ax_v.plot(x, pd.Series(v).rolling(20, min_periods=1).mean(), color="#fbbf24", linewidth=1.1, zorder=3)
        ax_v.set_ylabel("Vol", color=fg, fontsize=7.5)
    else:
        ax_v.text(0.5, 0.5, "Index volume N/A on Yahoo feed", color="#94a3b8", fontsize=7.5, ha="center", va="center", transform=ax_v.transAxes)

    ax_v.grid(True, color=grid_c, linewidth=0.4, alpha=0.6)
    ax_v.tick_params(colors=fg, labelsize=7.5)
    ax_v.yaxis.tick_right()
    ax_v.set_xlim(-1.5, n + 2.5)

    date_col = df.columns[0]
    ticks = np.linspace(0, n - 1, min(6, n), dtype=int)
    labels = [
        df[date_col].iloc[p].strftime("%d %b %H:%M" if "1H" in title else "%d %b %y")
        if hasattr(df[date_col].iloc[p], "strftime") else str(df[date_col].iloc[p])[:10]
        for p in ticks
    ]
    ax_v.set_xticks(ticks)
    ax_v.set_xticklabels(labels, fontsize=7.5, color=fg)


def generate_chart_png_bytes(
    symbol: str,
    ce_wall=None,
    pe_wall=None,
    ce_oi_val=0,
    pe_oi_val=0,
    oi_profile_df: pd.DataFrame = None,
    include_monthly=False,
    ema_periods=(22, 50, 200),
    show_ema=True,
    show_sr=True,
    trade_levels: dict = None,
    show_levels=True,
    dark_mode=True,
) -> bytes:
    tfs = [
        ("1H (Hourly + Vol)", "60m", "30d", 80),
        ("1D (Daily + Entry/SL/Target)", "1d", "2y", 125),
        ("1W (Weekly + Vol)", "1wk", "5y", 120),
    ]
    if include_monthly:
        tfs.append(("1M (Monthly + Vol)", "1mo", "15y", 110))

    with ThreadPoolExecutor(max_workers=len(tfs)) as ex:
        dfs = list(ex.map(lambda item: fetch_ohlcv(symbol, item[1], item[2]), tfs))

    ratios = []
    for _ in tfs:
        ratios.extend([3.3, 1.0])

    bg = "#0f172a" if dark_mode else "#ffffff"
    fig = Figure(figsize=(10.5, 3.9 * len(tfs)), dpi=115, facecolor=bg)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(nrows=len(tfs) * 2, ncols=1, height_ratios=ratios, hspace=0.25)

    lvl_txt = ""
    if show_levels and trade_levels:
        lvl_txt = (
            f"  |  {trade_levels['direction']} ({trade_levels['score']}%)  •  "
            f"ENT: {trade_levels['entry']:,.1f}  •  SL: {trade_levels['sl']:,.1f}  •  T2: {trade_levels['t2']:,.1f}"
        )
    oi_txt = f"  |  PE: {pe_wall:,.0f} • CE: {ce_wall:,.0f}" if (ce_wall or pe_wall) else ""
    fig.suptitle(f"{symbol.upper()}{lvl_txt}{oi_txt}", color="#f8fafc" if dark_mode else "#0f172a", fontsize=11, fontweight="bold", y=0.995)

    for idx, ((label, _, _, max_bars), df) in enumerate(zip(tfs, dfs)):
        ax_p = fig.add_subplot(gs[idx * 2, 0])
        ax_v = fig.add_subplot(gs[idx * 2 + 1, 0])
        panel_levels = trade_levels if (show_levels and idx == 1) else None
        plot_tf_panel(
            ax_p, ax_v, df, label,
            max_bars=max_bars, ce_wall=ce_wall, pe_wall=pe_wall,
            ce_oi_val=ce_oi_val, pe_oi_val=pe_oi_val,
            oi_profile_df=oi_profile_df, ema_periods=ema_periods,
            show_ema=show_ema, show_sr=show_sr,
            trade_levels=panel_levels, dark_mode=dark_mode,
        )

    fig.subplots_adjust(left=0.035, right=0.91, top=0.95, bottom=0.035)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, facecolor=bg)
    return buf.getvalue()


def generate_oi_bar_chart_png(
    symbol: str,
    full_df: pd.DataFrame,
    selected_expiry: str,
    strikes_above: int = 5,
    strikes_below: int = 5,
    dark_mode: bool = True,
) -> bytes:
    sub = full_df[full_df["SYMBOL"] == symbol.upper()].copy()
    if sub.empty:
        raise ValueError(f"No OI data found for {symbol}.")

    if selected_expiry and selected_expiry != "Earliest (Auto)":
        sub = sub[sub["EXPIRY"].dt.strftime("%d-%b-%Y") == selected_expiry]
    else:
        earliest = sub["EXPIRY"].min()
        sub = sub[sub["EXPIRY"] == earliest]
        selected_expiry = earliest.strftime("%d-%b-%Y") if pd.notnull(earliest) else "-"

    if sub.empty:
        raise ValueError(f"No OI rows for {symbol} on expiry {selected_expiry}.")

    spot_df = fetch_ohlcv(symbol, "1d", "5d")
    spot_price = float(spot_df["Close"].iloc[-1]) if not spot_df.empty else float(sub["STRIKE"].median())

    all_strikes = sorted(sub["STRIKE"].unique())
    atm_idx = int(np.argmin([abs(s - spot_price) for s in all_strikes]))
    low_i = max(0, atm_idx - max(1, strikes_below))
    high_i = min(len(all_strikes), atm_idx + max(1, strikes_above) + 1)
    win_strikes = all_strikes[low_i:high_i]

    ce_oi, pe_oi, ce_chg, pe_chg = [], [], [], []
    for st in win_strikes:
        ce_row = sub[(sub["STRIKE"] == st) & (sub["OPT_TYPE"] == "CE")]
        pe_row = sub[(sub["STRIKE"] == st) & (sub["OPT_TYPE"] == "PE")]
        ce_oi.append(float(ce_row["OI_LOTS"].sum()) if not ce_row.empty else 0.0)
        pe_oi.append(float(pe_row["OI_LOTS"].sum()) if not pe_row.empty else 0.0)
        ce_chg.append(float(ce_row["CHG_OI"].sum()) if ("CHG_OI" in sub.columns and not ce_row.empty) else 0.0)
        pe_chg.append(float(pe_row["CHG_OI"].sum()) if ("CHG_OI" in sub.columns and not pe_row.empty) else 0.0)

    bg = "#0f172a" if dark_mode else "#ffffff"
    fg = "#e2e8f0" if dark_mode else "#0f172a"
    grid_c = "#1e293b" if dark_mode else "#e2e8f0"

    fig = Figure(figsize=(10.0, 6.8), dpi=120, facecolor=bg)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)

    x = np.arange(len(win_strikes))
    w = 0.36
    atm_pos = win_strikes.index(all_strikes[atm_idx])

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.grid(True, color=grid_c, linewidth=0.5, alpha=0.8)
        ax.tick_params(colors=fg, labelsize=8.5)
        ax.axvline(atm_pos, color="#fbbf24", linestyle="--", linewidth=1.2, label=f"Spot ~{spot_price:,.1f}")

    ax1.bar(x - w / 2, ce_oi, width=w, color="#ef4444", label="Call (CE) OI")
    ax1.bar(x + w / 2, pe_oi, width=w, color="#22c55e", label="Put (PE) OI")
    ax1.set_title(
        f"{symbol.upper()}  |  Expiry: {selected_expiry}  |  Spot: {spot_price:,.2f}  (-{strikes_below}/+{strikes_above} Strikes)",
        color=fg, fontsize=11, fontweight="bold", loc="left",
    )
    ax1.set_ylabel("Open Interest", color=fg, fontsize=9)
    ax1.legend(loc="upper right", fontsize=8, facecolor=bg, labelcolor=fg)

    ax2.bar(x - w / 2, ce_chg, width=w, color="#f43f5e", label="Call (CE) Chg OI")
    ax2.bar(x + w / 2, pe_chg, width=w, color="#10b981", label="Put (PE) Chg OI")
    ax2.axhline(0, color="#94a3b8", linewidth=0.8)
    ax2.set_title("Change in Open Interest (Fresh Writing vs Unwinding)", color=fg, fontsize=10, fontweight="bold", loc="left")
    ax2.set_ylabel("Chg in OI", color=fg, fontsize=9)
    ax2.legend(loc="upper right", fontsize=8, facecolor=bg, labelcolor=fg)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s:,.0f}" for s in win_strikes], rotation=45, ha="right", color=fg, fontsize=8.5)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, facecolor=bg)
    return buf.getvalue()


# ==============================================================================
# 5. FLET MOBILE-SAFE UI (ALL BUTTONS VISIBLE + WORKING PREVIEW + PA SCANNER)
# ==============================================================================
def main(page: ft.Page):
    page.title = "NSE Trending OI"
    page.theme_mode = ft.ThemeMode.DARK
    page.padding = 10
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "oi_summary_df": pd.DataFrame(),
        "oi_full_df": pd.DataFrame(),
        "oi_tech_map": {},
        "oi_date": datetime.date.today().strftime("%d%m%Y"),
        "export_dir": get_default_export_dir(),
        "dark_chart": True,
        "include_monthly": False,
        "show_ema": True,
        "show_sr": True,
        "show_levels": True,
        "scan_matches": [],
        "pa_cache": {},
        "chart_cache": {},
        "feed_refs": {},
        "review_mode": "feed",
        "current_idx": 0,
        "shortlisted": {},
        "ignored": set(),
        "current_png": None,
        "current_symbol": None,
        "stop_scan": False,
        "is_scanning": False,
        "stop_pa_scan": False,
        "is_pa_scanning": False,
        "last_trade_plan": "",
    }

    chart_executor = ThreadPoolExecutor(max_workers=3)

    def make_chart_image(b64: str) -> ft.Image:
        # No border_radius (prevents Android Flet grey-box bug)
        w = min(int(page.width - 36), 900) if page.width else 350
        return ft.Image(
            src_base64=b64,
            width=w,
            fit=ft.ImageFit.FIT_WIDTH,
            gapless_playback=True,
        )

    # --- Quick Help Dialog ---
    help_dialog = ft.AlertDialog(
        title=ft.Text("Quick App Guide (Button Meanings)", weight=ft.FontWeight.BOLD, size=16),
        content=ft.Column(
            scroll=ft.ScrollMode.AUTO,
            height=340,
            spacing=8,
            controls=[
                ft.Text("1. Screener Tab:", weight=ft.FontWeight.BOLD, color=ft.Colors.CYAN_300),
                ft.Text("• Run Stock Scan: Scans selected NIFTY list for Long & Short setups.\n• Entry/SL Lines: Draws Entry, Stop-Loss & Targets on the LEFT side of 1D chart.\n• Scroll All Charts: View all matched stock charts stacked one below another.\n• One-by-One View: Flip through matched charts one at a time.\n• Export PDF & PNGs: Saves all selected charts as PDF + PNG images.", size=12),
                ft.Text("2. Smart OI Tab:", weight=ft.FontWeight.BOLD, color=ft.Colors.AMBER_300),
                ft.Text("• Auto-Fetch NSE OI: Downloads latest NSE F&O Bhavcopy.\n• Upload OI ZIP/CSV: Load local NSE Option Chain CSV or ZIP.\n• Check Bull/Bear Bias: Tags F&O stocks as Bullish/Bearish.\n• Price + OI Chart / OI Bar Chart: Visualizes OI walls & changes.", size=12),
                ft.Text("3. Swing PA Tab:", weight=ft.FontWeight.BOLD, color=ft.Colors.PURPLE_300),
                ft.Text("• Scan Price Action: Directly scans NIFTY 500 / ALL NSE for Long & Short swing setups.\n• Tap any matched stock chip to auto-fill its 8-Point Checklist & ATR Risk Plan.\n• Save Trade Plan (.TXT): Saves your complete plan to Downloads.", size=12),
            ],
        ),
        actions=[ft.TextButton("Got it", on_click=lambda _: page.close(help_dialog))],
    )

    matched_header = ft.Text("Matched Stocks (Tap chip for One-by-One, or scroll All Charts below):", size=12, weight=ft.FontWeight.BOLD, color=ft.Colors.CYAN_300, visible=False)
    matched_chips_row = ft.Row(wrap=True, spacing=6, run_spacing=6)

    chart_status = ft.Text(f"Export Folder: {state['export_dir']}", size=11, color=ft.Colors.BLUE_GREY_300)
    flip_chart_holder = ft.Container(alignment=ft.alignment.center)
    chart_loader = ft.ProgressRing(visible=False, width=22, height=22)
    shortlist_badge = ft.Text("Selected for PDF: 0", size=12, weight=ft.FontWeight.BOLD, color=ft.Colors.GREEN_300)

    feed_column = ft.Column(spacing=12, visible=True)
    flip_container = ft.Column(spacing=8, visible=False)

    # ==========================================================================
    # VIEW 3: SWING PRICE ACTION SCANNER + 8-POINT CHECKLIST & RISK CALCULATOR
    # ==========================================================================
    pa_uni_dd = ft.Dropdown(
        label="PA Scan List",
        value="NIFTY 500",
        text_size=12,
        expand=True,
        options=[
            ft.dropdown.Option("NIFTY 50"),
            ft.dropdown.Option("NIFTY 100"),
            ft.dropdown.Option("NIFTY MIDCAP 150"),
            ft.dropdown.Option("NIFTY SMALLCAP 250"),
            ft.dropdown.Option("NIFTY 500"),
            ft.dropdown.Option("NIFTY 750"),
            ft.dropdown.Option("ALL NSE"),
        ],
    )
    pa_bias_dd = ft.Dropdown(
        label="Bias",
        value="BOTH",
        text_size=12,
        width=115,
        options=[
            ft.dropdown.Option("BOTH", "Long & Short"),
            ft.dropdown.Option("LONG", "Long Only"),
            ft.dropdown.Option("SHORT", "Short Only"),
        ],
    )
    pa_start_tf = ft.TextField(label="Start #", value="1", width=70, text_size=12)
    pa_batch_tf = ft.TextField(label="Batch", value="30", width=70, text_size=12)
    pa_min_sc_tf = ft.TextField(label="Min Score%", value="60", width=88, text_size=12)
    pa_scan_progress = ft.ProgressBar(value=0, visible=False)
    pa_scan_status = ft.Text("Tap 'Scan Price Action' to auto-find Long & Short setups from NIFTY 500 / ALL NSE.", size=11.5, color=ft.Colors.AMBER_300)
    pa_matched_chips = ft.Row(wrap=True, spacing=6, run_spacing=6)
    pa_stop_btn = ft.OutlinedButton("Stop PA Scan", icon=ft.Icons.STOP, visible=False, on_click=lambda _: state.update({"stop_pa_scan": True}))

    cl_symbol_tf = ft.TextField(label="Selected Stock", value="RELIANCE", width=130, text_size=12)
    cl_dir_dd = ft.Dropdown(
        label="Direction",
        value="Long (Buy)",
        width=130,
        text_size=12,
        options=[ft.dropdown.Option("Long (Buy)"), ft.dropdown.Option("Short (Sell)")],
    )
    cl_status = ft.Text("Tap any scanned stock chip above, or type a stock & tap 'Analyze Stock'.", size=11.5, color=ft.Colors.CYAN_300)
    cl_loader = ft.ProgressRing(visible=False, width=18, height=18)

    checklist_defs = [
        ("structure", "1. Market Structure: Daily HH-HL (Long) / LH-LL (Short)", 15),
        ("zone", "2. Key Zone: At Support/Demand or Resistance/Supply", 15),
        ("mtf", "3. Multi-TF: Weekly & Daily RSI Aligned", 15),
        ("candle", "4. Candlestick: Hammer / ShootingStar / Engulfing / Marubozu", 10),
        ("breakout", "5. Breakout vs Fakeout: Solid Close (No Long Wick)", 15),
        ("volume", "6. Volume & Smart Money: Volume >= 1.5x 20D Avg", 10),
        ("ema_rsi", "7. Trend & Momentum: EMA 22/50 Aligned + RSI", 10),
        ("rr_check", "8. Risk-Reward: Min 1:2 R:R before Major Zone", 10),
    ]

    cl_boxes = {}
    verdict_title = ft.Text("Setup Score: 0% — NO TRADE", size=14.5, weight=ft.FontWeight.BOLD, color="#ef4444")
    verdict_sub = ft.Text("Scan above or tap 'Analyze Stock' to auto-score.", size=11.5, color="#cbd5e1")
    verdict_card = ft.Container(
        padding=10,
        border_radius=10,
        bgcolor="#450a0a",
        border=ft.border.all(1, "#ef4444"),
        content=ft.Column([verdict_title, verdict_sub], spacing=3),
    )

    def update_cl_score(e=None):
        score = sum(w for k, _, w in checklist_defs if cl_boxes[k].value)
        if score >= 80:
            verdict_title.value = f"Setup Score: {score}% — A+ HIGH PROBABILITY"
            verdict_title.color = "#22c55e"
            verdict_sub.value = "Strong Price Action setup. Full position size allowed per risk plan."
            verdict_card.bgcolor = "#052e16"
            verdict_card.border = ft.border.all(1, "#22c55e")
        elif score >= 60:
            verdict_title.value = f"Setup Score: {score}% — B GRADE (CAUTION)"
            verdict_title.color = "#f59e0b"
            verdict_sub.value = "Moderate setup. Wait for Retest or take 50% quantity only."
            verdict_card.bgcolor = "#451a03"
            verdict_card.border = ft.border.all(1, "#f59e0b")
        else:
            verdict_title.value = f"Setup Score: {score}% — AVOID / FAKEOUT RISK"
            verdict_title.color = "#ef4444"
            verdict_sub.value = "Weak setup or Trap risk. Skip this trade."
            verdict_card.bgcolor = "#450a0a"
            verdict_card.border = ft.border.all(1, "#ef4444")
        page.update()

    # Mobile-safe wrapped checkboxes (prevents right-side text clipping)
    cl_controls = []
    for key, lbl, wt in checklist_defs:
        cb = ft.Checkbox(value=False, on_change=update_cl_score)
        cl_boxes[key] = cb
        cl_controls.append(
            ft.Row(
                [cb, ft.Text(f"{lbl} ({wt}%)", size=12, expand=True)],
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=4,
            )
        )

    rm_capital = ft.TextField(label="Total Capital (₹)", value="100000", width=118, text_size=12)
    rm_risk_pct = ft.TextField(label="Risk %", value="1.0", width=78, text_size=12)
    rm_entry = ft.TextField(label="Entry Price (₹)", value="500", width=110, text_size=12)
    rm_support = ft.TextField(label="Swing Low/High", value="485", width=115, text_size=12)
    rm_atr = ft.TextField(label="ATR(14)", value="10", width=85, text_size=12)
    rm_atr_mult = ft.Dropdown(
        label="SL ATR Buffer",
        value="0.5",
        width=115,
        text_size=12,
        options=[
            ft.dropdown.Option("0.0", "0x Exact"),
            ft.dropdown.Option("0.5", "0.5x ATR"),
            ft.dropdown.Option("1.0", "1.0x ATR"),
        ],
    )

    rm_output = ft.Text("Tap 'Calculate Qty & Targets' to get exact share count, Smart SL & 1:1 / 1:2 / 1:3 Targets.", size=12, color="#e2e8f0")

    def calculate_swing_risk(e=None):
        try:
            cap = float(rm_capital.value or 100000)
            rpct = float(rm_risk_pct.value or 1.0)
            entry = float(rm_entry.value)
            sup = float(rm_support.value)
            atr = float(rm_atr.value or 0)
            mult = float(rm_atr_mult.value or 0.5)
            is_long = (cl_dir_dd.value == "Long (Buy)")

            max_risk = cap * (rpct / 100.0)
            smart_sl = (sup - atr * mult) if is_long else (sup + atr * mult)
            rps = (entry - smart_sl) if is_long else (smart_sl - entry)
            if rps <= 0:
                rm_output.value = "Error: For Long, Stop-Loss must be below Entry (above for Short)."
                page.update()
                return

            qty = math.floor(max_risk / rps)
            cap_req = qty * entry
            t1 = entry + rps if is_long else entry - rps
            t2 = entry + 2 * rps if is_long else entry - 2 * rps
            t3 = entry + 3 * rps if is_long else entry - 3 * rps

            plan = (
                f"Stock: {cl_symbol_tf.value.upper()} ({cl_dir_dd.value})\n"
                f"{verdict_title.value}\n"
                f"--------------------------------------\n"
                f"• Max Risk ({rpct}%): ₹{max_risk:,.0f}\n"
                f"• Smart SL ({mult}x ATR Buffer): ₹{smart_sl:,.2f}\n"
                f"• Risk / Share: ₹{rps:,.2f}\n"
                f"• Exact Quantity: {qty} Shares (Cap: ₹{cap_req:,.0f})\n"
                f"--------------------------------------\n"
                f"1:1 Break-Even: ₹{t1:,.2f} (Move SL to Entry)\n"
                f"1:2 Target (Book 50%): ₹{t2:,.2f} (+₹{qty * rps * 2:,.0f})\n"
                f"1:3 Trail (20 EMA): ₹{t3:,.2f} (+₹{qty * rps * 3:,.0f})"
            )
            rm_output.value = plan
            state["last_trade_plan"] = plan
            page.update()
        except Exception as ex:
            rm_output.value = f"Input Error: {ex}"
            page.update()

    def apply_pa_to_checklist(res: dict):
        cl_symbol_tf.value = res["symbol"]
        cl_dir_dd.value = "Long (Buy)" if res["direction"] == "LONG" else "Short (Sell)"
        rm_entry.value = str(res["entry"])
        rm_support.value = str(res["swing_ref"])
        rm_atr.value = str(res["atr"])
        for k, v in res["checks"].items():
            if k in cl_boxes:
                cl_boxes[k].value = v
        pat_str = ", ".join(res["patterns"]) if res["patterns"] else "None"
        cl_status.value = (
            f"{res['symbol']} ({res['direction']}) | LTP: ₹{res['ltp']} | SL: ₹{res['sl']} | T2: ₹{res['t2']} | "
            f"1D/1W RSI: {res['rsi_d']}/{res['rsi_w']} | Vol: {res['vol_ratio']}x | Candle: {pat_str}"
        )
        update_cl_score()
        calculate_swing_risk()

    def auto_analyze_checklist_symbol(sym: str, also_show_chart: bool = False):
        sym = sym.strip().upper()
        if not sym:
            return
        if sym in state["pa_cache"]:
            apply_pa_to_checklist(state["pa_cache"][sym])
            if also_show_chart:
                show_chart(sym, note=f"{state['pa_cache'][sym]['direction']} {state['pa_cache'][sym]['score']}%")
            return
        cl_symbol_tf.value = sym
        cl_loader.visible = True
        cl_status.value = f"Analyzing Price Action & ATR(14) for {sym}..."
        page.update()

        def worker():
            try:
                res = analyze_swing_price_action(sym)
                if not res:
                    raise ValueError("Insufficient data")
                state["pa_cache"][sym] = res
                with _UI_LOCK:
                    apply_pa_to_checklist(res)
                if also_show_chart:
                    show_chart(sym, note=f"{res['direction']} {res['score']}%")
            except Exception as ex:
                with _UI_LOCK:
                    cl_status.value = f"Analyze Error ({sym}): {ex}"
            finally:
                with _UI_LOCK:
                    cl_loader.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_run_pa_tab_scan(e):
        if state["is_pa_scanning"]:
            return
        state["is_pa_scanning"] = True
        state["stop_pa_scan"] = False
        pa_matched_chips.controls.clear()
        pa_scan_progress.value = 0
        pa_scan_progress.visible = True
        pa_stop_btn.visible = True
        pa_scan_status.value = f"Fetching {pa_uni_dd.value}..."
        page.update()

        def worker():
            try:
                all_syms = fetch_universe_symbols(pa_uni_dd.value)
                start_i = max(0, int(pa_start_tf.value or 1) - 1)
                b_size = max(1, int(pa_batch_tf.value or 30))
                min_sc = int(pa_min_sc_tf.value or 60)
                bias_mode = pa_bias_dd.value
                force_dir = "LONG" if bias_mode == "LONG" else ("SHORT" if bias_mode == "SHORT" else None)

                batch = all_syms[start_i : start_i + b_size]
                total = len(batch)
                done = 0
                found = 0

                with ThreadPoolExecutor(max_workers=6) as ex:
                    fmap = {ex.submit(analyze_swing_price_action, s, None, None, force_dir): s for s in batch}
                    for fut in as_completed(fmap):
                        if state["stop_pa_scan"]:
                            for f in fmap:
                                f.cancel()
                            break
                        s = fmap[fut]
                        done += 1
                        try:
                            res = fut.result()
                        except Exception:
                            res = {}

                        if res and res["score"] >= min_sc and not res["fakeout_risk"]:
                            found += 1
                            state["pa_cache"][s] = res
                            is_l = (res["direction"] == "LONG")
                            chip_bg = "#15803d" if is_l else "#b91c1c"
                            ico = "▲" if is_l else "▼"
                            with _UI_LOCK:
                                pa_matched_chips.controls.append(
                                    ft.ElevatedButton(
                                        f"{ico} {s} ({res['score']}%)",
                                        bgcolor=chip_bg,
                                        color=ft.Colors.WHITE,
                                        height=32,
                                        style=ft.ButtonStyle(padding=ft.padding.symmetric(horizontal=9, vertical=0)),
                                        on_click=lambda ev, sym=s: auto_analyze_checklist_symbol(sym, also_show_chart=True),
                                    )
                                )
                                if found == 1:
                                    apply_pa_to_checklist(res)

                        with _UI_LOCK:
                            pa_scan_progress.value = done / max(total, 1)
                            pa_scan_status.value = f"PA Scan: {done}/{total} • {found} setups found (Tap any stock below)"
                            page.update()

                with _UI_LOCK:
                    pa_scan_status.value = f"Done! {found} Price Action setups found in {pa_uni_dd.value}. Tap any stock to view Checklist & Chart."
            except Exception as ex:
                with _UI_LOCK:
                    pa_scan_status.value = f"PA Scan error: {ex}"
            finally:
                state["is_pa_scanning"] = False
                with _UI_LOCK:
                    pa_scan_progress.visible = False
                    pa_stop_btn.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def send_to_checklist(sym: str):
        switch_mode("checklist")
        auto_analyze_checklist_symbol(sym)

    def on_save_trade_plan(e):
        if not state["last_trade_plan"]:
            calculate_swing_risk()
        if not state["last_trade_plan"]:
            return
        try:
            out_dir = state["export_dir"]
            os.makedirs(out_dir, exist_ok=True)
            ts = datetime.datetime.now().strftime("%d%m%Y_%H%M")
            sym_clean = cl_symbol_tf.value.strip().upper().replace(".NS", "")
            fpath = os.path.join(out_dir, f"SwingPlan_{sym_clean}_{ts}.txt")
            checked = [f"[x] {lbl}" for k, lbl, _ in checklist_defs if cl_boxes[k].value]
            with open(fpath, "w", encoding="utf-8") as f:
                f.write("=== NSE TRENDING OI — SWING TRADE PLAN ===\n")
                f.write(state["last_trade_plan"] + "\n\n")
                f.write("Confirmed Price Action Rules:\n")
                f.write("\n".join(checked) if checked else "None checked")
            cl_status.value = f"Saved Trade Plan: {fpath}"
        except Exception as ex:
            cl_status.value = f"Save error: {ex}"
        page.update()

    def on_reset_cl(e):
        for cb in cl_boxes.values():
            cb.value = False
        update_cl_score()

    checklist_view = ft.Column(
        visible=False,
        spacing=8,
        controls=[
            ft.Container(
                bgcolor="#111827",
                border=ft.border.all(1, "#334155"),
                border_radius=10,
                padding=8,
                content=ft.Column(
                    [
                        ft.Text("Auto Price Action Scanner (NIFTY 500 / ALL NSE)", size=13.5, weight=ft.FontWeight.BOLD, color=ft.Colors.AMBER_300),
                        ft.Row([pa_uni_dd, pa_bias_dd], spacing=6),
                        ft.Row([pa_start_tf, pa_batch_tf, pa_min_sc_tf], wrap=True, spacing=6),
                        ft.Row(
                            [
                                ft.ElevatedButton(
                                    "Scan Price Action",
                                    icon=ft.Icons.BOLT,
                                    bgcolor="#7c3aed",
                                    color=ft.Colors.WHITE,
                                    on_click=on_run_pa_tab_scan,
                                ),
                                pa_stop_btn,
                            ],
                            wrap=True,
                            spacing=6,
                        ),
                        pa_scan_progress,
                        pa_scan_status,
                        pa_matched_chips,
                    ],
                    spacing=6,
                ),
            ),
            ft.Row(
                [
                    cl_symbol_tf,
                    cl_dir_dd,
                    ft.ElevatedButton(
                        "Analyze Stock",
                        icon=ft.Icons.AUTO_FIX_HIGH,
                        bgcolor="#2563eb",
                        color=ft.Colors.WHITE,
                        on_click=lambda _: auto_analyze_checklist_symbol(cl_symbol_tf.value, also_show_chart=True),
                    ),
                    cl_loader,
                ],
                wrap=True,
                spacing=6,
            ),
            cl_status,
            verdict_card,
            ft.Container(
                bgcolor="#111827",
                border=ft.border.all(1, "#1e293b"),
                border_radius=10,
                padding=8,
                content=ft.Column(cl_controls, spacing=4),
            ),
            ft.Row([ft.OutlinedButton("Reset All Ticks", on_click=on_reset_cl)]),
            ft.Divider(),
            ft.Text("Smart ATR Stop-Loss & Position Sizing", size=14, weight=ft.FontWeight.BOLD, color=ft.Colors.CYAN_300),
            ft.Row([rm_capital, rm_risk_pct, rm_entry], wrap=True, spacing=6),
            ft.Row([rm_support, rm_atr, rm_atr_mult], wrap=True, spacing=6),
            ft.Row(
                [
                    ft.ElevatedButton(
                        "Calculate Qty & Targets",
                        icon=ft.Icons.CALCULATE,
                        bgcolor="#2563eb",
                        color=ft.Colors.WHITE,
                        on_click=calculate_swing_risk,
                    ),
                    ft.ElevatedButton(
                        "Save Trade Plan (.TXT)",
                        icon=ft.Icons.SAVE,
                        bgcolor="#15803d",
                        color=ft.Colors.WHITE,
                        on_click=on_save_trade_plan,
                    ),
                ],
                wrap=True,
                spacing=8,
            ),
            ft.Container(bgcolor="#1e293b", border_radius=10, padding=10, content=rm_output),
        ],
    )

    def get_active_ema_periods():
        try:
            return (
                int(ema1_period.value or 22),
                int(ema2_period.value or 50),
                int(ema3_period.value or 200),
            )
        except Exception:
            return (22, 50, 200)

    def get_symbol_oi_profile(symbol: str, selected_expiry: str = "Earliest (Auto)") -> pd.DataFrame:
        full_df = state["oi_full_df"]
        if full_df.empty:
            return pd.DataFrame()
        sub = full_df[full_df["SYMBOL"] == symbol.upper()]
        if sub.empty:
            return pd.DataFrame()
        if selected_expiry and selected_expiry != "Earliest (Auto)":
            return sub[sub["EXPIRY"].dt.strftime("%d-%b-%Y") == selected_expiry]
        earliest = sub["EXPIRY"].min()
        return sub[sub["EXPIRY"] == earliest]

    def get_oi_walls_for_symbol(symbol: str):
        if not state["oi_summary_df"].empty:
            m = state["oi_summary_df"][state["oi_summary_df"]["SYMBOL"] == symbol]
            if not m.empty:
                return (
                    m.iloc[0]["MAX_CE_STRIKE"],
                    m.iloc[0]["MAX_PE_STRIKE"],
                    m.iloc[0]["MAX_CE_OI"],
                    m.iloc[0]["MAX_PE_OI"],
                )
        return None, None, 0, 0

    def rebuild_matched_chips():
        matched_chips_row.controls.clear()
        matches = state["scan_matches"]
        matched_header.visible = len(matches) > 0
        for idx, (sym, _, pa) in enumerate(matches):
            d_ico = "▲" if pa.get("direction") == "LONG" else "▼"
            if sym in state["shortlisted"]:
                bg, label = "#15803d", f"✓ {sym}"
            elif sym in state["ignored"]:
                bg, label = "#475569", f"✕ {sym}"
            elif idx == state["current_idx"] and state["review_mode"] == "flip":
                bg, label = "#2563eb", f"▶ {sym}"
            else:
                bg, label = ("#065f46" if pa.get("direction") == "LONG" else "#7f1d1d"), f"{d_ico} {sym}"

            matched_chips_row.controls.append(
                ft.ElevatedButton(
                    label,
                    bgcolor=bg,
                    color=ft.Colors.WHITE,
                    height=30,
                    style=ft.ButtonStyle(padding=ft.padding.symmetric(horizontal=9, vertical=0)),
                    on_click=lambda e, i=idx: on_chip_click(i),
                )
            )

    def on_chip_click(idx: int):
        set_review_mode("flip")
        load_gallery_index(idx)

    def toggle_shortlist_symbol(sym: str, checked: bool):
        if checked:
            png = state["chart_cache"].get(sym)
            if png:
                state["shortlisted"][sym] = png
            state["ignored"].discard(sym)
        else:
            state["shortlisted"].pop(sym, None)
            state["ignored"].add(sym)

        if sym in state["feed_refs"]:
            state["feed_refs"][sym][1].value = checked
        shortlist_badge.value = f"Selected for PDF: {len(state['shortlisted'])}"
        rebuild_matched_chips()
        page.update()

    def add_feed_card_and_prerender(sym: str, note: str, pa: dict):
        chart_holder = ft.Container(
            alignment=ft.alignment.center,
            padding=ft.padding.symmetric(vertical=6),
            content=ft.Row(
                [ft.ProgressRing(width=18, height=18), ft.Text(f"Rendering {sym} chart...", size=11, color=ft.Colors.BLUE_GREY_300)],
                alignment=ft.MainAxisAlignment.CENTER,
            ),
        )
        chk_ctrl = ft.Checkbox(
            label="Include in PDF",
            value=sym in state["shortlisted"],
            on_change=lambda e, s=sym: toggle_shortlist_symbol(s, e.control.value),
        )
        state["feed_refs"][sym] = (chart_holder, chk_ctrl)

        is_long = (pa.get("direction") == "LONG")
        dir_bg = "#15803d" if is_long else "#b91c1c"
        lvl_line = (
            f"Entry: ₹{pa['entry']:,.1f}  |  SL: ₹{pa['sl']:,.1f}  |  T1: ₹{pa['t1']:,.1f}  |  T2: ₹{pa['t2']:,.1f}"
            if pa else ""
        )

        card = ft.Container(
            bgcolor="#111827",
            border=ft.border.all(1, "#1e293b"),
            border_radius=10,
            padding=8,
            content=ft.Column(
                [
                    ft.Row(
                        [
                            ft.Column(
                                [
                                    ft.Row(
                                        [
                                            ft.Text(sym, size=14.5, weight=ft.FontWeight.BOLD, color="#f8fafc"),
                                            ft.Container(
                                                bgcolor=dir_bg,
                                                border_radius=5,
                                                padding=ft.padding.symmetric(horizontal=6, vertical=2),
                                                content=ft.Text(f"{pa.get('direction', '')} {pa.get('score', 0)}% ({pa.get('grade', '')})", size=10, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                                            ),
                                        ],
                                        spacing=6,
                                    ),
                                    ft.Text(note, size=10.5, color=ft.Colors.CYAN_300),
                                    ft.Text(lvl_line, size=11, weight=ft.FontWeight.BOLD, color=ft.Colors.AMBER_300),
                                ],
                                spacing=2,
                                expand=True,
                            ),
                            ft.ElevatedButton(
                                "Open in Checklist",
                                icon=ft.Icons.CHECK_CIRCLE,
                                bgcolor="#7c3aed",
                                color=ft.Colors.WHITE,
                                height=32,
                                style=ft.ButtonStyle(padding=ft.padding.symmetric(horizontal=8, vertical=0)),
                                on_click=lambda e, s=sym: send_to_checklist(s),
                            ),
                            chk_ctrl,
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                    ),
                    chart_holder,
                ],
                spacing=6,
            ),
        )
        with _UI_LOCK:
            feed_column.controls.append(card)
            page.update()

        def render_task():
            try:
                ce_w, pe_w, ce_v, pe_v = get_oi_walls_for_symbol(sym)
                oi_prof = get_symbol_oi_profile(sym, oi_expiry_dd.value)
                png = generate_chart_png_bytes(
                    sym,
                    ce_wall=ce_w,
                    pe_wall=pe_w,
                    ce_oi_val=ce_v,
                    pe_oi_val=pe_v,
                    oi_profile_df=oi_prof,
                    include_monthly=state["include_monthly"],
                    ema_periods=get_active_ema_periods(),
                    show_ema=state["show_ema"],
                    show_sr=state["show_sr"],
                    trade_levels=pa,
                    show_levels=state["show_levels"],
                    dark_mode=state["dark_chart"],
                )
                b64 = base64.b64encode(png).decode("utf-8")
                state["chart_cache"][sym] = png

                with _UI_LOCK:
                    if chk_ctrl.value:
                        state["shortlisted"][sym] = png
                        shortlist_badge.value = f"Selected for PDF: {len(state['shortlisted'])}"

                    chart_holder.content = make_chart_image(b64)

                    if state["review_mode"] == "flip" and state["current_symbol"] == sym:
                        state["current_png"] = png
                        flip_chart_holder.content = make_chart_image(b64)
                        chart_loader.visible = False
                        chart_status.value = f"{sym} ({note}) — Ready"
                    page.update()
            except Exception as ex:
                with _UI_LOCK:
                    chart_holder.content = ft.Text(f"Chart error ({sym}): {ex}", size=11, color=ft.Colors.RED_300)
                    page.update()

        chart_executor.submit(render_task)

    def show_chart(symbol: str, ce_wall=None, pe_wall=None, ce_oi_val=0, pe_oi_val=0, note: str = ""):
        set_review_mode("flip")
        state["current_symbol"] = symbol
        cached_png = state["chart_cache"].get(symbol)
        if cached_png and ce_wall is None and pe_wall is None:
            state["current_png"] = cached_png
            flip_chart_holder.content = make_chart_image(base64.b64encode(cached_png).decode("utf-8"))
            chart_loader.visible = False
            chart_status.value = f"{symbol} {f'({note})' if note else ''} — Loaded"
            page.update()
            return

        chart_loader.visible = True
        flip_chart_holder.content = None
        chart_status.value = f"Loading crisp 1H/1D/1W + Entry/SL/Targets for {symbol}..."
        page.update()

        def worker():
            try:
                oi_prof = get_symbol_oi_profile(symbol, oi_expiry_dd.value)
                pa = state["pa_cache"].get(symbol) or analyze_swing_price_action(symbol)
                if pa:
                    state["pa_cache"][symbol] = pa
                png = generate_chart_png_bytes(
                    symbol,
                    ce_wall=ce_wall,
                    pe_wall=pe_wall,
                    ce_oi_val=ce_oi_val,
                    pe_oi_val=pe_oi_val,
                    oi_profile_df=oi_prof,
                    include_monthly=state["include_monthly"],
                    ema_periods=get_active_ema_periods(),
                    show_ema=state["show_ema"],
                    show_sr=state["show_sr"],
                    trade_levels=pa,
                    show_levels=state["show_levels"],
                    dark_mode=state["dark_chart"],
                )
                b64 = base64.b64encode(png).decode("utf-8")
                state["chart_cache"][symbol] = png
                state["current_png"] = png
                with _UI_LOCK:
                    flip_chart_holder.content = make_chart_image(b64)
                    chart_status.value = f"{symbol} {f'({note})' if note else ''} — Loaded"
            except Exception as ex:
                with _UI_LOCK:
                    chart_status.value = f"Chart error ({symbol}): {ex}"
            finally:
                with _UI_LOCK:
                    chart_loader.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def show_oi_bar_chart(symbol: str):
        set_review_mode("flip")
        chart_loader.visible = True
        flip_chart_holder.content = None
        chart_status.value = f"Plotting OI & Chg-in-OI for {symbol}..."
        page.update()

        def worker():
            try:
                above = max(1, int(strikes_above_tf.value or 5))
                below = max(1, int(strikes_below_tf.value or 5))
                png = generate_oi_bar_chart_png(
                    symbol=symbol,
                    full_df=state["oi_full_df"],
                    selected_expiry=oi_expiry_dd.value,
                    strikes_above=above,
                    strikes_below=below,
                    dark_mode=state["dark_chart"],
                )
                b64 = base64.b64encode(png).decode("utf-8")
                state["current_png"] = png
                state["current_symbol"] = f"{symbol}_OI"
                state["chart_cache"][f"{symbol}_OI"] = png
                with _UI_LOCK:
                    flip_chart_holder.content = make_chart_image(b64)
                    chart_status.value = f"{symbol} OI & Chg-in-OI ({oi_expiry_dd.value}) loaded."
            except Exception as ex:
                with _UI_LOCK:
                    chart_status.value = f"OI Chart error ({symbol}): {ex}"
            finally:
                with _UI_LOCK:
                    chart_loader.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def load_gallery_index(idx: int):
        matches = state["scan_matches"]
        if not matches:
            return
        idx = max(0, min(idx, len(matches) - 1))
        state["current_idx"] = idx
        sym, note, _ = matches[idx]
        ce_w, pe_w, ce_v, pe_v = get_oi_walls_for_symbol(sym)
        rebuild_matched_chips()
        show_chart(sym, ce_wall=ce_w, pe_wall=pe_w, ce_oi_val=ce_v, pe_oi_val=pe_v, note=f"{idx + 1}/{len(matches)} • {note}")

    def on_shortlist(e):
        if state["current_symbol"] and state["current_png"]:
            sym = state["current_symbol"]
            state["chart_cache"][sym] = state["current_png"]
            toggle_shortlist_symbol(sym, True)
            if state["scan_matches"] and state["current_idx"] + 1 < len(state["scan_matches"]):
                load_gallery_index(state["current_idx"] + 1)

    def on_discard(e):
        if state["current_symbol"]:
            toggle_shortlist_symbol(state["current_symbol"], False)
        if state["scan_matches"] and state["current_idx"] + 1 < len(state["scan_matches"]):
            load_gallery_index(state["current_idx"] + 1)

    def on_select_all_matched(e):
        for sym, _, _ in state["scan_matches"]:
            if sym in state["chart_cache"]:
                state["shortlisted"][sym] = state["chart_cache"][sym]
            state["ignored"].discard(sym)
            if sym in state["feed_refs"]:
                state["feed_refs"][sym][1].value = True
        shortlist_badge.value = f"Selected for PDF: {len(state['shortlisted'])}"
        rebuild_matched_chips()
        page.update()

    def on_clear_shortlist(e):
        state["shortlisted"].clear()
        for sym in state["feed_refs"]:
            state["feed_refs"][sym][1].value = False
        shortlist_badge.value = "Selected for PDF: 0"
        rebuild_matched_chips()
        page.update()

    def on_folder_picked(e: ft.FilePickerResultEvent):
        if e.path:
            state["export_dir"] = e.path
            chart_status.value = f"Export folder: {e.path}"
            page.update()

    folder_picker = ft.FilePicker(on_result=on_folder_picked)
    page.overlay.append(folder_picker)

    def on_export_pdf_and_images(e):
        if not state["shortlisted"]:
            chart_status.value = "Check 'Include in PDF' on at least 1 chart first."
            page.update()
            return
        out_dir = state["export_dir"]
        dt_tag = datetime.datetime.now().strftime("%d%m%Y_%H%M")
        out_pdf = os.path.join(out_dir, f"NSE_Shortlisted_{dt_tag}.pdf")
        try:
            os.makedirs(out_dir, exist_ok=True)
            imgs = []
            for sym, png_bytes in state["shortlisted"].items():
                img_path = os.path.join(out_dir, f"{sym}_{dt_tag}.png")
                with open(img_path, "wb") as f:
                    f.write(png_bytes)
                imgs.append(PILImage.open(io.BytesIO(png_bytes)).convert("RGB"))
            imgs[0].save(out_pdf, save_all=True, append_images=imgs[1:])
            chart_status.value = f"Saved PDF + {len(imgs)} PNGs in:\n{out_dir}"
        except Exception as ex:
            chart_status.value = f"Export error: {ex}. Tap 'Export Folder' -> Downloads."
        page.update()

    # ==========================================================================
    # VIEW 1: PRO FLEXIBLE NSE TRENDING & PRICE ACTION SWING SCREENER
    # ==========================================================================
    universe_dd = ft.Dropdown(
        label="Stock List",
        value="NIFTY 500",
        text_size=12,
        expand=True,
        options=[
            ft.dropdown.Option("NIFTY 50"),
            ft.dropdown.Option("NIFTY 100"),
            ft.dropdown.Option("NIFTY MIDCAP 150"),
            ft.dropdown.Option("NIFTY SMALLCAP 250"),
            ft.dropdown.Option("NIFTY 500"),
            ft.dropdown.Option("NIFTY 750"),
            ft.dropdown.Option("ALL NSE"),
            ft.dropdown.Option("CUSTOM"),
        ],
    )
    swing_mode_dd = ft.Dropdown(
        label="Swing Bias",
        value="BOTH",
        text_size=12,
        width=125,
        options=[
            ft.dropdown.Option("BOTH", "Long & Short"),
            ft.dropdown.Option("LONG", "Long Only"),
            ft.dropdown.Option("SHORT", "Short Only"),
        ],
    )
    match_mode_dd = ft.Dropdown(
        label="Rule Match",
        value="ALL",
        text_size=12,
        width=90,
        options=[ft.dropdown.Option("ALL"), ft.dropdown.Option("ANY")],
    )
    custom_tickers_tf = ft.TextField(label="Custom Stocks (if CUSTOM selected)", hint_text="RELIANCE, TCS, SBIN", text_size=12)
    start_num_tf = ft.TextField(label="Start #", value="1", width=72, text_size=12)
    batch_size_tf = ft.TextField(label="Batch", value="30", width=72, text_size=12)

    chk_pa_swing = ft.Checkbox(label="Auto Price Action Swing (Long/Short)", value=True)
    pa_min_score_tf = ft.TextField(label="Min Score %", value="60", width=95, text_size=12)
    chk_pa_candle = ft.Checkbox(label="Require Candlestick Pattern (Hammer/Engulf/Marubozu)", value=False)
    chk_no_fakeout = ft.Checkbox(label="Filter Out Fakeout Wicks", value=True)

    pa_tile = ft.ExpansionTile(
        title=ft.Text("Price Action Swing Scanner (Long / Short)", weight=ft.FontWeight.BOLD, size=13, color=ft.Colors.AMBER_300),
        subtitle=ft.Text("Auto-scores HH/HL, LH/LL, Zones & Plots Entry/SL/Targets", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=True,
        controls=[
            ft.Container(
                padding=6,
                content=ft.Column(
                    [
                        ft.Row([chk_pa_swing, pa_min_score_tf], wrap=True, spacing=6),
                        chk_pa_candle,
                        chk_no_fakeout,
                    ],
                    spacing=4,
                ),
            )
        ],
    )

    ema1_chk = ft.Checkbox(label="EMA 1", value=False)
    ema1_period = ft.TextField(label="Days", value="22", width=68, text_size=12)
    ema1_cond = ft.Dropdown(label="1D Price", value="Above", width=98, text_size=12, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema2_chk = ft.Checkbox(label="EMA 2", value=False)
    ema2_period = ft.TextField(label="Days", value="50", width=68, text_size=12)
    ema2_cond = ft.Dropdown(label="1D Price", value="Above", width=98, text_size=12, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema3_chk = ft.Checkbox(label="EMA 3", value=False)
    ema3_period = ft.TextField(label="Days", value="200", width=68, text_size=12)
    ema3_cond = ft.Dropdown(label="1D Price", value="Above", width=98, text_size=12, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema_tile = ft.ExpansionTile(
        title=ft.Text("Daily (1D) Custom EMA Rules", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("1D Price Above/Below any EMA period", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=6,
                content=ft.Column(
                    [
                        ft.Row([ema1_chk, ema1_period, ema1_cond], wrap=True, spacing=6),
                        ft.Row([ema2_chk, ema2_period, ema2_cond], wrap=True, spacing=6),
                        ft.Row([ema3_chk, ema3_period, ema3_cond], wrap=True, spacing=6),
                    ],
                    spacing=6,
                ),
            )
        ],
    )

    rsi_1h_chk = ft.Checkbox(label="1H RSI", value=False)
    rsi_1h_min = ft.TextField(label="Min", value="55", width=68, text_size=12)
    rsi_1h_max = ft.TextField(label="Max", value="100", width=68, text_size=12)

    rsi_1d_chk = ft.Checkbox(label="1D RSI", value=False)
    rsi_1d_min = ft.TextField(label="Min", value="55", width=68, text_size=12)
    rsi_1d_max = ft.TextField(label="Max", value="100", width=68, text_size=12)

    rsi_1w_chk = ft.Checkbox(label="1W RSI", value=False)
    rsi_1w_min = ft.TextField(label="Min", value="55", width=68, text_size=12)
    rsi_1w_max = ft.TextField(label="Max", value="100", width=68, text_size=12)

    rsi_1m_chk = ft.Checkbox(label="1M RSI", value=False)
    rsi_1m_min = ft.TextField(label="Min", value="55", width=68, text_size=12)
    rsi_1m_max = ft.TextField(label="Max", value="100", width=68, text_size=12)

    rsi_tile = ft.ExpansionTile(
        title=ft.Text("Multi-TF RSI (1H / 1D / 1W / 1M)", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("Enable any timeframe Min/Max RSI", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=6,
                content=ft.Column(
                    [
                        ft.Row([rsi_1h_chk, rsi_1h_min, rsi_1h_max], wrap=True, spacing=6),
                        ft.Row([rsi_1d_chk, rsi_1d_min, rsi_1d_max], wrap=True, spacing=6),
                        ft.Row([rsi_1w_chk, rsi_1w_min, rsi_1w_max], wrap=True, spacing=6),
                        ft.Row([rsi_1m_chk, rsi_1m_min, rsi_1m_max], wrap=True, spacing=6),
                    ],
                    spacing=6,
                ),
            )
        ],
    )

    lookback_dd = ft.Dropdown(
        label="Lookback Period",
        value="3M (63D)",
        text_size=12,
        options=[ft.dropdown.Option(k) for k in LOOKBACK_BARS.keys()],
    )
    chk_breakout = ft.Checkbox(label="Breakout (> Lookback High)", value=False)
    chk_about_bo = ft.Checkbox(label="About to Breakout (Near High)", value=False)
    chk_tight_consol = ft.Checkbox(label="Tight Consolidation (<15% Range)", value=False)
    chk_breakdown = ft.Checkbox(label="Breakdown (< Lookback Low)", value=False)
    chk_about_bd = ft.Checkbox(label="About to Breakdown (Near Low)", value=False)
    chk_hh_hl = ft.Checkbox(label="Trend Structure (HH/HL or LH/LL)", value=False)

    bo_tile = ft.ExpansionTile(
        title=ft.Text("Breakout / Breakdown & Consol.", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("1M / 3M / 6M / 1Y range & breakouts", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=6,
                content=ft.Column(
                    [lookback_dd, chk_breakout, chk_about_bo, chk_tight_consol, chk_breakdown, chk_about_bd, chk_hh_hl],
                    spacing=2,
                ),
            )
        ],
    )

    chk_vol_spike = ft.Checkbox(label="Enable Volume Spike", value=False)
    vol_mult_tf = ft.TextField(label="Spike (x)", value="1.5", width=95, text_size=12)
    vol_period_tf = ft.TextField(label="Avg Days", value="20", width=95, text_size=12)

    vol_tile = ft.ExpansionTile(
        title=ft.Text("Volume Spike Filter", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("Multiplier vs N-day avg volume", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=6,
                content=ft.Column(
                    [chk_vol_spike, ft.Row([vol_mult_tf, vol_period_tf], wrap=True, spacing=8)],
                    spacing=6,
                ),
            )
        ],
    )

    levels_sw = ft.Switch(label="Entry/SL Lines", value=True, on_change=lambda e: state.update({"show_levels": e.control.value}))
    monthly_sw = ft.Switch(label="1M Chart", value=False, on_change=lambda e: state.update({"include_monthly": e.control.value}))
    ema_sw = ft.Switch(label="EMA Lines", value=True, on_change=lambda e: state.update({"show_ema": e.control.value}))
    sr_sw = ft.Switch(label="S/R Zones", value=True, on_change=lambda e: state.update({"show_sr": e.control.value}))
    dark_sw = ft.Switch(label="Dark Mode", value=True, on_change=lambda e: state.update({"dark_chart": e.control.value}))

    scan_status = ft.Text("Tap 'Run Stock Scan' to find Long & Short swing setups.", size=12, color=ft.Colors.BLUE_GREY_300)
    scan_progress = ft.ProgressBar(value=0, visible=False)
    stop_btn = ft.OutlinedButton("Stop Scan", icon=ft.Icons.STOP, visible=False, on_click=lambda _: state.update({"stop_scan": True}))

    def build_scan_config():
        return {
            "match_mode": match_mode_dd.value,
            "swing_mode": swing_mode_dd.value,
            "chk_pa_swing": chk_pa_swing.value,
            "pa_min_score": int(pa_min_score_tf.value or 60),
            "chk_pa_candle": chk_pa_candle.value,
            "chk_no_fakeout": chk_no_fakeout.value,
            "emas": [
                {"enabled": ema1_chk.value, "period": int(ema1_period.value or 22), "cond": ema1_cond.value},
                {"enabled": ema2_chk.value, "period": int(ema2_period.value or 50), "cond": ema2_cond.value},
                {"enabled": ema3_chk.value, "period": int(ema3_period.value or 200), "cond": ema3_cond.value},
            ],
            "rsi_1h": {"enabled": rsi_1h_chk.value, "min": float(rsi_1h_min.value or 0), "max": float(rsi_1h_max.value or 100)},
            "rsi_1d": {"enabled": rsi_1d_chk.value, "min": float(rsi_1d_min.value or 0), "max": float(rsi_1d_max.value or 100)},
            "rsi_1w": {"enabled": rsi_1w_chk.value, "min": float(rsi_1w_min.value or 0), "max": float(rsi_1w_max.value or 100)},
            "rsi_1m": {"enabled": rsi_1m_chk.value, "min": float(rsi_1m_min.value or 0), "max": float(rsi_1m_max.value or 100)},
            "lookback_bars": LOOKBACK_BARS.get(lookback_dd.value, 63),
            "chk_breakout": chk_breakout.value,
            "chk_about_bo": chk_about_bo.value,
            "chk_tight_consol": chk_tight_consol.value,
            "chk_breakdown": chk_breakdown.value,
            "chk_about_bd": chk_about_bd.value,
            "chk_hh_hl": chk_hh_hl.value,
            "chk_vol_spike": chk_vol_spike.value,
            "vol_mult": float(vol_mult_tf.value or 1.5),
            "vol_period": int(vol_period_tf.value or 20),
        }

    def on_run_scan(e):
        if state["is_scanning"]:
            return
        state["is_scanning"] = True
        state["stop_scan"] = False
        state["scan_matches"] = []
        state["chart_cache"] = {}
        state["feed_refs"] = {}
        state["ignored"] = set()
        state["current_idx"] = 0
        matched_chips_row.controls.clear()
        feed_column.controls.clear()
        matched_header.visible = False
        scan_progress.value = 0
        scan_progress.visible = True
        stop_btn.visible = True
        scan_status.value = f"Fetching {universe_dd.value}..."
        set_review_mode("feed")
        page.update()

        def worker():
            try:
                cfg = build_scan_config()
                all_syms = fetch_universe_symbols(universe_dd.value, custom_tickers_tf.value)
                start_i = max(0, int(start_num_tf.value or 1) - 1)
                b_size = max(1, int(batch_size_tf.value or 30))
                batch = all_syms[start_i : start_i + b_size]
                total = len(batch)

                if total == 0:
                    with _UI_LOCK:
                        scan_status.value = "No symbols found."
                    return

                done_count = 0
                with ThreadPoolExecutor(max_workers=6) as executor:
                    future_map = {executor.submit(evaluate_flexible_rules, sym, cfg): sym for sym in batch}
                    for fut in as_completed(future_map):
                        if state["stop_scan"]:
                            for f in future_map:
                                f.cancel()
                            break
                        sym = future_map[fut]
                        done_count += 1
                        try:
                            ok, note, pa = fut.result()
                        except Exception:
                            ok, note, pa = False, "", {}

                        if ok and pa:
                            state["pa_cache"][sym] = pa
                            state["scan_matches"].append((sym, note, pa))
                            with _UI_LOCK:
                                rebuild_matched_chips()
                            add_feed_card_and_prerender(sym, note, pa)

                        with _UI_LOCK:
                            scan_progress.value = done_count / total
                            scan_status.value = f"Scanning: {done_count}/{total} • {len(state['scan_matches'])} matched"
                            page.update()

                status_prefix = "Stopped" if state["stop_scan"] else "Done"
                with _UI_LOCK:
                    scan_status.value = f"{status_prefix}! {len(state['scan_matches'])}/{done_count} matched. Scroll below for Entry/SL/Target charts."
            except Exception as ex:
                with _UI_LOCK:
                    scan_status.value = f"Scan error: {ex}"
            finally:
                state["is_scanning"] = False
                with _UI_LOCK:
                    scan_progress.visible = False
                    stop_btn.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    screener_view = ft.Column(
        visible=True,
        spacing=8,
        controls=[
            ft.Row([universe_dd, swing_mode_dd, match_mode_dd], spacing=6),
            custom_tickers_tf,
            ft.Row([start_num_tf, batch_size_tf, levels_sw, monthly_sw, ema_sw, sr_sw, dark_sw], wrap=True, spacing=6),
            pa_tile,
            ema_tile,
            rsi_tile,
            bo_tile,
            vol_tile,
            ft.Row(
                [
                    ft.ElevatedButton(
                        "Run Stock Scan",
                        icon=ft.Icons.BOLT,
                        bgcolor="#2563eb",
                        color=ft.Colors.WHITE,
                        on_click=on_run_scan,
                    ),
                    stop_btn,
                ]
            ),
            scan_progress,
            scan_status,
        ],
    )

    # ==========================================================================
    # VIEW 2: SMART MONEY OI TRACKER (+ TECHNICAL BULLISH/BEARISH MODE)
    # ==========================================================================
    oi_scope_dd = ft.Dropdown(
        label="F&O Scope",
        value="INDICES",
        text_size=12,
        expand=True,
        options=[
            ft.dropdown.Option("INDICES", "Indices (Nifty, BankNifty...)"),
            ft.dropdown.Option("ALL_MAJOR", "Indices + Major F&O (47)"),
            ft.dropdown.Option("CUSTOM", "Custom F&O Symbol"),
        ],
    )
    oi_tech_filter_dd = ft.Dropdown(
        label="Tech Filter",
        value="ALL",
        text_size=12,
        width=125,
        options=[
            ft.dropdown.Option("ALL", "All Modes"),
            ft.dropdown.Option("BULLISH", "Bullish Only"),
            ft.dropdown.Option("BEARISH", "Bearish Only"),
            ft.dropdown.Option("NEUTRAL", "Neutral Only"),
        ],
    )
    oi_custom_tf = ft.TextField(label="Custom F&O Symbol", hint_text="e.g. RELIANCE", text_size=12)
    oi_expiry_dd = ft.Dropdown(
        label="Expiry Date",
        value="Earliest (Auto)",
        text_size=12,
        width=155,
        options=[ft.dropdown.Option("Earliest (Auto)")],
    )
    strikes_above_tf = ft.TextField(label="Strikes Above", value="5", width=95, text_size=12)
    strikes_below_tf = ft.TextField(label="Strikes Below", value="5", width=95, text_size=12)

    oi_status = ft.Text(
        "Tap 'Auto-Fetch NSE OI' or 'Upload OI ZIP/CSV'. Then tap 'Check Bull/Bear Bias'.",
        size=11.5,
        color=ft.Colors.AMBER_300,
    )
    oi_loader = ft.ProgressRing(visible=False, width=20, height=20)
    oi_cards = ft.Column(spacing=8)

    def selected_oi_symbols():
        if oi_scope_dd.value == "INDICES":
            return INDICES_LIST
        if oi_scope_dd.value == "CUSTOM" and oi_custom_tf.value.strip():
            return [oi_custom_tf.value.strip().upper()]
        return ALL_ARTICLE_FNO_SYMBOLS

    def render_oi_cards(sdf: pd.DataFrame):
        oi_cards.controls.clear()
        if sdf.empty:
            oi_cards.controls.append(ft.Text("No matching symbols for this expiry/filter.", color=ft.Colors.RED_300, size=12))
            page.update()
            return

        tech_filter = oi_tech_filter_dd.value
        shown_count = 0

        for _, r in sdf.iterrows():
            sym, ce_s, ce_oi, pe_s, pe_oi, exp, pcr, bias = (
                r["SYMBOL"], r["MAX_CE_STRIKE"], r["MAX_CE_OI"], r["MAX_PE_STRIKE"],
                r["MAX_PE_OI"], r["EXPIRY"], r["PCR_WALL"], r["BIAS"],
            )
            tech_mode, tech_detail = state["oi_tech_map"].get(sym, ("UNCHECKED", ""))
            if tech_filter != "ALL" and tech_mode != tech_filter:
                continue

            shown_count += 1
            tech_bg = "#15803d" if tech_mode == "BULLISH" else ("#b91c1c" if tech_mode == "BEARISH" else "#334155")
            tech_txt = f"TECH: {tech_mode} ({tech_detail})" if tech_mode != "UNCHECKED" else "TECH: Tap 'Check Bull/Bear Bias'"

            oi_cards.controls.append(
                ft.Container(
                    bgcolor="#1e293b",
                    border_radius=10,
                    padding=10,
                    content=ft.Column(
                        [
                            ft.Row(
                                [
                                    ft.Text(f"{sym} ({r['TYPE']})", size=13.5, weight=ft.FontWeight.BOLD),
                                    ft.Text(f"Exp: {exp}", size=11, color=ft.Colors.BLUE_GREY_300),
                                ],
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                            ),
                            ft.Row(
                                [
                                    ft.Container(
                                        content=ft.Text(f"OI: {bias} | PCR {pcr}", size=10, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                                        bgcolor="#0f766e" if pcr >= 1 else "#9f1239",
                                        padding=ft.padding.symmetric(horizontal=7, vertical=3),
                                        border_radius=6,
                                    ),
                                    ft.Container(
                                        content=ft.Text(tech_txt, size=10, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                                        bgcolor=tech_bg,
                                        padding=ft.padding.symmetric(horizontal=7, vertical=3),
                                        border_radius=6,
                                    ),
                                ],
                                wrap=True,
                                spacing=6,
                            ),
                            ft.Text(f"Call Resistance: {ce_s:,.0f} CE ({fmt_oi(ce_oi)})" if ce_s else "Call Resistance: N/A", size=11.5, color=ft.Colors.RED_300),
                            ft.Text(f"Put Support: {pe_s:,.0f} PE ({fmt_oi(pe_oi)})" if pe_s else "Put Support: N/A", size=11.5, color=ft.Colors.GREEN_300),
                            ft.Row(
                                [
                                    ft.ElevatedButton(
                                        "Price + OI Chart",
                                        icon=ft.Icons.CANDLESTICK_CHART,
                                        bgcolor="#2563eb",
                                        color=ft.Colors.WHITE,
                                        on_click=lambda e, s=sym, c=ce_s, p=pe_s, cv=ce_oi, pv=pe_oi, ex=exp: show_chart(
                                            s, ce_wall=c, pe_wall=p, ce_oi_val=cv, pe_oi_val=pv, note=f"OI {ex}"
                                        ),
                                    ),
                                    ft.OutlinedButton(
                                        "OI Bar Chart",
                                        icon=ft.Icons.BAR_CHART,
                                        on_click=lambda e, s=sym: show_oi_bar_chart(s),
                                    ),
                                    ft.ElevatedButton(
                                        "Open in Checklist",
                                        icon=ft.Icons.CHECK_CIRCLE,
                                        bgcolor="#7c3aed",
                                        color=ft.Colors.WHITE,
                                        on_click=lambda e, s=sym: send_to_checklist(s),
                                    ),
                                ],
                                wrap=True,
                                spacing=6,
                            ),
                        ],
                        spacing=5,
                    ),
                )
            )

        if shown_count == 0:
            oi_cards.controls.append(
                ft.Text(f"No {tech_filter} F&O stocks found. Tap 'Check Bull/Bear Bias' first or switch to 'All Modes'.", color=ft.Colors.AMBER_300, size=12)
            )
        page.update()

    def refresh_oi_view_from_state(e=None):
        if state["oi_full_df"].empty:
            return
        sdf = build_oi_summary_from_clean(state["oi_full_df"], selected_oi_symbols(), oi_expiry_dd.value)
        state["oi_summary_df"] = sdf
        render_oi_cards(sdf)

    oi_expiry_dd.on_change = refresh_oi_view_from_state
    oi_scope_dd.on_change = refresh_oi_view_from_state
    oi_tech_filter_dd.on_change = lambda _: render_oi_cards(state["oi_summary_df"])

    def on_check_fno_tech_bias(e):
        if state["oi_summary_df"].empty:
            oi_status.value = "Fetch or upload NSE OI data first."
            page.update()
            return
        syms = state["oi_summary_df"]["SYMBOL"].tolist()
        oi_loader.visible = True
        oi_status.value = f"Checking 1D RSI + EMA Bullish/Bearish bias for {len(syms)} F&O symbols..."
        page.update()

        def worker():
            try:
                done = 0
                with ThreadPoolExecutor(max_workers=6) as ex:
                    fmap = {ex.submit(compute_fno_tech_bias, s): s for s in syms}
                    for fut in as_completed(fmap):
                        s = fmap[fut]
                        done += 1
                        try:
                            state["oi_tech_map"][s] = fut.result()
                        except Exception:
                            state["oi_tech_map"][s] = ("NEUTRAL", "Err")
                        if done % 3 == 0 or done == len(syms):
                            with _UI_LOCK:
                                oi_status.value = f"Tech Bias checked: {done}/{len(syms)} symbols..."
                                render_oi_cards(state["oi_summary_df"])
                bull_n = sum(1 for s in syms if state["oi_tech_map"].get(s, ("", ""))[0] == "BULLISH")
                bear_n = sum(1 for s in syms if state["oi_tech_map"].get(s, ("", ""))[0] == "BEARISH")
                with _UI_LOCK:
                    oi_status.value = f"Tech Bias Done! Bullish: {bull_n} • Bearish: {bear_n} • Use 'Tech Filter' above."
            except Exception as ex:
                with _UI_LOCK:
                    oi_status.value = f"Tech check error: {ex}"
            finally:
                with _UI_LOCK:
                    oi_loader.visible = False
                    render_oi_cards(state["oi_summary_df"])

        threading.Thread(target=worker, daemon=True).start()

    def process_oi_bytes(csv_bytes: bytes, ddmmyyyy: str, fname: str):
        clean_df = parse_op_csv_to_clean_df(csv_bytes, source_name=fname)
        state["oi_full_df"] = clean_df
        state["oi_date"] = ddmmyyyy

        exp_dates = sorted(clean_df["EXPIRY"].dropna().unique())
        exp_opts = [ft.dropdown.Option("Earliest (Auto)")] + [
            ft.dropdown.Option(pd.Timestamp(d).strftime("%d-%b-%Y")) for d in exp_dates
        ]
        with _UI_LOCK:
            oi_expiry_dd.options = exp_opts
            oi_expiry_dd.value = "Earliest (Auto)"
            sdf = build_oi_summary_from_clean(clean_df, selected_oi_symbols(), "Earliest (Auto)")
            state["oi_summary_df"] = sdf
            oi_status.value = f"Loaded {len(sdf)} symbols ({ddmmyyyy}). Tap 'Check Bull/Bear Bias' for technical trend."
            render_oi_cards(sdf)

    def on_auto_fetch_oi(e):
        oi_loader.visible = True
        oi_status.value = "Fetching latest NSE UDiFF F&O Bhavcopy..."
        page.update()

        def worker():
            try:
                csv_b, dt_s, fn = fetch_latest_nse_op_bytes()
                process_oi_bytes(csv_b, dt_s, fn)
            except Exception as ex:
                with _UI_LOCK:
                    oi_status.value = str(ex)
            finally:
                with _UI_LOCK:
                    oi_loader.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_pick_oi_file(e: ft.FilePickerResultEvent):
        if not e.files:
            return
        fp, fn = e.files[0].path, e.files[0].name
        oi_loader.visible = True
        oi_status.value = f"Parsing {fn}..."
        page.update()

        def worker():
            try:
                with open(fp, "rb") as f:
                    raw = f.read()
                csv_b, used = extract_op_csv_from_zip(raw) if fn.lower().endswith(".zip") else (raw, fn)
                dm = re.search(r"(\d{8})", used or fn)
                process_oi_bytes(csv_b, dm.group(1) if dm else datetime.date.today().strftime("%d%m%Y"), used or fn)
            except Exception as ex:
                with _UI_LOCK:
                    oi_status.value = f"Upload error: {ex}"
            finally:
                with _UI_LOCK:
                    oi_loader.visible = False
                    page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_export_excel(e):
        if state["oi_summary_df"].empty:
            oi_status.value = "Fetch or upload OI data first."
            page.update()
            return
        out_dir = state["export_dir"]
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"Options_{state['oi_date']}.xlsx")
        try:
            with pd.ExcelWriter(out, engine="openpyxl") as w:
                state["oi_summary_df"].to_excel(w, sheet_name="Smart_Money_Summary", index=False)
                state["oi_full_df"].drop(columns=["INST_ORDER", "OPT_ORDER"], errors="ignore").to_excel(w, sheet_name="Sorted_OPTIDX_OPTSTK", index=False)
            oi_status.value = f"Saved Excel in:\n{out}"
        except Exception as ex:
            oi_status.value = f"Excel export error: {ex}"
        page.update()

    picker = ft.FilePicker(on_result=on_pick_oi_file)
    page.overlay.append(picker)

    oi_view = ft.Column(
        visible=False,
        spacing=8,
        controls=[
            ft.Row([oi_scope_dd, oi_tech_filter_dd], spacing=6),
            oi_custom_tf,
            ft.Row([oi_expiry_dd, strikes_above_tf, strikes_below_tf], wrap=True, spacing=6),
            ft.Row(
                [
                    ft.ElevatedButton("Auto-Fetch NSE OI", icon=ft.Icons.CLOUD_DOWNLOAD, bgcolor="#2563eb", color=ft.Colors.WHITE, on_click=on_auto_fetch_oi),
                    ft.OutlinedButton("Upload OI ZIP/CSV", icon=ft.Icons.UPLOAD_FILE, on_click=lambda _: picker.pick_files(allowed_extensions=["zip", "csv"])),
                    ft.ElevatedButton("Check Bull/Bear Bias", icon=ft.Icons.ANALYTICS, bgcolor="#0f766e", color=ft.Colors.WHITE, on_click=on_check_fno_tech_bias),
                    ft.OutlinedButton("Export OI Excel", icon=ft.Icons.TABLE_VIEW, on_click=on_export_excel),
                    oi_loader,
                ],
                wrap=True,
                spacing=6,
            ),
            oi_status,
            ft.Divider(),
            oi_cards,
        ],
    )

    # --- Top Mode Switcher (Clean Rectangular Mobile Tabs) ---
    tab_btn_style = ft.ButtonStyle(
        shape=ft.RoundedRectangleBorder(radius=8),
        padding=ft.padding.symmetric(horizontal=6, vertical=10),
    )
    btn_screener = ft.ElevatedButton("Screener", icon=ft.Icons.TRENDING_UP, bgcolor="#2563eb", color=ft.Colors.WHITE, expand=True, style=tab_btn_style)
    btn_oi = ft.ElevatedButton("Smart OI", icon=ft.Icons.RADAR, bgcolor="#1e293b", color=ft.Colors.WHITE, expand=True, style=tab_btn_style)
    btn_cl = ft.ElevatedButton("Swing PA", icon=ft.Icons.CHECK_CIRCLE, bgcolor="#1e293b", color=ft.Colors.WHITE, expand=True, style=tab_btn_style)

    def switch_mode(mode: str):
        screener_view.visible = (mode == "screener")
        oi_view.visible = (mode == "oi")
        checklist_view.visible = (mode == "checklist")
        btn_screener.bgcolor = "#2563eb" if mode == "screener" else "#1e293b"
        btn_oi.bgcolor = "#2563eb" if mode == "oi" else "#1e293b"
        btn_cl.bgcolor = "#7c3aed" if mode == "checklist" else "#1e293b"
        page.update()

    btn_screener.on_click = lambda _: switch_mode("screener")
    btn_oi.on_click = lambda _: switch_mode("oi")
    btn_cl.on_click = lambda _: switch_mode("checklist")

    # --- Review Mode Switcher ---
    btn_feed_mode = ft.ElevatedButton("Scroll All Charts", icon=ft.Icons.VIEW_AGENDA, bgcolor="#0284c7", color=ft.Colors.WHITE)
    btn_flip_mode = ft.ElevatedButton("One-by-One View", icon=ft.Icons.VIEW_CAROUSEL, bgcolor="#1e293b", color=ft.Colors.WHITE)

    def set_review_mode(mode: str):
        state["review_mode"] = mode
        is_feed = (mode == "feed")
        feed_column.visible = is_feed
        flip_container.visible = not is_feed
        btn_feed_mode.bgcolor = "#0284c7" if is_feed else "#1e293b"
        btn_flip_mode.bgcolor = "#1e293b" if is_feed else "#0284c7"
        if not is_feed and state["scan_matches"] and not state["current_png"]:
            load_gallery_index(state["current_idx"])
        page.update()

    btn_feed_mode.on_click = lambda _: set_review_mode("feed")
    btn_flip_mode.on_click = lambda _: set_review_mode("flip")

    flip_container.controls = [
        ft.Row(
            [
                ft.ElevatedButton("Prev Stock", icon=ft.Icons.ARROW_BACK, bgcolor="#334155", color=ft.Colors.WHITE, on_click=lambda _: load_gallery_index(state["current_idx"] - 1)),
                ft.ElevatedButton("Save & Next", icon=ft.Icons.CHECK, bgcolor="#15803d", color=ft.Colors.WHITE, on_click=on_shortlist),
                ft.OutlinedButton("Skip & Next", icon=ft.Icons.CLOSE, on_click=on_discard),
                ft.ElevatedButton(
                    "Open in Checklist",
                    icon=ft.Icons.CHECK_CIRCLE,
                    bgcolor="#7c3aed",
                    color=ft.Colors.WHITE,
                    on_click=lambda _: send_to_checklist(state["current_symbol"].replace("_OI", "")) if state["current_symbol"] else None,
                ),
                chart_loader,
            ],
            wrap=True,
            spacing=6,
        ),
        flip_chart_holder,
    ]

    page.appbar = ft.AppBar(
        title=ft.Text("NSE Trending OI", weight=ft.FontWeight.BOLD, size=18),
        bgcolor="#0f172a",
        actions=[
            ft.TextButton(
                "Guide",
                icon=ft.Icons.HELP_OUTLINE,
                on_click=lambda _: page.open(help_dialog),
            )
        ],
    )

    chart_section = ft.Container(
        bgcolor="#0b1220",
        border_radius=12,
        padding=8,
        content=ft.Column(
            [
                matched_header,
                matched_chips_row,
                ft.Row(
                    [
                        btn_feed_mode,
                        btn_flip_mode,
                        ft.OutlinedButton("Select All Charts", on_click=on_select_all_matched),
                        ft.OutlinedButton("Clear Selection", on_click=on_clear_shortlist),
                        ft.OutlinedButton("Export Folder", icon=ft.Icons.FOLDER_OPEN, on_click=lambda _: folder_picker.get_directory_path()),
                        ft.ElevatedButton("Export PDF & PNGs", icon=ft.Icons.PICTURE_AS_PDF, bgcolor="#15803d", color=ft.Colors.WHITE, on_click=on_export_pdf_and_images),
                        shortlist_badge,
                    ],
                    wrap=True,
                    spacing=6,
                ),
                chart_status,
                flip_container,
                feed_column,
            ],
            spacing=8,
        ),
    )

    page.add(
        ft.Row([btn_screener, btn_oi, btn_cl], spacing=6),
        ft.Divider(),
        screener_view,
        oi_view,
        checklist_view,
        ft.Divider(),
        chart_section,
    )


ft.app(target=main)
