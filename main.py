import os
import io
import gc
import time
import datetime
import threading
import requests
import pandas as pd
import yfinance as yf
import flet as ft
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# 1. STORAGE, INDICES & WATCHLIST LOADER
# ==========================================
def get_output_dir():
    """Uses Android Downloads folder if writable, else falls back to app storage."""
    android_dl = "/storage/emulated/0/Download/NSE_Screener"
    try:
        os.makedirs(android_dl, exist_ok=True)
        test_file = os.path.join(android_dl, ".test")
        with open(test_file, "w") as f:
            f.write("ok")
        os.remove(test_file)
        return android_dl
    except Exception:
        fallback = os.path.join(
            os.getenv("FLET_APP_STORAGE_DATA", os.path.expanduser("~")),
            "nse_screener_output",
        )
        os.makedirs(fallback, exist_ok=True)
        return fallback

OUTPUT_DIR = get_output_dir()
CACHE_DIR = os.path.join(OUTPUT_DIR, "index_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

NIFTY_50_FALLBACK = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS"
]

INDEX_URLS = {
    "NIFTY 50": [
        "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
    ],
    "NIFTY Midcap 150": [
        "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    ],
    "NIFTY Smallcap 250": [
        "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    ],
    "NIFTY 500": [
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    ],
    "NIFTY 750 / Total Market": [
        "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    ],
    "ALL NSE Stocks": [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ],
}

LOOKBACK_DAYS = {
    "1M (21D)": 21,
    "3M (63D)": 63,
    "6M (126D)": 126,
    "9M (189D)": 189,
    "1Y / 52W (252D)": 252,
}

CHART_DURATIONS = {
    "1H": {"7D (50)": 50, "15D (100)": 100, "30D (140)": 140, "60D (250)": 250},
    "1D": {"6M (126)": 126, "9M (190)": 190, "1Y (252)": 252, "1.5Y (378)": 378, "2Y (504)": 504},
    "1W": {"2Y (104)": 104, "3Y (156)": 156, "5Y (260)": 260},
    "1M": {"5Y (60)": 60, "10Y (120)": 120, "15Y (180)": 180, "20Y (240)": 240},
}


def fetch_watchlist(index_name, status_cb=None):
    """Fetches NSE index CSV using fast mirrors, strict timeouts, and 7-day local cache."""
    urls = INDEX_URLS.get(index_name, [])
    if not urls:
        return NIFTY_50_FALLBACK

    safe_file = index_name.replace(" ", "_").replace("/", "_") + ".csv"
    cache_path = os.path.join(CACHE_DIR, safe_file)

    use_cache = (
        os.path.exists(cache_path)
        and (time.time() - os.path.getmtime(cache_path)) < 7 * 86400
    )

    csv_text = None
    if use_cache:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                csv_text = f.read()
        except Exception:
            csv_text = None

    if not csv_text:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
            "Accept": "text/csv,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "close",
        }
        for idx, url in enumerate(urls, 1):
            if status_cb:
                status_cb(f"Loading {index_name} (mirror {idx}/{len(urls)})...")
            try:
                resp = requests.get(url, headers=headers, timeout=(4, 6))
                if resp.status_code == 200 and "," in resp.text and len(resp.text) > 100:
                    csv_text = resp.text
                    try:
                        with open(cache_path, "w", encoding="utf-8") as f:
                            f.write(csv_text)
                    except Exception:
                        pass
                    break
            except Exception as e:
                print(f"Mirror {idx} failed ({url}): {e}")

        if not csv_text:
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        csv_text = f.read()
                except Exception:
                    return NIFTY_50_FALLBACK
            else:
                if status_cb:
                    status_cb("NSE mirrors unreachable; using NIFTY 50 fallback.")
                return NIFTY_50_FALLBACK

    try:
        df = pd.read_csv(io.StringIO(csv_text))
        df.columns = [c.strip() for c in df.columns]

        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip().str.upper() == "EQ"]

        sym_col = "Symbol" if "Symbol" in df.columns else ("SYMBOL" if "SYMBOL" in df.columns else None)
        if not sym_col:
            return NIFTY_50_FALLBACK

        symbols = [
            f"{str(s).strip().upper()}.NS"
            for s in df[sym_col].dropna().unique()
            if str(s).strip() and not str(s).strip().startswith("DUMMY")
        ]
        return symbols if symbols else NIFTY_50_FALLBACK
    except Exception as e:
        print(f"CSV parse failed for {index_name}: {e}")
        return NIFTY_50_FALLBACK


# ==========================================
# 2. DATA, INDICATORS & PATTERN ENGINE
# ==========================================
def clean_yf_df(df):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return df if len(df) > 0 else None


def compute_indicators(df):
    df = clean_yf_df(df)
    if df is None or len(df) < 15:
        return None

    df = df.copy()

    # EMAs & SMAs
    df["EMA22"] = df["Close"].ewm(span=22, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

    df["SMA20"] = df["Close"].rolling(window=20).mean()
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["SMA200"] = df["Close"].rolling(window=200).mean()

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, 1e-9)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + rs))

    # Stochastic RSI (14, 3, 3)
    rsi_min = df["RSI14"].rolling(window=14).min()
    rsi_max = df["RSI14"].rolling(window=14).max()
    denom = (rsi_max - rsi_min).replace(0, 1e-9)
    df["StochRSI"] = 100.0 * ((df["RSI14"] - rsi_min) / denom)
    df["StochRSI_K"] = df["StochRSI"].rolling(window=3).mean()
    df["StochRSI_D"] = df["StochRSI_K"].rolling(window=3).mean()

    # MACD (12, 26, 9)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # VWAP
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    cum_vol = df["Volume"].cumsum().replace(0, 1)
    df["VWAP"] = (tp * df["Volume"]).cumsum() / cum_vol

    # ADX (14)
    high_diff = df["High"].diff()
    low_diff = df["Low"].diff()
    plus_dm = pd.Series(0.0, index=df.index)
    minus_dm = pd.Series(0.0, index=df.index)
    plus_dm[(high_diff > 0) & (high_diff > -low_diff)] = high_diff
    minus_dm[(low_diff > 0) & (-low_diff > high_diff)] = low_diff
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean().replace(0, 1e-9)
    plus_di = 100.0 * (plus_dm.rolling(window=14).mean() / atr)
    minus_di = 100.0 * (minus_dm.rolling(window=14).mean() / atr)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9))
    df["ADX14"] = dx.rolling(window=14).mean()

    return df


def find_pivots(highs, lows, window=5):
    n = len(highs)
    p_highs, p_lows = [], []
    for i in range(window, n - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            p_highs.append((i, float(highs[i])))
        if lows[i] == min(lows[i - window : i + window + 1]):
            p_lows.append((i, float(lows[i])))
    return p_highs, p_lows


def cluster_levels(levels, tol=0.02):
    if not levels:
        return []
    levels = sorted(levels)
    clusters = [[levels[0]]]
    for val in levels[1:]:
        if abs(val - clusters[-1][-1]) / max(clusters[-1][-1], 1e-6) <= tol:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    ranked = sorted(clusters, key=lambda c: len(c), reverse=True)
    return [sum(c) / len(c) for c in ranked]


def check_trend_reversal_hh_hl(df_1d, lookback_days=126, near_high_pct=5.0):
    if df_1d is None or len(df_1d) < max(lookback_days, 80):
        return False

    sub = df_1d.tail(lookback_days)
    highs = sub["High"].values
    lows = sub["Low"].values
    close = float(sub["Close"].iloc[-1])
    period_high = float(sub["High"].max())
    period_low = float(sub["Low"].min())

    if (period_high - period_low) / max(period_high, 1e-6) < 0.10:
        return False

    p_highs, p_lows = find_pivots(highs, lows, window=5)
    if len(p_highs) < 2 or len(p_lows) < 2:
        return False

    hh = p_highs[-1][1] > p_highs[-2][1]
    hl = p_lows[-1][1] > p_lows[-2][1]
    if not (hh and hl):
        return False

    ema22 = float(sub["EMA22"].iloc[-1])
    if close < ema22:
        return False

    dist_pct = ((period_high - close) / max(period_high, 1e-6)) * 100.0
    return 0.0 <= dist_pct <= near_high_pct


def check_chartink_200d_base(df_1d, mult=1.05, min_price=90.0, vol_sma_len=50):
    if df_1d is None or len(df_1d) < 200:
        return False
    close = float(df_1d["Close"].iloc[-1])
    vol = float(df_1d["Volume"].iloc[-1])
    max_200_high = float(df_1d["High"].tail(200).max())
    max_30_high = float(df_1d["High"].tail(30).max())
    prior_8_high = float(df_1d["High"].iloc[-38:-30].max())
    vol_sma = float(df_1d["Volume"].tail(int(vol_sma_len)).mean())

    return (
        (close * mult > max_200_high)
        and (max_30_high <= prior_8_high)
        and (vol > vol_sma)
        and (close > min_price)
    )


def check_chartink_120d_breakout(df_1d, mult=1.05, vol_sma_len=5):
    if df_1d is None or len(df_1d) < 126:
        return False
    close = float(df_1d["Close"].iloc[-1])
    prev_close = float(df_1d["Close"].iloc[-2])
    vol = float(df_1d["Volume"].iloc[-1])
    max_5_close = float(df_1d["Close"].tail(5).max())
    prior_120_close = float(df_1d["Close"].iloc[-126:-6].max())
    vol_sma = float(df_1d["Volume"].tail(int(vol_sma_len)).mean())

    return (
        (max_5_close > prior_120_close * mult)
        and (vol > vol_sma)
        and (close > prev_close)
    )


# ==========================================
# 3. SCREENING EVALUATOR (PRESETS & PRO)
# ==========================================
def check_rsi_bounds(df, rsi_rule):
    if not rsi_rule["enabled"]:
        return True, 0
    if df is None or "RSI14" not in df or pd.isna(df["RSI14"].iloc[-1]):
        return False, 1
    val = float(df["RSI14"].iloc[-1])
    if rsi_rule["min"] is not None and val < rsi_rule["min"]:
        return False, 1
    if rsi_rule["max"] is not None and val > rsi_rule["max"]:
        return False, 1
    return True, 1


def evaluate_pro_price_rules(df_1d, price_rules):
    close = df_1d["Close"].iloc[-1]
    active_count = 0

    r = price_rules["near_high"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        p_high = df_1d["High"].tail(days).max()
        dist = ((p_high - close) / p_high) * 100.0
        if not (0 <= dist <= r["pct"]):
            return False, active_count

    r = price_rules["above_high"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        prior_high = df_1d["High"].iloc[-(days + 1):-1].max()
        pct_above = ((close - prior_high) / prior_high) * 100.0
        if not (0 < pct_above <= r["pct"]):
            return False, active_count

    r = price_rules["near_low"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        p_low = df_1d["Low"].tail(days).min()
        dist = ((close - p_low) / p_low) * 100.0
        if not (0 <= dist <= r["pct"]):
            return False, active_count

    r = price_rules["below_low"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        prior_low = df_1d["Low"].iloc[-(days + 1):-1].min()
        pct_below = ((prior_low - close) / prior_low) * 100.0
        if not (0 < pct_below <= r["pct"]):
            return False, active_count

    r = price_rules["near_support"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        tol = r["pct"] / 100.0
        levels = [
            df_1d["Low"].tail(days).min(),
            df_1d["EMA22"].iloc[-1],
            df_1d["EMA50"].iloc[-1],
            df_1d["EMA200"].iloc[-1],
        ]
        if not any(abs(close - lvl) / lvl <= tol for lvl in levels if pd.notna(lvl) and lvl > 0):
            return False, active_count

    r = price_rules["near_resistance"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        p_high = df_1d["High"].tail(days).max()
        if (abs(p_high - close) / p_high) * 100.0 > r["pct"]:
            return False, active_count

    r = price_rules["trend_reversal"]
    if r["enabled"]:
        active_count += 1
        days = LOOKBACK_DAYS[r["period"]]
        if not check_trend_reversal_hh_hl(df_1d, lookback_days=days, near_high_pct=r["pct"]):
            return False, active_count

    return True, active_count


def evaluate_stock(df_1h, df_1d, df_1w, df_1m, preset_cfg, match_mode, pro_rsi_cfg, pro_ma_cfg, pro_cfg, pro_price_cfg, is_pro_mode):
    if df_1d is None or len(df_1d) < 60:
        return False, ""

    d_last = df_1d.iloc[-1]
    d_prev = df_1d.iloc[-2]
    close = d_last["Close"]
    vol = d_last["Volume"]
    avg_vol = df_1d["Volume"].tail(20).mean()
    high_52w = df_1d["High"].tail(252).max()
    low_52w = df_1d["Low"].tail(252).min()

    if is_pro_mode:
        active_checks = 0

        for key, df_tf in [("rsi_1h", df_1h), ("rsi_1d", df_1d), ("rsi_1w", df_1w), ("rsi_1m", df_1m)]:
            ok, cnt = check_rsi_bounds(df_tf, pro_rsi_cfg[key])
            active_checks += cnt
            if not ok:
                return False, ""

        ma_cols = {
            "ema22": "EMA22", "ema50": "EMA50", "ema200": "EMA200",
            "sma20": "SMA20", "sma50": "SMA50", "sma200": "SMA200",
        }
        for key, col in ma_cols.items():
            rule = pro_ma_cfg[key]
            if rule["enabled"]:
                active_checks += 1
                ma_val = d_last[col]
                if pd.isna(ma_val):
                    return False, ""
                if rule["op"] == "Above (>)" and not (close > ma_val):
                    return False, ""
                if rule["op"] == "Below (<)" and not (close < ma_val):
                    return False, ""

        if pro_cfg["c1_200d_base"]["enabled"]:
            active_checks += 1
            if not check_chartink_200d_base(df_1d):
                return False, ""
        if pro_cfg["c2_120d_brk"]["enabled"]:
            active_checks += 1
            if not check_chartink_120d_breakout(df_1d):
                return False, ""
        if pro_cfg["stoch_rsi"]["enabled"]:
            active_checks += 1
            if d_last["StochRSI_K"] < pro_cfg["stoch_rsi"]["val"]:
                return False, ""
        if pro_cfg["stoch_cross"]["enabled"]:
            active_checks += 1
            if d_last["StochRSI_K"] <= d_last["StochRSI_D"]:
                return False, ""
        if pro_cfg["macd_bull"]["enabled"]:
            active_checks += 1
            if d_last["MACD_Hist"] <= 0:
                return False, ""
        if pro_cfg["macd_bear"]["enabled"]:
            active_checks += 1
            if d_last["MACD_Hist"] >= 0:
                return False, ""
        if pro_cfg["vwap_1h"]["enabled"]:
            active_checks += 1
            if df_1h is None or df_1h["Close"].iloc[-1] < df_1h["VWAP"].iloc[-1]:
                return False, ""
        if pro_cfg["adx_min"]["enabled"]:
            active_checks += 1
            if d_last["ADX14"] < pro_cfg["adx_min"]["val"]:
                return False, ""
        if pro_cfg["vol_mult"]["enabled"]:
            active_checks += 1
            if vol < (pro_cfg["vol_mult"]["val"] * avg_vol):
                return False, ""

        passed_price, price_checks = evaluate_pro_price_rules(df_1d, pro_price_cfg)
        if not passed_price:
            return False, ""
        active_checks += price_checks

        return (active_checks > 0), "Pro Custom Match"

    enabled_presets = [name for name, p in preset_cfg.items() if p["enabled"]]
    if not enabled_presets:
        return False, ""

    matched_tags = []
    for name in enabled_presets:
        rules = preset_cfg[name]["rules"]
        checks = []

        if name == "200D High Base (C1)":
            mult = float(rules["mult"]["val"]) if rules["mult"]["enabled"] else 1.05
            min_p = float(rules["min_price"]["val"]) if rules["min_price"]["enabled"] else 0.0
            v_len = int(rules["vol_sma"]["val"]) if rules["vol_sma"]["enabled"] else 50
            checks.append(check_chartink_200d_base(df_1d, mult=mult, min_price=min_p, vol_sma_len=v_len))

        elif name == "120D Close Breakout (C2)":
            mult = float(rules["mult"]["val"]) if rules["mult"]["enabled"] else 1.05
            v_len = int(rules["vol_sma"]["val"]) if rules["vol_sma"]["enabled"] else 5
            checks.append(check_chartink_120d_breakout(df_1d, mult=mult, vol_sma_len=v_len))

        elif name == "Strong Uptrend":
            if rules["ema_stack"]["enabled"]:
                checks.append(close > d_last["EMA22"] > d_last["EMA50"] > d_last["EMA200"])
            if rules["rsi_min"]["enabled"]:
                checks.append(d_last["RSI14"] >= rules["rsi_min"]["val"])
            if rules["adx_min"]["enabled"]:
                checks.append(d_last["ADX14"] >= rules["adx_min"]["val"])

        elif name == "Trend Reversal (HH/HL)":
            days = int(rules["lookback_days"]["val"]) if rules["lookback_days"]["enabled"] else 126
            pct = float(rules["near_pct"]["val"]) if rules["near_pct"]["enabled"] else 5.0
            checks.append(check_trend_reversal_hh_hl(df_1d, lookback_days=days, near_high_pct=pct))

        elif name == "Consolidation Breakout":
            box = df_1d.iloc[-21:-1]
            if rules["box_pct"]["enabled"]:
                checks.append(((box["High"].max() - box["Low"].min()) / box["Low"].min()) * 100.0 <= rules["box_pct"]["val"])
            if rules["broke_box"]["enabled"]:
                checks.append(close > box["High"].max())
            if rules["vol_mult"]["enabled"]:
                checks.append(vol > (rules["vol_mult"]["val"] * avg_vol))

        elif name == "Near Support (Pullback)":
            if rules["above_200"]["enabled"]:
                checks.append(close > d_last["EMA200"])
            if rules["near_ema"]["enabled"]:
                tol = rules["near_ema"]["val"] / 100.0
                checks.append(
                    (abs(close - d_last["EMA22"]) / d_last["EMA22"] <= tol)
                    or (abs(close - d_last["EMA50"]) / d_last["EMA50"] <= tol)
                )
            if rules["rsi_zone"]["enabled"]:
                checks.append(d_last["RSI14"] <= rules["rsi_zone"]["val"])

        elif name == "About to Breakout":
            if rules["near_52w"]["enabled"]:
                checks.append(((high_52w - close) / high_52w) * 100.0 <= rules["near_52w"]["val"])
            if rules["tight_5d"]["enabled"]:
                r5 = df_1d.tail(5)
                checks.append(((r5["High"].max() - r5["Low"].min()) / r5["Low"].min()) * 100.0 <= rules["tight_5d"]["val"])
            if rules["above_ema"]["enabled"]:
                checks.append(close > d_last["EMA22"])

        elif name == "Fresh Momentum":
            if rules["min_gain"]["enabled"]:
                checks.append(((close - d_prev["Close"]) / d_prev["Close"]) * 100.0 >= rules["min_gain"]["val"])
            if rules["vol_mult"]["enabled"]:
                checks.append(vol > (rules["vol_mult"]["val"] * avg_vol))
            if rules["above_ema"]["enabled"]:
                checks.append(close > d_last["EMA22"])

        elif name == "Strong Downtrend (Bearish)":
            if rules["ema_stack"]["enabled"]:
                checks.append(close < d_last["EMA22"] < d_last["EMA50"] < d_last["EMA200"])
            if rules["rsi_max"]["enabled"]:
                checks.append(d_last["RSI14"] <= rules["rsi_max"]["val"])
            if rules["adx_min"]["enabled"]:
                checks.append(d_last["ADX14"] >= rules["adx_min"]["val"])

        elif name == "Support Breakdown (Bearish)":
            box = df_1d.iloc[-21:-1]
            if rules["broke_low"]["enabled"]:
                checks.append(close < box["Low"].min())
            if rules["vol_mult"]["enabled"]:
                checks.append(vol > (rules["vol_mult"]["val"] * avg_vol))

        elif name == "About to Breakdown (Bearish)":
            if rules["near_52w_low"]["enabled"]:
                checks.append(((close - low_52w) / max(low_52w, 1e-6)) * 100.0 <= rules["near_52w_low"]["val"])
            if rules["tight_5d"]["enabled"]:
                r5 = df_1d.tail(5)
                checks.append(((r5["High"].max() - r5["Low"].min()) / r5["Low"].min()) * 100.0 <= rules["tight_5d"]["val"])
            if rules["below_ema"]["enabled"]:
                checks.append(close < d_last["EMA22"])

        if checks and all(checks):
            matched_tags.append(name)

    if match_mode == "ALL":
        return (len(matched_tags) == len(enabled_presets)), " + ".join(matched_tags)
    return (len(matched_tags) > 0), " + ".join(matched_tags)


# ==========================================
# 4. 4-TIMEFRAME STACKED CHART RENDERER (CUSTOM DURATIONS + DARK/LIGHT + S/R)
# ==========================================
CHART_PALETTES = {
    "Dark": {
        "bg": "#0B0F19", "panel": "#0F172A", "border": "#1E293B", "grid": "#1E293B",
        "header": "#38BDF8", "text": "#E2E8F0", "axis": "#94A3B8", "muted": "#64748B",
        "up": "#10B981", "down": "#EF4444", "ema22": "#F59E0B", "ema50": "#3B82F6",
        "ema200": "#A855F7", "vwap": "#06B6D4", "sup": "#22C55E", "res": "#F87171",
    },
    "Light": {
        "bg": "#F8FAFC", "panel": "#FFFFFF", "border": "#CBD5E1", "grid": "#E2E8F0",
        "header": "#0369A1", "text": "#0F172A", "axis": "#475569", "muted": "#64748B",
        "up": "#16A34A", "down": "#DC2626", "ema22": "#D97706", "ema50": "#2563EB",
        "ema200": "#9333EA", "vwap": "#0891B2", "sup": "#15803D", "res": "#B91C1C",
    },
}


def draw_dashed_hline(draw, x0, x1, y, color, dash=6, gap=4):
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=color, width=1)
        x += dash + gap


def render_stacked_chart(ticker, df_1h, df_1d, df_1w, df_1m, reason_tag, dpi=100, theme="Dark", draw_sr=True, dur_cfg=None):
    pal = CHART_PALETTES.get(theme, CHART_PALETTES["Dark"])
    dur_cfg = dur_cfg or {
        "1H": ("15D (100)", 100), "1D": ("9M (190)", 190),
        "1W": ("5Y (260)", 260), "1M": ("15Y (180)", 180),
    }

    scale = 1.5 if dpi >= 150 else 1.0
    W, H = int(960 * scale), int(1460 * scale)
    img = Image.new("RGB", (W, H), pal["bg"])
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    cmp_price = df_1d["Close"].iloc[-1]
    header_text = f"{ticker}  |  CMP: Rs.{cmp_price:,.2f}  |  {reason_tag}"
    draw.text((int(20 * scale), int(12 * scale)), header_text, fill=pal["header"], font=font)
    sr_note = " | S/R: Green=Sup, Red=Res" if draw_sr else ""
    draw.text(
        (int(20 * scale), int(28 * scale)),
        f"Legend: EMA22 (Amber) | EMA50 (Blue) | EMA200 (Purple) | 1H VWAP (Cyan){sr_note}",
        fill=pal["axis"],
        font=font,
    )

    panels = [
        (f"1H (Hourly) - {dur_cfg['1H'][0]}", df_1h, True, dur_cfg["1H"][1], "%d %b"),
        (f"1D (Daily) - {dur_cfg['1D'][0]}", df_1d, False, dur_cfg["1D"][1], "%b %y"),
        (f"1W (Weekly) - {dur_cfg['1W'][0]}", df_1w, False, dur_cfg["1W"][1], "%b %y"),
        (f"1M (Monthly) - {dur_cfg['1M'][0]}", df_1m, False, dur_cfg["1M"][1], "%Y"),
    ]

    top_offset = int(50 * scale)
    panel_h = int((H - top_offset - int(16 * scale)) / 4)
    margin_x = int(20 * scale)
    right_pad = int(78 * scale)
    plot_w = W - margin_x - right_pad

    for idx, (title, df, is_hourly, max_bars, date_fmt) in enumerate(panels):
        y0 = top_offset + idx * panel_h
        y1 = y0 + panel_h - int(12 * scale)
        chart_y0 = y0 + int(24 * scale)
        chart_y1 = y1 - int(20 * scale)

        draw.rectangle([margin_x, y0, W - margin_x, y1], fill=pal["panel"], outline=pal["border"])

        if df is None or len(df) < 5:
            draw.text((margin_x + 15, y0 + 8), f"{title} | No Data", fill=pal["muted"], font=font)
            continue

        df_slice = df.tail(max_bars)
        dates = df_slice.index
        df_p = df_slice.reset_index(drop=True)
        n = len(df_p)

        rsi_val = df_p["RSI14"].iloc[-1] if "RSI14" in df_p and pd.notna(df_p["RSI14"].iloc[-1]) else 0.0
        draw.text(
            (margin_x + 10, y0 + 6),
            f"{title} ({n} bars)  |  RSI(14): {rsi_val:.1f}",
            fill=pal["text"],
            font=font,
        )

        p_min = float(df_p["Low"].min())
        p_max = float(df_p["High"].max())
        if p_max <= p_min:
            p_max = p_min + 1.0
        pad = (p_max - p_min) * 0.06
        p_min -= pad
        p_max += pad

        def price_to_y(price):
            ratio = (price - p_min) / (p_max - p_min)
            return int(chart_y1 - ratio * (chart_y1 - chart_y0))

        for g in range(4):
            gy = int(chart_y0 + g * (chart_y1 - chart_y0) / 3)
            g_price = p_max - g * (p_max - p_min) / 3
            draw.line([(margin_x, gy), (W - right_pad, gy)], fill=pal["grid"], width=1)
            draw.text((W - right_pad + 6, gy - 5), f"{g_price:.1f}", fill=pal["axis"], font=font)

        step_x = plot_w / max(n, 1)
        candle_w = max(int(step_x * 0.68), 2 if n <= 260 else 1)

        tick_count = min(5, n)
        if tick_count > 1:
            for t in range(tick_count):
                bar_i = int(t * (n - 1) / (tick_count - 1))
                tx = int(margin_x + (bar_i + 0.5) * step_x)
                draw.line([(tx, chart_y0), (tx, chart_y1)], fill=pal["grid"], width=1)
                try:
                    lbl = dates[bar_i].strftime(date_fmt)
                except Exception:
                    lbl = ""
                draw.text((max(margin_x + 2, tx - int(14 * scale)), chart_y1 + int(4 * scale)), lbl, fill=pal["axis"], font=font)

        if draw_sr and n >= 20:
            win = max(3, min(8, n // 25))
            p_highs, p_lows = find_pivots(df_p["High"].values, df_p["Low"].values, window=win)
            last_c = float(df_p["Close"].iloc[-1])
            res_lvls = cluster_levels([v for _, v in p_highs if v >= last_c * 0.98])[:2]
            sup_lvls = cluster_levels([v for _, v in p_lows if v <= last_c * 1.02])[:2]

            for lvl in res_lvls:
                if p_min <= lvl <= p_max:
                    ry = price_to_y(lvl)
                    draw_dashed_hline(draw, margin_x, W - right_pad, ry, pal["res"])
                    draw.text((margin_x + 6, max(chart_y0, ry - 11)), f"R {lvl:.1f}", fill=pal["res"], font=font)

            for lvl in sup_lvls:
                if p_min <= lvl <= p_max:
                    sy = price_to_y(lvl)
                    draw_dashed_hline(draw, margin_x, W - right_pad, sy, pal["sup"])
                    draw.text((margin_x + 6, min(chart_y1 - 11, sy + 2)), f"S {lvl:.1f}", fill=pal["sup"], font=font)

        for i, row in df_p.iterrows():
            cx = int(margin_x + (i + 0.5) * step_x)
            y_open = price_to_y(row["Open"])
            y_close = price_to_y(row["Close"])
            y_high = price_to_y(row["High"])
            y_low = price_to_y(row["Low"])
            color = pal["up"] if row["Close"] >= row["Open"] else pal["down"]

            draw.line([(cx, y_high), (cx, y_low)], fill=color, width=1)
            top_b, bot_b = min(y_open, y_close), max(y_open, y_close)
            if bot_b == top_b:
                bot_b += 1
            if candle_w <= 1:
                draw.line([(cx, top_b), (cx, bot_b)], fill=color, width=1)
            else:
                draw.rectangle([cx - candle_w // 2, top_b, cx + candle_w // 2, bot_b], fill=color)

        def draw_series(col_name, color):
            if col_name not in df_p:
                return
            pts = []
            for i, val in enumerate(df_p[col_name]):
                if pd.notna(val) and p_min <= val <= p_max:
                    pts.append((int(margin_x + (i + 0.5) * step_x), price_to_y(val)))
            if len(pts) > 1:
                draw.line(pts, fill=color, width=max(int(1.4 * scale), 1))

        draw_series("EMA22", pal["ema22"])
        draw_series("EMA50", pal["ema50"])
        if not is_hourly:
            draw_series("EMA200", pal["ema200"])
        else:
            draw_series("VWAP", pal["vwap"])

    safe_name = ticker.replace(".", "_").replace("&", "_")
    chart_path = os.path.join(OUTPUT_DIR, f"{safe_name}_{theme.lower()}_stacked.png")
    img.save(chart_path)
    gc.collect()
    return chart_path


# ==========================================
# 5. FLET 1.0 ANDROID UI (PORTRAIT-SAFE WRAPPING)
# ==========================================
def main(page: ft.Page):
    page.title = "NSE Trending Screener"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#0B0F19"
    page.padding = 10
    page.scroll = ft.ScrollMode.AUTO

    # App State
    all_screened_charts = []
    shortlisted_charts = []
    current_index = [0]
    stop_flag = [False]
    is_pro_mode = [False]

    # Helper: Checkbox with auto-wrapping text so it NEVER clips in portrait mode
    def wrap_checkbox(label, value, on_change, size=12, weight=None):
        cb = ft.Checkbox(value=value, on_change=on_change)
        return ft.Row(
            [
                cb,
                ft.Text(label, size=size, weight=weight, expand=True),
            ],
            spacing=2,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ), cb

    # Presets Config
    preset_config = {
        "200D High Base (C1)": {
            "enabled": True,
            "desc": "Tight 30D base near 200D high with Vol > 50D SMA & Price > Rs 90.",
            "rules": {
                "mult":      {"enabled": True, "label": "Close * Mult > 200D High", "val": 1.05},
                "min_price": {"enabled": True, "label": "Min Close Price (Rs)", "val": 90.0},
                "vol_sma":   {"enabled": True, "label": "Vol > Vol SMA Days", "val": 50.0},
            },
        },
        "120D Close Breakout (C2)": {
            "enabled": True,
            "desc": "5D max close > 5% above prior 120D close, green day & Vol > 5D SMA.",
            "rules": {
                "mult":    {"enabled": True, "label": "5D Max > 6D-ago 120D * Mult", "val": 1.05},
                "vol_sma": {"enabled": True, "label": "Vol > Vol SMA Days", "val": 5.0},
            },
        },
        "Strong Uptrend": {
            "enabled": False,
            "desc": "Bullish EMA stack (22>50>200) with strong Daily RSI & ADX.",
            "rules": {
                "ema_stack": {"enabled": True, "label": "Price > EMA 22 > 50 > 200", "val": None},
                "rsi_min":   {"enabled": True, "label": "Daily RSI >=", "val": 55.0},
                "adx_min":   {"enabled": True, "label": "ADX (14) >=", "val": 22.0},
            },
        },
        "Trend Reversal (HH/HL)": {
            "enabled": False,
            "desc": "Prior dip -> Higher High & Higher Low above EMA 22, near 6M/9M high.",
            "rules": {
                "lookback_days": {"enabled": True, "label": "Lookback (126=6M, 189=9M)", "val": 126.0},
                "near_pct":      {"enabled": True, "label": "Within % of Period High", "val": 5.0},
            },
        },
        "Consolidation Breakout": {
            "enabled": False,
            "desc": "Breaks above a tight 20D price box with volume surge.",
            "rules": {
                "box_pct":   {"enabled": True, "label": "20D Box Range <= %", "val": 10.0},
                "broke_box": {"enabled": True, "label": "Close > 20D High", "val": None},
                "vol_mult":  {"enabled": True, "label": "Volume > 20D Avg x", "val": 1.5},
            },
        },
        "Near Support (Pullback)": {
            "enabled": False,
            "desc": "Uptrend (>EMA 200) pulling back near EMA 22/50 with cooled RSI.",
            "rules": {
                "above_200": {"enabled": True, "label": "Close > EMA 200", "val": None},
                "near_ema":  {"enabled": True, "label": "Within % of EMA 22/50", "val": 2.5},
                "rsi_zone":  {"enabled": True, "label": "Daily RSI <=", "val": 55.0},
            },
        },
        "About to Breakout": {
            "enabled": False,
            "desc": "Coiled in a tight 5D range just below 52W high & above EMA 22.",
            "rules": {
                "near_52w":  {"enabled": True, "label": "Within % of 52W High", "val": 4.5},
                "tight_5d":  {"enabled": True, "label": "5D Tight Range <= %", "val": 5.0},
                "above_ema": {"enabled": True, "label": "Price > EMA 22", "val": None},
            },
        },
        "Fresh Momentum": {
            "enabled": False,
            "desc": "Strong single-day gain with 2x volume above EMA 22.",
            "rules": {
                "min_gain":  {"enabled": True, "label": "Today's Gain >= %", "val": 3.5},
                "vol_mult":  {"enabled": True, "label": "Volume > 20D Avg x", "val": 2.0},
                "above_ema": {"enabled": True, "label": "Price > EMA 22", "val": None},
            },
        },
        "Strong Downtrend (Bearish)": {
            "enabled": False,
            "desc": "Bearish EMA stack (Price < 22 < 50 < 200) with weak RSI & strong ADX.",
            "rules": {
                "ema_stack": {"enabled": True, "label": "Price < EMA 22 < 50 < 200", "val": None},
                "rsi_max":   {"enabled": True, "label": "Daily RSI <=", "val": 45.0},
                "adx_min":   {"enabled": True, "label": "ADX (14) >=", "val": 22.0},
            },
        },
        "Support Breakdown (Bearish)": {
            "enabled": False,
            "desc": "Closes below prior 20-day support low with heavy selling volume.",
            "rules": {
                "broke_low": {"enabled": True, "label": "Close < 20D Low", "val": None},
                "vol_mult":  {"enabled": True, "label": "Volume > 20D Avg x", "val": 1.5},
            },
        },
        "About to Breakdown (Bearish)": {
            "enabled": False,
            "desc": "Hovering near 52W low in a tight 5D range below EMA 22.",
            "rules": {
                "near_52w_low": {"enabled": True, "label": "Within % of 52W Low", "val": 4.5},
                "tight_5d":     {"enabled": True, "label": "5D Tight Range <= %", "val": 5.0},
                "below_ema":    {"enabled": True, "label": "Price < EMA 22", "val": None},
            },
        },
    }

    # Pro Multi-Timeframe RSI (Min & Max bounds)
    pro_rsi_config = {
        "rsi_1h": {"enabled": False, "label": "Hourly (1H) RSI",  "min": 50.0, "max": 100.0},
        "rsi_1d": {"enabled": True,  "label": "Daily (1D) RSI",   "min": 0.0,  "max": 40.0},
        "rsi_1w": {"enabled": True,  "label": "Weekly (1W) RSI",  "min": 60.0, "max": 100.0},
        "rsi_1m": {"enabled": True,  "label": "Monthly (1M) RSI", "min": 60.0, "max": 100.0},
    }

    # Pro Flexible Individual EMA / SMA Checks
    pro_ma_config = {
        "ema22":  {"enabled": False, "label": "Price vs EMA 22",  "op": "Below (<)"},
        "ema50":  {"enabled": False, "label": "Price vs EMA 50",  "op": "Above (>)"},
        "ema200": {"enabled": False, "label": "Price vs EMA 200", "op": "Above (>)"},
        "sma20":  {"enabled": False, "label": "Price vs SMA 20",  "op": "Above (>)"},
        "sma50":  {"enabled": False, "label": "Price vs SMA 50",  "op": "Above (>)"},
        "sma200": {"enabled": False, "label": "Price vs SMA 200", "op": "Above (>)"},
    }

    # Pro Other Technical Indicators
    pro_config = {
        "c1_200d_base": {"enabled": False, "label": "200D High Base (C1)", "val": None},
        "c2_120d_brk":  {"enabled": False, "label": "120D Close Breakout (C2)", "val": None},
        "stoch_rsi":    {"enabled": False, "label": "Stoch RSI %K >=", "val": 60.0},
        "stoch_cross":  {"enabled": False, "label": "Stoch RSI %K > %D", "val": None},
        "macd_bull":    {"enabled": False, "label": "MACD > Signal (Bullish)", "val": None},
        "macd_bear":    {"enabled": False, "label": "MACD < Signal (Bearish)", "val": None},
        "vwap_1h":      {"enabled": False, "label": "1H Price > VWAP", "val": None},
        "adx_min":      {"enabled": False, "label": "ADX (14) >=", "val": 20.0},
        "vol_mult":     {"enabled": False, "label": "Volume > 20D Avg x", "val": 1.5},
    }

    # Pro Dynamic Lookback Price & Reversal Rules
    pro_price_rules = {
        "trend_reversal": {
            "enabled": False,
            "label": "Downtrend -> Uptrend (HH/HL) Near High %",
            "period": "6M (126D)",
            "pct": 5.0,
        },
        "near_high": {
            "enabled": False,
            "label": "Close within % BELOW Period High",
            "period": "1Y / 52W (252D)",
            "pct": 5.0,
        },
        "above_high": {
            "enabled": False,
            "label": "Breakout % ABOVE Prior Period High",
            "period": "6M (126D)",
            "pct": 2.0,
        },
        "near_low": {
            "enabled": False,
            "label": "Close within % ABOVE Period Low",
            "period": "3M (63D)",
            "pct": 5.0,
        },
        "below_low": {
            "enabled": False,
            "label": "Breakdown % BELOW Prior Period Low",
            "period": "3M (63D)",
            "pct": 2.0,
        },
        "near_support": {
            "enabled": False,
            "label": "Near Support (EMA / Swing Low) %",
            "period": "1M (21D)",
            "pct": 2.5,
        },
        "near_resistance": {
            "enabled": False,
            "label": "Near Resistance (Swing High) %",
            "period": "3M (63D)",
            "pct": 2.5,
        },
    }

    # --- Portrait-Safe UI Builders ---
    def build_rsi_minmax_row(rsi_dict):
        def on_check(e):
            rsi_dict["enabled"] = e.control.value

        def on_min(e):
            txt = e.control.value.strip()
            try:
                rsi_dict["min"] = float(txt) if txt != "" else None
            except ValueError:
                pass

        def on_max(e):
            txt = e.control.value.strip()
            try:
                rsi_dict["max"] = float(txt) if txt != "" else None
            except ValueError:
                pass

        cb_row, _ = wrap_checkbox(rsi_dict["label"], rsi_dict["enabled"], on_check, size=12)
        return ft.Container(
            bgcolor="#0F172A",
            border_radius=6,
            padding=6,
            content=ft.Column([
                cb_row,
                ft.Row([
                    ft.TextField(
                        label="Min >=",
                        value="" if rsi_dict["min"] is None else str(int(rsi_dict["min"])),
                        expand=True, height=38, text_size=12, content_padding=6,
                        keyboard_type=ft.KeyboardType.NUMBER, on_change=on_min,
                    ),
                    ft.TextField(
                        label="Max <=",
                        value="" if rsi_dict["max"] is None else str(int(rsi_dict["max"])),
                        expand=True, height=38, text_size=12, content_padding=6,
                        keyboard_type=ft.KeyboardType.NUMBER, on_change=on_max,
                    ),
                ], spacing=8),
            ], spacing=4),
        )

    def build_ma_flex_row(ma_dict):
        def on_check(e):
            ma_dict["enabled"] = e.control.value

        def on_op(e):
            ma_dict["op"] = e.control.value

        cb_row, _ = wrap_checkbox(ma_dict["label"], ma_dict["enabled"], on_check, size=12)
        return ft.Row([
            ft.Container(content=cb_row, expand=True),
            ft.Dropdown(
                value=ma_dict["op"],
                options=[ft.dropdown.Option("Above (>)"), ft.dropdown.Option("Below (<)")],
                width=112,
                text_size=11,
                on_select=on_op,
            ),
        ], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER)

    def build_rule_row(rule_dict):
        def on_check(e):
            rule_dict["enabled"] = e.control.value

        cb_row, _ = wrap_checkbox(rule_dict["label"], rule_dict["enabled"], on_check, size=12)
        if rule_dict["val"] is None:
            return cb_row

        def on_num(e):
            try:
                rule_dict["val"] = float(e.control.value)
            except ValueError:
                pass

        return ft.Row([
            ft.Container(content=cb_row, expand=True),
            ft.TextField(
                value=str(rule_dict["val"]),
                width=64, height=36, text_size=12, content_padding=6,
                keyboard_type=ft.KeyboardType.NUMBER, on_change=on_num,
            ),
        ], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER)

    def build_preset_card(name):
        p_data = preset_config[name]
        rules_col = ft.Column(
            visible=False,
            spacing=4,
            controls=[build_rule_row(r) for r in p_data["rules"].values()],
        )

        def toggle_preset(e):
            p_data["enabled"] = e.control.value

        def toggle_expand(e):
            rules_col.visible = not rules_col.visible
            page.update()

        is_bear = "(Bearish)" in name
        border_col = "#7F1D1D" if is_bear else "#1E293B"
        cb_row, _ = wrap_checkbox(name, p_data["enabled"], toggle_preset, size=13, weight=ft.FontWeight.W_600)

        return ft.Container(
            bgcolor="#111827",
            border=ft.Border.all(1, border_col),
            border_radius=8,
            padding=8,
            content=ft.Column([
                ft.Row([
                    ft.Container(content=cb_row, expand=True),
                    ft.IconButton(icon=ft.Icons.TUNE, icon_size=18, tooltip="Adjust sub-rules", on_click=toggle_expand),
                ], vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ft.Text(p_data["desc"], size=11, color="#94A3B8"),
                rules_col,
            ], spacing=3),
        )

    def build_price_rule_row(rule_dict):
        def on_check(e):
            rule_dict["enabled"] = e.control.value

        def on_period(e):
            rule_dict["period"] = e.control.value

        def on_pct(e):
            try:
                rule_dict["pct"] = float(e.control.value)
            except ValueError:
                pass

        cb_row, _ = wrap_checkbox(rule_dict["label"], rule_dict["enabled"], on_check, size=12)
        return ft.Container(
            bgcolor="#0F172A",
            border_radius=6,
            padding=6,
            content=ft.Column([
                cb_row,
                ft.Row([
                    ft.Dropdown(
                        value=rule_dict["period"],
                        options=[ft.dropdown.Option(k) for k in LOOKBACK_DAYS.keys()],
                        expand=True, text_size=12, on_select=on_period,
                    ),
                    ft.TextField(
                        label="%",
                        value=str(rule_dict["pct"]),
                        width=68, height=40, text_size=12, content_padding=6,
                        keyboard_type=ft.KeyboardType.NUMBER, on_change=on_pct,
                    ),
                ], spacing=8),
            ], spacing=4),
        )

    # --- Watchlist, Chart Theme, Durations & Pagination ---
    watchlist_dropdown = ft.Dropdown(
        label="Watchlist / Index",
        value="NIFTY 500",
        options=[ft.dropdown.Option(k) for k in INDEX_URLS.keys()],
        expand=True, text_size=12,
    )

    chart_theme_dropdown = ft.Dropdown(
        label="Chart Theme",
        value="Dark",
        options=[
            ft.dropdown.Option("Dark", "Dark (Night)"),
            ft.dropdown.Option("Light", "Light (Day)"),
        ],
        expand=True, text_size=12,
    )

    dpi_dropdown = ft.Dropdown(
        label="Chart DPI",
        value="100",
        options=[
            ft.dropdown.Option("100", "Fast (100)"),
            ft.dropdown.Option("150", "HD (150)"),
        ],
        expand=True, text_size=12,
    )

    dd_dur_1h = ft.Dropdown(label="1H Duration", value="15D (100)", options=[ft.dropdown.Option(k) for k in CHART_DURATIONS["1H"].keys()], expand=True, text_size=12)
    dd_dur_1d = ft.Dropdown(label="1D Duration", value="9M (190)", options=[ft.dropdown.Option(k) for k in CHART_DURATIONS["1D"].keys()], expand=True, text_size=12)
    dd_dur_1w = ft.Dropdown(label="1W Duration", value="5Y (260)", options=[ft.dropdown.Option(k) for k in CHART_DURATIONS["1W"].keys()], expand=True, text_size=12)
    dd_dur_1m = ft.Dropdown(label="1M Duration", value="15Y (180)", options=[ft.dropdown.Option(k) for k in CHART_DURATIONS["1M"].keys()], expand=True, text_size=12)

    draw_sr_row, draw_sr_checkbox = wrap_checkbox("Draw Support & Resistance Lines", True, None, size=12)

    chart_settings_tile = ft.ExpansionTile(
        title=ft.Text("Chart Durations & S/R Settings", size=13, weight=ft.FontWeight.W_600),
        subtitle=ft.Text("1D: 9M (crisp) | 1W: 5Y | 1M: 15Y | 1H: 15D", size=11, color="#94A3B8"),
        controls=[
            ft.Row([dd_dur_1h, dd_dur_1d], spacing=8),
            ft.Container(height=6),
            ft.Row([dd_dur_1w, dd_dur_1m], spacing=8),
            draw_sr_row,
        ],
    )

    start_idx_input = ft.TextField(label="Start #", value="1", expand=True, height=42, text_size=12, content_padding=6, keyboard_type=ft.KeyboardType.NUMBER)
    batch_size_input = ft.TextField(label="Batch Size", value="50", expand=True, height=42, text_size=12, content_padding=6, keyboard_type=ft.KeyboardType.NUMBER)

    def advance_batch(e):
        try:
            s = int(start_idx_input.value)
            b = int(batch_size_input.value)
            start_idx_input.value = str(s + b)
            page.update()
            start_scan(None)
        except ValueError:
            pass

    next_batch_btn = ft.Button("NEXT", on_click=advance_batch, bgcolor="#475569", color="white", height=42)
    custom_tickers_input = ft.TextField(label="Custom Tickers (e.g. HAL, TCS)", hint_text="Leave blank to scan index", text_size=12, height=44)

    match_mode_radio = ft.RadioGroup(
        value="ANY",
        content=ft.Column([
            ft.Radio(value="ANY", label="Match ANY preset (OR)"),
            ft.Radio(value="ALL", label="Match ALL presets (AND)"),
        ], spacing=0),
    )

    presets_panel = ft.Column(
        controls=[match_mode_radio] + [build_preset_card(n) for n in preset_config],
        spacing=6,
    )

    pro_panel = ft.Container(
        visible=False,
        bgcolor="#111827",
        border=ft.Border.all(1, "#1E293B"),
        border_radius=8,
        padding=8,
        content=ft.Column(
            controls=(
                [ft.Text("Multi-Timeframe RSI (Min >= & Max <=)", color="#38BDF8", weight=ft.FontWeight.BOLD, size=13)]
                + [build_rsi_minmax_row(r) for r in pro_rsi_config.values()]
                + [ft.Divider(color="#1E293B"),
                   ft.Text("Flexible Moving Averages (Above / Below)", color="#38BDF8", weight=ft.FontWeight.BOLD, size=13),
                   ft.Text("Example: Below EMA 22 + Above EMA 50 & 200", size=11, color="#94A3B8")]
                + [build_ma_flex_row(r) for r in pro_ma_config.values()]
                + [ft.Divider(color="#1E293B"),
                   ft.Text("Chartink & Technical Indicators", color="#38BDF8", weight=ft.FontWeight.BOLD, size=13)]
                + [build_rule_row(r) for r in pro_config.values()]
                + [ft.Divider(color="#1E293B"),
                   ft.Text("Breakout / Breakdown / S&R Rules", color="#38BDF8", weight=ft.FontWeight.BOLD, size=13)]
                + [build_price_rule_row(r) for r in pro_price_rules.values()]
            ),
            spacing=6,
        ),
    )

    def set_mode(pro_selected: bool):
        is_pro_mode[0] = pro_selected
        presets_panel.visible = not pro_selected
        pro_panel.visible = pro_selected
        beginner_mode_btn.bgcolor = "#1E293B" if pro_selected else "#0284C7"
        pro_mode_btn.bgcolor = "#0284C7" if pro_selected else "#1E293B"
        page.update()

    beginner_mode_btn = ft.Button("PRESETS", bgcolor="#0284C7", color="white", expand=True, height=40, on_click=lambda e: set_mode(False))
    pro_mode_btn = ft.Button("PRO CUSTOM", bgcolor="#1E293B", color="white", expand=True, height=40, on_click=lambda e: set_mode(True))
    mode_row = ft.Row([beginner_mode_btn, pro_mode_btn], spacing=8)

    # --- Gallery & PDF Controls ---
    progress_bar = ft.ProgressBar(color="#06B6D4", visible=False)
    status_label = ft.Text("Ready to scan.", color="#94A3B8", size=12)
    counter_label = ft.Text("Stock 0 of 0 • 0 Shortlisted", color="#E2E8F0", weight=ft.FontWeight.BOLD, size=13)
    chart_holder = ft.Container()
    empty_msg = ft.Text("Run a scan to generate swipeable 4-timeframe charts.", color="#64748B", size=12)

    def update_export_btn():
        cnt = len(shortlisted_charts)
        export_btn.content = f"EXPORT SHORTLISTED PDF ({cnt})"
        export_btn.disabled = cnt == 0
        page.update()

    def show_current_chart():
        idx = current_index[0]
        if idx < len(all_screened_charts):
            item = all_screened_charts[idx]
            chart_holder.content = ft.Image(item["path"], height=480, fit=ft.BoxFit.CONTAIN)
            empty_msg.visible = False
            action_row.visible = True
            counter_label.value = f"{item['ticker']} ({idx + 1}/{len(all_screened_charts)}) • {len(shortlisted_charts)} Shortlisted"
        else:
            chart_holder.content = None
            empty_msg.value = (
                "All screened charts reviewed! Tap Export below."
                if all_screened_charts else "No stocks matched your filters in this batch."
            )
            empty_msg.visible = True
            action_row.visible = False
            counter_label.value = f"Finished • {len(shortlisted_charts)} Shortlisted"
        page.update()

    def do_shortlist(e=None):
        idx = current_index[0]
        if idx < len(all_screened_charts):
            path = all_screened_charts[idx]["path"]
            if path not in shortlisted_charts:
                shortlisted_charts.append(path)
            current_index[0] += 1
            update_export_btn()
            show_current_chart()

    def do_discard(e=None):
        if current_index[0] < len(all_screened_charts):
            current_index[0] += 1
            show_current_chart()

    def on_swipe_end(e: ft.DragEndEvent):
        if e.primary_velocity is None:
            return
        if e.primary_velocity > 250:
            do_shortlist()
        elif e.primary_velocity < -250:
            do_discard()

    swipe_container = ft.GestureDetector(
        on_horizontal_drag_end=on_swipe_end,
        content=ft.Container(
            alignment=ft.Alignment.CENTER,
            content=ft.Column([chart_holder, empty_msg], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
        ),
    )

    def notify(msg: str):
        status_label.value = msg
        try:
            page.open(ft.SnackBar(ft.Text(msg)))
        except Exception:
            pass
        page.update()

    def export_shortlisted_pdf(e):
        if not shortlisted_charts:
            notify("No charts shortlisted! Swipe right to select stocks first.")
            return

        imgs = []
        for path in shortlisted_charts:
            if os.path.exists(path):
                imgs.append(Image.open(path).convert("RGB"))

        if imgs:
            ts = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
            pdf_path = os.path.join(OUTPUT_DIR, f"Shortlisted_NSE_Charts_{ts}.pdf")
            imgs[0].save(pdf_path, save_all=True, append_images=imgs[1:])
            notify(f"Saved {len(imgs)} shortlisted charts to: {pdf_path}")

    # --- Background Scanner Thread (Crash-Proof) ---
    def run_scan_worker():
        def set_status(msg):
            status_label.value = msg
            page.update()

        stop_flag[0] = False
        all_screened_charts.clear()
        shortlisted_charts.clear()
        current_index[0] = 0
        update_export_btn()

        progress_bar.visible = True
        scan_btn.disabled = True
        stop_btn.visible = True
        page.update()

        try:
            raw_custom = (custom_tickers_input.value or "").strip()
            if raw_custom:
                full_list = [
                    (t.strip().upper() if t.strip().upper().endswith(".NS") else f"{t.strip().upper()}.NS")
                    for t in raw_custom.split(",") if t.strip()
                ]
                watchlist = full_list
                total_universe = len(full_list)
            else:
                idx_name = watchlist_dropdown.value
                set_status(f"Loading {idx_name} constituents...")
                full_list = fetch_watchlist(idx_name, status_cb=set_status)
                total_universe = len(full_list)

                try:
                    start_i = max(int(start_idx_input.value) - 1, 0)
                except ValueError:
                    start_i = 0
                try:
                    batch_sz = max(int(batch_size_input.value), 1)
                except ValueError:
                    batch_sz = 50

                watchlist = full_list[start_i:start_i + batch_sz]
                if not watchlist:
                    set_status(f"Start #{start_i + 1} exceeds {idx_name} size ({total_universe}). Reset Start # to 1.")
                    return

            is_pro = is_pro_mode[0]
            dpi_val = int(dpi_dropdown.value)
            selected_theme = chart_theme_dropdown.value
            show_sr = draw_sr_checkbox.value
            dur_cfg = {
                "1H": (dd_dur_1h.value, CHART_DURATIONS["1H"][dd_dur_1h.value]),
                "1D": (dd_dur_1d.value, CHART_DURATIONS["1D"][dd_dur_1d.value]),
                "1W": (dd_dur_1w.value, CHART_DURATIONS["1W"][dd_dur_1w.value]),
                "1M": (dd_dur_1m.value, CHART_DURATIONS["1M"][dd_dur_1m.value]),
            }

            for i, sym in enumerate(watchlist):
                if stop_flag[0]:
                    set_status("Scan stopped by user.")
                    break

                set_status(f"Scanning {sym} ({i + 1}/{len(watchlist)} of {total_universe})...")

                try:
                    df_1d = compute_indicators(yf.download(sym, period="2y", interval="1d", progress=False))
                    if df_1d is None or len(df_1d) < 60:
                        continue

                    if not is_pro:
                        matched, tag = evaluate_stock(
                            None, df_1d, None, None,
                            preset_cfg=preset_config,
                            match_mode=match_mode_radio.value,
                            pro_rsi_cfg=pro_rsi_config,
                            pro_ma_cfg=pro_ma_config,
                            pro_cfg=pro_config,
                            pro_price_cfg=pro_price_rules,
                            is_pro_mode=False,
                        )
                        if not matched:
                            time.sleep(0.1)
                            continue
                        df_1h = compute_indicators(yf.download(sym, period="60d", interval="1h", progress=False))
                        df_1w = compute_indicators(yf.download(sym, period="5y", interval="1wk", progress=False))
                        df_1m = compute_indicators(yf.download(sym, period="max", interval="1mo", progress=False))
                    else:
                        df_1h = compute_indicators(yf.download(sym, period="60d", interval="1h", progress=False))
                        df_1w = compute_indicators(yf.download(sym, period="5y", interval="1wk", progress=False))
                        df_1m = compute_indicators(yf.download(sym, period="max", interval="1mo", progress=False))
                        matched, tag = evaluate_stock(
                            df_1h, df_1d, df_1w, df_1m,
                            preset_cfg=preset_config,
                            match_mode=match_mode_radio.value,
                            pro_rsi_cfg=pro_rsi_config,
                            pro_ma_cfg=pro_ma_config,
                            pro_cfg=pro_config,
                            pro_price_cfg=pro_price_rules,
                            is_pro_mode=True,
                        )

                    if matched:
                        path = render_stacked_chart(
                            sym, df_1h, df_1d, df_1w, df_1m, tag,
                            dpi=dpi_val, theme=selected_theme, draw_sr=show_sr, dur_cfg=dur_cfg
                        )
                        all_screened_charts.append({"ticker": sym, "path": path, "reason": tag})

                    time.sleep(0.15)
                except Exception as ex:
                    print(f"Skipped {sym}: {ex}")

            set_status(f"Done! {len(all_screened_charts)} stocks matched in this batch.")
        except Exception as ex:
            set_status(f"Scan error: {ex}")
        finally:
            progress_bar.visible = False
            scan_btn.disabled = False
            stop_btn.visible = False
            show_current_chart()

    def start_scan(e):
        threading.Thread(target=run_scan_worker, daemon=True).start()

    def stop_scan(e):
        stop_flag[0] = True

    scan_btn = ft.Button("RUN SCAN", on_click=start_scan, bgcolor="#0284C7", color="white", height=44, expand=True)
    stop_btn = ft.Button("STOP", on_click=stop_scan, bgcolor="#DC2626", color="white", height=44, visible=False)

    action_row = ft.Row(
        visible=False,
        spacing=10,
        controls=[
            ft.Button("Discard", on_click=do_discard, bgcolor="#EF4444", color="white", expand=True),
            ft.Button("Shortlist", on_click=do_shortlist, bgcolor="#10B981", color="white", expand=True),
        ],
    )

    export_btn = ft.Button(
        "EXPORT SHORTLISTED PDF (0)",
        disabled=True,
        on_click=export_shortlisted_pdf,
        bgcolor="#06B6D4",
        color="white",
        height=46,
    )

    disclaimer = ft.Text(
        "Disclaimer: Technical charting & screening utility for educational purposes only. Not SEBI-registered investment advice.",
        size=10,
        color="#64748B",
        text_align=ft.TextAlign.CENTER,
    )

    page.add(
        ft.Container(height=28),
        ft.Row([
            ft.Icon(ft.Icons.TRENDING_UP, color="#10B981", size=24),
            ft.Text("NSE Trending Screener", size=19, weight=ft.FontWeight.BOLD),
        ], alignment=ft.MainAxisAlignment.CENTER),
        mode_row,
        ft.Row([watchlist_dropdown]),
        ft.Row([chart_theme_dropdown, dpi_dropdown], spacing=8),
        chart_settings_tile,
        ft.Row([start_idx_input, batch_size_input, next_batch_btn], spacing=6),
        ft.Row([scan_btn, stop_btn], spacing=8),
        custom_tickers_input,
        presets_panel,
        pro_panel,
        progress_bar,
        status_label,
        ft.Divider(color="#1E293B"),
        ft.Column([
            counter_label,
            swipe_container,
            action_row,
            ft.Container(height=6),
            export_btn,
            ft.Container(height=8),
            disclaimer,
        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
    )


if __name__ == "__main__":
    ft.run(main)
