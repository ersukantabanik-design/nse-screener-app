import base64
import datetime
import io
import os
import re
import threading
import zipfile

import flet as ft
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.patches import Rectangle
from PIL import Image as PILImage

matplotlib.use("Agg")

# ==============================================================================
# 1. NSE INDEX & EQUITY UNIVERSES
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
    "NIFTY 750 / TOTAL MARKET": "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "ALL NSE STOCKS": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
}

UNIVERSE_CACHE: dict[str, list[str]] = {}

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
    "1M (20 Days)": 20,
    "3M (63 Days)": 63,
    "6M (126 Days)": 126,
    "1Y (252 Days)": 252,
}


def to_yf_ticker(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym in INDEX_YF_MAP:
        return INDEX_YF_MAP[sym]
    if sym.endswith(".NS") or sym.startswith("^"):
        return sym
    return f"{sym}.NS"


def fetch_universe_symbols(universe_name: str, custom_text: str = "") -> list[str]:
    if universe_name == "CUSTOM TICKERS":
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
# 2. TECHNICAL INDICATORS & FLEXIBLE PRO SCREENER ENGINE
# ==============================================================================
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def evaluate_flexible_rules(symbol: str, cfg: dict) -> tuple[bool, str]:
    """
    Evaluates:
    - Custom EMA 1/2/3 (individual enable, custom period, Above/Below)
    - Multi-TF RSI (1H, 1D, 1W, 1M) with individual enable + Min/Max
    - Breakout / About to Breakout / Breakdown / About to Breakdown / Tight Consolidation / HH-HL
    - Custom Volume Spike (Multiplier x N-day Average)
    """
    df_1d = fetch_ohlcv(symbol, "1d", "2y")
    if df_1d.empty or len(df_1d) < 30:
        return False, ""

    close = df_1d["Close"]
    high = df_1d["High"]
    low = df_1d["Low"]
    vol = df_1d["Volume"]
    c = float(close.iloc[-1])

    rule_results = []
    tags = []

    # 1. Custom EMAs (ANDed together when enabled, or combined via match_mode)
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

    # 2. Breakout / Breakdown / Consolidation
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
        h_now, h_prev = float(high.tail(5).max()), float(high.iloc[-15:-5].max())
        l_now, l_prev = float(low.tail(5).min()), float(low.iloc[-15:-5].min())
        ok = (h_now > h_prev) and (l_now > l_prev)
        rule_results.append(ok)
        if ok:
            tags.append("HH/HL")

    # 3. Custom Volume Spike
    if cfg["chk_vol_spike"]:
        v_period = max(2, int(cfg["vol_period"]))
        v_mult = float(cfg["vol_mult"])
        v_avg = float(vol.iloc[-(v_period + 1) : -1].mean()) if len(vol) > v_period else float(vol.mean())
        v_now = float(vol.iloc[-1])
        ok = (v_avg > 0) and (v_now >= v_mult * v_avg)
        rule_results.append(ok)
        if ok:
            tags.append(f"Vol {v_now / v_avg:.1f}x")

    # Check non-RSI rules first (short-circuit before fetching extra timeframes)
    if rule_results:
        passed_core = all(rule_results) if cfg["match_mode"] == "ALL" else any(rule_results)
        if not passed_core:
            return False, ""

    # 4. Multi-Timeframe RSI (1H, 1D, 1W, 1M) — all enabled RSI filters must pass
    rsi_tags = []
    tf_map = [
        ("1H", "60m", "30d", cfg["rsi_1h"]),
        ("1D", "1d", "1y", cfg["rsi_1d"]),
        ("1W", "1wk", "3y", cfg["rsi_1w"]),
        ("1M", "1mo", "10y", cfg["rsi_1m"]),
    ]
    for label, interval, period, rcfg in tf_map:
        if not rcfg["enabled"]:
            continue
        df_tf = df_1d if label == "1D" else fetch_ohlcv(symbol, interval, period)
        if df_tf.empty or len(df_tf) < 16:
            return False, ""
        val = float(compute_rsi(df_tf["Close"], 14).iloc[-1])
        if not (rcfg["min"] <= val <= rcfg["max"]):
            return False, ""
        rsi_tags.append(f"{label} RSI {val:.1f}")

    summary = " • ".join(tags + rsi_tags) if (tags or rsi_tags) else "Matched"
    return True, summary


# ==============================================================================
# 3. SMART MONEY OI REPORT FETCHER & PARSER (ON-DEMAND)
# ==============================================================================
def extract_op_csv_from_zip(zip_bytes: bytes):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        op_files = [
            info for info in zf.infolist()
            if info.filename.lower().endswith(".csv")
            and os.path.basename(info.filename).lower().startswith("op")
        ]
        if not op_files:
            op_files = [info for info in zf.infolist() if info.filename.lower().endswith(".csv")]
        if not op_files:
            return None, None
        largest = max(op_files, key=lambda x: x.file_size)
        return zf.read(largest.filename), os.path.basename(largest.filename)


def fetch_latest_nse_op_bytes(max_lookback_days: int = 7):
    session = requests.Session()
    session.headers.update(NSE_HEADERS)
    today = datetime.date.today()

    for delta in range(max_lookback_days):
        dt = today - datetime.timedelta(days=delta)
        if dt.weekday() >= 5:
            continue
        ddmmyyyy = dt.strftime("%d%m%Y")
        for url in [
            f"https://nsearchives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
            f"https://archives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
        ]:
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    csv_bytes, fname = extract_op_csv_from_zip(resp.content)
                    if csv_bytes:
                        return csv_bytes, ddmmyyyy, fname
            except Exception:
                continue

    raise RuntimeError(
        "Auto-fetch blocked or report not published yet. "
        "Download 'F&O Market Activity Report' from nseindia.com/all-reports-derivatives and tap 'Upload ZIP/CSV'."
    )


def parse_op_csv_to_oi_summary(csv_bytes: bytes, target_symbols: list[str]):
    df = pd.read_csv(io.BytesIO(csv_bytes))
    df.columns = [str(c).strip().upper() for c in df.columns]
    if len(df) > 1:
        df = df.iloc[:-1].copy()

    col0 = df.columns[0]
    if "CONTRACT" in col0 or df[col0].astype(str).str.contains("OPTIDX|OPTSTK", case=False, na=False).any():
        oi_col = df.columns[9] if len(df.columns) > 9 else next((c for c in df.columns if "OI" in c), df.columns[-1])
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
                strike_val = float(strike_str)
                exp_dt = pd.to_datetime(exp_str, format="%d-%b-%Y", errors="coerce")
            except Exception:
                continue
            rows.append(
                {
                    "INSTRUMENT": inst,
                    "SYMBOL": sym,
                    "EXPIRY": exp_dt,
                    "OPT_TYPE": opt_type,
                    "STRIKE": strike_val,
                    "OI_LOTS": oi_val,
                }
            )
        clean_df = pd.DataFrame(rows)
    else:
        inst_col = next((c for c in df.columns if c in ("INSTRUMENT", "FININSTRMTP")), None)
        sym_col = next((c for c in df.columns if c in ("SYMBOL", "TCKRSYMB")), None)
        exp_col = next((c for c in df.columns if c in ("EXPIRY_DT", "XPRYDT")), None)
        opt_col = next((c for c in df.columns if c in ("OPTION_TYP", "OPTNTP")), None)
        strk_col = next((c for c in df.columns if c in ("STRIKE_PR", "STRKPRIC")), None)
        oi_col = next((c for c in df.columns if c in ("OPEN_INT", "OPNINTRST", "OI_NO_CON")), None)
        if not all([inst_col, sym_col, exp_col, opt_col, strk_col, oi_col]):
            raise ValueError("Unrecognized NSE options CSV format.")
        clean_df = pd.DataFrame(
            {
                "INSTRUMENT": df[inst_col].astype(str).str.strip().str.upper(),
                "SYMBOL": df[sym_col].astype(str).str.strip().str.upper(),
                "EXPIRY": pd.to_datetime(df[exp_col], errors="coerce"),
                "OPT_TYPE": df[opt_col].astype(str).str.strip().str.upper(),
                "STRIKE": pd.to_numeric(df[strk_col], errors="coerce"),
                "OI_LOTS": pd.to_numeric(df[oi_col], errors="coerce"),
            }
        )
        clean_df = clean_df[clean_df["OPT_TYPE"].isin(["CE", "PE"])].dropna(subset=["EXPIRY", "STRIKE", "OI_LOTS"])

    if clean_df.empty:
        raise ValueError("No valid OPTIDX/OPTSTK option rows found.")

    clean_df["INST_ORDER"] = clean_df["INSTRUMENT"].apply(lambda x: 0 if "IDX" in x else 1)
    clean_df["OPT_ORDER"] = clean_df["OPT_TYPE"].apply(lambda x: 0 if x == "CE" else 1)
    clean_df = clean_df.sort_values(
        by=["INST_ORDER", "SYMBOL", "OPT_ORDER", "OI_LOTS"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)

    summary_rows = []
    for sym in [s.upper() for s in target_symbols]:
        sub = clean_df[clean_df["SYMBOL"] == sym]
        if sub.empty:
            continue
        earliest_exp = sub["EXPIRY"].min()
        exp_sub = sub[sub["EXPIRY"] == earliest_exp]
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
                "EXPIRY": earliest_exp.strftime("%d-%b-%Y") if pd.notnull(earliest_exp) else "-",
                "MAX_CE_STRIKE": max_ce_strike,
                "MAX_CE_OI": max_ce_oi,
                "MAX_PE_STRIKE": max_pe_strike,
                "MAX_PE_OI": max_pe_oi,
                "PCR_WALL": pcr,
                "BIAS": bias,
            }
        )
    return pd.DataFrame(summary_rows), clean_df


# ==============================================================================
# 4. MULTI-TIMEFRAME CHART ENGINE (EXACT PERFECT CHART VIEW + CUSTOM EMAs)
# ==============================================================================
def fetch_ohlcv(symbol: str, interval: str, period: str) -> pd.DataFrame:
    ticker = to_yf_ticker(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": period, "interval": interval}
    try:
        resp = requests.get(url, headers=YF_HEADERS, params=params, timeout=15)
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
        return df.set_index("Date")
    except Exception:
        return pd.DataFrame()


def plot_tf_panel(
    ax_p,
    ax_v,
    df: pd.DataFrame,
    title: str,
    ce_wall=None,
    pe_wall=None,
    ema_periods=(22, 50, 200),
    show_ema=True,
    show_sr=True,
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
    df = df.tail(90).reset_index()
    n = len(df)
    x = np.arange(n)
    o, h, l, c, v = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values, df["Volume"].values

    for i in range(n):
        col = up_c if c[i] >= o[i] else dn_c
        ax_p.plot([i, i], [l[i], h[i]], color=col, linewidth=1.0, zorder=2)
        bh = max(abs(c[i] - o[i]), (h[i] - l[i]) * 0.02 + 1e-6)
        ax_p.add_patch(Rectangle((i - 0.31, min(o[i], c[i])), 0.62, bh, facecolor=col, edgecolor=col, zorder=3))

    if show_ema:
        ema_colors = ["#38bdf8", "#f59e0b", "#c084fc"]
        for p, col_e in zip(ema_periods, ema_colors):
            if p >= 2 and len(df_full_close) >= min(p, 20):
                e_vals = df_full_close.ewm(span=p, adjust=False).mean().tail(n).values
                ax_p.plot(x, e_vals, color=col_e, linewidth=1.2, label=f"EMA {p}", zorder=4)

    if show_sr and n >= 20:
        res_lvl = float(np.max(h[-30:]))
        sup_lvl = float(np.min(l[-30:]))
        ax_p.axhline(res_lvl, color="#fb7185", linestyle=":", linewidth=1.0, alpha=0.8)
        ax_p.axhline(sup_lvl, color="#34d399", linestyle=":", linewidth=1.0, alpha=0.8)

    if ce_wall and ce_wall > 0:
        ax_p.axhline(ce_wall, color="#f43f5e", linestyle="--", linewidth=1.6, zorder=5)
        ax_p.text(n - 1, ce_wall, f" MAX CE OI (Cap): {ce_wall:,.0f} ", color="#fff", backgroundcolor="#be123c", fontsize=8, fontweight="bold", ha="right", va="bottom", zorder=6)
    if pe_wall and pe_wall > 0:
        ax_p.axhline(pe_wall, color="#10b981", linestyle="--", linewidth=1.6, zorder=5)
        ax_p.text(n - 1, pe_wall, f" MAX PE OI (Floor): {pe_wall:,.0f} ", color="#fff", backgroundcolor="#047857", fontsize=8, fontweight="bold", ha="right", va="top", zorder=6)

    ax_p.axhline(c[-1], color="#94a3b8", linestyle=":", linewidth=0.9)
    ax_p.set_title(f"{title}  |  LTP: {c[-1]:,.2f}", color=fg, fontsize=10, fontweight="bold", loc="left", pad=4)
    ax_p.grid(True, color=grid_c, linewidth=0.5, alpha=0.8)
    ax_p.tick_params(colors=fg, labelsize=8)
    ax_p.yaxis.tick_right()
    ax_p.set_xlim(-1, n + 1)
    ax_p.set_xticklabels([])

    # Dedicated Volume Panel for this timeframe
    v_cols = [up_c if c[i] >= o[i] else dn_c for i in range(n)]
    if np.nanmax(v) > 0:
        ax_v.bar(x, v, width=0.65, color=v_cols, alpha=0.82, zorder=2)
        ax_v.plot(x, pd.Series(v).rolling(20, min_periods=1).mean(), color="#fbbf24", linewidth=1.0, zorder=3)
        ax_v.set_ylabel("Vol", color=fg, fontsize=7)
    else:
        ax_v.text(0.5, 0.5, "Index volume N/A on Yahoo feed", color="#94a3b8", fontsize=7.5, ha="center", va="center", transform=ax_v.transAxes)

    ax_v.grid(True, color=grid_c, linewidth=0.4, alpha=0.6)
    ax_v.tick_params(colors=fg, labelsize=7)
    ax_v.yaxis.tick_right()
    ax_v.set_xlim(-1, n + 1)

    date_col = df.columns[0]
    ticks = np.linspace(0, n - 1, min(6, n), dtype=int)
    labels = [
        df[date_col].iloc[p].strftime("%d %b %H:%M" if "1H" in title else "%d %b %y")
        if hasattr(df[date_col].iloc[p], "strftime") else str(df[date_col].iloc[p])[:10]
        for p in ticks
    ]
    ax_v.set_xticks(ticks)
    ax_v.set_xticklabels(labels, fontsize=7, color=fg)


def generate_chart_png_bytes(
    symbol: str,
    ce_wall=None,
    pe_wall=None,
    include_monthly=False,
    ema_periods=(22, 50, 200),
    show_ema=True,
    show_sr=True,
    dark_mode=True,
) -> bytes:
    tfs = [
        ("1H (Hourly + Hourly Vol)", "60m", "30d"),
        ("1D (Daily + Daily Vol)", "1d", "1y"),
        ("1W (Weekly + Weekly Vol)", "1wk", "3y"),
    ]
    if include_monthly:
        tfs.append(("1M (Monthly + Monthly Vol)", "1mo", "10y"))

    ratios = []
    for _ in tfs:
        ratios.extend([3.2, 1.0])

    bg = "#0f172a" if dark_mode else "#ffffff"
    fig, axes = plt.subplots(
        nrows=len(tfs) * 2,
        ncols=1,
        figsize=(10.5, 4.0 * len(tfs)),
        gridspec_kw={"height_ratios": ratios, "hspace": 0.22},
        facecolor=bg,
    )

    oi_txt = f"  |  OI Floor: {pe_wall:,.0f} PE  •  OI Cap: {ce_wall:,.0f} CE" if (ce_wall or pe_wall) else ""
    fig.suptitle(f"{symbol.upper()}{oi_txt}", color="#f8fafc" if dark_mode else "#0f172a", fontsize=12, fontweight="bold", y=0.995)

    for idx, (label, interval, period) in enumerate(tfs):
        df = fetch_ohlcv(symbol, interval, period)
        plot_tf_panel(
            axes[idx * 2], axes[idx * 2 + 1], df, label,
            ce_wall=ce_wall, pe_wall=pe_wall, ema_periods=ema_periods,
            show_ema=show_ema, show_sr=show_sr, dark_mode=dark_mode,
        )

    plt.subplots_adjust(left=0.04, right=0.91, top=0.955, bottom=0.03)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


# ==============================================================================
# 5. FLET MOBILE-SAFE UI
# ==============================================================================
def main(page: ft.Page):
    page.title = "NSE Trending OI"
    page.theme_mode = ft.ThemeMode.DARK
    page.padding = 12
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "oi_summary_df": pd.DataFrame(),
        "oi_full_df": pd.DataFrame(),
        "oi_date": datetime.date.today().strftime("%d%m%Y"),
        "dark_chart": True,
        "include_monthly": False,
        "show_ema": True,
        "show_sr": True,
        "scan_matches": [],
        "current_idx": 0,
        "shortlisted": {},
        "current_png": None,
        "current_symbol": None,
    }

    # --- Shared Chart Viewer ---
    chart_status = ft.Text("Run a scan or tap any F&O OI card to view 1H/1D/1W + Volume charts.", size=12, color=ft.Colors.BLUE_GREY_300)
    chart_img = ft.Image(src_base64="", visible=False, fit=ft.ImageFit.CONTAIN)
    chart_loader = ft.ProgressRing(visible=False, width=22, height=22)
    shortlist_badge = ft.Text("Shortlisted: 0", size=12, weight=ft.FontWeight.BOLD, color=ft.Colors.GREEN_300)

    def get_active_ema_periods():
        try:
            return (
                int(ema1_period.value or 22),
                int(ema2_period.value or 50),
                int(ema3_period.value or 200),
            )
        except Exception:
            return (22, 50, 200)

    def show_chart(symbol: str, ce_wall=None, pe_wall=None, note: str = ""):
        chart_loader.visible = True
        chart_img.visible = False
        chart_status.value = f"Loading 1H / 1D / 1W + Volume for {symbol}..."
        page.update()

        def worker():
            try:
                png = generate_chart_png_bytes(
                    symbol,
                    ce_wall=ce_wall,
                    pe_wall=pe_wall,
                    include_monthly=state["include_monthly"],
                    ema_periods=get_active_ema_periods(),
                    show_ema=state["show_ema"],
                    show_sr=state["show_sr"],
                    dark_mode=state["dark_chart"],
                )
                state["current_png"] = png
                state["current_symbol"] = symbol
                chart_img.src_base64 = base64.b64encode(png).decode("utf-8")
                chart_img.visible = True
                chart_status.value = f"{symbol} {f'({note})' if note else ''} — Loaded with per-candle Volume"
            except Exception as ex:
                chart_status.value = f"Chart error ({symbol}): {ex}"
            finally:
                chart_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    def load_gallery_index(idx: int):
        matches = state["scan_matches"]
        if not matches:
            return
        idx = max(0, min(idx, len(matches) - 1))
        state["current_idx"] = idx
        sym, note = matches[idx]
        ce_w, pe_w = None, None
        if not state["oi_summary_df"].empty:
            m = state["oi_summary_df"][state["oi_summary_df"]["SYMBOL"] == sym]
            if not m.empty:
                ce_w, pe_w = m.iloc[0]["MAX_CE_STRIKE"], m.iloc[0]["MAX_PE_STRIKE"]
        show_chart(sym, ce_wall=ce_w, pe_wall=pe_w, note=f"{idx + 1}/{len(matches)} • {note}")

    def on_shortlist(e):
        if state["current_symbol"] and state["current_png"]:
            state["shortlisted"][state["current_symbol"]] = state["current_png"]
            shortlist_badge.value = f"Shortlisted: {len(state['shortlisted'])}"
            if state["scan_matches"] and state["current_idx"] + 1 < len(state["scan_matches"]):
                load_gallery_index(state["current_idx"] + 1)
            else:
                page.update()

    def on_discard(e):
        if state["scan_matches"] and state["current_idx"] + 1 < len(state["scan_matches"]):
            load_gallery_index(state["current_idx"] + 1)

    def on_export_pdf(e):
        if not state["shortlisted"]:
            chart_status.value = "Shortlist at least 1 chart first before exporting PDF."
            page.update()
            return
        out_pdf = f"NSE_Shortlisted_{datetime.date.today().strftime('%d%m%Y')}.pdf"
        try:
            imgs = [PILImage.open(io.BytesIO(b)).convert("RGB") for b in state["shortlisted"].values()]
            imgs[0].save(out_pdf, save_all=True, append_images=imgs[1:])
            chart_status.value = f"Exported {len(imgs)} charts to {os.path.abspath(out_pdf)}"
        except Exception as ex:
            chart_status.value = f"PDF export error: {ex}"
        page.update()

    # ==========================================================================
    # VIEW 1: PRO FLEXIBLE NSE TRENDING SCREENER
    # ==========================================================================
    universe_dd = ft.Dropdown(
        label="NSE Universe",
        value="NIFTY 50",
        expand=True,
        options=[
            ft.dropdown.Option("NIFTY 50"),
            ft.dropdown.Option("NIFTY 100"),
            ft.dropdown.Option("NIFTY MIDCAP 150"),
            ft.dropdown.Option("NIFTY SMALLCAP 250"),
            ft.dropdown.Option("NIFTY 500"),
            ft.dropdown.Option("NIFTY 750 / TOTAL MARKET"),
            ft.dropdown.Option("ALL NSE STOCKS"),
            ft.dropdown.Option("CUSTOM TICKERS"),
        ],
    )
    match_mode_dd = ft.Dropdown(
        label="Rule Logic",
        value="ALL",
        width=115,
        options=[ft.dropdown.Option("ALL"), ft.dropdown.Option("ANY")],
    )
    custom_tickers_tf = ft.TextField(label="Custom Tickers (comma-separated)", hint_text="RELIANCE, TCS, SBIN")
    start_num_tf = ft.TextField(label="Start #", value="1", width=90)
    batch_size_tf = ft.TextField(label="Batch Size", value="20", width=105)

    # --- A. Custom EMA Controls (Check + Period + Above/Below) ---
    ema1_chk = ft.Checkbox(label="EMA 1", value=True)
    ema1_period = ft.TextField(label="Period", value="22", width=75)
    ema1_cond = ft.Dropdown(label="Price", value="Above", width=105, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema2_chk = ft.Checkbox(label="EMA 2", value=False)
    ema2_period = ft.TextField(label="Period", value="50", width=75)
    ema2_cond = ft.Dropdown(label="Price", value="Above", width=105, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema3_chk = ft.Checkbox(label="EMA 3", value=True)
    ema3_period = ft.TextField(label="Period", value="200", width=75)
    ema3_cond = ft.Dropdown(label="Price", value="Above", width=105, options=[ft.dropdown.Option("Above"), ft.dropdown.Option("Below")])

    ema_tile = ft.ExpansionTile(
        title=ft.Text("Custom EMA Rules (Above / Below)", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("Mix & match any EMA period (e.g., >200 EMA & <22 EMA)", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=True,
        controls=[
            ft.Container(
                padding=8,
                content=ft.Column(
                    [
                        ft.Row([ema1_chk, ema1_period, ema1_cond], wrap=True),
                        ft.Row([ema2_chk, ema2_period, ema2_cond], wrap=True),
                        ft.Row([ema3_chk, ema3_period, ema3_cond], wrap=True),
                    ],
                    spacing=6,
                ),
            )
        ],
    )

    # --- B. Multi-Timeframe RSI (1H, 1D, 1W, 1M) ---
    rsi_1h_chk = ft.Checkbox(label="1H RSI", value=False)
    rsi_1h_min = ft.TextField(label="Min", value="55", width=75)
    rsi_1h_max = ft.TextField(label="Max", value="100", width=75)

    rsi_1d_chk = ft.Checkbox(label="1D RSI", value=False)
    rsi_1d_min = ft.TextField(label="Min", value="55", width=75)
    rsi_1d_max = ft.TextField(label="Max", value="100", width=75)

    rsi_1w_chk = ft.Checkbox(label="1W RSI", value=False)
    rsi_1w_min = ft.TextField(label="Min", value="55", width=75)
    rsi_1w_max = ft.TextField(label="Max", value="100", width=75)

    rsi_1m_chk = ft.Checkbox(label="1M RSI", value=False)
    rsi_1m_min = ft.TextField(label="Min", value="55", width=75)
    rsi_1m_max = ft.TextField(label="Max", value="100", width=75)

    rsi_tile = ft.ExpansionTile(
        title=ft.Text("Multi-Timeframe RSI (1H / 1D / 1W / 1M)", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("Check any timeframe to filter by Min/Max RSI", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=8,
                content=ft.Column(
                    [
                        ft.Row([rsi_1h_chk, rsi_1h_min, rsi_1h_max], wrap=True),
                        ft.Row([rsi_1d_chk, rsi_1d_min, rsi_1d_max], wrap=True),
                        ft.Row([rsi_1w_chk, rsi_1w_min, rsi_1w_max], wrap=True),
                        ft.Row([rsi_1m_chk, rsi_1m_min, rsi_1m_max], wrap=True),
                    ],
                    spacing=6,
                ),
            )
        ],
    )

    # --- C. Breakout, Breakdown & Consolidation ---
    lookback_dd = ft.Dropdown(
        label="Consolidation / High-Low Lookback",
        value="3M (63 Days)",
        options=[ft.dropdown.Option(k) for k in LOOKBACK_BARS.keys()],
    )
    chk_breakout = ft.Checkbox(label="Breakout (Price > Lookback High)", value=False)
    chk_about_bo = ft.Checkbox(label="About to Breakout (Within 2% of High)", value=False)
    chk_tight_consol = ft.Checkbox(label="Tight Consolidation (<15% Range, Near Top)", value=False)
    chk_breakdown = ft.Checkbox(label="Breakdown (Price < Lookback Low)", value=False)
    chk_about_bd = ft.Checkbox(label="About to Breakdown (Within 2% of Low)", value=False)
    chk_hh_hl = ft.Checkbox(label="Trend Reversal (Higher High / Higher Low)", value=False)

    bo_tile = ft.ExpansionTile(
        title=ft.Text("Breakout / Breakdown & Consolidation", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("1M / 3M / 6M / 1Y consolidation & breakout sub-options", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=8,
                content=ft.Column(
                    [lookback_dd, chk_breakout, chk_about_bo, chk_tight_consol, chk_breakdown, chk_about_bd, chk_hh_hl],
                    spacing=4,
                ),
            )
        ],
    )

    # --- D. Volume Spike Filter ---
    chk_vol_spike = ft.Checkbox(label="Enable Sudden Volume Spike", value=False)
    vol_mult_tf = ft.TextField(label="Spike (x Avg)", value="1.5", width=110)
    vol_period_tf = ft.TextField(label="Avg Days", value="20", width=100)

    vol_tile = ft.ExpansionTile(
        title=ft.Text("Volume Spike Filter", weight=ft.FontWeight.BOLD, size=13),
        subtitle=ft.Text("Custom multiplier vs 20-day / 30-day average volume", size=11, color=ft.Colors.BLUE_GREY_300),
        initially_expanded=False,
        controls=[
            ft.Container(
                padding=8,
                content=ft.Column(
                    [chk_vol_spike, ft.Row([vol_mult_tf, vol_period_tf], wrap=True)],
                    spacing=6,
                ),
            )
        ],
    )

    monthly_sw = ft.Switch(label="1M Chart", value=False, on_change=lambda e: state.update({"include_monthly": e.control.value}))
    ema_sw = ft.Switch(label="EMAs", value=True, on_change=lambda e: state.update({"show_ema": e.control.value}))
    sr_sw = ft.Switch(label="S/R", value=True, on_change=lambda e: state.update({"show_sr": e.control.value}))
    dark_sw = ft.Switch(label="Dark", value=True, on_change=lambda e: state.update({"dark_chart": e.control.value}))

    scan_status = ft.Text("Ready to scan with your custom rules.", size=12, color=ft.Colors.BLUE_GREY_300)
    scan_loader = ft.ProgressRing(visible=False, width=20, height=20)

    def build_scan_config():
        return {
            "match_mode": match_mode_dd.value,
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
        scan_loader.visible = True
        scan_status.value = f"Fetching {universe_dd.value} constituents..."
        page.update()

        def worker():
            try:
                cfg = build_scan_config()
                all_syms = fetch_universe_symbols(universe_dd.value, custom_tickers_tf.value)
                start_i = max(0, int(start_num_tf.value or 1) - 1)
                b_size = max(1, int(batch_size_tf.value or 20))
                batch = all_syms[start_i : start_i + b_size]

                matches = []
                for idx, sym in enumerate(batch, 1):
                    scan_status.value = f"Scanning {idx}/{len(batch)}: {sym} (Universe: {len(all_syms)})..."
                    page.update()
                    ok, note = evaluate_flexible_rules(sym, cfg)
                    if ok:
                        matches.append((sym, note))

                state["scan_matches"] = matches
                state["current_idx"] = 0
                scan_status.value = f"Done! {len(matches)}/{len(batch)} matched in {universe_dd.value}."
                if matches:
                    load_gallery_index(0)
            except Exception as ex:
                scan_status.value = f"Scan error: {ex}"
            finally:
                scan_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    screener_view = ft.Column(
        visible=True,
        spacing=8,
        controls=[
            ft.Row([universe_dd, match_mode_dd]),
            custom_tickers_tf,
            ft.Row([start_num_tf, batch_size_tf, monthly_sw, ema_sw, sr_sw, dark_sw], wrap=True),
            ema_tile,
            rsi_tile,
            bo_tile,
            vol_tile,
            ft.Row([ft.ElevatedButton("Run Batch Scan", icon=ft.Icons.PLAY_ARROW, bgcolor="#2563eb", color="#fff", on_click=on_run_scan), scan_loader]),
            scan_status,
        ],
    )

    # ==========================================================================
    # VIEW 2: ON-DEMAND SMART MONEY OI TRACKER (F&O PRE-MARKET)
    # ==========================================================================
    oi_scope_dd = ft.Dropdown(
        label="F&O Universe (On-Demand)",
        value="ALL_MAJOR",
        expand=True,
        options=[
            ft.dropdown.Option("INDICES", "Indices Only (Nifty, BankNifty, FinNifty...)"),
            ft.dropdown.Option("ALL_MAJOR", "Nifty + BankNifty + Major F&O Stocks (47)"),
            ft.dropdown.Option("CUSTOM", "Custom F&O Symbol"),
        ],
    )
    oi_custom_tf = ft.TextField(label="Custom F&O Symbol", hint_text="e.g. RELIANCE")
    oi_status = ft.Text("On-demand: Tap 'Auto-Fetch NSE' or upload foDDMMYYYY.zip / opDDMMYYYY.csv.", size=12, color=ft.Colors.AMBER_300)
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
        for _, r in sdf.iterrows():
            sym, ce_s, ce_oi, pe_s, pe_oi, exp, pcr, bias = (
                r["SYMBOL"], r["MAX_CE_STRIKE"], r["MAX_CE_OI"], r["MAX_PE_STRIKE"],
                r["MAX_PE_OI"], r["EXPIRY"], r["PCR_WALL"], r["BIAS"],
            )
            oi_cards.controls.append(
                ft.Container(
                    bgcolor="#1e293b",
                    border_radius=10,
                    padding=10,
                    content=ft.Column(
                        [
                            ft.Row(
                                [
                                    ft.Text(f"{sym} ({r['TYPE']})", size=14, weight=ft.FontWeight.BOLD),
                                    ft.Text(f"Exp: {exp}", size=11, color=ft.Colors.BLUE_GREY_300),
                                    ft.Container(
                                        content=ft.Text(f"{bias} | PCR {pcr}", size=10, weight=ft.FontWeight.BOLD),
                                        bgcolor="#0f766e" if pcr >= 1 else "#9f1239",
                                        padding=ft.padding.symmetric(horizontal=8, vertical=3),
                                        border_radius=6,
                                    ),
                                ],
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                            ),
                            ft.Text(f"Call Wall (Cap): {ce_s:,.0f} CE ({ce_oi:,} lots)" if ce_s else "Call Wall: N/A", size=12, color=ft.Colors.RED_300),
                            ft.Text(f"Put Wall (Floor): {pe_s:,.0f} PE ({pe_oi:,} lots)" if pe_s else "Put Wall: N/A", size=12, color=ft.Colors.GREEN_300),
                            ft.ElevatedButton(
                                f"Plot {sym} (1H/1D/1W + Vol + OI Walls)",
                                icon=ft.Icons.CANDLESTICK_CHART,
                                on_click=lambda e, s=sym, c=ce_s, p=pe_s: show_chart(s, ce_wall=c, pe_wall=p, note=f"OI Exp {exp}"),
                            ),
                        ],
                        spacing=5,
                    ),
                )
            )
        page.update()

    def process_oi_bytes(csv_bytes: bytes, ddmmyyyy: str, fname: str):
        sdf, full_df = parse_op_csv_to_oi_summary(csv_bytes, selected_oi_symbols())
        state["oi_summary_df"], state["oi_full_df"], state["oi_date"] = sdf, full_df, ddmmyyyy
        oi_status.value = f"Loaded {len(sdf)} F&O symbols from {fname} ({ddmmyyyy})."
        render_oi_cards(sdf)

    def on_auto_fetch_oi(e):
        oi_loader.visible = True
        oi_status.value = "Fetching latest NSE foDDMMYYYY.zip..."
        page.update()

        def worker():
            try:
                csv_b, dt_s, fn = fetch_latest_nse_op_bytes()
                process_oi_bytes(csv_b, dt_s, fn)
            except Exception as ex:
                oi_status.value = str(ex)
            finally:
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
                oi_status.value = f"Upload error: {ex}"
            finally:
                oi_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_export_excel(e):
        if state["oi_summary_df"].empty:
            oi_status.value = "Fetch or upload OI data first."
            page.update()
            return
        out = f"Options_{state['oi_date']}.xlsx"
        with pd.ExcelWriter(out, engine="openpyxl") as w:
            state["oi_summary_df"].to_excel(w, sheet_name="Smart_Money_Summary", index=False)
            state["oi_full_df"].drop(columns=["INST_ORDER", "OPT_ORDER"], errors="ignore").to_excel(w, sheet_name="Sorted_OPTIDX_OPTSTK", index=False)
        oi_status.value = f"Saved {os.path.abspath(out)}"
        page.update()

    picker = ft.FilePicker(on_result=on_pick_oi_file)
    page.overlay.append(picker)

    oi_view = ft.Column(
        visible=False,
        spacing=10,
        controls=[
            oi_scope_dd,
            oi_custom_tf,
            ft.Row(
                [
                    ft.ElevatedButton("Auto-Fetch NSE", icon=ft.Icons.CLOUD_DOWNLOAD, on_click=on_auto_fetch_oi),
                    ft.OutlinedButton("Upload ZIP/CSV", icon=ft.Icons.UPLOAD_FILE, on_click=lambda _: picker.pick_files(allowed_extensions=["zip", "csv"])),
                    ft.OutlinedButton("Export Excel", icon=ft.Icons.TABLE_VIEW, on_click=on_export_excel),
                    oi_loader,
                ],
                wrap=True,
            ),
            oi_status,
            ft.Divider(),
            oi_cards,
        ],
    )

    # --- Top Mode Switcher ---
    btn_screener = ft.ElevatedButton("NSE Screener", icon=ft.Icons.TRENDING_UP, bgcolor="#2563eb", color="#ffffff", expand=True)
    btn_oi = ft.OutlinedButton("Smart Money OI", icon=ft.Icons.RADAR, expand=True)

    def switch_mode(mode: str):
        is_scr = (mode == "screener")
        screener_view.visible = is_scr
        oi_view.visible = not is_scr
        btn_screener.bgcolor = "#2563eb" if is_scr else "#1e293b"
        btn_oi.bgcolor = "#1e293b" if is_scr else "#2563eb"
        page.update()

    btn_screener.on_click = lambda _: switch_mode("screener")
    btn_oi.on_click = lambda _: switch_mode("oi")

    page.appbar = ft.AppBar(
        title=ft.Text("NSE Trending OI", weight=ft.FontWeight.BOLD),
        bgcolor="#0f172a",
    )

    chart_section = ft.Container(
        bgcolor="#0b1220",
        border_radius=12,
        padding=10,
        content=ft.Column(
            [
                ft.Row(
                    [
                        ft.ElevatedButton("Prev", icon=ft.Icons.ARROW_BACK, on_click=lambda _: load_gallery_index(state["current_idx"] - 1)),
                        ft.ElevatedButton("Shortlist", icon=ft.Icons.CHECK, bgcolor="#15803d", color="#fff", on_click=on_shortlist),
                        ft.OutlinedButton("Next", icon=ft.Icons.CLOSE, on_click=on_discard),
                        ft.OutlinedButton("Export PDF", icon=ft.Icons.PICTURE_AS_PDF, on_click=on_export_pdf),
                        shortlist_badge,
                        chart_loader,
                    ],
                    wrap=True,
                ),
                chart_status,
                chart_img,
            ],
            spacing=8,
        ),
    )

    page.add(
        ft.Row([btn_screener, btn_oi], spacing=8),
        ft.Divider(),
        screener_view,
        oi_view,
        ft.Divider(),
        chart_section,
    )


ft.app(target=main)
