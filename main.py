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
import yfinance as yf
from matplotlib.patches import Rectangle

matplotlib.use("Agg")

# ==============================================================================
# 1. SYMBOL UNIVERSE & TICKER MAPPING (From Article's Major F&O List)
# ==============================================================================
INDICES_LIST = [
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "NIFTYNXT50",
]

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

ALL_ARTICLE_SYMBOLS = INDICES_LIST + MAJOR_FNO_STOCKS

INDEX_YF_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
    "NIFTYNXT50": "^NSMIDCP",
}


def to_yf_ticker(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym in INDEX_YF_MAP:
        return INDEX_YF_MAP[sym]
    if sym.endswith(".NS") or sym.startswith("^"):
        return sym
    return f"{sym}.NS"


# ==============================================================================
# 2. NSE F&O MARKET ACTIVITY REPORT (opddmmyyyy.csv) FETCHER & PARSER
# ==============================================================================
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}


def fetch_latest_nse_op_bytes(max_lookback_days: int = 7):
    """
    Auto-downloads the latest available F&O Market Activity Report zip
    (foDDMMYYYY.zip) from NSE archives and extracts the largest opDDMMYYYY.csv.
    Returns (csv_bytes, date_str_ddmmyyyy, source_filename).
    """
    session = requests.Session()
    session.headers.update(NSE_HEADERS)
    today = datetime.date.today()

    for delta in range(max_lookback_days):
        dt = today - datetime.timedelta(days=delta)
        if dt.weekday() >= 5:  # Skip Saturday/Sunday
            continue
        ddmmyyyy = dt.strftime("%d%m%Y")
        urls = [
            f"https://nsearchives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
            f"https://archives.nseindia.com/archives/fo/mkt/fo{ddmmyyyy}.zip",
        ]
        for url in urls:
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    csv_bytes, fname = extract_op_csv_from_zip(resp.content)
                    if csv_bytes:
                        return csv_bytes, ddmmyyyy, fname
            except Exception:
                continue

    raise RuntimeError(
        "Could not auto-download from NSE (NSE may be blocking this IP or today's report is not yet published). "
        "Download 'F&O Market Activity Report' from nseindia.com/all-reports-derivatives and use 'Upload ZIP / CSV'."
    )


def extract_op_csv_from_zip(zip_bytes: bytes):
    """Extracts the opddmmyyyy.csv (largest options file) from foDDMMYYYY.zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        op_files = [
            info for info in zf.infolist()
            if info.filename.lower().endswith(".csv")
            and os.path.basename(info.filename).lower().startswith("op")
        ]
        if not op_files:
            # Fallback: pick largest CSV in zip
            op_files = [info for info in zf.infolist() if info.filename.lower().endswith(".csv")]
        if not op_files:
            return None, None
        largest = max(op_files, key=lambda x: x.file_size)
        return zf.read(largest.filename), os.path.basename(largest.filename)


def parse_op_csv_to_oi_summary(csv_bytes: bytes, target_symbols: list[str]):
    """
    Replicates the article's exact data workflow:
    1. Deletes last summary row if malformed/total.
    2. Splits OPTIDX above OPTSTK, CE above PE, sorts by OI (Column J) descending.
    3. Extracts earliest expiry's Highest Call (CE) OI Strike & Highest Put (PE) OI Strike.
    Returns (summary_df, full_sorted_df).
    """
    df = pd.read_csv(io.BytesIO(csv_bytes))
    df.columns = [str(c).strip().upper() for c in df.columns]

    # Drop last row (as specified in article instructions)
    if len(df) > 1:
        df = df.iloc[:-1].copy()

    # Format A: Standard opddmmyyyy.csv with CONTRACT_D in Column A and OI in Column J
    col0 = df.columns[0]
    if "CONTRACT" in col0 or df[col0].astype(str).str.contains("OPTIDX|OPTSTK", case=False, na=False).any():
        # Column J is 0-indexed column 9; fallback to any column containing 'OI'
        oi_col = df.columns[9] if len(df.columns) > 9 else next(
            (c for c in df.columns if "OI" in c), df.columns[-1]
        )
        pattern = re.compile(
            r"^(OPTIDX|OPTSTK)\s*([A-Z0-9&\-]+?)\s*(\d{2}-[A-Z]{3}-\d{4})\s*(CE|PE)\s*([\d\.]+)$",
            re.IGNORECASE,
        )

        parsed_rows = []
        for idx, row in df.iterrows():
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
            parsed_rows.append(
                {
                    "INSTRUMENT": inst,
                    "SYMBOL": sym,
                    "EXPIRY": exp_dt,
                    "EXPIRY_STR": exp_str,
                    "OPT_TYPE": opt_type,
                    "STRIKE": strike_val,
                    "OI_LOTS": oi_val,
                }
            )
        clean_df = pd.DataFrame(parsed_rows)
    else:
        # Format B: UDiFF / Standard Bhavcopy columns fallback
        inst_col = next((c for c in df.columns if c in ("INSTRUMENT", "FININSTRMTP")), None)
        sym_col = next((c for c in df.columns if c in ("SYMBOL", "TCKRSYMB")), None)
        exp_col = next((c for c in df.columns if c in ("EXPIRY_DT", "XPRYDT")), None)
        opt_col = next((c for c in df.columns if c in ("OPTION_TYP", "OPTNTP")), None)
        strk_col = next((c for c in df.columns if c in ("STRIKE_PR", "STRKPRIC")), None)
        oi_col = next((c for c in df.columns if c in ("OPEN_INT", "OPNINTRST", "OI_NO_CON")), None)

        if not all([inst_col, sym_col, exp_col, opt_col, strk_col, oi_col]):
            raise ValueError("Unrecognized NSE options CSV format. Please upload opddmmyyyy.csv or foDDMMYYYY.zip.")

        clean_df = pd.DataFrame(
            {
                "INSTRUMENT": df[inst_col].astype(str).str.strip().str.upper(),
                "SYMBOL": df[sym_col].astype(str).str.strip().str.upper(),
                "EXPIRY": pd.to_datetime(df[exp_col], errors="coerce"),
                "EXPIRY_STR": df[exp_col].astype(str).str.strip(),
                "OPT_TYPE": df[opt_col].astype(str).str.strip().str.upper(),
                "STRIKE": pd.to_numeric(df[strk_col], errors="coerce"),
                "OI_LOTS": pd.to_numeric(df[oi_col], errors="coerce"),
            }
        )
        clean_df = clean_df[clean_df["OPT_TYPE"].isin(["CE", "PE"])].dropna(subset=["EXPIRY", "STRIKE", "OI_LOTS"])

    if clean_df.empty:
        raise ValueError("No valid OPTIDX/OPTSTK option rows found in the file.")

    # Sort: OPTIDX above OPTSTK, Symbol A-Z, CE above PE, OI descending
    clean_df["INST_ORDER"] = clean_df["INSTRUMENT"].apply(lambda x: 0 if "IDX" in x else 1)
    clean_df["OPT_ORDER"] = clean_df["OPT_TYPE"].apply(lambda x: 0 if x == "CE" else 1)
    clean_df = clean_df.sort_values(
        by=["INST_ORDER", "SYMBOL", "OPT_ORDER", "OI_LOTS"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)

    # Extract earliest expiry max CE & max PE for requested symbols
    summary_rows = []
    target_upper = [s.upper() for s in target_symbols]

    for sym in target_upper:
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

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, clean_df


# ==============================================================================
# 3. MULTI-TIMEFRAME CHART ENGINE (1H, 1D, 1W, Optional 1M) WITH VOLUME ON EVERY CHART
# ==============================================================================
def fetch_ohlcv(symbol: str, interval: str, period: str) -> pd.DataFrame:
    ticker = to_yf_ticker(symbol)
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    for col in needed:
        if col not in df.columns:
            df[col] = 0.0
    df = df[needed].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df["Volume"] = df["Volume"].fillna(0)
    return df


def plot_timeframe_with_volume(
    ax_price,
    ax_vol,
    df: pd.DataFrame,
    title: str,
    ce_wall: float | None = None,
    pe_wall: float | None = None,
    dark_mode: bool = True,
):
    bg = "#0f172a" if dark_mode else "#ffffff"
    fg = "#e2e8f0" if dark_mode else "#0f172a"
    grid_c = "#1e293b" if dark_mode else "#e2e8f0"
    up_c = "#22c55e"
    dn_c = "#ef4444"

    ax_price.set_facecolor(bg)
    ax_vol.set_facecolor(bg)

    if df.empty:
        ax_price.text(0.5, 0.5, f"{title}: Data unavailable", color=fg, ha="center", va="center", transform=ax_price.transAxes)
        ax_price.set_xticks([])
        ax_vol.set_xticks([])
        return

    # Keep last N bars for crisp mobile readability
    df = df.tail(90).reset_index()
    n = len(df)
    x = np.arange(n)

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    # Candlesticks
    width = 0.62
    for i in range(n):
        c = up_c if closes[i] >= opens[i] else dn_c
        ax_price.plot([i, i], [lows[i], highs[i]], color=c, linewidth=1.0, zorder=2)
        body_low = min(opens[i], closes[i])
        body_h = max(abs(closes[i] - opens[i]), (highs[i] - lows[i]) * 0.02 + 1e-6)
        ax_price.add_patch(Rectangle((i - width / 2, body_low), width, body_h, facecolor=c, edgecolor=c, zorder=3))

    # EMAs (22 & 200 if enough bars)
    close_s = pd.Series(closes)
    if n >= 22:
        ax_price.plot(x, close_s.ewm(span=22, adjust=False).mean(), color="#38bdf8", linewidth=1.2, label="EMA 22", zorder=4)
    if n >= 50:
        ax_price.plot(x, close_s.ewm(span=50, adjust=False).mean(), color="#f59e0b", linewidth=1.1, label="EMA 50", zorder=4)

    # Smart Money OI Walls (Call Resistance & Put Support)
    last_close = closes[-1]
    if ce_wall is not None and ce_wall > 0:
        ax_price.axhline(ce_wall, color="#f43f5e", linestyle="--", linewidth=1.6, zorder=5)
        ax_price.text(
            n - 1, ce_wall, f" MAX CE OI (Cap): {ce_wall:,.0f} ",
            color="#ffffff", backgroundcolor="#be123c", fontsize=8, fontweight="bold",
            ha="right", va="bottom", zorder=6,
        )
    if pe_wall is not None and pe_wall > 0:
        ax_price.axhline(pe_wall, color="#10b981", linestyle="--", linewidth=1.6, zorder=5)
        ax_price.text(
            n - 1, pe_wall, f" MAX PE OI (Floor): {pe_wall:,.0f} ",
            color="#ffffff", backgroundcolor="#047857", fontsize=8, fontweight="bold",
            ha="right", va="top", zorder=6,
        )

    # Current Price Tag
    ax_price.axhline(last_close, color="#94a3b8", linestyle=":", linewidth=0.9)
    ax_price.set_title(f"{title}  |  LTP: {last_close:,.2f}", color=fg, fontsize=10, fontweight="bold", loc="left", pad=4)
    ax_price.grid(True, color=grid_c, linestyle="-", linewidth=0.5, alpha=0.8)
    ax_price.tick_params(colors=fg, labelsize=8)
    ax_price.yaxis.tick_right()
    ax_price.set_xlim(-1, n + 1)
    ax_price.set_xticklabels([])

    # Dedicated Volume Panel for this timeframe
    bar_colors = [up_c if closes[i] >= opens[i] else dn_c for i in range(n)]
    if np.nanmax(vols) > 0:
        ax_vol.bar(x, vols, width=0.65, color=bar_colors, alpha=0.82, zorder=2)
        vol_ma = pd.Series(vols).rolling(20, min_periods=1).mean()
        ax_vol.plot(x, vol_ma, color="#fbbf24", linewidth=1.0, zorder=3)
        ax_vol.set_ylabel("Vol", color=fg, fontsize=7)
    else:
        ax_vol.text(
            0.5, 0.5, "Volume N/A on Yahoo feed for this index timeframe",
            color="#94a3b8", fontsize=7.5, ha="center", va="center", transform=ax_vol.transAxes,
        )

    ax_vol.grid(True, color=grid_c, linestyle="-", linewidth=0.4, alpha=0.6)
    ax_vol.tick_params(colors=fg, labelsize=7)
    ax_vol.yaxis.tick_right()
    ax_vol.set_xlim(-1, n + 1)

    # Sparse date ticks on volume axis
    date_col = df.columns[0]
    tick_positions = np.linspace(0, n - 1, min(6, n), dtype=int)
    tick_labels = []
    for pos in tick_positions:
        val = df[date_col].iloc[pos]
        if hasattr(val, "strftime"):
            tick_labels.append(val.strftime("%d %b %H:%M") if "1H" in title else val.strftime("%d %b %y"))
        else:
            tick_labels.append(str(val)[:10])
    ax_vol.set_xticks(tick_positions)
    ax_vol.set_xticklabels(tick_labels, fontsize=7, color=fg)


def generate_multi_tf_chart_b64(
    symbol: str,
    ce_wall: float | None = None,
    pe_wall: float | None = None,
    include_monthly: bool = False,
    dark_mode: bool = True,
) -> str:
    """
    Generates a stacked multi-timeframe chart (1H, 1D, 1W, optional 1M)
    where EVERY timeframe has its own paired Candlestick + Volume subplot.
    """
    tf_configs = [
        ("1H (Hourly + Hourly Vol)", "60m", "30d"),
        ("1D (Daily + Daily Vol)", "1d", "9mo"),
        ("1W (Weekly + Weekly Vol)", "1wk", "3y"),
    ]
    if include_monthly:
        tf_configs.append(("1M (Monthly + Monthly Vol)", "1mo", "10y"))

    num_tfs = len(tf_configs)
    height_ratios = []
    for _ in range(num_tfs):
        height_ratios.extend([3.2, 1.0])  # Price + Volume per timeframe

    fig_h = 4.0 * num_tfs
    bg = "#0f172a" if dark_mode else "#ffffff"
    fig, axes = plt.subplots(
        nrows=num_tfs * 2,
        ncols=1,
        figsize=(10.5, fig_h),
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.22},
        facecolor=bg,
    )

    oi_note = ""
    if ce_wall or pe_wall:
        oi_note = f"  |  Smart Money OI: PE Floor {pe_wall:,.0f} — CE Cap {ce_wall:,.0f}"
    fig.suptitle(
        f"{symbol.upper()}{oi_note}",
        color="#f8fafc" if dark_mode else "#0f172a",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )

    for idx, (label, interval, period) in enumerate(tf_configs):
        df = fetch_ohlcv(symbol, interval=interval, period=period)
        ax_p = axes[idx * 2]
        ax_v = axes[idx * 2 + 1]
        plot_timeframe_with_volume(ax_p, ax_v, df, label, ce_wall=ce_wall, pe_wall=pe_wall, dark_mode=dark_mode)

    plt.subplots_adjust(left=0.04, right=0.91, top=0.955, bottom=0.03)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor=bg)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ==============================================================================
# 4. FLET UI APPLICATION
# ==============================================================================
def main(page: ft.Page):
    page.title = "NSE Trending Screener + Smart Money OI"
    page.theme_mode = ft.ThemeMode.DARK
    page.padding = 12
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "oi_summary_df": pd.DataFrame(),
        "oi_full_df": pd.DataFrame(),
        "oi_date": datetime.date.today().strftime("%d%m%Y"),
        "dark_chart": True,
        "include_monthly": False,
    }

    # --- Shared Chart Viewer Dialog / Container ---
    chart_status = ft.Text("Select a symbol to load 1H / 1D / 1W charts with Volume.", size=12, color=ft.Colors.BLUE_GREY_300)
    chart_img = ft.Image(src_base64="", visible=False, fit=ft.ImageFit.CONTAIN, expand=True)
    chart_loader = ft.ProgressRing(visible=False, width=22, height=22)

    def load_chart_for_symbol(symbol: str, ce_wall=None, pe_wall=None):
        chart_loader.visible = True
        chart_img.visible = False
        chart_status.value = f"Fetching 1H / 1D / 1W candles & volume for {symbol}..."
        page.update()

        def worker():
            try:
                b64 = generate_multi_tf_chart_b64(
                    symbol=symbol,
                    ce_wall=ce_wall,
                    pe_wall=pe_wall,
                    include_monthly=state["include_monthly"],
                    dark_mode=state["dark_chart"],
                )
                chart_img.src_base64 = b64
                chart_img.visible = True
                tf_txt = "1H, 1D, 1W, 1M" if state["include_monthly"] else "1H, 1D, 1W"
                chart_status.value = f"Loaded {symbol} ({tf_txt} with per-candle Volume)"
            except Exception as ex:
                chart_status.value = f"Chart error for {symbol}: {ex}"
            finally:
                chart_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    # ==========================================================================
    # TAB 1: NSE TRENDING SCREENER (Quick Symbol + Breakout/Volume View)
    # ==========================================================================
    screener_symbol_input = ft.TextField(
        label="NSE Symbol (e.g. RELIANCE, HDFCBANK, NIFTY, BANKNIFTY)",
        value="RELIANCE",
        expand=True,
    )
    monthly_switch = ft.Switch(
        label="Include 1M (Monthly)",
        value=False,
        on_change=lambda e: state.update({"include_monthly": e.control.value}),
    )
    dark_switch = ft.Switch(
        label="Dark Charts",
        value=True,
        on_change=lambda e: state.update({"dark_chart": e.control.value}),
    )

    def on_plot_screener(e):
        sym = screener_symbol_input.value.strip().upper()
        if not sym:
            return
        # If OI data was already loaded in Tab 2, optionally overlay its walls!
        ce_w, pe_w = None, None
        sdf = state["oi_summary_df"]
        if not sdf.empty:
            match = sdf[sdf["SYMBOL"] == sym]
            if not match.empty:
                ce_w = match.iloc[0]["MAX_CE_STRIKE"]
                pe_w = match.iloc[0]["MAX_PE_STRIKE"]
        load_chart_for_symbol(sym, ce_wall=ce_w, pe_wall=pe_w)

    tab1_content = ft.Column(
        [
            ft.Text("NSE Multi-Timeframe Chart & Volume Viewer", size=16, weight=ft.FontWeight.BOLD),
            ft.Row([screener_symbol_input, ft.ElevatedButton("Plot Chart", icon=ft.Icons.SHOW_CHART, on_click=on_plot_screener)]),
            ft.Row([monthly_switch, dark_switch], wrap=True),
            ft.Text(
                "Tip: Every timeframe (1H, 1D, 1W) renders its own dedicated candle volume panel below price. "
                "If you load Smart Money OI in Tab 2, OI walls will auto-overlay here too.",
                size=11,
                color=ft.Colors.BLUE_GREY_300,
            ),
        ],
        spacing=10,
    )

    # ==========================================================================
    # TAB 2: ON-DEMAND SMART MONEY OI TRACKER (Pre-Market F&O Workflow)
    # ==========================================================================
    oi_scope_dropdown = ft.Dropdown(
        label="F&O Universe",
        value="ALL_MAJOR",
        options=[
            ft.dropdown.Option("INDICES", "Indices Only (Nifty, BankNifty, FinNifty...)"),
            ft.dropdown.Option("ALL_MAJOR", "Nifty + BankNifty + Major F&O Stocks (47)"),
            ft.dropdown.Option("CUSTOM", "Custom Symbol Only"),
        ],
        width=310,
    )
    oi_custom_sym = ft.TextField(label="Custom F&O Symbol (optional)", width=180, hint_text="e.g. SBIN")
    oi_status = ft.Text(
        "On-demand mode: Tap 'Auto-Fetch NSE Report' or upload foDDMMYYYY.zip / opDDMMYYYY.csv.",
        size=12,
        color=ft.Colors.AMBER_300,
    )
    oi_loader = ft.ProgressRing(visible=False, width=20, height=20)
    oi_results_list = ft.Column(spacing=8)

    def get_selected_symbols():
        scope = oi_scope_dropdown.value
        if scope == "INDICES":
            return INDICES_LIST
        if scope == "CUSTOM" and oi_custom_sym.value.strip():
            return [oi_custom_sym.value.strip().upper()]
        return ALL_ARTICLE_SYMBOLS

    def render_oi_cards(summary_df: pd.DataFrame):
        oi_results_list.controls.clear()
        if summary_df.empty:
            oi_results_list.controls.append(ft.Text("No matching F&O symbols found.", color=ft.Colors.RED_300))
            page.update()
            return

        for _, row in summary_df.iterrows():
            sym = row["SYMBOL"]
            ce_s = row["MAX_CE_STRIKE"]
            ce_oi = row["MAX_CE_OI"]
            pe_s = row["MAX_PE_STRIKE"]
            pe_oi = row["MAX_PE_OI"]
            exp = row["EXPIRY"]
            bias = row["BIAS"]
            pcr = row["PCR_WALL"]

            card = ft.Container(
                bgcolor="#1e293b",
                border_radius=10,
                padding=10,
                content=ft.Column(
                    [
                        ft.Row(
                            [
                                ft.Text(f"{sym} ({row['TYPE']})", size=14, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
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
                        ft.Row(
                            [
                                ft.Text(
                                    f"Call Wall (Resistance): {ce_s:,.0f} CE ({ce_oi:,} lots)" if ce_s else "Call Wall: N/A",
                                    size=12,
                                    color=ft.Colors.RED_300,
                                ),
                                ft.Text(
                                    f"Put Wall (Support): {pe_s:,.0f} PE ({pe_oi:,} lots)" if pe_s else "Put Wall: N/A",
                                    size=12,
                                    color=ft.Colors.GREEN_300,
                                ),
                            ],
                            wrap=True,
                            spacing=16,
                        ),
                        ft.ElevatedButton(
                            f"Plot {sym} on 1H/1D/1W Chart + OI Walls",
                            icon=ft.Icons.CANDLESTICK_CHART,
                            on_click=lambda e, s=sym, c=ce_s, p=pe_s: load_chart_for_symbol(s, ce_wall=c, pe_wall=p),
                        ),
                    ],
                    spacing=6,
                ),
            )
            oi_results_list.controls.append(card)
        page.update()

    def process_csv_bytes(csv_bytes: bytes, ddmmyyyy: str, source_name: str):
        symbols = get_selected_symbols()
        summary_df, full_df = parse_op_csv_to_oi_summary(csv_bytes, symbols)
        state["oi_summary_df"] = summary_df
        state["oi_full_df"] = full_df
        state["oi_date"] = ddmmyyyy
        oi_status.value = f"Loaded {len(summary_df)} symbols from {source_name} (Report Date: {ddmmyyyy}). Tap any card to plot."
        render_oi_cards(summary_df)

    def on_auto_fetch_nse(e):
        oi_loader.visible = True
        oi_status.value = "Downloading latest NSE F&O Market Activity Report (foDDMMYYYY.zip)..."
        page.update()

        def worker():
            try:
                csv_bytes, ddmmyyyy, fname = fetch_latest_nse_op_bytes()
                process_csv_bytes(csv_bytes, ddmmyyyy, fname)
            except Exception as ex:
                oi_status.value = str(ex)
            finally:
                oi_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_file_picked(e: ft.FilePickerResultEvent):
        if not e.files:
            return
        file_path = e.files[0].path
        fname = e.files[0].name
        oi_loader.visible = True
        oi_status.value = f"Parsing {fname}..."
        page.update()

        def worker():
            try:
                with open(file_path, "rb") as f:
                    raw = f.read()
                if fname.lower().endswith(".zip"):
                    csv_bytes, inner_name = extract_op_csv_from_zip(raw)
                    if not csv_bytes:
                        raise ValueError("No opddmmyyyy.csv found inside the uploaded ZIP.")
                    fname_used = inner_name
                else:
                    csv_bytes = raw
                    fname_used = fname
                date_match = re.search(r"(\d{8})", fname_used)
                ddmmyyyy = date_match.group(1) if date_match else datetime.date.today().strftime("%d%m%Y")
                process_csv_bytes(csv_bytes, ddmmyyyy, fname_used)
            except Exception as ex:
                oi_status.value = f"Upload parse error: {ex}"
            finally:
                oi_loader.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    def on_export_excel(e):
        sdf = state["oi_summary_df"]
        if sdf.empty:
            oi_status.value = "Fetch or upload OI data first before exporting Excel."
            page.update()
            return
        out_name = f"Options_{state['oi_date']}.xlsx"
        try:
            with pd.ExcelWriter(out_name, engine="openpyxl") as writer:
                sdf.to_excel(writer, sheet_name="Smart_Money_Summary", index=False)
                if not state["oi_full_df"].empty:
                    state["oi_full_df"].drop(columns=["INST_ORDER", "OPT_ORDER"], errors="ignore").to_excel(
                        writer, sheet_name="Sorted_OPTIDX_OPTSTK", index=False
                    )
            oi_status.value = f"Saved Excel file: {os.path.abspath(out_name)}"
        except Exception as ex:
            oi_status.value = f"Excel export error: {ex}"
        page.update()

    file_picker = ft.FilePicker(on_result=on_file_picked)
    page.overlay.append(file_picker)

    tab2_content = ft.Column(
        [
            ft.Text("Daily Pre-Market Smart Money OI Tracker (OPTIDX & OPTSTK)", size=16, weight=ft.FontWeight.BOLD),
            ft.Row([oi_scope_dropdown, oi_custom_sym], wrap=True),
            ft.Row(
                [
                    ft.ElevatedButton("Auto-Fetch NSE Report", icon=ft.Icons.CLOUD_DOWNLOAD, on_click=on_auto_fetch_nse),
                    ft.OutlinedButton(
                        "Upload ZIP / CSV",
                        icon=ft.Icons.UPLOAD_FILE,
                        on_click=lambda _: file_picker.pick_files(allowed_extensions=["zip", "csv"]),
                    ),
                    ft.OutlinedButton("Export Excel", icon=ft.Icons.TABLE_VIEW, on_click=on_export_excel),
                    oi_loader,
                ],
                wrap=True,
            ),
            oi_status,
            ft.Divider(),
            oi_results_list,
        ],
        spacing=10,
    )

    tabs = ft.Tabs(
        selected_index=1,
        animation_duration=200,
        tabs=[
            ft.Tab(text="Trending Screener", icon=ft.Icons.TRENDING_UP, content=ft.Container(content=tab1_content, padding=10)),
            ft.Tab(text="Smart Money OI (F&O)", icon=ft.Icons.RADAR, content=ft.Container(content=tab2_content, padding=10)),
        ],
    )

    chart_section = ft.Container(
        bgcolor="#0b1220",
        border_radius=12,
        padding=10,
        content=ft.Column(
            [
                ft.Row([ft.Text("Multi-Timeframe Chart (Price + Volume + OI Walls)", weight=ft.FontWeight.BOLD), chart_loader]),
                chart_status,
                chart_img,
            ],
            spacing=8,
        ),
    )

    page.add(tabs, ft.Divider(), chart_section)


ft.app(target=main)
