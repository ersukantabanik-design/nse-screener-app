from datetime import datetime
import io
import os
import threading
import time
import flet as ft
from PIL import Image

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.getenv("FLET_APP_STORAGE_DATA", "."), "matplotlib"),
)

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


# ==========================================
# DATA & TECHNICAL INDICATOR ENGINE
# ==========================================
HEADERS = {"User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36"}


def get_nse_tickers(watchlist_type):
  urls = {
      "NIFTY500": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
      "NIFTY750": "https://archives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
      "ALL_NSE": "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
  }
  try:
    res = requests.get(urls[watchlist_type], headers=HEADERS, timeout=12)
    df = pd.read_csv(io.StringIO(res.content.decode("utf-8")))
    col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
    return [f"{s.strip()}.NS" for s in df[col].dropna().unique()]
  except Exception:
    return ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]


def fetch_ohlcv(ticker, range_str="2y", interval="1d"):
  url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
  params = {"range": range_str, "interval": interval}
  try:
    r = requests.get(url, headers=HEADERS, params=params, timeout=10)
    data = r.json()["chart"]["result"][0]
    ts = data.get("timestamp", [])
    q = data["indicators"]["quote"][0]
    if not ts:
      return pd.DataFrame()
    df = pd.DataFrame({
        "Open": q["open"],
        "High": q["high"],
        "Low": q["low"],
        "Close": q["close"],
        "Volume": q["volume"],
    }, index=pd.to_datetime(ts, unit="s"))
    return df.dropna()
  except Exception:
    return pd.DataFrame()


def calc_sma(s, length):
  return s.rolling(window=int(length)).mean()


def calc_ema(s, length):
  return s.ewm(span=int(length), adjust=False).mean()


def calc_rsi(s, length=14):
  length = int(length)
  if len(s) < length + 2:
    return pd.Series(dtype=float)
  delta = s.diff()
  gain = delta.clip(lower=0)
  loss = -delta.clip(upper=0)
  ag = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
  al = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
  rs = ag / al.replace(0, np.nan)
  return 100 - (100 / (1 + rs))


def calc_macd(s, fast=12, slow=26, signal=9):
  ml = calc_ema(s, fast) - calc_ema(s, slow)
  sl = calc_ema(ml, signal)
  return ml, sl


def calc_adx(df, length=14):
  h, l, c = df["High"], df["Low"], df["Close"]
  tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
  up, dn = h.diff(), -l.diff()
  pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
  mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
  atr = tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
  pdi = 100 * pdm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
  mdi = 100 * mdm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
  dx = ((pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)) * 100
  return dx.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def safe_last(s):
  if s is None or len(s) == 0:
    return np.nan
  v = s.iloc[-1]
  return float(v) if pd.notna(v) else np.nan


def get_writable_save_dir(folder_name):
  candidates = [
      os.path.join("/storage/emulated/0/Download", folder_name),
      os.path.join(os.getenv("FLET_APP_STORAGE_DATA", "."), folder_name),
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
  return None


# ==========================================
# SUPPORT, RESISTANCE & TRENDLINE DETECTION
# ==========================================
def find_pivots(highs, lows, window=5):
  n = len(highs)
  pivot_highs, pivot_lows = [], []
  for i in range(window, n - window):
    if highs[i] == np.max(highs[i - window : i + window + 1]):
      pivot_highs.append((i, float(highs[i])))
    if lows[i] == np.min(lows[i - window : i + window + 1]):
      pivot_lows.append((i, float(lows[i])))
  return pivot_highs, pivot_lows


def cluster_levels(levels, tol=0.018):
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
  return [float(np.mean(c)) for c in ranked]


def draw_sr_and_trendlines(ax, df, draw_sr=True, draw_trend=True):
  n = len(df)
  if n < 20:
    return
  h = df["High"].values
  l = df["Low"].values
  last_close = float(df["Close"].iloc[-1])
  win = max(3, min(10, n // 25))
  p_highs, p_lows = find_pivots(h, l, window=win)

  if draw_sr:
    res_levels = cluster_levels([v for _, v in p_highs if v >= last_close * 0.98])[:2]
    sup_levels = cluster_levels([v for _, v in p_lows if v <= last_close * 1.02])[:2]

    for lvl in res_levels:
      ax.axhline(lvl, color="#d32f2f", linestyle="--", linewidth=0.95, alpha=0.75)
      ax.text(n - 1, lvl, f" R {lvl:.1f}", color="#d32f2f", fontsize=7.5, va="bottom", ha="right")

    for lvl in sup_levels:
      ax.axhline(lvl, color="#2e7d32", linestyle="--", linewidth=0.95, alpha=0.75)
      ax.text(n - 1, lvl, f" S {lvl:.1f}", color="#2e7d32", fontsize=7.5, va="top", ha="right")

  if draw_trend:
    x_all = np.arange(n)
    if len(p_lows) >= 2:
      p1, p2 = p_lows[-2], p_lows[-1]
      if p2[0] > p1[0]:
        slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
        y_line = p1[1] + slope * (x_all - p1[0])
        mask = x_all >= p1[0]
        ax.plot(x_all[mask], y_line[mask], color="#00897b", linestyle="-.", linewidth=1.2, alpha=0.85)

    if len(p_highs) >= 2:
      p1, p2 = p_highs[-2], p_highs[-1]
      if p2[0] > p1[0]:
        slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
        y_line = p1[1] + slope * (x_all - p1[0])
        mask = x_all >= p1[0]
        ax.plot(x_all[mask], y_line[mask], color="#e53935", linestyle="-.", linewidth=1.2, alpha=0.85)

  y_min, y_max = float(np.min(l)), float(np.max(h))
  pad = (y_max - y_min) * 0.06
  ax.set_ylim(y_min - pad, y_max + pad)


# ==========================================
# SCREENING ENGINE
# ==========================================
def screen_stock(ticker, p):
  df_1d = fetch_ohlcv(ticker, "3y" if p["use_brk_high"] else "2y", "1d")
  if df_1d.empty or len(df_1d) < 30:
    return False, None

  c1d = df_1d["Close"]
  cmp_val = float(c1d.iloc[-1])
  metrics = {"Close": round(cmp_val, 2)}

  if p["use_rsi_1d"]:
    v = safe_last(calc_rsi(c1d, p["rsi_len"]))
    if np.isnan(v) or not (v > p["rsi_1d_min"]):
      return False, None
    metrics["RSI_1D"] = round(v, 1)

  if p["use_ema"]:
    ef = safe_last(calc_ema(c1d, p["ema_fast"]))
    es = safe_last(calc_ema(c1d, p["ema_slow"]))
    if np.isnan(ef) or np.isnan(es) or not (cmp_val > ef > es):
      return False, None
    metrics["EMA"] = "BULL"

  if p["use_sma"]:
    sf = safe_last(calc_sma(c1d, p["sma_fast"]))
    ss = safe_last(calc_sma(c1d, p["sma_slow"]))
    if np.isnan(sf) or np.isnan(ss) or not (cmp_val > sf > ss):
      return False, None
    metrics["SMA"] = "BULL"

  if p["use_macd"]:
    ml, ms = calc_macd(c1d)
    if np.isnan(safe_last(ml)) or np.isnan(safe_last(ms)) or not (safe_last(ml) > safe_last(ms)):
      return False, None
    metrics["MACD"] = "BULL"

  if p["use_adx"]:
    av = safe_last(calc_adx(df_1d, 14))
    if np.isnan(av) or not (av >= p["adx_min"]):
      return False, None
    metrics["ADX"] = round(av, 1)

  if p["use_vol_1d"]:
    vs = safe_last(calc_sma(df_1d["Volume"], 20))
    if np.isnan(vs) or not (float(df_1d["Volume"].iloc[-1]) > vs * p["vol_mult"]):
      return False, None
    metrics["Vol"] = "SURGE"

  if p["use_brk_high"]:
    n = min(int(p["brk_days"]), len(df_1d))
    if not ((cmp_val * p["brk_mult"]) > float(df_1d["High"].tail(n).max())):
      return False, None
    metrics[f"Max{n}"] = "PASS"

  if p["use_rsi_1w"]:
    df_1w = fetch_ohlcv(ticker, "5y", "1wk")
    v = safe_last(calc_rsi(df_1w["Close"], p["rsi_len"])) if not df_1w.empty else np.nan
    if np.isnan(v) or not (v > p["rsi_1w_min"]):
      return False, None
    metrics["RSI_1W"] = round(v, 1)

  if p["use_rsi_1m"]:
    df_1m = fetch_ohlcv(ticker, "max", "1mo")
    v = safe_last(calc_rsi(df_1m["Close"], p["rsi_len"])) if not df_1m.empty else np.nan
    if np.isnan(v) or not (v > p["rsi_1m_min"]):
      return False, None
    metrics["RSI_1M"] = round(v, 1)

  if p["use_rsi_1h"]:
    df_1h = fetch_ohlcv(ticker, "1mo", "1h")
    v = safe_last(calc_rsi(df_1h["Close"], p["rsi_len"])) if not df_1h.empty else np.nan
    if np.isnan(v) or not (v > p["rsi_1h_min"]):
      return False, None
    metrics["RSI_1H"] = round(v, 1)

  return True, metrics


# ==========================================
# FAST VECTORIZED VERTICAL CHART & PDF EXPORT
# ==========================================
def draw_candles(ax, df, title, p):
  if df.empty or len(df) < 10:
    ax.set_title(f"{title} — Insufficient Data", fontsize=10, loc="left")
    return

  x = np.arange(len(df))
  o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
  colors = np.where(c >= o, "#26a69a", "#ef5350")
  bottoms = np.minimum(o, c)
  heights = np.maximum(np.abs(c - o), (h - l) * 0.02)

  ax.vlines(x, l, h, color=colors, linewidth=0.8)
  ax.bar(x, heights, bottom=bottoms, width=0.64, color=colors, edgecolor=colors, linewidth=0.4)

  handles, tags = [], []
  close_s = df["Close"]
  if p["use_ema"]:
    for ln, col in [(p["ema_fast"], "#1e88e5"), (p["ema_slow"], "#fb8c00")]:
      s = calc_ema(close_s, ln)
      v = safe_last(s)
      if not np.isnan(v):
        ax.plot(x, s.values, color=col, lw=1.3)
        handles.append(Line2D([0], [0], color=col, lw=1.5, label=f"EMA{ln}: {v:.2f}"))
        tags.append(f"EMA{ln}={v:.2f}")

  if p["use_sma"]:
    for ln, col in [(p["sma_fast"], "#8e24aa"), (p["sma_slow"], "#6d4c41")]:
      s = calc_sma(close_s, ln)
      v = safe_last(s)
      if not np.isnan(v):
        ax.plot(x, s.values, color=col, lw=1.2, ls="--")
        handles.append(Line2D([0], [0], color=col, lw=1.4, ls="--", label=f"SMA{ln}: {v:.2f}"))
        tags.append(f"SMA{ln}={v:.2f}")

  if p["draw_sr"] or p["draw_trend"]:
    draw_sr_and_trendlines(ax, df, draw_sr=p["draw_sr"], draw_trend=p["draw_trend"])

  rv = safe_last(calc_rsi(close_s, p["rsi_len"]))
  if not np.isnan(rv):
    tags.append(f"RSI({p['rsi_len']})={rv:.1f}")
  if p["use_adx"]:
    av = safe_last(calc_adx(df, 14))
    if not np.isnan(av):
      tags.append(f"ADX={av:.1f}")

  step = max(1, len(df) // 6)
  ax.set_xticks(x[::step])
  ax.set_xticklabels([d.strftime("%d %b %y") for d in df.index[::step]], fontsize=8)
  ax.grid(True, linestyle=":", alpha=0.5)
  ax.set_title(f"{title}\n{' | '.join(tags)}", fontsize=9.5, loc="left")
  if handles:
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)


def generate_vertical_chart(ticker, metrics, p, save_dir):
  frames = []
  if p["plot_1h"]:
    df_1h = fetch_ohlcv(ticker, "730d", "1h").tail(int(p["1h_bars"]))
    frames.append((f"Hourly (1H) — Last {len(df_1h)} Bars", df_1h))
  if p["plot_1d"]:
    df_1d = fetch_ohlcv(ticker, "2y", "1d")
    frames.append((f"Daily (1D) — 2 Year ({len(df_1d)} Bars)", df_1d))
  if p["plot_1w"]:
    df_1w = fetch_ohlcv(ticker, "5y", "1wk")
    frames.append((f"Weekly (1W) — 5 Year ({len(df_1w)} Bars)", df_1w))
  if p["plot_1m"]:
    df_1m = fetch_ohlcv(ticker, "max", "1mo").tail(180)
    frames.append((f"Monthly (1M) — Long-Term ({len(df_1m)} Mo)", df_1m))

  if not frames:
    return None, None

  sym = ticker.replace(".NS", "")
  fig, axes = plt.subplots(len(frames), 1, figsize=(10, 3.8 * len(frames)))
  if len(frames) == 1:
    axes = [axes]

  info = " | ".join(f"{k}: {v}" for k, v in metrics.items())
  fig.suptitle(f"{sym} | {info}", fontsize=11, fontweight="bold", y=1.005)
  for ax, (title, data) in zip(axes, frames):
    draw_candles(ax, data, title, p)

  plt.tight_layout()
  buf = io.BytesIO()
  plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
  plt.close(fig)
  img_bytes = buf.getvalue()

  out_path = None
  if save_dir:
    try:
      out_path = os.path.join(save_dir, f"{sym}_vertical.png")
      with open(out_path, "wb") as f:
        f.write(img_bytes)
    except Exception:
      out_path = None

  return out_path, img_bytes


def export_chart_book_pdf(shortlisted_items, watchlist_name):
  if not shortlisted_items:
    return None
  save_dir = get_writable_save_dir("ChartBooks")
  if not save_dir:
    return None

  date_tag = datetime.now().strftime("%d%b")
  pdf_name = f"{watchlist_name}_Breakouts_{date_tag}.pdf"
  pdf_path = os.path.join(save_dir, pdf_name)

  pil_pages = [Image.open(io.BytesIO(item["bytes"])).convert("RGB") for item in shortlisted_items]
  pil_pages[0].save(
      pdf_path,
      "PDF",
      resolution=130.0,
      save_all=True,
      append_images=pil_pages[1:],
  )
  return pdf_path


# ==========================================
# NATIVE ANDROID FLET 1.0 UI
# ==========================================
def main(page: ft.Page):
  page.title = "NSE Trending Screener"
  page.theme_mode = ft.ThemeMode.LIGHT
  page.scroll = ft.ScrollMode.AUTO
  page.padding = 14

  state = {"charts": [], "idx": 0, "shortlist": [], "watchlist": "NIFTY500", "range_tag": "1-50"}

  # Watchlist & Batch Range Controls
  dd_watch = ft.Dropdown(
      label="Watchlist",
      value="NIFTY500",
      options=[ft.dropdown.Option("NIFTY500"), ft.dropdown.Option("NIFTY750"), ft.dropdown.Option("ALL_NSE")],
      expand=True,
  )
  tf_start = ft.TextField(label="Start #", value="1", width=95, keyboard_type=ft.KeyboardType.NUMBER)
  tf_limit = ft.TextField(label="Batch (0=All)", value="50", width=115, keyboard_type=ft.KeyboardType.NUMBER)

  def on_next_batch(e):
    cur_start = max(1, int(tf_start.value or 1))
    batch = max(1, int(tf_limit.value or 50))
    tf_start.value = str(cur_start + batch)
    page.update()

  def on_reset_batch(e):
    tf_start.value = "1"
    page.update()

  btn_next = ft.Button("Next Batch →", on_click=on_next_batch, height=44)
  btn_reset = ft.Button("Reset #1", on_click=on_reset_batch, height=44)

  # Multi-Timeframe RSI (Portrait-friendly)
  cb_rsi_1d = ft.Checkbox(label="Daily (1D) RSI >", value=True)
  tf_rsi_1d = ft.TextField(value="55", width=85, keyboard_type=ft.KeyboardType.NUMBER)
  cb_rsi_1w = ft.Checkbox(label="Weekly (1W) RSI >", value=True)
  tf_rsi_1w = ft.TextField(value="50", width=85, keyboard_type=ft.KeyboardType.NUMBER)
  cb_rsi_1m = ft.Checkbox(label="Monthly (1M) RSI >", value=True)
  tf_rsi_1m = ft.TextField(value="55", width=85, keyboard_type=ft.KeyboardType.NUMBER)
  cb_rsi_1h = ft.Checkbox(label="Hourly (1H) RSI >", value=False)
  tf_rsi_1h = ft.TextField(value="50", width=85, keyboard_type=ft.KeyboardType.NUMBER)

  # Trend Controls
  cb_ema = ft.Checkbox(label="EMA (C>F>S)", value=True)
  tf_ef = ft.TextField(label="Fast", value="20", width=75, keyboard_type=ft.KeyboardType.NUMBER)
  tf_es = ft.TextField(label="Slow", value="50", width=75, keyboard_type=ft.KeyboardType.NUMBER)

  cb_sma = ft.Checkbox(label="SMA (C>F>S)", value=False)
  tf_sf = ft.TextField(label="Fast", value="20", width=75, keyboard_type=ft.KeyboardType.NUMBER)
  tf_ss = ft.TextField(label="Slow", value="50", width=75, keyboard_type=ft.KeyboardType.NUMBER)

  cb_macd = ft.Checkbox(label="MACD Bullish", value=True)
  cb_adx = ft.Checkbox(label="ADX >=", value=False)
  tf_adx = ft.TextField(value="20", width=75, keyboard_type=ft.KeyboardType.NUMBER)

  # Volume & Breakout Controls
  cb_vol = ft.Checkbox(label="1D Vol > SMA20 x", value=False)
  tf_vol = ft.TextField(value="1.2", width=75, keyboard_type=ft.KeyboardType.NUMBER)

  cb_brk = ft.Checkbox(label="Close*Mult > Max High", value=False)
  tf_brk_m = ft.TextField(label="Mult", value="1.05", width=75, keyboard_type=ft.KeyboardType.NUMBER)
  tf_brk_d = ft.TextField(label="Days", value="200", width=85, keyboard_type=ft.KeyboardType.NUMBER)

  # Chart Timeframes, S/R, Trendlines & Direct PNG Folder Save
  cb_1h = ft.Checkbox(label="1H", value=True)
  cb_1d = ft.Checkbox(label="1D (2Y)", value=True)
  cb_1w = ft.Checkbox(label="1W (5Y)", value=True)
  cb_1m = ft.Checkbox(label="1M", value=True)
  cb_sr = ft.Checkbox(label="Support & Resistance", value=True)
  cb_trend = ft.Checkbox(label="Auto Trendlines", value=True)
  cb_save_png = ft.Checkbox(label="Save All PNGs to Folder", value=True)
  tf_1h_bars = ft.TextField(label="1H Bars", value="250", width=105, keyboard_type=ft.KeyboardType.NUMBER)

  status_txt = ft.Text("", size=13, weight=ft.FontWeight.W_500)
  pbar = ft.ProgressBar(value=0, visible=False)
  results_col = ft.Column(spacing=10)

  # ==========================================
  # OPTIONAL SWIPEABLE GALLERY & PDF ADD-ON
  # ==========================================
  gallery_header = ft.Text("", size=16, weight=ft.FontWeight.BOLD)
  gallery_sub = ft.Text("", size=12)
  gallery_img = ft.Image(src=b"", fit=ft.BoxFit.CONTAIN, visible=False)
  shortlist_txt = ft.Text("Shortlisted (0): None yet", size=12, weight=ft.FontWeight.W_500)
  action_status_txt = ft.Text("", size=12)

  def refresh_gallery():
    charts = state["charts"]
    idx = state["idx"]
    sl_syms = [x["sym"] for x in state["shortlist"]]
    shortlist_txt.value = f"Shortlisted ({len(sl_syms)}): {', '.join(sl_syms) if sl_syms else 'None yet'}"
    btn_export_pdf.disabled = len(state["shortlist"]) == 0

    if not charts:
      gallery_container.visible = False
    elif idx >= len(charts):
      gallery_header.value = f"Review Complete ({len(charts)}/{len(charts)})"
      gallery_sub.value = "Tap 'Export Chart Book (PDF)' below or 'Review Again'."
      gallery_img.visible = False
      btn_discard.disabled = True
      btn_shortlist.disabled = True
    else:
      item = charts[idx]
      gallery_header.value = f"{idx + 1}/{len(charts)} — {item['sym']} (₹{item['metrics']['Close']})"
      gallery_sub.value = "Swipe Right = Shortlist | Swipe Left = Discard\n" + " | ".join(
          f"{k}:{v}" for k, v in item["metrics"].items() if k != "Close"
      )
      gallery_img.src = item["bytes"]
      gallery_img.visible = True
      btn_discard.disabled = False
      btn_shortlist.disabled = False
    page.update()

  def decide_current(keep: bool):
    if state["idx"] < len(state["charts"]):
      item = state["charts"][state["idx"]]
      if keep and all(x["sym"] != item["sym"] for x in state["shortlist"]):
        state["shortlist"].append(item)
      state["idx"] += 1
      refresh_gallery()

  def on_swipe(e: ft.DragEndEvent):
    vel = getattr(e, "primary_velocity", 0) or 0
    if vel > 150:
      decide_current(True)
    elif vel < -150:
      decide_current(False)

  def on_toggle_gallery(e):
    gallery_container.visible = not gallery_container.visible
    btn_toggle_gallery.text = "Hide Swipe Gallery" if gallery_container.visible else "Open Swipe Gallery (Add-On)"
    if gallery_container.visible:
      refresh_gallery()
    page.update()

  def on_save_all_pngs(e):
    if not state["charts"]:
      return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"TrendingCharts_{state['watchlist']}_{state['range_tag']}_{stamp}"
    save_dir = get_writable_save_dir(folder)
    if not save_dir:
      action_status_txt.value = "Could not access mobile storage."
      page.update()
      return
    saved_cnt = 0
    for item in state["charts"]:
      try:
        with open(os.path.join(save_dir, f"{item['sym']}_vertical.png"), "wb") as f:
          f.write(item["bytes"])
        saved_cnt += 1
      except Exception:
        pass
    action_status_txt.value = f"Saved {saved_cnt} PNG images to:\n{save_dir}"
    page.update()

  def on_export_pdf(e):
    if not state["shortlist"]:
      action_status_txt.value = "Shortlist at least 1 stock in Swipe Gallery first."
      page.update()
      return
    action_status_txt.value = "Generating Chart Book PDF..."
    page.update()
    try:
      pdf_path = export_chart_book_pdf(state["shortlist"], state["watchlist"])
      action_status_txt.value = f"Chart Book PDF saved:\n{pdf_path}" if pdf_path else "Could not write PDF."
    except Exception as ex:
      action_status_txt.value = f"PDF Error: {ex}"
    page.update()

  btn_toggle_gallery = ft.Button("Open Swipe Gallery (Add-On)", on_click=on_toggle_gallery, height=44)
  btn_save_pngs = ft.Button("Save All PNGs Now", icon=ft.Icons.DOWNLOAD, on_click=on_save_all_pngs, height=44)
  addon_bar = ft.Row([btn_toggle_gallery, btn_save_pngs], wrap=True, visible=False)

  btn_discard = ft.Button("✕ Discard", on_click=lambda e: decide_current(False), height=44)
  btn_shortlist = ft.Button("✓ Shortlist", on_click=lambda e: decide_current(True), height=44)
  btn_review = ft.Button("Review Again", on_click=lambda e: (state.update({"idx": 0}), refresh_gallery()), height=40)
  btn_export_pdf = ft.Button(
      "Export Chart Book (PDF)",
      icon=ft.Icons.PICTURE_AS_PDF,
      on_click=on_export_pdf,
      disabled=True,
      width=360,
      height=46,
  )

  swipe_card = ft.GestureDetector(
      on_horizontal_drag_end=on_swipe,
      content=ft.Container(
          padding=8,
          border=ft.border.all(1, "#cbd5e1"),
          border_radius=10,
          content=ft.Column([gallery_header, gallery_sub, gallery_img], spacing=6),
      ),
  )

  gallery_container = ft.Column(
      visible=False,
      spacing=10,
      controls=[
          swipe_card,
          ft.Row([btn_discard, btn_shortlist, btn_review], wrap=True),
          shortlist_txt,
          btn_export_pdf,
      ],
  )

  # ==========================================
  # SCAN WORKER
  # ==========================================
  def run_scan(e):
    btn_scan.disabled = True
    pbar.visible = True
    pbar.value = 0
    results_col.controls.clear()
    state["charts"] = []
    state["idx"] = 0
    state["shortlist"] = []
    state["watchlist"] = dd_watch.value
    gallery_container.visible = False
    btn_toggle_gallery.text = "Open Swipe Gallery (Add-On)"
    addon_bar.visible = False
    action_status_txt.value = ""
    status_txt.value = "Fetching NSE watchlist..."
    page.update()

    def worker():
      try:
        start_num = max(1, int(tf_start.value or 1))
        limit = max(0, int(tf_limit.value or 50))
        p = {
            "watchlist": dd_watch.value,
            "rsi_len": 14,
            "use_rsi_1d": cb_rsi_1d.value,
            "rsi_1d_min": float(tf_rsi_1d.value or 55),
            "use_rsi_1w": cb_rsi_1w.value,
            "rsi_1w_min": float(tf_rsi_1w.value or 50),
            "use_rsi_1m": cb_rsi_1m.value,
            "rsi_1m_min": float(tf_rsi_1m.value or 55),
            "use_rsi_1h": cb_rsi_1h.value,
            "rsi_1h_min": float(tf_rsi_1h.value or 50),
            "use_ema": cb_ema.value,
            "ema_fast": int(tf_ef.value or 20),
            "ema_slow": int(tf_es.value or 50),
            "use_sma": cb_sma.value,
            "sma_fast": int(tf_sf.value or 20),
            "sma_slow": int(tf_ss.value or 50),
            "use_macd": cb_macd.value,
            "use_adx": cb_adx.value,
            "adx_min": float(tf_adx.value or 20),
            "use_vol_1d": cb_vol.value,
            "vol_mult": float(tf_vol.value or 1.2),
            "use_brk_high": cb_brk.value,
            "brk_mult": float(tf_brk_m.value or 1.05),
            "brk_days": int(tf_brk_d.value or 200),
            "plot_1h": cb_1h.value,
            "plot_1d": cb_1d.value,
            "plot_1w": cb_1w.value,
            "plot_1m": cb_1m.value,
            "draw_sr": cb_sr.value,
            "draw_trend": cb_trend.value,
            "save_png": cb_save_png.value,
            "1h_bars": int(tf_1h_bars.value or 250),
        }

        all_tickers = get_nse_tickers(p["watchlist"])
        total_n = len(all_tickers)
        start_idx = start_num - 1
        if start_idx >= total_n:
          status_txt.value = f"Start #{start_num} is past the end of {p['watchlist']} ({total_n} stocks). Tap Reset #1."
          return

        tickers = all_tickers[start_idx : start_idx + limit] if limit > 0 else all_tickers[start_idx:]
        end_num = start_idx + len(tickers)
        state["range_tag"] = f"{start_num}-{end_num}"

        matches = []
        for i, t in enumerate(tickers, 1):
          status_txt.value = f"Scanning #{start_num + i - 1} ({i}/{len(tickers)} of {start_num}–{end_num}/{total_n}): {t.replace('.NS', '')}"
          pbar.value = i / len(tickers)
          page.update()
          ok, m = screen_stock(t, p)
          if ok:
            matches.append((t, m))
          if i % 25 == 0:
            time.sleep(0.2)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = get_writable_save_dir(f"TrendingCharts_{p['watchlist']}_{start_num}-{end_num}_{stamp}") if p["save_png"] else None

        if not matches:
          status_txt.value = f"No matches in #{start_num}–{end_num} of {total_n}. Tap 'Next Batch →' to scan further."
        else:
          for i, (t, m) in enumerate(matches, 1):
            sym = t.replace(".NS", "")
            status_txt.value = f"Plotting {i}/{len(matches)}: {sym}..."
            pbar.value = i / len(matches)
            page.update()
            path, img_bytes = generate_vertical_chart(t, m, p, save_dir)
            if img_bytes:
              state["charts"].append({"sym": sym, "metrics": m, "bytes": img_bytes})
              results_col.controls.append(
                  ft.ExpansionTile(
                      title=ft.Text(f"{sym} — ₹{m['Close']}", weight=ft.FontWeight.BOLD),
                      subtitle=ft.Text(" | ".join(f"{k}:{v}" for k, v in m.items() if k != "Close"), size=11),
                      controls=[ft.Image(src=img_bytes, fit=ft.BoxFit.CONTAIN)],
                  )
              )
              page.update()

          addon_bar.visible = True
          loc = save_dir if save_dir else "In-app view only (tap 'Save All PNGs Now' to download)"
          status_txt.value = f"Done (#{start_num}–{end_num}/{total_n})! {len(matches)} charts ready.\nPNG Folder: {loc}"
      except Exception as ex:
        status_txt.value = f"Error: {ex}"
      finally:
        pbar.visible = False
        btn_scan.disabled = False
        page.update()

    threading.Thread(target=worker, daemon=True).start()

  btn_scan = ft.Button(
      "Scan & Save Charts to Folder",
      icon=ft.Icons.SEARCH,
      on_click=run_scan,
      width=360,
      height=48,
  )

  disclaimer_banner = ft.Container(
      padding=8,
      border_radius=8,
      bgcolor="#f1f5f9",
      content=ft.Text(
          "Disclaimer: Technical charting & screening utility for educational study only. No buy/sell advice or investment recommendations.",
          size=11,
          color="#475569",
      ),
  )

  page.add(
      ft.Container(height=18),
      ft.Text("NSE Trending Screener", size=22, weight=ft.FontWeight.BOLD),
      disclaimer_banner,
      ft.Row([dd_watch]),
      ft.Row([tf_start, tf_limit], wrap=True),
      ft.Row([btn_next, btn_reset], wrap=True),
      ft.ExpansionTile(
          title=ft.Text("Multi-Timeframe RSI"),
          controls=[
              ft.Row([cb_rsi_1d, tf_rsi_1d], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
              ft.Row([cb_rsi_1w, tf_rsi_1w], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
              ft.Row([cb_rsi_1m, tf_rsi_1m], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
              ft.Row([cb_rsi_1h, tf_rsi_1h], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
          ],
      ),
      ft.ExpansionTile(
          title=ft.Text("Trend (EMA / SMA / MACD / ADX)"),
          controls=[
              ft.Row([cb_ema, tf_ef, tf_es], wrap=True),
              ft.Row([cb_sma, tf_sf, tf_ss], wrap=True),
              ft.Row([cb_macd, cb_adx, tf_adx], wrap=True),
          ],
      ),
      ft.ExpansionTile(
          title=ft.Text("Volume & Breakout Multiplier"),
          controls=[
              ft.Row([cb_vol, tf_vol], wrap=True),
              ft.Row([cb_brk, tf_brk_m, tf_brk_d], wrap=True),
          ],
      ),
      ft.ExpansionTile(
          title=ft.Text("Vertical Charts, S/R & Trendlines"),
          controls=[
              ft.Row([cb_1h, cb_1d, cb_1w, cb_1m], wrap=True),
              ft.Row([cb_sr, cb_trend, cb_save_png], wrap=True),
              tf_1h_bars,
          ],
      ),
      btn_scan,
      pbar,
      status_txt,
      addon_bar,
      action_status_txt,
      gallery_container,
      results_col,
      ft.Divider(),
      ft.Text(
          "Educational Use Only • Technical Charting Utility • Not SEBI-Registered Advice",
          size=10.5,
          color="#64748b",
      ),
  )


ft.run(main)
