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
                ft.ElevatedButton(
                    "Check Fundamentals",
                    icon=ft.Icons.ACCOUNT_BALANCE,
                    bgcolor="#0f766e",
                    color=ft.Colors.WHITE,
                    on_click=lambda _: load_cl_fundamentals(cl_symbol_tf.value),
                ),
                cl_loader,
            ],
            wrap=True,
            spacing=6,
        ),
        cl_status,
        verdict_card,
        cl_funda_holder,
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

def load_single_feed_fundamental(sym: str, pa_dir: str):
    if sym not in state["feed_refs"]:
        return
    funda_box = state["feed_refs"][sym][2]
    with _UI_LOCK:
        funda_box.visible = True
        funda_box.content = ft.Row([ft.ProgressRing(width=14, height=14), ft.Text(f"Checking {sym} fundamentals...", size=11, color=ft.Colors.AMBER_300)])
        page.update()

    def worker():
        res = analyze_fundamentals(sym, pa_direction=pa_dir)
        with _UI_LOCK:
            funda_box.content = build_funda_summary_widget(res)
            page.update()

    threading.Thread(target=worker, daemon=True).start()

def on_check_fundamentals_matched(e):
    if not state["scan_matches"]:
        chart_status.value = "Run a Stock Scan first, then check fundamentals on matched stocks."
        page.update()
        return
    chart_status.value = f"Checking Fundamentals (Pros & Cons) for {len(state['scan_matches'])} matched stocks..."
    page.update()

    def worker():
        done = 0
        total = len(state["scan_matches"])
        # 4 workers keeps Yahoo happy without rate-limiting
        with ThreadPoolExecutor(max_workers=4) as ex:
            fmap = {
                ex.submit(analyze_fundamentals, sym, pa.get("direction")): sym
                for sym, _, pa in state["scan_matches"]
            }
            for fut in as_completed(fmap):
                sym = fmap[fut]
                done += 1
                try:
                    res = fut.result()
                except Exception as err:
                    res = {"symbol": sym, "error": str(err)}
                if sym in state["feed_refs"]:
                    funda_box = state["feed_refs"][sym][2]
                    with _UI_LOCK:
                        funda_box.visible = True
                        funda_box.content = build_funda_summary_widget(res)
                        chart_status.value = f"Fundamentals checked: {done}/{total} matched stocks."
                        page.update()
        with _UI_LOCK:
            chart_status.value = f"Done! Fundamentals (Pros & Cons) loaded for {total} matched stocks."
            page.update()

    threading.Thread(target=worker, daemon=True).start()

def add_feed_card_and_prerender(sym: str, note: str, pa: dict):
    chart_holder = ft.Container(
        alignment=ft.alignment.center,
        padding=ft.padding.symmetric(vertical=6),
        content=ft.Row(
            [ft.ProgressRing(width=18, height=18), ft.Text(f"Loading {sym} chart...", size=11, color=ft.Colors.BLUE_GREY_300)],
            alignment=ft.MainAxisAlignment.CENTER,
        ),
    )
    funda_box = ft.Container(visible=False)
    chk_ctrl = ft.Checkbox(
        label="Select / Save for PDF",
        value=sym in state["shortlisted"],
        on_change=lambda e, s=sym: toggle_shortlist_symbol(s, e.control.value),
    )
    state["feed_refs"][sym] = (chart_holder, chk_ctrl, funda_box)

    is_long = (pa.get("direction") == "LONG")
    dir_bg = "#15803d" if is_long else "#b91c1c"
    lvl_line = (
        f"Entry: ₹{pa['entry']:,.1f} | SL: ₹{pa['sl']:,.1f} | T1: ₹{pa['t1']:,.1f} | T2: ₹{pa['t2']:,.1f}"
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
                        ft.Text(sym, size=15, weight=ft.FontWeight.BOLD, color="#f8fafc"),
                        ft.Container(
                            bgcolor=dir_bg,
                            border_radius=5,
                            padding=ft.padding.symmetric(horizontal=6, vertical=2),
                            content=ft.Text(
                                f"{pa.get('direction', '')} {pa.get('score', 0)}% ({pa.get('grade', '')})",
                                size=10,
                                weight=ft.FontWeight.BOLD,
                                color=ft.Colors.WHITE,
                            ),
                        ),
                    ],
                    spacing=8,
                ),
                ft.Text(note, size=10.5, color=ft.Colors.CYAN_300),
                ft.Text(lvl_line, size=11, weight=ft.FontWeight.BOLD, color=ft.Colors.AMBER_300),
                ft.Row(
                    [
                        chk_ctrl,
                        ft.ElevatedButton(
                            "Fundamentals",
                            icon=ft.Icons.ACCOUNT_BALANCE,
                            bgcolor="#0f766e",
                            color=ft.Colors.WHITE,
                            height=32,
                            style=ft.ButtonStyle(padding=ft.padding.symmetric(horizontal=9, vertical=0)),
                            on_click=lambda e, s=sym, d=pa.get("direction"): load_single_feed_fundamental(s, d),
                        ),
                        ft.ElevatedButton(
                            "Open in Checklist",
                            icon=ft.Icons.CHECK_CIRCLE,
                            bgcolor="#7c3aed",
                            color=ft.Colors.WHITE,
                            height=32,
                            style=ft.ButtonStyle(padding=ft.padding.symmetric(horizontal=9, vertical=0)),
                            on_click=lambda e, s=sym: send_to_checklist(s),
                        ),
                    ],
                    wrap=True,
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                funda_box,
                chart_holder,
            ],
            spacing=4,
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
        chart_status.value = "Check 'Select / Save for PDF' on at least 1 chart first."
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
                scan_status.value = f"{status_prefix}! {len(state['scan_matches'])}/{done_count} matched. Tap 'Check Fundamentals (Matched)' or scroll charts below."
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
                    ft.ElevatedButton(
                        "Check Fundamentals (Matched)",
                        icon=ft.Icons.ACCOUNT_BALANCE,
                        bgcolor="#0f766e",
                        color=ft.Colors.WHITE,
                        on_click=on_check_fundamentals_matched,
                    ),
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
