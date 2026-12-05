
import io

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from wor_engine import (compute_qo_qw, days_since_start, differentiate_simple, differentiate_tvr,
                        classify_mechanism, drop_undefined_wor, count_duplicate_dates)

st.set_page_config(page_title="Chan's Plot Diagnostic Tool", layout="wide", page_icon="🛢️",
                   initial_sidebar_state="collapsed")

C_SLATE = "#25323D"
C_TEAL = "#0F9D8A"
C_NEG = "#E4572E"
C_TEXT = "#18232C"
C_MUTED = "#5F6D78"
C_BORDER = "#DCE2E6"
C_GRID = "#E8ECEF"

HINTS = True

FORMAT_OPTIONS = {
    "Format A · Q liquid + Water cut": "liquid_wc",
    "Format B · Qo + Qw": "qo_qw",
}

st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 3.4rem; max-width: 1400px; }}
    div[data-testid="stMetric"] {{
        background: #FFFFFF; border: 1px solid {C_BORDER}; border-top: 4px solid {C_TEAL}; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 2px 10px rgba(24,35,44,.06); min-height: 90px;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
        font-size: .72rem !important; letter-spacing: .12em; text-transform: uppercase;
        color: {C_MUTED} !important; font-weight: 600;
    }}
    [data-testid="stMetricValue"] {{ font-size: 1.45rem; font-weight: 700; color: {C_TEXT}; }}
    /* tab bergaya pil */
    [role="tablist"], div[data-baseweb="tab-list"] {{
        background: {C_GRID}; border-radius: 12px; padding: 4px; gap: 4px; width: fit-content;
    }}
    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{ display: none; }}
    [role="tab"] {{ border-radius: 9px; padding: 6px 16px; height: auto; }}
    [role="tab"][aria-selected="true"] {{ background: #FFFFFF; box-shadow: 0 1px 3px rgba(0,0,0,.12); }}
    .kartu-mekanisme {{
        background: #FFFFFF; border: 1px solid {C_BORDER}; border-top: 4px solid {C_TEAL};
        border-radius: 14px; padding: 12px 16px; box-shadow: 0 2px 10px rgba(24,35,44,.06); min-height: 90px;
    }}
    .kartu-mekanisme .lbl {{ font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
        color: {C_MUTED}; font-weight: 600; }}
    .kartu-mekanisme .val {{ font-size: 1.2rem; font-weight: 700; color: {C_TEXT}; line-height: 1.3; margin-top: 4px; }}
    /* header */
    .hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
        padding: 1rem 1.4rem; border-radius: 12px; background: {C_SLATE}; border-bottom: 4px solid {C_TEAL};
        margin-bottom: 1rem; }}
    .hdr .t {{ color: #FFFFFF; font-size: 1.45rem; font-weight: 700; line-height: 1.3; }}
    .hdr .s {{ color: #D5DEE4; font-size: .9rem; margin-top: .25rem; }}
    .hdr .chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .hdr .chips span {{ background: #33444F; color: #D5DEE4; border-radius: 999px; padding: 3px 12px; font-size: .8rem; }}
    /* strip ringkasan data */
    .strip {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; padding-top: 6px; }}
    .strip .chip {{ background: #FFFFFF; border: 1px solid {C_BORDER}; border-radius: 999px; padding: 5px 14px;
        font-size: .84rem; color: {C_TEXT}; }}
    .strip .chip i {{ font-style: normal; color: {C_MUTED}; margin-right: 6px; }}
    /* panel parameter */
    .ptitle {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: {C_MUTED}; font-weight: 700; margin-bottom: .5rem; }}
    .sb-prow {{ display: flex; justify-content: space-between; align-items: center; font-size: .9rem; margin-top: .5rem; }}
    .sb-badge {{ background: #D9F3EF; color: #0B6B5D; border-radius: 6px; padding: 1px 9px; font-weight: 700; }}
    .sb-hint {{ font-size: .78rem; color: {C_MUTED}; line-height: 1.4; margin-top: -.9rem; margin-bottom: .6rem; }}
    /* badge statis "metode dasar" -- bukan widget, tidak bisa diklik */
    .sb-tag-fix {{
        display: inline-flex; align-items: center; gap: 10px; background: {C_SLATE}; color: #FFFFFF;
        border-radius: 9px; padding: 7px 14px; font-size: .86rem; font-weight: 700; margin-bottom: .3rem;
    }}
    .sb-tag-fix span {{
        background: #33444F; color: #D5DEE4; font-size: .62rem; font-weight: 700; letter-spacing: .06em;
        border-radius: 5px; padding: 2px 6px;
    }}
    /* keterangan di bawah badge statis (BUKAN di bawah slider) -- beda dari
       .sb-hint: margin-top di sini POSITIF karena tidak ada jarak kosong
       bawaan slider yang perlu dikompensasi */
    .sb-hint-tag {{ font-size: .78rem; color: {C_MUTED}; line-height: 1.4; margin-top: .3rem; margin-bottom: .6rem; }}
    /* keterangan Aktif/Nonaktif di sebelah toggle penghalusan */
    .sb-status-on, .sb-status-off {{ font-size: .86rem; font-weight: 700; padding-top: 7px; }}
    .sb-status-on {{ color: #0B6B5D; }}
    .sb-status-off {{ color: {C_MUTED}; }}
    /* segmented control: lebar penuh, pilihan aktif terisi teal */
    [class*="st-key-teknik_halus"], [class*="st-key-orde"] {{ width: 100% !important; }}
    [data-testid="stButtonGroup"] {{ display: flex !important; width: 100%; flex-wrap: nowrap; }}
    [data-testid="stButtonGroup"] > div:last-child {{ flex: 1 1 100% !important; width: 100% !important; max-width: none !important; }}
    [data-testid="stButtonGroup"] button {{ flex: 1 1 0; justify-content: center; padding-left: 4px; padding-right: 4px; min-width: 0; }}
    [data-testid="stButtonGroup"] button * {{ font-size: .8rem !important; overflow: visible !important; text-overflow: clip !important; }}
    button[data-variant="segmented_control"][aria-checked="true"],
    button[data-variant="segmented_control"][data-selected="true"] {{
        background: {C_TEAL} !important; color: #FFFFFF !important; border-color: {C_TEAL} !important; font-weight: 700;
    }}
    button[data-variant="segmented_control"][aria-checked="true"] * {{ color: #FFFFFF !important; }}
    [data-testid="stSliderThumbValue"] {{ display: none; }}
    /* popover "Ubah data & kolom" */
    div[data-testid="stPopoverBody"] {{ width: min(560px, 92vw); }}
    /* halaman awal (landing) */
    .land-title {{ text-align: center; font-size: 1.35rem; font-weight: 700; color: {C_TEXT}; margin: .6rem 0 .2rem; }}
    .land-sub {{ text-align: center; color: {C_MUTED}; font-size: .92rem; margin-bottom: .8rem; }}
    [data-testid="stFileUploaderDropzone"] {{ border: 2px dashed {C_TEAL}; background: #F0FAF8; border-radius: 14px; padding: 1.6rem; }}
    .fmt {{ background: #FFFFFF; border: 1px solid {C_BORDER}; border-radius: 14px; padding: 14px 18px; height: 100%; }}
    .fmt {{ padding-bottom: 60px; }}
    .fmt h4 {{ margin: 0 0 .15rem 0; font-size: 1rem; color: {C_TEXT}; }}
    .fmt p {{ margin: 0 0 .6rem 0; color: {C_MUTED}; font-size: .85rem; }}
    .fmt table {{ width: 100%; border-collapse: collapse; font-size: .82rem; }}
    .fmt th {{ text-align: left; color: {C_MUTED}; font-weight: 600; border-bottom: 1px solid {C_BORDER}; padding: 3px 6px; }}
    .fmt td {{ padding: 3px 6px; color: {C_TEXT}; }}
    .fmt.sel {{ border-color: {C_TEAL}; border-width: 2px; background: #F0FBF9;
                box-shadow: 0 2px 10px rgba(15,157,138,.14); }}
    [class*="st-key-card_a_box"], [class*="st-key-card_b_box"] {{ position: relative; }}
    [class*="st-key-card_a_box"] [class*="st-key-pick_fmt_a"],
    [class*="st-key-card_b_box"] [class*="st-key-pick_fmt_b"] {{
        position: absolute !important; right: 16px; bottom: 12px; width: auto !important; z-index: 2;
    }}
    [class*="st-key-pick_fmt_a"] button, [class*="st-key-pick_fmt_b"] button {{
        border-radius: 999px !important; padding: 2px 16px !important; font-size: .82rem !important;
    }}
    [class*="st-key-lanjut_landing"] button {{
        border-radius: 999px !important; padding: 4px 22px !important; font-size: .86rem !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

PENULIS = "Muhammad Riyad Litiloly"
NIM = "202398013"
UNIVERSITAS = "Teknik Perminyakan"

st.markdown(
    f"""
    <div class="hdr">
        <div>
            <div class="t">Aplikasi Diagnostic Water Production — Chan's Plot</div>
            <div class="s">Analisis WOR, WOR' dan klasifikasi mekanisme produksi air</div>
        </div>
        <div class="chips"><span>{PENULIS}</span><span>{NIM}</span><span>{UNIVERSITAS}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state


def _set_data(data_bytes, name):
    ss["data_bytes"] = data_bytes
    ss["data_name"] = name


def _reset_data():
    ss["data_bytes"] = None
    ss["data_name"] = None
    ss["last_up_sig"] = None


def _take_upload(f):
    if f is None:
        return
    sig = (f.name, f.size)
    if ss.get("last_up_sig") != sig:
        ss["last_up_sig"] = sig
        _set_data(f.getvalue(), f.name)
        st.rerun()


def _fmt_card(title, desc, headers, rows, selected=False):
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cls = "fmt sel" if selected else "fmt"
    return (f'<div class="{cls}"><h4>{title}</h4><p>{desc}</p>'
            f"<table><tr>{th}</tr>{tr}</table></div>")


if ss.get("data_bytes") is None:
    _, mid, _ = st.columns([1, 2.4, 1])
    with mid:
        st.markdown('<div class="land-title">Mulai dengan mengunggah data produksi</div>'
                    '<div class="land-sub">File Excel (.xlsx, .xls) atau CSV. File ini diproses di server aplikasi '
                    'tidak disimpan oleh aplikasi ini.</div>', unsafe_allow_html=True)
        up = st.file_uploader("Upload file data (Excel/CSV)", type=["xlsx", "xls", "csv"],
                              key="landing_upload", label_visibility="collapsed")

    _FORMAT_A = "Format A · Q liquid + Water cut"
    _FORMAT_B = "Format B · Qo + Qw"
    picked_fmt = ss.get("format_data")

    fa, fb = st.columns(2)
    with fa:
        with st.container(key="card_a_box"):
            st.markdown(_fmt_card(_FORMAT_A, "Tanggal, Q liquid (BPD), Water cut (%)",
                                  ["Tanggal", "Q liquid", "Water cut"],
                                  [["2024-01-01", "1200", "35"], ["2024-01-08", "1180", "38"]],
                                  selected=(picked_fmt == _FORMAT_A)), unsafe_allow_html=True)
            _label_a = "✓ Terpilih" if picked_fmt == _FORMAT_A else "Pilih →"
            if st.button(_label_a, key="pick_fmt_a",
                        type="primary" if picked_fmt == _FORMAT_A else "secondary"):
                ss["format_data"] = _FORMAT_A
                st.rerun()
    with fb:
        with st.container(key="card_b_box"):
            st.markdown(_fmt_card(_FORMAT_B, "Tanggal, Qo (BPD), Qw (BPD)",
                                  ["Tanggal", "Qo", "Qw"],
                                  [["2024-01-01", "780", "420"], ["2024-01-08", "732", "448"]],
                                  selected=(picked_fmt == _FORMAT_B)), unsafe_allow_html=True)
            _label_b = "✓ Terpilih" if picked_fmt == _FORMAT_B else "Pilih →"
            if st.button(_label_b, key="pick_fmt_b",
                        type="primary" if picked_fmt == _FORMAT_B else "secondary"):
                ss["format_data"] = _FORMAT_B
                st.rerun()

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    _ready = (up is not None) and (picked_fmt is not None)
    if not _ready:
        _missing = []
        if up is None:
            _missing.append("upload file")
        if picked_fmt is None:
            _missing.append("pilih salah satu format di atas")
        st.caption("Lengkapi dulu: " + " dan ".join(_missing) + ".")
    _l, _mid_btn, _r = st.columns([1.5, 1, 1.5])
    with _mid_btn:
        if st.button("Lanjut ke Analisis →", use_container_width=True, type="primary",
                     disabled=not _ready, key="lanjut_landing"):
            _set_data(up.getvalue(), up.name)
            st.rerun()

    st.caption("Dikembangkan berdasarkan Chan (1995) SPE 30775, Khan (thesis), Hamdoon et al. (2024), "
               "Bin Marta et al. (2025), Chartrand (2011), dan Schmid et al. (2022).")
    st.stop()


@st.cache_data(show_spinner=False)
def _read_table(data_bytes, name):
    buf = io.BytesIO(data_bytes)
    return pd.read_csv(buf) if name.lower().endswith(".csv") else pd.read_excel(buf)


try:
    df_raw = _read_table(ss["data_bytes"], ss["data_name"])
except Exception as e:
    st.error(f"File tidak bisa dibaca: {e}")
    st.button("Kembali ke halaman awal", on_click=_reset_data)
    st.stop()

row_l, row_r = st.columns([5, 1.3])
strip_slot = row_l.empty()
pop = row_r.popover("⚙ Ubah data & kolom", use_container_width=True)

with pop:
    st.markdown("**Data**")
    up2 = st.file_uploader("Ganti dengan file lain (Excel/CSV)", type=["xlsx", "xls", "csv"], key="pop_upload")
    _take_upload(up2)
    st.button("Kembali ke halaman awal", on_click=_reset_data)
    fmt_label = st.radio("Format data:", options=list(FORMAT_OPTIONS), key="format_data")

cols = df_raw.columns.tolist()


def _guess_col(cols, keywords, exclude_keywords=None, fallback_idx=0):
    exclude_keywords = exclude_keywords or []
    for i, c in enumerate(cols):
        cl = str(c).lower()
        if any(ex in cl for ex in exclude_keywords):
            continue
        if any(kw in cl for kw in keywords):
            return i
    return min(fallback_idx, len(cols) - 1)


mode = FORMAT_OPTIONS[fmt_label]
with pop:
    st.markdown("**Pemetaan kolom**")
    date_col = st.selectbox("Kolom Tanggal", cols, index=_guess_col(cols, ["tanggal", "date"], fallback_idx=0))

    if mode == "liquid_wc":
        ql_idx = _guess_col(cols, ["liquid", "ql"], exclude_keywords=["water cut", "wc"], fallback_idx=1)
        wc_idx = _guess_col(cols, ["water cut", "wc", "cut"], fallback_idx=2)
        ql_col = st.selectbox("Kolom Q liquid", cols, index=ql_idx)
        wc_col = st.selectbox("Kolom Water Cut (%)", cols, index=wc_idx)
        qo_col, qw_col = None, None
    else:
        qo_idx = _guess_col(cols, ["qo", "oil rate", "oil"], exclude_keywords=["water"], fallback_idx=1)
        qw_idx = _guess_col(cols, ["qw", "water rate", "water"], exclude_keywords=["cut"], fallback_idx=2)
        qo_col = st.selectbox("Kolom Qo", cols, index=qo_idx)
        qw_col = st.selectbox("Kolom Qw", cols, index=qw_idx)
        ql_col, wc_col = None, None

    st.caption("⚠️ Kolom di atas ditebak otomatis berdasarkan nama — cek ulang sebelum lanjut, "
               "terutama kalau file punya banyak kolom mirip (mis. sekaligus ada Water Cut & Qw).")

try:
    kwargs = {"date_col": date_col}
    if mode == "liquid_wc":
        kwargs.update({"ql_col": ql_col, "wc_col": wc_col})
    else:
        kwargs.update({"qo_col": qo_col, "qw_col": qw_col})

    df = compute_qo_qw(df_raw, mode=mode, **kwargs)
except Exception as e:
    st.error(f"Gagal memproses data: {e}")
    st.stop()

df, n_dropped = drop_undefined_wor(df)
if n_dropped:
    st.warning(f"{n_dropped} baris dibuang karena WOR tidak terdefinisi (Qo = 0 atau data kosong).")
n_dup = count_duplicate_dates(df)
if n_dup:
    st.warning(f"Ada {n_dup} baris dengan tanggal ganda. Periksa data -- selisih waktu nol dapat "
               "mengganggu perhitungan WOR' (Finite Difference memakai central difference, jadi "
               "biasanya cuma titik di awal/akhir data yang terdampak, bukan di tengah).")

with pop:
    st.markdown("**Filter & periode**")
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    excluded = st.multiselect(
        "Kecualikan titik data (misal outlier jelas)",
        options=df["date_str"].tolist(),
        default=[],
    )
    df_clean = df[~df["date_str"].isin(excluded)].reset_index(drop=True)

    if len(df_clean) < 5:
        st.error("Data tersisa terlalu sedikit setelah exclude. Kurangi jumlah titik yang dikecualikan.")
        st.stop()

    min_date, max_date = df_clean["date"].min().date(), df_clean["date"].max().date()
    date_range = st.date_input(
        "Rentang tanggal untuk analisis",
        value=(min_date, max_date),
        min_value=min_date, max_value=max_date,
    )

if len(date_range) == 2:
    start_d, end_d = date_range
    df_period = df_clean[(df_clean["date"].dt.date >= start_d) & (df_clean["date"].dt.date <= end_d)].reset_index(drop=True)
else:
    df_period = df_clean

if len(df_period) < 5:
    st.error("Titik data pada periode terpilih terlalu sedikit (minimal 5).")
    st.stop()

_all_dates = (len(df_period) == len(df_clean))
_periode_txt = "Semua data" if _all_dates else f"{df_period['date'].min():%Y-%m-%d} → {df_period['date'].max():%Y-%m-%d}"
_fmt_short = fmt_label.split(" · ")[0]
strip_slot.markdown(
    f"""
    <div class="strip">
        <span class="chip"><i>File</i><b>{ss['data_name']}</b></span>
        <span class="chip"><i>Titik</i><b>{len(df_period)}</b></span>
        <span class="chip"><i>Format</i><b>{_fmt_short}</b></span>
        <span class="chip"><i>Periode</i><b>{_periode_txt}</b></span>
    </div>
    """,
    unsafe_allow_html=True,
)

cards_slot = st.container()
tab1, tab2, tab3 = st.tabs(["Chan's Plot & Klasifikasi", "Riwayat Produksi", "Tabel Data"])


def _segmented(label, options, default, key, format_func=str):
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, default=default, key=key,
                                 format_func=format_func, label_visibility="collapsed")
        if v is None:
            v = st.session_state.get(key + "_last", default)
        st.session_state[key + "_last"] = v
        return v
    return st.radio(label, options, index=options.index(default), key=key,
                    format_func=format_func, horizontal=True, label_visibility="collapsed")


def _param_head(slot, name, value):
    slot.markdown(f'<div class="sb-prow"><span>{name}</span><span class="sb-badge">{value}</span></div>',
                  unsafe_allow_html=True)


def _hint(text):
    if HINTS:
        st.markdown(f'<div class="sb-hint">{text}</div>', unsafe_allow_html=True)


with tab1:
    col_chart, col_side = st.columns([2.4, 1])
    with col_side:
        ctrl = st.container(border=True)
        res = st.container(border=True)

_TEKNIK_LABEL = {"Simple (Smoothed)": "Smoothed (WH)", "Advanced (TVR)": "TVR"}
with ctrl:
    st.markdown('<div class="ptitle">Metode Dasar</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-tag-fix">Finite Difference </div>',
        unsafe_allow_html=True,
    )
   
    st.markdown('<div class="ptitle" style="margin-top:.4rem;">Penghalusan Data</div>', unsafe_allow_html=True)
    _col_toggle, _col_status = st.columns([0.6, 4], gap="small")
    with _col_toggle:
        smoothing_on = st.toggle("Penghalusan Data", value=False, key="smoothing_on",
                                 label_visibility="collapsed")
    with _col_status:
        _status_class = "sb-status-on" if smoothing_on else "sb-status-off"
        _status_label = "Aktif" if smoothing_on else "Nonaktif"
        st.markdown(f'<div class="{_status_class}">{_status_label}</div>', unsafe_allow_html=True)

    if smoothing_on:
        method = _segmented("Teknik penghalusan", list(_TEKNIK_LABEL), "Simple (Smoothed)",
                            key="teknik_halus", format_func=_TEKNIK_LABEL.get)

        if method == "Simple (Smoothed)":
            _slot = st.empty()
            lam = st.slider("Lambda — kekuatan smoothing (λ)", min_value=0.1, max_value=1000.0, value=10.0, step=0.1,
                            label_visibility="collapsed")
            _param_head(_slot, "λ (lambda)", f"{lam:g}")
            _hint("Makin besar, kurva makin halus.")

            _slot = st.empty()
            diff_order = _segmented("Orde beda hingga (Whittaker-Henderson)", [1, 2], 2, key="orde",
                                    format_func=lambda d: f"Orde {d}")
            _param_head(_slot, "Orde diferensiasi", diff_order)
            _hint("Orde 1 menghukum slope (kurva ditarik ke datar).  Orde 2 menghukum kelengkungan, tren naik/turun dipertahankan.")
        else:
            _slot = st.empty()
            alpha = st.slider("Parameter regularisasi (α)", min_value=0.01, max_value=5.0, value=0.5, step=0.01,
                              label_visibility="collapsed")
            _param_head(_slot, "α (regularisasi)", f"{alpha:g}")
            _hint("Makin besar, hasil makin berbentuk tangga datar; terlalu besar menghapus lompatan nyata.")

            tvr_conv_slot = st.empty()
    else:
        method = "Simple (Finite Difference)"

t = days_since_start(df_period["date"])
wor = df_period["WOR"].to_numpy()

if method == "Simple (Finite Difference)":
    wor_calc, wor_prime = differentiate_simple(t, wor, smoothing=False)
    method_label = "Simple — Finite Difference (rumus Chan 1995 / Bin Marta et al. 2025)"
elif method == "Simple (Smoothed)":
    wor_calc, wor_prime = differentiate_simple(t, wor, lam=lam, diff_order=diff_order, smoothing=True)
    method_label = f"Simple — Whittaker-Henderson Smoothing (λ={lam}, orde beda={diff_order}) — Schmid et al. (2022)"
else:
    with st.spinner("Menghitung TVR..."):
        wor_calc, wor_prime, tvr_info = differentiate_tvr(t, wor, alpha=alpha)
    method_label = f"Advanced — Total Variation Regularization (α={alpha}) — Chartrand (2011)"
    if tvr_info["converged"]:
        tvr_conv_slot.markdown(
            f'<div class="sb-status-on" style="margin-bottom:1.1rem;">Konvergen setelah {tvr_info["n_iter_used"]} iterasi</div>',
            unsafe_allow_html=True)
    else:
        tvr_conv_slot.markdown(
            f'<div class="sb-status-off" style="margin-bottom:1.1rem;">Belum konvergen dalam {tvr_info["max_iter"]} iterasi — hasil tetap dipakai (perubahan antar-iterasi sudah sangat kecil)</div>',
            unsafe_allow_html=True)

classification = classify_mechanism(t, wor, wor_prime)

with cards_slot:
    m1, m2, m3, m4 = st.columns([1, 1.5, 1, 1])
    method_label_short = method.replace("Simple (", "").replace("Advanced (", "").replace(")", "")
    m1.metric("Metode Aktif", method_label_short)

    mech_label = classification["label"] if classification["slope_wor"] is not None else "Data tidak cukup"
    m2.markdown(
        f"""
        <div class="kartu-mekanisme">
            <div class="lbl">Mekanisme Terdeteksi</div>
            <div class="val">{mech_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m3.metric("Jumlah Titik Data", f"{len(df_period)}")
    m4.metric("Rentang Analisis", f"{(df_period['date'].max() - df_period['date'].min()).days} hari")

with col_chart:
    with st.container(border=True):
        st.subheader("Chan's Plot (Log-Log)")

        fig = go.Figure()
        if method == "Simple (Finite Difference)":
            wor_display_label = "WOR"
        elif method == "Simple (Smoothed)":
            wor_display_label = "WOR — Smoothed (WH)"
        else:
            wor_display_label = "WOR — Rekonstruksi TVR"
        fig.add_trace(go.Scatter(x=t, y=wor_calc, mode="markers", name=wor_display_label,
                                 marker=dict(color=C_SLATE, size=6)))

        abs_worp = np.abs(wor_prime)

        # Grafik HARUS sama persis dengan angka di tabel: titik digambar di ketinggian
        # NILAI ASLINYA, sekecil apapun (1e-07, 1e-17, dst) -- TIDAK ada lagi floor yang
        # ngeratain titik kecil ke satu garis dasar yang sama. Satu-satunya yang gak bisa
        # digambar di skala log adalah titik yang nilainya PERSIS 0 (log(0) gak
        # terdefinisi), jadi cuma titik itu yang gak muncul di grafik -- tapi tetap ada &
        # kebaca jelas di tabel.
        exact_zero_mask = abs_worp == 0
        finite_mask = np.isfinite(abs_worp) & ~exact_zero_mask

        pos_mask = (wor_prime >= 0) & finite_mask
        neg_mask = (wor_prime < 0) & finite_mask

        if pos_mask.any():
            fig.add_trace(go.Scatter(
                x=t[pos_mask], y=abs_worp[pos_mask], mode="markers",
                name="WOR' naik (+)", marker=dict(color=C_TEAL, size=7, symbol="triangle-up"),
                customdata=wor_prime[pos_mask],
                hovertemplate="t=%{x}<br>WOR'=%{customdata:.5g}<extra></extra>"
            ))
        _neg_trace_index = None
        if neg_mask.any():
            _neg_trace_index = len(fig.data)
            fig.add_trace(go.Scatter(
                x=t[neg_mask], y=abs_worp[neg_mask], mode="markers",
                name="WOR' turun (−)", marker=dict(color=C_NEG, size=8, symbol="triangle-down"),
                customdata=wor_prime[neg_mask],
                hovertemplate="t=%{x}<br>WOR'=%{customdata:.5g}<extra></extra>"
            ))

        # dtick=1/exponentformat="none" di sumbu X: satu label tiap dekade (1, 10, 100,
        # 1000 hari), angka biasa -- biar gak numpuk label minor (2, 5) di tiap dekade.
        fig.update_xaxes(type="log", title="Waktu", gridcolor=C_GRID, linecolor=C_BORDER,
                         dtick=1, exponentformat="none", automargin=True)

        # Sumbu Y: angka biasa (1, 10, 0.1, 0.01, 0.001) buat nilai >= 0.001, tapi format
        # pangkat-10 (10⁻⁴, 10⁻⁵, ... 10⁻¹⁷) buat nilai di bawah 0.001 -- Plotly gak bisa
        # bikin format "campuran" kayak gini otomatis (exponentformat cuma satu gaya buat
        # SELURUH sumbu), jadi tick-nya dibikin manual satu-satu lewat tickvals/ticktext.
        def _superscript_exp(n):
            _sup = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵",
                    "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻"}
            return "10" + "".join(_sup[c] for c in str(n))

        # Skala sumbu Y dikunci berdasarkan rentang Finite Difference, SUPAYA pas
        # penghalusan dinyalain, grafiknya gak "mengecil" (soalnya hasil penghalusan
        # biasanya jauh lebih rapi/gak seekstrem FD, jadi kalau skalanya ngikutin metode
        # yang aktif doang, rentangnya bisa berubah-ubah tiap ganti metode). Kalau metode
        # aktifnya emang udah FD, gak perlu dihitung ulang -- tinggal pakai yang udah ada.
        if method == "Simple (Finite Difference)":
            _wor_calc_fd, _wor_prime_fd = wor_calc, wor_prime
        else:
            _wor_calc_fd, _wor_prime_fd = differentiate_simple(t, wor, smoothing=False)
        _abs_worp_fd = np.abs(_wor_prime_fd)

        # Rentangnya tetap 100% otomatis ngikutin HASIL PERHITUNGAN (bukan angka yang
        # di-hardcode) -- gabungan dari metode aktif + metode FD, jadi kalau nanti ada
        # dataset lain yang WOR'-nya sampai 1e-24, skala ini otomatis ikut turun ke situ.
        _y_candidates = np.concatenate([
            wor_calc[np.isfinite(wor_calc) & (wor_calc > 0)],
            abs_worp[finite_mask & (abs_worp > 0)],
            _wor_calc_fd[np.isfinite(_wor_calc_fd) & (_wor_calc_fd > 0)],
            _abs_worp_fd[np.isfinite(_abs_worp_fd) & (_abs_worp_fd > 0)],
        ])
        if _y_candidates.size:
            _y_min_exp = int(np.floor(np.log10(_y_candidates.min())))
            _y_max_exp = int(np.ceil(np.log10(_y_candidates.max())))
        else:
            _y_min_exp, _y_max_exp = -3, 1

        _y_tickvals = [10.0 ** e for e in range(_y_min_exp, _y_max_exp + 1)]
        _y_ticktext = []
        for _e in range(_y_min_exp, _y_max_exp + 1):
            if _e >= -3:
                _y_ticktext.append(str(int(round(10.0 ** _e))) if _e >= 0
                                   else f"{10.0 ** _e:.{abs(_e)}f}")
            else:
                _y_ticktext.append(_superscript_exp(_e))

        fig.update_yaxes(type="log", title="WOR atau |WOR'|", gridcolor=C_GRID, linecolor=C_BORDER,
                         tickmode="array", tickvals=_y_tickvals, ticktext=_y_ticktext,
                         range=[_y_min_exp, _y_max_exp], autorange=False, automargin=True)
        fig.update_layout(height=520,
                          legend=dict(orientation="h", y=1.08, itemwidth=40, tracegroupgap=24),
                          plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color=C_TEXT),
                          margin=dict(l=70, r=20, t=40, b=50))

        # Toolbar grafik ini sekarang DIBIKIN MANUAL urutan & isinya lewat "modeBarButtons"
        # (bukan modeBarButtonsToAdd/ToRemove yang nambahin ke urutan default Plotly) --
        # ini supaya posisi tiap ikon PASTI sesuai yang diminta, gak gantung ke urutan
        # bawaan Plotly yang bisa beda-beda: ikon WOR' selalu di paling KIRI (sebelah kiri
        # kamera), ikon fullscreen selalu di paling KANAN -- sama kayak gambar referensi.
        #
        # Toggle "sembunyikan WOR' negatif" & "lihat fullscreen" jalan murni di browser
        # (JavaScript) lewat Plotly.restyle() / Fullscreen API, gak lewat Streamlit. Jadi
        # statusnya cuma hidup selama grafik belum digambar ulang -- begitu ada widget LAIN
        # yang bikin Streamlit reload (ganti tanggal/metode/slider/dll), grafik digambar
        # ulang dari Python dan kedua ikon balik ke kondisi default.
        _neg_icon_path = "M3 4 L13 4 L8 13 Z"  # segitiga ke-bawah, sama kayak marker WOR' turun
        # 4 siku di pojok (kayak ikon "lihat fullscreen" pada umumnya), digambar simetris
        # atas-bawah & kiri-kanan di kotak 16x16 unit biar gak kebalik render-nya.
        _fullscreen_icon_path = ("M1 1 L1 5 L2.5 5 L2.5 2.5 L5 2.5 L5 1 Z "
                                 "M15 1 L15 5 L13.5 5 L13.5 2.5 L11 2.5 L11 1 Z "
                                 "M1 15 L1 11 L2.5 11 L2.5 13.5 L5 13.5 L5 15 Z "
                                 "M15 15 L15 11 L13.5 11 L13.5 13.5 L11 13.5 L11 15 Z")

        _CHART_HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; overflow: hidden; }
  /* Tinggi div HARUS dikunci eksplisit di sini -- kalau dibiarin "auto", browser gak
     punya patokan tinggi buat dibandingin pas "responsive: true" ngukur ulang ukuran
     kontainernya, dan itu yang bikin grafik kelihatan "membesar sendiri" / sumbu-X
     ke-dorong turun sampai gak keliatan lagi di dalam iframe. */
  #chanplot_div { width: 100%; height: 520px; }
</style>
</head>
<body>
  <div id="chanplot_div"></div>
  <script>__PLOTLYJS_SOURCE__</script>
  <script>
    var figDict = __FIG_JSON__;
    var customConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtons: __MODEBAR_BUTTONS__
    };
    Plotly.newPlot("chanplot_div", figDict.data, figDict.layout, customConfig).then(function(gd) {
      document.addEventListener("fullscreenchange", function() { Plotly.Plots.resize(gd); });
      document.addEventListener("webkitfullscreenchange", function() { Plotly.Plots.resize(gd); });
    });
  </script>
</body>
</html>
"""
        _neg_button_js = ("""{
        name: "toggle_wor_neg",
        title: "Sembunyikan WOR' negatif",
        icon: { width: 16, height: 16, path: "__NEG_ICON_PATH__", transform: "matrix(1 0 0 -1 0 16)" },
        click: function(gd) {
          var traceIdx = __NEG_TRACE_INDEX__;
          var curVis = gd.data[traceIdx].visible;
          var newVis = (curVis === false) ? true : false;
          Plotly.restyle(gd, {"visible": newVis}, [traceIdx]);
        }
      }""")
        _neg_button_js = (_neg_button_js
                         .replace("__NEG_ICON_PATH__", _neg_icon_path)
                         .replace("__NEG_TRACE_INDEX__", str(_neg_trace_index if _neg_trace_index is not None else -1)))

        _fullscreen_button_js = ("""{
        name: "toggle_fullscreen",
        title: "Lihat grafik dalam mode layar penuh",
        icon: { width: 16, height: 16, path: "__FULLSCREEN_ICON_PATH__", transform: "matrix(1 0 0 -1 0 16)" },
        click: function(gd) {
          var fsEl = document.fullscreenElement || document.webkitFullscreenElement;
          if (fsEl) {
            if (document.exitFullscreen) { document.exitFullscreen(); }
            else if (document.webkitExitFullscreen) { document.webkitExitFullscreen(); }
            return;
          }
          var reqFn = gd.requestFullscreen || gd.webkitRequestFullscreen;
          if (!reqFn) {
            window.alert("Mode fullscreen tidak didukung di browser ini.");
            return;
          }
          var req = reqFn.call(gd);
          if (req && req.catch) {
            req.catch(function(err) {
              window.alert("Mode fullscreen tidak bisa diaktifkan di tampilan ini (biasanya dibatasi oleh iframe Streamlit). Coba perbesar jendela browser sebagai gantinya.");
            });
          }
        }
      }""").replace("__FULLSCREEN_ICON_PATH__", _fullscreen_icon_path)

        _modebar_groups = []
        if _neg_trace_index is not None:
            _modebar_groups.append("[" + _neg_button_js + "]")
        _modebar_groups.append('["toImage"]')
        _modebar_groups.append('["zoom2d", "pan2d"]')
        _modebar_groups.append('["zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"]')
        _modebar_groups.append("[" + _fullscreen_button_js + "]")
        _modebar_buttons_js = "[\n" + ",\n".join(_modebar_groups) + "\n]"

        _fig_json = fig.to_json()
        _plotlyjs_source = get_plotlyjs()
        _chart_html = (_CHART_HTML_TEMPLATE
                       .replace("__PLOTLYJS_SOURCE__", _plotlyjs_source)
                       .replace("__FIG_JSON__", _fig_json)
                       .replace("__MODEBAR_BUTTONS__", _modebar_buttons_js))
        components.html(_chart_html, height=560, scrolling=False)

with res:
    st.markdown('<div class="ptitle">Hasil klasifikasi</div>', unsafe_allow_html=True)
    if classification["slope_wor"] is not None:
        st.metric("Slope log(WOR) vs t (Theil-Sen)", f"{classification['slope_wor']:.4e}")
        st.metric("Slope WOR' vs t (Theil-Sen)", f"{classification['slope_worp']:.4e}")
        st.caption(f"Selang kepercayaan 95% slope WOR': [{classification['worp_ci_low']:.4e}, {classification['worp_ci_high']:.4e}]")
        st.markdown(f"#### {classification['label']}")
    else:
        st.warning(classification["label"])

    st.info("⚠️ Klasifikasi ini bersifat indikatif berdasarkan analisis slope. "
            "Konfirmasi dengan well test/logging tetap direkomendasikan sebelum "
            "mengambil keputusan treatment.")

with tab2:
    st.subheader("Riwayat Produksi (Qo & Qw vs Waktu)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df_period["date"], y=df_period["Qo"], mode="lines+markers", name="Qo (Oil Rate)", line=dict(color=C_TEAL)))
    fig2.add_trace(go.Scatter(x=df_period["date"], y=df_period["Qw"], mode="lines+markers", name="Qw (Water Rate)", line=dict(color=C_SLATE)))
    fig2.update_yaxes(type="log", title="Rate (BPD)", gridcolor=C_GRID, linecolor=C_BORDER)
    fig2.update_xaxes(title="Time", gridcolor=C_GRID, linecolor=C_BORDER)
    fig2.update_layout(height=450, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color=C_TEXT))
    st.plotly_chart(fig2, use_container_width=True)

def _fmt_num(v):
    """Format angka biar selalu jelas, SELALU aktif (bukan opsi/toggle): nilai yang
    terlalu kecil (atau terlalu besar) buat notasi desimal biasa otomatis dipindah ke
    notasi ilmiah (mis. 6.1065E-07, bahkan sampai skala 1.0E-17 ke bawah pun tetap
    kebaca jelas, gak dibulatkan jadi '0.000000'). Nilai yang beneran 0, atau kosong
    (NaN), ditampilkan apa adanya."""
    if pd.isna(v):
        return ""
    if v == 0:
        return "0"
    av = abs(v)
    if av < 1e-3 or av >= 1e6:
        return f"{v:.4E}"
    return f"{v:.6f}"


with tab3:
    st.subheader("Tabel Data Perhitungan")
    result_df = df_period.copy()
    result_df["WOR_dihitung"] = wor_calc
    result_df["WOR_prime"] = wor_prime
    display_df = result_df.drop(columns=["date_str"])
    display_df.index.name = "No"

    _fmt_cols = [c for c in ["WOR", "WOR_dihitung", "WOR_prime", "Qo", "Qw"] if c in display_df.columns]
    try:
        styled = display_df.style.background_gradient(subset=["WOR"], cmap="Blues") \
                                  .background_gradient(subset=["WOR_prime"], cmap="RdYlGn_r") \
                                  .format({c: _fmt_num for c in _fmt_cols})
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(display_df, use_container_width=True)

    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download hasil (CSV)", data=csv, file_name="hasil_wor_analysis.csv", mime="text/csv")

st.caption("Dikembangkan berdasarkan Chan (1995) SPE 30775, Khan (thesis), Hamdoon et al. (2024), "
           "Bin Marta et al. (2025), Chartrand (2011), dan Schmid et al. (2022).")
