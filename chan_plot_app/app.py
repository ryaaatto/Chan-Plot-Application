"""
app.py — Aplikasi Diagnostic Chan's Plot (WOR, WOR')
Skripsi: Pengembangan Perangkat Lunak untuk Aplikasi Teknik Perminyakan

Fitur:
- Upload data (Format A: Q liquid + Water Cut, ATAU Format B: Qo + Qw langsung)
  
- Kalkulasi WOR
- Diferensiasi WOR' dengan Finite Difference (central difference, rumus
  Chan 1995 / Bin Marta et al. 2025); opsional dihaluskan dulu pakai
  Whittaker-Henderson Smoothing (Schmid et al. 2022) atau TVR (Chartrand
  2011) -- bukan 3 metode terpisah, cuma 1 metode + 2 opsi penghalusan
- Chan's Plot log-log interaktif
- Klasifikasi mekanisme otomatis (channeling/coning/near-wellbore)
- Pemilihan periode of interest (expanded plot)
- Manual outlier exclusion

CATATAN REVISI UI (layout "N2", tanpa sidebar): file ini HANYA mengubah tampilan.
Seluruh logika kalkulasi (pemanggilan fungsi dari wor_engine.py dan urutan
pemrosesannya) PERSIS SAMA dengan versi sebelumnya -- tidak ada perubahan pada
hasil angka yang ditampilkan.
"""

import io

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from wor_engine import (compute_qo_qw, days_since_start, differentiate_simple, differentiate_tvr,
                        classify_mechanism, drop_undefined_wor, count_duplicate_dates)

st.set_page_config(page_title="Chan's Plot Diagnostic Tool", layout="wide", page_icon="🛢️",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# PALET WARNA (Slate & Teal) -- satu tempat untuk semua warna di app.py.
# ---------------------------------------------------------------------------
C_SLATE = "#25323D"      # warna 30%: header
C_TEAL = "#0F9D8A"       # warna 10%: aksen (positif / elemen aktif)
C_NEG = "#E4572E"        # WOR' negatif -- sengaja hangat agar kontras dengan teal
C_TEXT = "#18232C"
C_MUTED = "#5F6D78"
C_BORDER = "#DCE2E6"
C_GRID = "#E8ECEF"

# Tampilkan keterangan satu baris di bawah tiap parameter? (False = sembunyikan)
HINTS = True

# Label tampilan -> kode mode yang dipakai wor_engine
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
    .fmt h4 {{ margin: 0 0 .15rem 0; font-size: 1rem; color: {C_TEXT}; }}
    .fmt p {{ margin: 0 0 .6rem 0; color: {C_MUTED}; font-size: .85rem; }}
    .fmt table {{ width: 100%; border-collapse: collapse; font-size: .82rem; }}
    .fmt th {{ text-align: left; color: {C_MUTED}; font-weight: 600; border-bottom: 1px solid {C_BORDER}; padding: 3px 6px; }}
    .fmt td {{ padding: 3px 6px; color: {C_TEXT}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# IDENTITAS / HEADER
# ---------------------------------------------------------------------------
# GANTI DI SINI sesuai data diri -- nama, NIM, dan program studi tampil di
# pojok kanan header.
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


# ---------------------------------------------------------------------------
# SUMBER DATA: file upload. Isi file disimpan di
# session_state (bukan hanya di widget uploader) supaya tidak hilang saat
# halaman awal diganti halaman analisis.
# ---------------------------------------------------------------------------
def _set_data(data_bytes, name):
    ss["data_bytes"] = data_bytes
    ss["data_name"] = name


def _reset_data():
    ss["data_bytes"] = None
    ss["data_name"] = None
    ss["last_up_sig"] = None


def _take_upload(f):
    """Simpan file baru dari uploader; rerun hanya jika file-nya benar-benar baru."""
    if f is None:
        return
    sig = (f.name, f.size)
    if ss.get("last_up_sig") != sig:
        ss["last_up_sig"] = sig
        _set_data(f.getvalue(), f.name)
        st.rerun()


def _fmt_card(title, desc, headers, rows):
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div class="fmt"><h4>{title}</h4><p>{desc}</p>'
            f"<table><tr>{th}</tr>{tr}</table></div>")


if ss.get("data_bytes") is None:
    # ----------------------------- HALAMAN AWAL ----------------------------
    _, mid, _ = st.columns([1, 2.4, 1])
    with mid:
        st.markdown('<div class="land-title">Mulai dengan mengunggah data produksi</div>'
                    '<div class="land-sub">File Excel (.xlsx, .xls) atau CSV. Data dibaca langsung di browser Anda, '
                    'tidak disimpan ke mana pun.</div>', unsafe_allow_html=True)
        up = st.file_uploader("Upload file data (Excel/CSV)", type=["xlsx", "xls", "csv"],
                              key="landing_upload", label_visibility="collapsed")
        _take_upload(up)
    fa, fb = st.columns(2)
    fa.markdown(_fmt_card("Format A · Q liquid + Water cut", "Tanggal, Q liquid (BPD), Water cut (%)",
                          ["Tanggal", "Q liquid", "Water cut"],
                          [["2024-01-01", "1200", "35"], ["2024-01-08", "1180", "38"]]), unsafe_allow_html=True)
    fb.markdown(_fmt_card("Format B · Qo + Qw", "Tanggal, Qo (BPD), Qw (BPD)",
                          ["Tanggal", "Qo", "Qw"],
                          [["2024-01-01", "780", "420"], ["2024-01-08", "732", "448"]]), unsafe_allow_html=True)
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

# ---------------------------------------------------------------------------
# BARIS RINGKASAN DATA + tombol "Ubah data & kolom" (popover). Isi popover
# diisi bertahap lewat `with pop:` sesuai urutan logika (upload -> pemetaan
# kolom -> filter), ringkasan diisi belakangan lewat strip_slot.
# ---------------------------------------------------------------------------
row_l, row_r = st.columns([5, 1.3])
strip_slot = row_l.empty()
pop = row_r.popover("⚙ Ubah data & kolom", use_container_width=True)

with pop:
    st.markdown("**Data**")
    up2 = st.file_uploader("Ganti dengan file lain (Excel/CSV)", type=["xlsx", "xls", "csv"], key="pop_upload")
    _take_upload(up2)
    st.button("Kembali ke halaman awal", on_click=_reset_data)
    fmt_label = st.radio("Format data:", options=list(FORMAT_OPTIONS), index=0, key="format_data")

cols = df_raw.columns.tolist()


def _guess_col(cols, keywords, exclude_keywords=None, fallback_idx=0):
    """Tebak kolom yang paling cocok berdasarkan kata kunci dalam nama kolom
    (case-insensitive), bukan cuma berdasarkan posisi urutan. Ini penting supaya
    saat user ganti format (A <-> B), dropdown pemetaan kolom otomatis mengarah
    ke kolom yang masuk akal, bukan tetap nunjuk ke posisi kolom yang sama."""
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

# ---------------------------------------------------------------------------
# Hitung Qo, Qw, WOR
# ---------------------------------------------------------------------------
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

# Pembersihan data (hasil pengujian Tahap 4): baris dengan WOR tak terdefinisi
# (Qo = 0 / data kosong) dibuang, dan data bertanggal ganda diberi peringatan.
df, n_dropped = drop_undefined_wor(df)
if n_dropped:
    st.warning(f"{n_dropped} baris dibuang karena WOR tidak terdefinisi (Qo = 0 atau data kosong).")
n_dup = count_duplicate_dates(df)
if n_dup:
    st.warning(f"Ada {n_dup} baris dengan tanggal ganda. Periksa data -- selisih waktu nol dapat "
               "mengganggu perhitungan WOR' (Finite Difference memakai central difference, jadi "
               "biasanya cuma titik di awal/akhir data yang terdampak, bukan di tengah).")

# ---------------------------------------------------------------------------
# Exclude outlier manual + Periode analisis
# ---------------------------------------------------------------------------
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

# Strip ringkasan data (chip)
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

# ---------------------------------------------------------------------------
# KERANGKA TAMPILAN (layout dibuat dulu, diisi sesuai urutan logika)
# ---------------------------------------------------------------------------
cards_slot = st.container()
tab1, tab2, tab3 = st.tabs(["Chan's Plot & Klasifikasi", "Riwayat Produksi", "Tabel Data"])


def _segmented(label, options, default, key, format_func=str):
    """Kontrol pilihan bergaya segmented. Jika user mengklik pilihan aktif
    (membatalkan pilihan), nilai terakhir yang valid dipertahankan."""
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
    """Baris judul parameter + badge nilai. Slot diisi SETELAH widget dibuat
    supaya nilai yang tampil selalu nilai terbaru."""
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

# ---------------------------------------------------------------------------
# Metode dasar + penghalusan (nilai `method` tetap string yang sama dipakai
# logika kalkulasi di bawah, supaya tidak ada perubahan hasil angka).
#
# Koreksi dospem: ini BUKAN 3 metode yang sejajar/independen -- cuma SATU
# metode diferensiasi (Finite Difference / central difference). Smoothed (WH)
# dan TVR cuma teknik menghaluskan data SEBELUM diturunkan, jadi di UI badge
# "Finite Difference" dibuat tetap (bukan pilihan), dan smoothing jadi
# toggle terpisah: kalau nonaktif -> langsung Finite Difference dari data
# mentah, kalau aktif -> baru pilih teknik penghalusannya (2 opsi saja).
# ---------------------------------------------------------------------------
_TEKNIK_LABEL = {"Simple (Smoothed)": "Smoothed (WH)", "Advanced (TVR)": "TVR"}
with ctrl:
    st.markdown('<div class="ptitle">Metode Dasar</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-tag-fix">Finite Difference </div>',
        unsafe_allow_html=True,
    )
   
    st.markdown('<div class="ptitle" style="margin-top:.4rem;">Penghalusan Data</div>', unsafe_allow_html=True)
    _col_toggle, _col_status = st.columns([1, 2], gap="small")
    with _col_toggle:
        smoothing_on = st.toggle("Penghalusan Data", value=True, key="smoothing_on",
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
            _hint("Orde 1 menghukum slope (kurva ditarik ke datar). Orde 2 menghukum kelengkungan, tren naik/turun dipertahankan.")
        else:
            _slot = st.empty()
            alpha = st.slider("Parameter regularisasi (α)", min_value=0.01, max_value=5.0, value=0.5, step=0.01,
                              label_visibility="collapsed")
            _param_head(_slot, "α (regularisasi)", f"{alpha:g}")
            _hint("Makin besar, hasil makin berbentuk tangga datar; terlalu besar menghapus lompatan nyata.")

            _slot = st.empty()
            n_iter = st.slider("Jumlah iterasi", min_value=10, max_value=100, value=30, step=10,
                               label_visibility="collapsed")
            _param_head(_slot, "Jumlah iterasi", n_iter)
            _hint("Batas atas iterasi; berhenti lebih awal jika hasil sudah konvergen.")

        _hint("Matikan toggle di atas untuk lihat WOR' dari data mentah (tanpa penghalusan).")
    else:
        method = "Simple (Finite Difference)"

# ---------------------------------------------------------------------------
# KALKULASI (logika sama persis dengan versi sebelumnya, tidak diubah)
# ---------------------------------------------------------------------------
t = days_since_start(df_period["date"])
wor = df_period["WOR"].to_numpy()

if method == "Simple (Finite Difference)":
    wor_calc, wor_prime = differentiate_simple(t, wor, smoothing=False)
    method_label = "Simple — Finite Difference (rumus Chan 1995 / Bin Marta et al. 2025)"
elif method == "Simple (Smoothed)":
    wor_calc, wor_prime = differentiate_simple(t, wor, lam=lam, diff_order=diff_order, smoothing=True)
    method_label = f"Simple — Whittaker-Henderson Smoothing (λ={lam}, orde beda={diff_order}) — Schmid et al. (2022)"
else:
    wor_calc, wor_prime = differentiate_tvr(t, wor, alpha=alpha, n_iter=n_iter)
    method_label = f"Advanced — Total Variation Regularization (α={alpha}) — Chartrand (2011)"

classification = classify_mechanism(t, wor, wor_prime)

# ---------------------------------------------------------------------------
# RINGKASAN CEPAT (kartu) -- diisi ke kerangka cards_slot di atas tab
# ---------------------------------------------------------------------------
with cards_slot:
    m1, m2, m3, m4 = st.columns([1, 1.5, 1, 1])
    method_label_short = method.replace("Simple (", "").replace("Advanced (", "").replace(")", "")
    m1.metric("Metode Aktif", method_label_short)

    # Kartu mekanisme dibuat sebagai HTML (bukan st.metric) karena label mekanisme
    # bisa panjang dan st.metric memotongnya dengan "...".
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

# ---------------------------------------------------------------------------
# TAB 1: Chan's Plot + hasil klasifikasi
# ---------------------------------------------------------------------------
with col_chart:
    with st.container(border=True):
        st.subheader("Chan's Plot (Log-Log)")
        fig = go.Figure()
        # Satu trace WOR saja, langsung pakai wor_calc -- untuk Finite Difference
        # wor_calc == wor (data mentah, tidak ada bedanya). Untuk Smoothed, ini
        # hasil Whittaker-Henderson. Untuk TVR, ini BUKAN hasil smoothing
        # langsung -- melainkan rekonstruksi integral-balik dari WOR' yang
        # ditemukan (lihat PENJELASAN_KONSEP_PARAMETER.md bag. 3 untuk kenapa
        # urutannya kebalik: TVR cari WOR' dulu, WOR baru konsekuensinya).
        # TIDAK ADA overlay garis putus-putus terpisah lagi -- data mentah vs
        # hasil penghalusan tidak ditampilkan berbarengan, cukup satu kurva
        # yang aktif sesuai pilihan di panel kiri.
        if method == "Simple (Finite Difference)":
            wor_display_label = "WOR"
        elif method == "Simple (Smoothed)":
            wor_display_label = "WOR — Smoothed (WH)"
        else:
            wor_display_label = "WOR — Rekonstruksi TVR"
        fig.add_trace(go.Scatter(x=t, y=wor_calc, mode="markers", name=wor_display_label,
                                 marker=dict(color=C_SLATE, size=6)))

        # WOR' bisa positif (naik) maupun negatif (turun) -- pada skala log, tanda
        # negatif tidak bisa langsung diplot. Pisahkan jadi 2 trace (naik vs turun)
        # memakai nilai absolut untuk posisi Y, warna/simbol beda supaya arahnya
        # terbaca. Titik yang nyaris nol diberi batas bawah kecil (floor) supaya
        # tidak "hilang" di skala log.
        abs_worp = np.abs(wor_prime)
        # PENTING: np.nanmax mengabaikan NaN tapi TIDAK mengabaikan inf. Kalau ada
        # 1 titik WOR' yang inf (lihat catatan tanggal ganda di wor_engine.py /
        # PETA_KODE.md bag. 2.5), np.nanmax(abs_worp) ikut jadi inf -> floor jadi
        # inf -> SEMUA titik (bukan cuma yang inf) ikut "dibulatkan" ke floor lewat
        # np.where di bawah, karena semua nilai finite otomatis < inf. Akibatnya
        # SELURUH segitiga WOR' hilang dari grafik, bukan cuma 1 titik yang rusak.
        # Fix: hitung floor HANYA dari nilai yang finite.
        finite_abs_worp = abs_worp[np.isfinite(abs_worp)]
        floor = (max(np.nanmax(finite_abs_worp) * 1e-4, 1e-8)
                 if finite_abs_worp.size and np.nanmax(finite_abs_worp) > 0 else 1e-8)
        abs_worp_plot = np.where(abs_worp < floor, floor, abs_worp)

        pos_mask = wor_prime >= 0
        neg_mask = wor_prime < 0

        if pos_mask.any():
            fig.add_trace(go.Scatter(
                x=t[pos_mask], y=abs_worp_plot[pos_mask], mode="markers",
                name="WOR' naik (+)", marker=dict(color=C_TEAL, size=7, symbol="triangle-up"),
                customdata=wor_prime[pos_mask],
                hovertemplate="t=%{x}<br>WOR'=%{customdata:.6f}<extra></extra>"
            ))
        if neg_mask.any():
            fig.add_trace(go.Scatter(
                x=t[neg_mask], y=abs_worp_plot[neg_mask], mode="markers",
                name="WOR' turun (−)", marker=dict(color=C_NEG, size=8, symbol="triangle-down"),
                customdata=wor_prime[neg_mask],
                hovertemplate="t=%{x}<br>WOR'=%{customdata:.6f}<extra></extra>"
            ))

        fig.update_xaxes(type="log", title="Waktu (hari sejak titik awal)", gridcolor=C_GRID, linecolor=C_BORDER)
        fig.update_yaxes(type="log", title="WOR atau |WOR'|", gridcolor=C_GRID, linecolor=C_BORDER)
        fig.update_layout(height=520, legend=dict(orientation="h", y=1.08),
                          plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color=C_TEXT),
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Posisi vertikal segitiga memakai nilai absolut karena skala log tidak bisa menampilkan angka negatif, "
                   "warna & arah segitiga mengikuti legenda di atas grafik. Titik WOR di atas mengikuti metode yang "
                   "aktif: data mentah untuk Finite Difference tanpa penghalusan, atau kurva yang sudah dihaluskan "
                   "(Smoothed/TVR) kalau penghalusan diaktifkan.")

with res:
    st.markdown('<div class="ptitle">Hasil klasifikasi</div>', unsafe_allow_html=True)
    if classification["slope_wor"] is not None:
        # Notasi ilmiah (bukan .6f) -- slope WOR' biasanya berorde 1e-6, jadi
        # format desimal biasa cuma nyisain 1 angka penting dan bikin nilai
        # yang BEDA kelihatan SAMA di layar (angkanya tetap beda, cuma kepotong
        # pembulatan tampilan). Lihat PENJELASAN_KONSEP_PARAMETER.md kalau ada
        # yang nanya kenapa ganti λ/α kelihatannya "gak ngaruh" di versi lama.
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
    fig2.update_xaxes(title="Tanggal", gridcolor=C_GRID, linecolor=C_BORDER)
    fig2.update_layout(height=450, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color=C_TEXT))
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Tabel Data Perhitungan")
    result_df = df_period.copy()
    result_df["WOR_dihitung"] = wor_calc
    result_df["WOR_prime"] = wor_prime
    display_df = result_df.drop(columns=["date_str"])

    # Conditional formatting: gradasi warna pada kolom WOR dan WOR_prime.
    try:
        styled = display_df.style.background_gradient(subset=["WOR"], cmap="Blues") \
                                  .background_gradient(subset=["WOR_prime"], cmap="RdYlGn_r")
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(display_df, use_container_width=True)

    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download hasil (CSV)", data=csv, file_name="hasil_wor_analysis.csv", mime="text/csv")

st.caption("Dikembangkan berdasarkan Chan (1995) SPE 30775, Khan (thesis), Hamdoon et al. (2024), "
           "Bin Marta et al. (2025), Chartrand (2011), dan Schmid et al. (2022).")
