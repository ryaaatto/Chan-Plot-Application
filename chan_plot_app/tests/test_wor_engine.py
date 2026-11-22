"""
Tes otomatis wor_engine.py (Tahap 4: validasi & pengujian).

Cara menjalankan (dari folder chan_plot_app):
    python -m pip install pytest
    python -m pytest tests -v

Setiap tes memeriksa satu hal yang jawabannya diketahui secara matematis,
jadi lulus/gagalnya tes bisa dipertanggungjawabkan tanpa membandingkan
dengan "hasil yang kebetulan mirip".
"""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wor_engine as e


def _frame(wc, ql=400.0, start="2025-01-01", step="7D"):
    n = len(wc)
    return pd.DataFrame({"Tanggal": pd.date_range(start, periods=n, freq=step),
                         "ql": [ql] * n, "wc": wc})


def _wor(d):
    return e.compute_qo_qw(d, "liquid_wc", "Tanggal", "ql", "wc", None, None)


# --- 1. Rumus WOR -----------------------------------------------------------
@pytest.mark.parametrize("wc", [10.0, 50.0, 63.5, 90.0])
def test_wor_sama_dengan_wc_per_100_minus_wc(wc):
    r = _wor(_frame([wc] * 5))
    assert r["WOR"].iloc[0] == pytest.approx(wc / (100 - wc), rel=1e-12)


def test_wor_tidak_bergantung_q_liquid():
    a = _wor(_frame([60.0] * 5, ql=100.0))["WOR"].iloc[0]
    b = _wor(_frame([60.0] * 5, ql=9999.0))["WOR"].iloc[0]
    assert a == pytest.approx(b, rel=1e-12)


def test_mode_qo_qw_langsung():
    d = pd.DataFrame({"Tanggal": pd.date_range("2025-01-01", periods=3, freq="7D"),
                      "qo": [200.0, 100.0, 50.0], "qw": [200.0, 300.0, 150.0]})
    r = e.compute_qo_qw(d, "qo_qw", "Tanggal", None, None, "qo", "qw")
    assert r["WOR"].tolist() == pytest.approx([1.0, 3.0, 3.0])


def test_mode_salah_ditolak():
    with pytest.raises(ValueError):
        e.compute_qo_qw(_frame([50.0] * 5), "xx")


def test_data_tak_terurut_diurutkan_tanggalnya():
    d = _frame(np.linspace(40, 70, 10)).sample(frac=1, random_state=3)
    r = _wor(d)
    assert r["date"].is_monotonic_increasing


def test_hari_sejak_awal():
    t = e.days_since_start(pd.Series(pd.to_datetime(["2025-01-05", "2025-01-06", "2025-01-12"])))
    assert t.tolist() == [0.0, 1.0, 7.0]


# --- 2. Finite difference (Chan 1995) ----------------------------------------
def test_fd_tepat_untuk_fungsi_linear_pada_waktu_tak_seragam():
    t = np.array([0, 1, 7, 8, 15, 30, 31, 60.0])
    w = 1 + 0.01 * t
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert p == pytest.approx(np.full_like(t, 0.01), abs=1e-12)


def test_fd_tengah_tepat_untuk_kuadratik_pada_grid_seragam():
    t = np.arange(0, 100, 5.0)
    w = 1 + 0.001 * t ** 2
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert p[1:-1] == pytest.approx(0.002 * t[1:-1], abs=1e-12)


# --- 3. Whittaker-Henderson (Schmid 2022) ------------------------------------
def test_wh_orde2_tidak_mengubah_garis_lurus():
    t = np.array([0, 1, 7, 8, 15, 30, 31, 60.0])
    w = 1 + 0.01 * t
    s = e._whittaker_henderson_smooth(t, w, lam=100.0, diff_order=2)
    assert s == pytest.approx(w, abs=1e-6)


def test_wh_lambda_besar_lebih_halus_daripada_lambda_kecil():
    rng = np.random.default_rng(0)
    t = np.arange(60.0)
    w = 2 + 0.01 * t + rng.normal(0, 0.1, 60)
    rough = lambda s: np.sum(np.diff(s, 2) ** 2)
    assert rough(e._whittaker_henderson_smooth(t, w, lam=1000.0)) < \
           rough(e._whittaker_henderson_smooth(t, w, lam=0.1))


# --- 4. TVR (Chartrand 2011) -------------------------------------------------
def test_tvr_memulihkan_turunan_konstan():
    t = np.array([0, 1, 7, 8, 15, 30, 31, 60.0, 61, 90])
    w = 1 + 0.01 * t
    _, p = e.differentiate_tvr(t, w, alpha=0.5, n_iter=30)
    assert p == pytest.approx(np.full_like(t, 0.01), abs=1e-6)


def test_tvr_hasil_integral_merekonstruksi_data():
    t = np.arange(0, 100, 5.0)
    w = 1 + 0.01 * t
    rec, _ = e.differentiate_tvr(t, w, alpha=0.01, n_iter=30)
    assert rec == pytest.approx(w, abs=1e-3)


def test_tvr_tahan_tanggal_duplikat():
    t = np.array([0, 1, 1, 8, 15, 30, 60.0])
    w = np.array([1.0, 1.1, 1.1, 1.2, 1.3, 1.5, 1.8])
    _, p = e.differentiate_tvr(t, w)
    assert np.all(np.isfinite(p))


# --- 5. Klasifikasi mekanisme -------------------------------------------------
def _t():
    return np.arange(0, 400, 4.0)


def test_klasifikasi_channeling():
    t = _t(); w = 1 + 2e-5 * t ** 2
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert e.classify_mechanism(t, w, p)["label"] == "Multilayer Channeling"


def test_klasifikasi_coning():
    t = _t(); w = 0.5 + 4 * (1 - np.exp(-t / 150))
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert e.classify_mechanism(t, w, p)["label"] == "Water Coning"


def test_klasifikasi_near_wellbore():
    t = _t(); w = 1 + 0.004 * t
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert e.classify_mechanism(t, w, p)["label"].startswith("Near-wellbore")


def test_data_terlalu_sedikit():
    t = np.array([0, 1, 2.0]); w = np.array([1, 1.1, 1.2])
    _, p = e.differentiate_simple(t, w, smoothing=False)
    assert e.classify_mechanism(t, w, p)["label"] == "Data tidak cukup"


# --- 6. Kasus tepi (temuan Tahap 4) -------------------------------------------
def test_qo_nol_menghasilkan_nan_pada_wor_bukan_error():
    d = _frame(np.linspace(50, 70, 10)); d.loc[4, "wc"] = 100.0
    r = _wor(d)
    assert np.isnan(r["WOR"].iloc[4])


def test_baris_wor_tak_terdefinisi_dibuang_dan_hasil_finit():
    d = _frame(np.linspace(50, 70, 20)); d.loc[10, "wc"] = 100.0
    r, n = e.drop_undefined_wor(_wor(d))
    assert n == 1 and len(r) == 19
    t = e.days_since_start(r["date"]); w = r["WOR"].to_numpy()
    for f in (lambda: e.differentiate_simple(t, w, smoothing=False),
              lambda: e.differentiate_simple(t, w),
              lambda: e.differentiate_tvr(t, w)):
        assert np.all(np.isfinite(f()[1]))


def test_tanpa_pembersihan_satu_nan_merusak_semua_titik_smoothed():
    """Dokumentasi MENGAPA drop_undefined_wor perlu: tanpa itu satu NaN
    membuat seluruh WOR' (Smoothed) NaN."""
    d = _frame(np.linspace(50, 70, 20)); d.loc[10, "wc"] = 100.0
    r = _wor(d); t = e.days_since_start(r["date"])
    _, p = e.differentiate_simple(t, r["WOR"].to_numpy())
    assert np.isnan(p).all()


def test_hitung_tanggal_ganda():
    d = _frame(np.linspace(50, 70, 10)); d.loc[5, "Tanggal"] = d.loc[4, "Tanggal"]
    assert e.count_duplicate_dates(_wor(d)) == 1


def test_tanggal_ganda_di_tengah_aman_untuk_fd():
    d = _frame(np.linspace(50, 70, 10)); d.loc[5, "Tanggal"] = d.loc[4, "Tanggal"]
    r = _wor(d); t = e.days_since_start(r["date"])
    _, p = e.differentiate_simple(t, r["WOR"].to_numpy(), smoothing=False)
    assert np.all(np.isfinite(p))


@pytest.mark.xfail(reason="Keterbatasan diketahui: tanggal ganda di titik AWAL/AKHIR membuat "
                          "selisih waktu nol pada rumus finite difference (hasil inf).", strict=True)
def test_tanggal_ganda_di_ujung_fd_finit():
    d = _frame(np.linspace(50, 70, 10)); d.loc[1, "Tanggal"] = d.loc[0, "Tanggal"]
    r = _wor(d); t = e.days_since_start(r["date"])
    _, p = e.differentiate_simple(t, r["WOR"].to_numpy(), smoothing=False)
    assert np.all(np.isfinite(p))


def test_wor_konstan_menghasilkan_near_wellbore():
    r = _wor(_frame([60.0] * 20)); t = e.days_since_start(r["date"]); w = r["WOR"].to_numpy()
    for f in (lambda: e.differentiate_simple(t, w, smoothing=False), lambda: e.differentiate_tvr(t, w)):
        assert e.classify_mechanism(t, w, f()[1])["label"].startswith("Near-wellbore")
