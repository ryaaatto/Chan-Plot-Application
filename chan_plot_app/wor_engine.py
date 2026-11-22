"""
wor_engine.py
Modul inti kalkulasi WOR (Water-Oil Ratio) dan WOR' (turunan WOR terhadap waktu)
untuk aplikasi diagnostic Chan's Plot.

Referensi primer (dibaca & diverifikasi langsung, bukan dikutip dari kutipan):
- Chan, K.S. (1995), SPE 30775 - Water Control Diagnostic Plots. CATATAN: paper
  ini mendeskripsikan WOR' secara KUALITATIF ("simple time derivative of WOR");
  TIDAK memuat rumus diskrit eksplisit atau tabel kriteria kuantitatif.
- Khan, Kamran (2021), tesis MSc Politecnico di Torino, "Identification of Water
  production causes in oil reservoir; A comparative analysis using Chan's
  Diagnostic Plot Technique" - memuat Eq. 3.1 (WOR=Qw/Qo, hlm. 29), Eq. 3.2
  (rumus diskrit WOR', hlm. 29), dan Tabel 4.1 (kriteria klasifikasi, dikutip
  dari Abdallah Abdelhafeez Abakor Mohamed et al., 2014).
- Bin Marta, E. et al. (2025), "Diagnosis and Control of Excessive Water
  Production in a Yemeni Oilfield", Improved Oil and Gas Recovery (peer-
  reviewed, Scopus/DOAJ-indexed) - memuat Eq. 1-2 (identik Khan 2021) dan
  Tabel 1 (kriteria klasifikasi, diadaptasi dari Changalvaie et al., 2012).
- Hamdoon, A. et al. (2024), "A Review of Chan Plot Application and Recent
  Advanced Models...", RGN Bulletin - review, dipakai utk konteks umum &
  pengakuan bahwa membedakan slope flat/horizontal itu sulit (mengutip
  Mukhanov et al., 2018).
- Chartrand, R. (2011) - Numerical Differentiation of Noisy, Nonsmooth Data (TVR)
- Schmid, M., Rath, D., Diebold, U. (2022), ACS Meas. Sci. Au - kritik & 
  perbaikan atas Savitzky-Golay filter, termasuk Whittaker-Henderson smoother.

Referensi sekunder (DISEBUT tapi TIDAK dibaca langsung -- hanya diketahui lewat
kutipan Khan 2021 / Bin Marta 2025 di atas; perlu ditelusuri terpisah jika mau
dijadikan sitasi utama di luar konteks tabel klasifikasi):
- Changalvaie, A.A., Lovimi, K., Khaksar, A. (2012) - sumber asli Tabel 1 Bin Marta.
- Abdallah Abdelhafeez Abakor Mohamed et al. (2014) - sumber asli Tabel 4.1 Khan.

PENTING -- inkonsistensi literatur yang BELUM terselesaikan (lihat docstring
classify_mechanism di bawah): Chan (1995) sendiri dan data lapangan Bin Marta
(2025) sendiri mendeskripsikan kejadian "near-wellbore" sebagai LONJAKAN TAJAM
(WOR' mendekati tak hingga), BUKAN garis datar. Tabel kuantitatif yang dipakai
di classify_mechanism() (flat -> near-wellbore) berasal dari sumber SEKUNDER
(Changalvaie 2012 / Abdallah 2014) yang mendefinisikan sub-kasus BERBEDA dari
near-wellbore ("shifting OWC", bukan kejadian mendadak). Modul ini HANYA
mengimplementasikan sub-kasus flat; sub-kasus lonjakan tidak terdeteksi.
"""

import numpy as np
import pandas as pd
from scipy.stats import theilslopes


# ---------------------------------------------------------------------------
# 1. KALKULASI DASAR: Qo, Qw, WOR
# ---------------------------------------------------------------------------

def compute_qo_qw(df: pd.DataFrame, mode: str,
                   date_col="Tanggal", ql_col="Q liquid (BPD)", wc_col="Water cut (%)",
                   qo_col="Qo (BPD)", qw_col="Qw (BPD)"):
    """
    Menghitung Qo dan Qw dari data mentah.
    mode:
      - "liquid_wc": input berupa Q liquid + Water Cut (%)
      - "qo_qw": input sudah berupa Qo dan Qw langsung
    Mengembalikan DataFrame terurut berdasarkan tanggal dengan kolom
    [date, Qo, Qw, WOR].
    """
    d = df.copy()

    if mode == "liquid_wc":
        d["Qo"] = d[ql_col] * (1 - d[wc_col] / 100.0)
        d["Qw"] = d[ql_col] * (d[wc_col] / 100.0)
    elif mode == "qo_qw":
        d["Qo"] = d[qo_col]
        d["Qw"] = d[qw_col]
    else:
        raise ValueError("mode harus 'liquid_wc' atau 'qo_qw'")

    d = d.rename(columns={date_col: "date"})
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)

    # Hindari pembagian oleh nol pada Qo
    d["WOR"] = np.where(d["Qo"] > 0, d["Qw"] / d["Qo"], np.nan)

    return d[["date", "Qo", "Qw", "WOR"]]


def days_since_start(dates: pd.Series) -> np.ndarray:
    """Konversi tanggal menjadi hari sejak titik pertama (basis waktu Chan's Plot)."""
    dates = pd.to_datetime(dates)
    t0 = dates.iloc[0]
    return (dates - t0).dt.days.to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# 2. METODE "SIMPLE": Finite difference (actual dt) + smoothing opsional
#    Whittaker-Henderson (Schmid et al. 2022, Eq. 9)
# ---------------------------------------------------------------------------

def _whittaker_henderson_smooth(t: np.ndarray, y: np.ndarray, lam: float = 10.0, diff_order: int = 2):
    """
    Whittaker-Henderson smoother, digeneralisasi untuk grid waktu TIDAK seragam.

    Ini adalah salah satu dari dua alternatif yang SECARA EKSPLISIT
    direkomendasikan Schmid et al. (2022) sebagai pengganti Savitzky-Golay
    filter (alternatif lainnya, modified sinc kernel, tidak diimplementasikan
    di sini karena didesain untuk domain frekuensi/grid seragam).

    Formulasi: cari s yang meminimalkan
        sum_i (y_i - s_i)^2  +  lambda * sum_i [ D^(diff_order) s ]_i^2
    dimana D^(diff_order) adalah operator beda hingga (finite-difference) orde
    ke-`diff_order` yang MEMPERHITUNGKAN actual dt antar titik (bukan operator
    beda-hingga standar yang mengasumsikan spacing seragam). CATATAN: perluasan ke
    grid tak seragam ini adalah ADAPTASI implementasi (rumus beda hingga tak-seragam
    standar); Schmid et al. (2022) tidak membahasnya (teksnya menyebut data equidistant).

    diff_order=1 -> menghukum kemiringan (turunan pertama) yang terlalu liar
    diff_order=2 -> menghukum kelengkungan (turunan kedua) -- default umum
                    untuk Whittaker-Henderson, menghasilkan kurva mulus.

    Diselesaikan sebagai sistem linear (least squares murni, TANPA reweighting
    non-linear apapun) -- solusi tertutup (closed-form), bukan pendekatan
    numerik lain di luar apa yang didefinisikan Whittaker-Henderson.

    Return: s (array hasil smoothing, panjang sama dengan y)
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    dt = np.diff(t)
    dt[dt <= 0] = 1e-6  # jaga-jaga bila ada tanggal duplikat/tidak terurut

    if diff_order == 1:
        # D1 s_i (pada segmen ke-i) ~ (s_{i+1}-s_i)/dt_i  -> aproksimasi turunan pertama
        D = np.zeros((n - 1, n))
        for i in range(n - 1):
            D[i, i] = -1.0 / dt[i]
            D[i, i + 1] = 1.0 / dt[i]
    else:
        # D2 s_i (pada titik interior i) -> aproksimasi turunan kedua non-uniform:
        # f''_i = 2*[h1*f_{i+1} - (h1+h2)*f_i + h2*f_{i-1}] / (h1*h2*(h1+h2))
        # dengan h1 = t_i - t_{i-1}, h2 = t_{i+1} - t_i
        D = np.zeros((n - 2, n))
        for j in range(n - 2):
            i = j + 1
            h1 = dt[i - 1]
            h2 = dt[i]
            denom = h1 * h2 * (h1 + h2)
            D[j, i - 1] = 2.0 * h2 / denom
            D[j, i] = -2.0 * (h1 + h2) / denom
            D[j, i + 1] = 2.0 * h1 / denom

    A = np.eye(n) + lam * (D.T @ D)
    s = np.linalg.solve(A, y)
    return s


def differentiate_simple(t: np.ndarray, wor: np.ndarray, lam: float = 10.0, diff_order: int = 2,
                          smoothing: bool = True):
    """
    Metode SIMPLE:
      - Jika smoothing=False: turunan dihitung via central finite difference
        dengan actual dt (titik i-1 dan i+1, lompat satu):
            WOR'_i = (WOR_{i+1} - WOR_{i-1}) / (t_{i+1} - t_{i-1})

        CATATAN SITASI (diperbaiki setelah verifikasi langsung ke paper):
        Chan (1995) HANYA mendeskripsikan WOR' secara kualitatif ("simple time
        derivative of WOR"), TANPA rumus diskrit eksplisit di papernya. Rumus
        diskrit eksplisit berasal dari Khan (tesis 2021, Eq. 3.2, hlm. 29) dan
        Bin Marta et al. (2025, Eq. 2) -- dan KEDUANYA menuliskannya sebagai
        selisih DUA TITIK BERURUTAN (WOR2-WOR1)/(t2-t1), BUKAN central
        difference lompat-satu seperti di atas. Central difference di sini
        adalah ADAPTASI implementasi (demi akurasi orde-2 pada grid waktu tak
        seragam, dibanding orde-1 pada rumus 2-titik aslinya) -- bukan kutipan
        literal dari jurnal manapun. Central difference adalah teknik numerik
        standar (bukan klaim orisinal modul ini), tapi sitasinya BUKAN ke
        paper-paper perminyakan di atas -- perlu dicek terpisah kalau mau
        dirujuk formal (belum diverifikasi di sini).

      - Jika smoothing=True: WOR dihaluskan dulu memakai Whittaker-Henderson
        smoother (salah satu alternatif yang direkomendasikan Schmid et al.
        2022 sebagai pengganti Savitzky-Golay), lalu diturunkan memakai RUMUS
        DIFERENSIASI YANG SAMA (central difference di atas) -- diterapkan ke
        data yang sudah dihaluskan, bukan data mentah.

    Return: (wor_smoothed, wor_prime)
    """
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    n = len(t)

    if smoothing:
        wor_smoothed = _whittaker_henderson_smooth(t, wor, lam=lam, diff_order=diff_order)
        source = wor_smoothed
    else:
        wor_smoothed = wor.copy()
        source = wor

    # --- central finite difference (lihat catatan sitasi di docstring atas:
    #     bentuk 2-titik dari Khan 2021/Bin Marta 2025, ADAPTASI jadi central
    #     di sini), diterapkan ke `source` (data mentah jika smoothing=False,
    #     atau data hasil Whittaker-Henderson jika smoothing=True) ---
    wor_prime = np.zeros(n)
    wor_prime[0] = (source[1] - source[0]) / (t[1] - t[0])
    wor_prime[-1] = (source[-1] - source[-2]) / (t[-1] - t[-2])
    for i in range(1, n - 1):
        wor_prime[i] = (source[i + 1] - source[i - 1]) / (t[i + 1] - t[i - 1])

    return wor_smoothed, wor_prime


# ---------------------------------------------------------------------------
# 3. METODE "ADVANCED": Total Variation Regularization (Chartrand, 2011)
# ---------------------------------------------------------------------------

def differentiate_tvr(t: np.ndarray, wor: np.ndarray, alpha: float = 0.5,
                       n_iter: int = 50, eps: float = 1e-6):
    """
    Diferensiasi numerik robust-terhadap-noise berbasis Total Variation
    Regularization, MENGIKUTI SKEMA ITERASI NUMERIK YANG DIPUBLIKASIKAN
    Chartrand (2011) -- bukan sekadar "terinspirasi" -- UNTUK BAGIAN ITERASI
    IRLS-nya. Lihat catatan ADAPTASI di bawah untuk bagian yang BUKAN kutipan
    literal (biar jujur & konsisten dengan catatan serupa di
    _whittaker_henderson_smooth di atas).

    Rumusan masalah (persis seperti Eq. 2.1 di paper):
        min_x  0.5||A x - b||^2 + alpha * TV(x),   TV(x) = sum|Dx|
    dimana A = operator integrasi kumulatif (aturan trapesium dengan actual dt,
    sehingga hasil integral dari x akan merekonstruksi kembali data WOR),
    D = operator beda hingga orde pertama, b = (wor - wor[0]).

    Karena suku TV(x) = sum|Dx| tidak dapat didiferensialkan di titik nol,
    Chartrand (2011) menyelesaikannya dengan pendekatan ITERATIVELY REWEIGHTED
    LEAST SQUARES / lagged-diffusivity (dikenal juga sebagai fixed-point
    iteration / majorize-minimize): pada tiap iterasi, |Dx| didekati dengan
    bobot berdasarkan solusi iterasi sebelumnya, sehingga masalah non-smooth
    berubah jadi rangkaian masalah least-squares berbobot yang diselesaikan
    berulang sampai konvergen:
        (A^T A + alpha * D^T W D) x = A^T b,   W = diag(1/sqrt((Dx)^2 + eps))
    Formula bobot W ini PERSIS sama dengan E_n di paper (hlm. 2-3). Update
    Newton eksplisit Chartrand per iterasi, H_n s_n = -g_n dengan
    H_n=A^TA+alpha*L_n dan g_n=H_n*u_n-A^Tb, bisa diturunkan secara aljabar
    menjadi u_{n+1}=u_n+s_n = H_n^{-1} A^T b -- PERSIS bentuk solve langsung
    (A^TA+alpha*L)x=A^Tb yang dipakai di bawah. Jadi "direct solve per
    iterasi" ini setara secara matematis dengan update Newton Chartrand,
    bukan penyederhanaan.

    CATATAN ADAPTASI (yang BUKAN "persis" dari paper): algoritma matriks-
    eksplisit Chartrand (2011, hlm. 2, utk problem berukuran kecil -- yang
    relevan di sini karena n~100an titik) secara eksplisit MENGASUMSIKAN GRID
    WAKTU SERAGAM ("we assume that u is defined on a uniform grid"), dan
    mendefinisikan turunan pada grid staggered (di tengah antar titik data).
    Implementasi di bawah men-generalisasi operator A dan D supaya pakai
    actual dt (grid tak seragam, karena data lapangan jarang berjarak sama),
    dan mendefinisikan turunan PADA titik data (bukan staggered). Generalisasi
    ini SEJENIS dengan yang sudah diungkap jujur di _whittaker_henderson_smooth
    di atas -- valid secara numerik, tapi bukan kutipan literal dari paper.

    Return: (wor_reconstructed, wor_prime)
    """
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    n = len(t)
    dt = np.diff(t)
    dt[dt <= 0] = 1e-6  # jaga-jaga tanggal duplikat

    b = wor - wor[0]

    # Operator integrasi kumulatif trapesium: A (n x n), x didefinisikan di
    # n titik, cumulative_integral_i(x) = sum trapesium dari titik 0..i
    A = np.zeros((n, n))
    for i in range(1, n):
        A[i, :i] += 0.0
        # trapesium antara titik j-1 dan j menambah 0.5*dt*(x_{j-1}+x_j)
        for j in range(1, i + 1):
            A[i, j - 1] += 0.5 * dt[j - 1]
            A[i, j] += 0.5 * dt[j - 1]

    # Operator first-difference D ((n-1) x n)
    D = np.zeros((n - 1, n))
    for i in range(n - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0

    # inisialisasi x dari central finite difference biasa. Pakai t_safe (bukan t
    # mentah) supaya aman kalau ada tanggal duplikat (dt=0) di data -- np.gradient
    # akan menghasilkan NaN kalau menerima titik waktu yang identik.
    t_safe = np.concatenate([[t[0]], t[0] + np.cumsum(dt)])
    x = np.gradient(wor, t_safe)

    AtA = A.T @ A
    Atb = A.T @ b

    for _ in range(n_iter):
        Dx = D @ x
        w = 1.0 / np.sqrt(Dx ** 2 + eps)  # bobot IRLS untuk pendekatan |.| via L2 berbobot
        W = np.diag(w)
        L = D.T @ W @ D
        try:
            x_new = np.linalg.solve(AtA + alpha * L, Atb)
        except np.linalg.LinAlgError:
            x_new = np.linalg.lstsq(AtA + alpha * L, Atb, rcond=None)[0]
        if np.linalg.norm(x_new - x) < 1e-8:
            x = x_new
            break
        x = x_new

    wor_reconstructed = wor[0] + A @ x
    return wor_reconstructed, x


# ---------------------------------------------------------------------------
# 4. KLASIFIKASI MEKANISME (berdasarkan slope WOR & WOR' di skala log-log)
# ---------------------------------------------------------------------------

def classify_mechanism(t: np.ndarray, wor: np.ndarray, wor_prime: np.ndarray,
                        min_points: int = 4, confidence: float = 0.95):
    """
    Klasifikasi kualitatif berdasarkan slope WOR & WOR':

        Slope WOR       Slope WOR'         Kemungkinan penyebab
        --------------  -----------------  ---------------------------
        Positif         Positif            Multilayer Channeling
        Positif         Negatif            Water Coning
        Positif linear  Mendatar (flat)    Near-wellbore (shifting OWC)

    SITASI TABEL (diperbaiki setelah verifikasi langsung ke tiap paper):
    Tabel di atas BUKAN tertulis langsung di Chan (1995) -- paper itu hanya
    membedakan Channeling (slope WOR' positif konstan) vs Coning (slope WOR'
    negatif berubah) secara kualitatif, tanpa baris "Near-wellbore/flat". Tabel
    3-baris di atas dikutip dari Bin Marta et al. (2025, Tabel 1), yang
    sendirinya mengadaptasi dari Changalvaie et al. (2012) -- sumber sekunder
    yang belum diverifikasi langsung di sini. Khan (tesis 2021, Tabel 4.1)
    memuat tabel yang identik, dikutip dari Abdallah Abdelhafeez Abakor
    Mohamed et al. (2014).

    PENJELASAN FISIK baris Near-wellbore (TIDAK ada di Bin Marta 2025, HANYA
    ada di Khan 2021 yang mengutip Abdallah et al. 2014, hlm. 7): OWC yang
    shifting/naik ke zona perforasi dideskripsikan sebagai SUBSET dari coning,
    terkait permeabilitas vertikal rendah dan laju alir DI BAWAH laju kritis
    -- berbeda dari coning "klasik" (laju di atas/dekat kritis) yang
    menghasilkan slope WOR' negatif berubah. Secara kualitatif, laju yang
    rendah & permeabilitas vertikal yang rendah membuat kenaikan air lebih
    gradual/hampir-seragam dibanding coning klasik, sehingga WOR' cenderung
    tidak berubah banyak (mendatar) dibanding melengkung turun.

    *** KETERBATASAN/INKONSISTENSI LITERATUR YANG BELUM TERSELESAIKAN ***
    Chan (1995) sendiri (hlm. 4, teks, bukan tabel) dan data lapangan Bin
    Marta et al. (2025) SENDIRI (Gambar 12, sumur W-10/W-15, "the slope has
    nearly reached infinity", puncak WOR' ~500) mendeskripsikan kejadian
    "near-wellbore" sebagai LONJAKAN TAJAM/mendekati tak hingga -- BUKAN garis
    datar. Jadi istilah "near-wellbore" dipakai utk DUA pola yang berbeda/
    kontradiktif di literatur yang sama: (a) lonjakan tajam (Chan 1995; studi
    kasus riil Bin Marta 2025 sendiri), dan (b) flat/mendatar (Tabel 1 Bin
    Marta 2025, yg bersumber dari Changalvaie 2012 -- bukan divalidasi dg
    data riil di paper manapun yang dibaca di sini). Fungsi ini HANYA
    mengimplementasikan pola (b); pola (a) -- lonjakan WOR' tajam -- TIDAK
    terdeteksi oleh kriteria CI di bawah. Ini bukan bug, tapi keterbatasan
    cakupan yang perlu didiskusikan dengan dosen pembimbing & ditulis sebagai
    batasan penelitian, bukan disembunyikan.

    Slope dihitung dengan Theil-Sen estimator (median dari seluruh slope antar
    pasangan titik) -- estimator regresi robust yang jauh lebih tahan terhadap
    noise/outlier dibanding regresi least-squares biasa, sehingga cocok untuk
    data lapangan yang tidak bersih.

    PENENTUAN "MENDATAR" (flat): bukan berdasarkan ambang batas magnitude yang
    dipilih sembarangan (rawan berubah-ubah antar metode diferensiasi yang
    skalanya berbeda), melainkan lewat SELANG KEPERCAYAAN (confidence interval)
    dari estimasi slope WOR' itu sendiri (bawaan dari Theil-Sen). Jika selang
    kepercayaan slope tersebut MENCAKUP NOL, maka secara statistik slope
    tersebut tidak dapat dibedakan dari nol (mendatar) pada tingkat kepercayaan
    yang dipakai -- ini adalah uji signifikansi statistik standar, bukan angka
    ambang batas buatan, sehingga hasilnya konsisten dipakai untuk metode
    diferensiasi apa pun tanpa perlu kalibrasi ulang per metode. CATATAN: uji
    statistik ini tidak serta-merta berlaku utk pola lonjakan (a) di atas --
    lihat keterbatasan di atas.

    Return dict berisi slope_wor, slope_worp, confidence interval slope WOR',
    dan label klasifikasi.
    """
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    wor_prime = np.asarray(wor_prime, dtype=float)

    mask_wor = wor > 0

    result = {"slope_wor": None, "slope_worp": None,
              "worp_ci_low": None, "worp_ci_high": None, "label": "Data tidak cukup"}

    if mask_wor.sum() < min_points or len(t) < min_points:
        return result

    slope_wor, _, _, _ = theilslopes(np.log10(wor[mask_wor]), t[mask_wor], alpha=confidence)
    slope_worp, _, lo_worp, hi_worp = theilslopes(wor_prime, t, alpha=confidence)

    result["slope_wor"] = slope_wor
    result["slope_worp"] = slope_worp
    result["worp_ci_low"] = lo_worp
    result["worp_ci_high"] = hi_worp

    is_flat = lo_worp <= 0 <= hi_worp  # selang kepercayaan mencakup nol -> tidak signifikan beda dari nol

    if is_flat:
        label = "Near-wellbore (indikasi shifting OWC / mekanisme dekat lubang sumur)"
    elif slope_wor > 0 and slope_worp > 0:
        label = "Multilayer Channeling"
    elif slope_wor > 0 and slope_worp < 0:
        label = "Water Coning"
    else:
        label = "Pola tidak khas / perlu data lebih panjang"

    result["label"] = label
    return result


# ---------------------------------------------------------------------------
# 5. PEMBERSIH DATA (pra-pemrosesan) -- ditambahkan setelah pengujian Tahap 4
# ---------------------------------------------------------------------------

def drop_undefined_wor(d: pd.DataFrame):
    """
    Membuang baris yang WOR-nya tidak terdefinisi (NaN/inf), terutama baris
    dengan Qo = 0 (mis. water cut 100%) atau data kosong.

    Dasar: WOR = Qw/Qo (Khan thesis hlm. 29, Eq. 3.1) memang tidak terdefinisi
    saat Qo = 0. Ini BUKAN metode kalkulasi baru, melainkan konsekuensi dari
    definisi WOR itu sendiri. Hasil pengujian Tahap 4 menunjukkan satu nilai
    NaN saja membuat seluruh hasil WOR' (metode Smoothed dan TVR, karena
    keduanya menyelesaikan sistem persamaan yang melibatkan semua titik)
    menjadi NaN -- sehingga baris tak-terdefinisi harus dikeluarkan sebelum
    diferensiasi.

    Return: (dataframe_bersih, jumlah_baris_dibuang)
    """
    ok = np.isfinite(d["WOR"].to_numpy(dtype=float))
    return d[ok].reset_index(drop=True), int((~ok).sum())


def count_duplicate_dates(d: pd.DataFrame) -> int:
    """Jumlah baris dengan tanggal yang sama dengan baris lain (dt = 0).
    Rumus finite difference Chan (1995) membagi dengan selisih waktu, jadi
    selisih nol tidak terdefinisi bila terjadi di titik ujung data."""
    return int(d["date"].duplicated().sum())
