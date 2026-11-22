# Peta Kode — Aplikasi Diagnostic Chan's Plot

Dokumen ini isinya penjelasan **setiap bagian kode** pakai bahasa awam, biar lu paham logikanya tanpa harus jadi expert Python. Tujuannya bukan buat dihafal kata-katanya, tapi buat dipahami konsepnya sampai lu bisa jelasin ulang pakai kata-kata sendiri.

**Pelengkap:** untuk penjelasan konsep di balik parameter Smoothed dan TVR (kenapa, apa, bagaimana), baca `PENJELASAN_KONSEP_PARAMETER.md`.

**Cara pakai dokumen ini:** baca satu bagian, tutup, coba jelasin ke diri sendiri (atau ke orang lain) tanpa lihat. Kalau nge-blank, itu tandanya perlu diulang bagian itu.

---

## 0. Kamus Istilah Python Dasar (yang dipakai di kode ini)

Sebelum masuk ke fungsi-fungsi, ini istilah Python yang bakal sering muncul:

| Istilah | Artinya |
|---|---|
| `def nama_fungsi(...):` | Mendefinisikan sebuah "fungsi" — blok kode yang bisa dipanggil berulang kali dengan input berbeda-beda |
| `import` | Memuat library luar (kayak numpy, pandas) supaya fungsi-fungsinya bisa dipakai |
| `for i in range(n):` | Perulangan — jalankan blok kode ini sebanyak `n` kali |
| `if ... elif ... else:` | Percabangan — "kalau kondisi A, lakukan ini; kalau kondisi B, lakukan itu; kalau tidak keduanya, lakukan yang lain" |
| `return` | Mengirim balik hasil dari sebuah fungsi ke pemanggilnya |
| `array` (dari numpy) | Semacam daftar angka yang bisa dioperasikan sekaligus (misal `array1 + array2` menjumlahkan elemen per elemen) |
| `DataFrame` (dari pandas) | Tabel data (seperti Excel) yang bisa diolah lewat kode — punya baris dan kolom |
| `dict` (dictionary) | Struktur data "kunci → nilai", contoh: `{"nama": "Riyad", "umur": 21}` |
| `try: ... except:` | "Coba jalankan ini; kalau ada error, tangani errornya di sini" — dipakai biar aplikasi tidak crash total kalau ada input salah |
| `f"...{variabel}..."` | Cara menyisipkan nilai variabel ke dalam teks (f-string) |
| `self`, `class` | Tidak dipakai di kode ini — kita tidak pakai pemrograman berorientasi objek, jadi aman diabaikan |

---

## 1. Struktur Besar Aplikasi

Ada 2 file utama (plus `.streamlit/config.toml` untuk tema warna), dan pembagian tugasnya **sengaja dipisah**:

- **`wor_engine.py`** = "otak" aplikasi. Isinya murni fungsi-fungsi matematika/kalkulasi. File ini **tidak tahu apa-apa** soal tampilan, tombol, atau grafik. Kalau nanti mau ganti wor_engine.py dari Streamlit ke platform lain (misal jadi aplikasi desktop), file ini tetap bisa dipakai tanpa ubah apa-apa.

- **`app.py`** = "wajah" aplikasi. Isinya kode yang bikin tombol, popover, grafik muncul di browser (pakai Streamlit). File ini **memanggil** fungsi-fungsi dari `wor_engine.py`, tapi tidak melakukan kalkulasi sendiri.

Prinsip ini disebut *separation of concerns* — pisahkan logika (kalkulasi) dari tampilan (UI). Kalau penguji nanya "kenapa dipisah jadi 2 file?", ini jawabannya: supaya kode lebih rapi, gampang ditest, dan logikanya tidak "ketutup" sama kode tampilan.

---

## 2. `wor_engine.py` — Bagian per Bagian

### 2.1 Bagian Import (baris 13-15)

```python
import numpy as np
import pandas as pd
from scipy.stats import theilslopes
```

**Artinya:** kita minjem 3 "kotak perkakas":
- `numpy` (disingkat `np`) → buat operasi matematika/array angka
- `pandas` (disingkat `pd`) → buat mengolah tabel data (DataFrame)
- `theilslopes` dari `scipy` → satu fungsi siap-pakai untuk menghitung slope secara robust (dijelaskan di bagian klasifikasi nanti)

---

### 2.2 Fungsi `compute_qo_qw` (baris 22-51)

**Tugasnya:** mengubah data mentah (yang lu upload) jadi kolom Qo, Qw, dan WOR yang siap dianalisis.

**Logikanya, langkah demi langkah:**

1. `d = df.copy()` → bikin salinan data, biar data asli tidak ke-utak-atik
2. Cek `mode`:
   - Kalau `"liquid_wc"` → hitung `Qo = Q_liquid × (1 - WC/100)` dan `Qw = Q_liquid × (WC/100)`
   - Kalau `"qo_qw"` → Qo dan Qw diambil langsung dari kolom yang dipilih user, tanpa dihitung ulang
3. Ganti nama kolom tanggal jadi `"date"` yang seragam (biar bagian kode lain tidak bingung nama kolomnya apa)
4. `pd.to_datetime(...)` → pastikan kolom tanggal beneran dianggap tanggal oleh Python, bukan teks biasa
5. `.sort_values("date")` → urutkan data berdasarkan tanggal — **ini penting** karena semua kalkulasi WOR' butuh data yang urut waktu
6. Hitung `WOR = Qw / Qo`, tapi pakai `np.where(...)` supaya kalau ada Qo = 0, hasilnya `NaN` (bukan error "dibagi nol")

**Kaitan ke jurnal:** rumus Qo/Qw ini dari **Thesis Kamran Khan, halaman 29** (Eq. 3.1: WOR = Qw/Qo).

**Pertanyaan latihan:** Kalau data lu belum diurutkan tanggalnya, apa yang bakal salah kalau baris `sort_values` ini dihapus?
*(Jawaban: perhitungan WOR' bisa kacau, karena rumus turunan butuh urutan waktu yang benar — titik "sebelum" dan "sesudah" jadi salah.)*

---

### 2.3 Fungsi `days_since_start` (baris 54-58)

**Tugasnya:** mengubah tanggal (misal `2025-01-05`) jadi angka "hari ke berapa sejak data pertama" (misal `0, 1, 7, 8, ...`).

**Kenapa perlu?** Karena semua rumus matematika (turunan, regresi) butuh angka, bukan format tanggal. Titik pertama jadi hari ke-0, titik berikutnya dihitung selisih harinya dari situ.

```python
t0 = dates.iloc[0]              # ambil tanggal pertama
return (dates - t0).dt.days...  # hitung selisih hari dari tanggal pertama
```

---

### 2.4 Fungsi `_whittaker_henderson_smooth` (baris 66-121)

**Tugasnya:** menghaluskan data WOR yang berisik, sebelum diturunkan jadi WOR'.

**Konsep intinya** (tanpa perlu paham detail matematikanya): kita cari kurva baru `s` yang:
- Mirip dengan data asli `y` (tidak boleh beda jauh)
- **DAN** tidak terlalu "bergelombang liar" (dihukum kalau terlalu kasar/berisik)

Dua tuntutan ini digabung jadi satu angka yang mau diminimalkan (`lambda` mengatur seberapa berat hukuman buat kurva yang bergelombang).

**Baris kunci:**
```python
A = np.eye(n) + lam * (D.T @ D)
s = np.linalg.solve(A, y)
```
Ini menyelesaikan "persamaan linear" — semacam sistem persamaan matematika dengan banyak variabel sekaligus, diselesaikan pakai fungsi bawaan numpy (`np.linalg.solve`). Lu tidak perlu paham cara `solve` bekerja di dalamnya (itu sudah jadi tanggung jawab numpy) — yang penting paham **apa yang dicari** (`s`, kurva halus) dan **dari persamaan apa** (`A` dan `y`).

**Kenapa ada 2 pilihan `diff_order` (1 atau 2)?**
- `diff_order=1` → menghukum kurva yang *kemiringannya* berubah-ubah liar
- `diff_order=2` → menghukum kurva yang *kelengkungannya* berubah-ubah liar (defaultnya, lebih umum dipakai)

**Kaitan ke jurnal:** ini rumus Eq. 9 dari **Schmid et al. (2022), halaman 188** — salah satu dari dua metode yang mereka rekomendasikan sebagai pengganti Savitzky-Golay filter.

**Pertanyaan latihan:** Kalau `lam` (lambda) dinaikkan jadi sangat besar, kira-kira kurva hasilnya bakal makin halus atau makin mirip data mentah?
*(Jawaban: makin halus/mulus — karena "hukuman" untuk kurva bergelombang jadi makin berat, jadi solusi optimalnya condong ke kurva yang sangat rata.)*

---

### 2.5 Fungsi `differentiate_simple` (baris 154-209)

**Tugasnya:** menghitung WOR' (turunan WOR terhadap waktu), dengan 2 mode:

**Mode `smoothing=False` (Finite Difference murni):**
```python
wor_prime[i] = (source[i+1] - source[i-1]) / (t[i+1] - t[i-1])
```
Ini rumus paling sederhana: "seberapa besar perubahan WOR dibagi seberapa lama waktu berlalu", dihitung pakai titik tetangga kiri-kanan (bukan cuma satu sisi) — ini yang disebut *central difference*.

**Mode `smoothing=True`:** panggil dulu `_whittaker_henderson_smooth` (bagian 2.4), baru rumus finite difference yang sama diterapkan ke hasil yang sudah dihaluskan, bukan data mentah.

**Kenapa rumus finite difference-nya dipakai dua kali (smoothing dan tidak)?** Supaya kita bisa bandingkan: apakah bedanya cuma dari data yang lebih halus, bukan dari rumus turunannya sendiri yang beda. Ini bikin perbandingan antar metode lebih adil.

**Kaitan ke jurnal (DIPERBAIKI setelah verifikasi langsung ke paper):** Chan (1995), halaman 757, HANYA mendeskripsikan WOR' secara kualitatif ("simple time derivative of WOR") — TIDAK ada rumus diskrit tertulis di sana. Rumus diskrit eksplisit (versi 2-titik berurutan, `(WOR2-WOR1)/(t2-t1)`) ada di **Khan (tesis 2021), halaman 29, Eq. 3.2** dan **Bin Marta et al. (2025), halaman 8, Eq. 2**. Yang dipakai di kode ini adalah versi *central difference* (lompat satu titik, `i-1` ke `i+1`) — ADAPTASI numerik dari rumus 2-titik tsb demi akurasi orde-2 pada grid tak seragam, bukan kutipan literal.

**Catatan (keputusan 17 Nov 2026, atas arahan dospem):** sempat dicoba revisi ke rumus 2-titik asli (orde-1, tanpa adaptasi) demi traceability sitasi yang lebih ketat, tapi diputuskan untuk **kembali memakai central difference** seperti semula. Pertimbangannya: akurasi orde-2 central difference (error ~1.8x lebih kecil dari rumus 2-titik di grid tak seragam, terbukti lewat simulasi) dan robustness-nya terhadap tanggal duplikat DI TENGAH data (central difference melompat satu titik, jadi otomatis "menghindar" dari 1 duplikat di tengah — beda dengan rumus 2-titik yang selalu kena tetangga langsung) dinilai lebih penting daripada status "sumber langsung". Status sitasinya tetap ADAPTASI (bukan kutipan literal) — itu sudah didisclosure secara eksplisit di atas, konsisten dengan prinsip kejujuran sitasi dospem.

---

### 2.6 Fungsi `differentiate_tvr` (baris 212-305)

Ini yang paling rumit secara matematika, tapi konsepnya bisa disederhanakan:

**Yang dicari:** turunan `x` (yaitu WOR') sedemikian rupa sehingga:
1. Kalau `x` "diintegralkan balik" (dijumlahkan secara kumulatif), hasilnya mendekati data WOR asli
2. `x` itu sendiri tidak berubah-ubah secara liar (tapi BOLEH ada perubahan tajam sesekali — beda dengan smoothing biasa yang selalu meratakan semuanya)

**Kenapa perlu proses berulang (loop `for _ in range(n_iter):`)?**
Karena syarat "tidak liar" itu (disebut *Total Variation*) susah dihitung langsung dalam satu langkah — matematikanya tidak mulus di titik nol. Solusinya: tebak dulu jawabannya secara kasar, lalu perbaiki berulang kali (`n_iter` kali) sampai jawabannya stabil (tidak berubah banyak lagi antar iterasi):

```python
for _ in range(n_iter):
    Dx = D @ x                          # hitung "kekasaran" tebakan saat ini
    w = 1.0 / np.sqrt(Dx**2 + eps)      # kasih bobot: titik yang kasar dapat bobot kecil
    ...
    x_new = np.linalg.solve(...)        # cari tebakan baru yang lebih baik
    if norm kecil: break                # kalau sudah stabil, berhenti lebih awal
    x = x_new
```

Ini disebut **Iteratively Reweighted Least Squares (IRLS)** — "cari solusi berulang kali, sambil menyesuaikan bobot tiap titik berdasarkan hasil sebelumnya".

**Kaitan ke jurnal:** seluruh skema iteratif ini (bukan cuma konsepnya) persis dari **Chartrand (2011)**:
- Rumusan masalah: **halaman 2** (Eq. 2.1)
- Algoritma iteratif (matriks `E`, `L`, penyelesaian `H·s = -g`): **halaman 3**

**Pertanyaan latihan:** Kenapa ada `break` di tengah loop (`if np.linalg.norm(x_new - x) < 1e-8: break`)?
*(Jawaban: supaya proses berhenti lebih cepat kalau jawabannya sudah tidak berubah signifikan lagi antar iterasi — buat apa lanjut iterasi kalau hasilnya sudah stabil, itu cuma buang waktu komputasi.)*

---

### 2.7 Fungsi `classify_mechanism` (baris 312-410)

**Tugasnya:** menentukan label mekanisme (Channeling / Coning / Near-wellbore) berdasarkan slope WOR dan WOR'.

**Langkah-langkahnya:**

1. **Hitung slope WOR** (tren naik-turunnya WOR terhadap waktu, dalam skala logaritma):
   ```python
   slope_wor, _, _, _ = theilslopes(np.log10(wor[mask_wor]), t[mask_wor], alpha=confidence)
   ```
   `theilslopes` itu cara menghitung slope yang **robust** — bukan cuma "tarik garis lurus terbaik" (itu cara biasa/OLS), tapi "ambil slope dari SEMUA pasangan titik yang mungkin, lalu ambil nilai tengahnya (median)". Ini bikin hasilnya tidak gampang terpengaruh satu-dua titik data yang aneh/outlier.

2. **Hitung slope WOR' dengan cara sama**, tapi fungsi `theilslopes` juga mengembalikan **selang kepercayaan** (`lo_worp`, `hi_worp`) — rentang nilai yang "masuk akal" untuk slope sebenarnya, dengan tingkat keyakinan 95% (`confidence=0.95`).

3. **Tentukan apakah "flat" (mendatar):**
   ```python
   is_flat = lo_worp <= 0 <= hi_worp
   ```
   Kalau angka nol berada **di dalam** rentang selang kepercayaan itu, artinya secara statistik kita **tidak bisa yakin** slope-nya benar-benar positif atau negatif — jadi dianggap "mendatar/flat". Ini pengujian statistik standar, bukan angka ambang batas yang dipilih sembarangan.

4. **Terapkan tabel keputusan:**
   ```python
   if is_flat: → Near-wellbore
   elif slope_wor > 0 and slope_worp > 0: → Channeling
   elif slope_wor > 0 and slope_worp < 0: → Coning
   else: → Pola tidak khas
   ```

**Kaitan ke jurnal (DIPERBAIKI):**
- Baris Channeling & Coning (deskripsi kualitatif, bukan tabel) — **Chan (1995), halaman 757**.
- Baris Near-wellbore/flat: **BUKAN** dari Chan (1995). Tabel 3-baris lengkap (yang kita pakai) ada di **Bin Marta et al. (2025), halaman 9, Table 1**, yang mereka sendiri adaptasi dari **Changalvaie et al. (2012)** — sumber sekunder yang belum kita baca langsung. **Thesis Kamran Khan, halaman 38, Table 4.1** memuat tabel yang SAMA PERSIS, tapi Khan mengutipnya dari **Abdallah Abdelhafeez Abakor Mohamed et al. (2014)** — bukan sumber independen, melainkan rantai sitasi yang beda dari Bin Marta.
- **Penting buat sidang:** Chan (1995) sendiri (hlm. 4 teksnya) dan studi kasus Bin Marta et al. (2025) SENDIRI (Gambar 12, sumur W-10/W-15) mendeskripsikan kejadian "near-wellbore" sebagai **lonjakan tajam WOR'** (mendekati tak hingga), BUKAN garis datar. Jadi ada dua definisi "near-wellbore" yang beda beredar di literatur ini — kode kita cuma mengimplementasikan versi flat-nya. Ini sudah ditulis lengkap di docstring `classify_mechanism()` sebagai keterbatasan, bukan ditutupi.

**Pertanyaan latihan:** Kenapa kita pakai selang kepercayaan (bukan cuma lihat tanda plus/minus dari `slope_worp` biasa)?
*(Jawaban: karena kalau datanya noisy, slope yang dihitung bisa kebetulan sedikit positif atau sedikit negatif padahal sebenarnya "flat" — selang kepercayaan membantu membedakan "beneran ada tren" vs "cuma kebetulan angkanya sedikit di atas/bawah nol karena noise".)*

---

### 2.8 Fungsi `drop_undefined_wor` dan `count_duplicate_dates` (ditambah setelah pengujian Tahap 4)

**Latar belakang:** pengujian kasus tepi menemukan bahwa kalau satu baris punya Qo = 0 (mis. water cut 100%) atau data kosong, nilai WOR baris itu `NaN`. Metode Finite Difference hanya rusak di 2 titik tetangganya, tapi metode **Smoothed dan TVR rusak di SEMUA titik**, karena keduanya menyelesaikan satu sistem persamaan yang melibatkan seluruh data. Akibatnya klasifikasi jadi "Pola tidak khas", padahal datanya hampir semuanya bagus.

**`drop_undefined_wor(d)`:** membuang baris yang WOR-nya bukan angka valid, lalu mengembalikan tabel bersih dan jumlah baris yang dibuang.
```python
ok = np.isfinite(d["WOR"].to_numpy(dtype=float))
return d[ok].reset_index(drop=True), int((~ok).sum())
```
`np.isfinite` bernilai True untuk angka biasa, False untuk `NaN` dan tak hingga. `~ok` membaliknya, jadi `(~ok).sum()` = jumlah baris yang dibuang.

**Dasar:** WOR = Qw/Qo (Khan hlm. 29, Eq. 3.1) memang tidak terdefinisi saat Qo = 0. Ini konsekuensi definisi WOR, **bukan metode perhitungan baru**, jadi tidak perlu rujukan jurnal tambahan.

**`count_duplicate_dates(d)`:** menghitung baris yang tanggalnya sama dengan baris lain. Rumus finite difference Chan (1995) membagi dengan selisih waktu, dan selisih nol di titik **awal atau akhir** data menghasilkan nilai tak hingga. Fungsi ini hanya menghitung, supaya app bisa memberi peringatan. Tanggal ganda di tengah data aman.

**Pertanyaan latihan:** Kenapa satu nilai NaN merusak semua titik di metode Smoothed, tapi di Finite Difference cuma merusak titik tetangganya?
*(Jawaban: Finite Difference menghitung tiap titik dari tetangga kiri-kanannya saja, jadi NaN hanya menyebar ke titik yang memakainya. Smoothed dan TVR menyelesaikan satu sistem persamaan besar yang mengaitkan semua titik, jadi satu NaN mencemari seluruh solusi.)*

---

## 3. `app.py` — Bagian per Bagian

File ini isinya kode Streamlit, yaitu library yang mengubah kode Python biasa jadi halaman web interaktif. Prinsip dasarnya: **setiap kali user mengubah sesuatu di layar (upload file, geser slider, dll), SELURUH file app.py dijalankan ulang dari atas ke bawah.**

**Penting buat sidang:** revisi UI terakhir (layout tanpa sidebar) HANYA mengubah tampilan. Pemanggilan fungsi kalkulasi dan urutannya tidak berubah; angka hasilnya identik dengan versi sebelumnya (26 tes lulus, 1 batasan yang sengaja ditandai).

Aplikasi tidak punya sidebar. Ada dua keadaan layar: **halaman awal** (belum ada data) dan **halaman analisis** (data sudah ada).

### 3.1 Baris 1-127 — Docstring, Import, Palet Warna, CSS
- Baris 36-45: konstanta warna `C_...` dan `HINTS = True` (baris 48; False = sembunyikan keterangan di bawah parameter).
- Baris 52-55: `FORMAT_OPTIONS`, kamus dari label tampilan ("Format A · Q liquid + Water cut", "Format B · Qo + Qw") ke kode `"liquid_wc"` / `"qo_qw"` yang dipakai `wor_engine.py`.
- Baris 57-125: blok `<style>` (CSS), murni tampilan.

### 3.2 Baris 134-149 — Header
`PENULIS`, `NIM`, `UNIVERSITAS` (baris 134-136): sudah diisi — Muhammad Riyad Litiloly, NIM 202398013. Tampil sebagai chip di kanan header.

### 3.3 Baris 151-221 — Sumber Data & Halaman Awal
- `ss = st.session_state` (baris 151) = "papan catatan" yang bertahan antar rerun. Isi file disimpan di `ss["data_bytes"]` dan namanya di `ss["data_name"]`, supaya tidak hilang ketika halaman awal diganti halaman analisis.
- `_reset_data()` mengosongkan data; `_take_upload()` menyimpan file baru dari uploader.
- `if ss.get("data_bytes") is None:` (baris 188): tampilkan halaman awal (area unggah, dua kartu Format A / Format B) lalu `st.stop()`.
- `_read_table` (baris 211): membaca CSV/Excel, di-cache supaya tidak dibaca ulang tiap rerun.

### 3.4 Baris 228-301 — Strip Ringkasan, Popover "Ubah data & kolom", Pemetaan Kolom
- `row_l, row_r = st.columns(...)` (baris 228): kiri = chip ringkasan (`strip_slot`, diisi belakangan), kanan = tombol popover `pop`.
- Isi popover diisi bertahap lewat `with pop:` (baris 232, 258, 306): upload ganti file + pilih Format A/B, lalu pemetaan kolom, lalu filter & periode.
- `_guess_col` (baris 242): menebak kolom dari kata kunci nama kolom. Radio Format A/B menghasilkan `mode`.

### 3.5 Baris 281-304 — Hitung Qo, Qw, WOR dan Pembersihan Data
Memanggil `compute_qo_qw`, `drop_undefined_wor`, `count_duplicate_dates` (peringatan kuning bila ada tanggal ganda). Logika tidak berubah.

### 3.6 Baris 306-351 — Filter, Periode, Chip Ringkasan
Exclude titik outlier (`multiselect`), rentang tanggal (`date_input`) menghasilkan `df_period`, minimal 5 titik. Lalu `strip_slot.markdown(...)` mengisi chip File / Titik / Format / Periode.

### 3.7 Baris 356-424 — Kerangka Layout dan Panel Metode
- `cards_slot = st.container()` (baris 356) dan `st.tabs(...)` (baris 357) dibuat dulu sebagai kerangka. Tab 1 dibagi dua kolom: grafik (kiri) dan panel kanan berisi kartu `ctrl` (parameter) dan `res` (hasil).
- Alasan kerangka dibuat dulu: nilai `method`, `lam`, dst. harus ada SEBELUM kalkulasi, tetapi kartu ringkasan yang tampil di atas butuh hasil kalkulasi. Container bisa diisi tidak berurutan.
- `with ctrl:` (baris 396-424) berisi pemilihan metode (segmented control) dan slider. **Nilai `method` tetap string yang sama** ("Simple (Finite Difference)", "Simple (Smoothed)", "Advanced (TVR)"). Default: λ=10, orde 2, α=0.5, 30 iterasi.

### 3.8 Baris 429-442 — Kalkulasi (Bagian Terpenting di app.py)
`days_since_start`, lalu cabang `if/elif/else` memanggil `differentiate_simple` (Finite Difference atau Smoothed) atau `differentiate_tvr`, lalu `classify_mechanism`. **Tidak berubah** sejak versi sebelum revisi UI.

### 3.9 Baris 447-465 — Empat Kartu Ringkasan (di `cards_slot`)
Metode aktif, Mekanisme terdeteksi (kartu HTML agar label panjang tidak terpotong), Jumlah titik, Rentang analisis.

### 3.10 Baris 470-526 — Tab 1: Chan's Plot
Grafik Plotly log-log. WOR' positif = segitiga teal, negatif = segitiga oranye-merah; posisi vertikal memakai nilai absolut karena skala log tidak bisa menampilkan angka negatif; nilai nyaris nol diberi batas bawah (`floor`) supaya tidak hilang.

**Overlay `wor_calc` (baris 476-488):** selain titik WOR mentah, grafik sekarang juga menggambar garis teal **putus-putus** dari `wor_calc` — TAPI hanya kalau metode bukan Finite Difference (karena di situ `wor_calc` sama persis dengan `wor`, jadi akan menumpuk percuma). Putus-putus (bukan solid) dipilih supaya tetap kebaca bentuknya (termasuk pola "tangga" khas TVR) tanpa terlalu dominan dibanding titik WOR mentah, dan secara konvensi visualisasi data menandakan "hasil turunan/model", bukan data mentah. Label garis beda tergantung metode: "WOR — Smoothed" (Whittaker-Henderson) atau "WOR — Rekonstruksi TVR" (integral balik dari WOR' yang ditemukan — ini sebabnya untuk TVR bukan disebut "hasil smoothing", karena memang bukan itu; lihat PENJELASAN_KONSEP_PARAMETER.md bag. 3 soal urutan kebalik TVR). Keputusan desain ini sudah difinalkan setelah didiskusikan & dimockup — bukan lagi catatan terbuka.

**Bug fix (17 Nov 2026) -- 1 titik WOR' yang `inf` dulu bikin SEMUA segitiga WOR' hilang, bukan cuma titik itu sendiri (baris 496-507):** `floor` dihitung dari `np.nanmax(abs_worp)` -- tapi `np.nanmax` cuma mengabaikan `NaN`, BUKAN `inf`. Begitu `wor_engine.py` menghasilkan 1 titik `inf` (misal karena tanggal duplikat PERSIS di titik paling awal/akhir data -- lihat xfail test di bag. 2.5, central difference yang dipakai sekarang relatif aman untuk duplikat di tengah), `np.nanmax(abs_worp)` ikut jadi `inf`, `floor` jadi `inf`, dan baris `np.where(abs_worp < floor, floor, abs_worp)` membulatkan SEMUA titik lain (yang sebenarnya valid/finite) ke `floor` juga -- karena semuanya otomatis "< infinity". Akibatnya seluruh grafik WOR' kosong, padahal hampir semua datanya baik-baik saja. Ini ditemukan lewat laporan user: software di-run dengan data yang ada 1 baris tanggal ganda, dan WOR' sama sekali tidak muncul di Chan's Plot (cuma titik WOR & garis Smoothed yang kelihatan). **Fix (tetap berlaku independen dari rumus diferensiasi yang dipakai):** `floor` sekarang dihitung hanya dari nilai-nilai yang finite (`abs_worp[np.isfinite(abs_worp)]`), jadi kalau suatu saat tetap ada 1 titik yang rusak (misal duplikat tepat di ujung data), cuma titik itu yang hilang dari grafik, sisanya tampil normal.

**Caption di bawah grafik (baris 533-536)** sengaja dipendekin: bagian yang menjelaskan warna/arah segitiga DIHAPUS karena sudah double dengan legenda grafik sendiri (`legend=dict(orientation="h", y=1.08)` di baris 529, tiap trace sudah punya `name` eksplisit). Yang dipertahankan cuma 2 hal yang TIDAK tercakup legenda: kenapa posisi vertikal pakai nilai absolut (konsekuensi skala log), dan kenapa garis `wor_calc` bukan sekadar hiasan.

**Caption kriteria di panel Hasil Klasifikasi — DIHAPUS** (dulu ada di bawah `st.markdown(f"#### {classification['label']}")`, baris ini sekarang cuma 1 baris, bukan 5). Alasan dihapus: teks lama itu nampilin SEMUA 3 baris kriteria (Channeling/Coning/Near-wellbore) sekaligus setiap kali, padahal yang relevan cuma 1 baris sesuai hasil yang keluar — dan sitasinya ("Chan 1995 / Khan thesis / Bin Marta et al. 2025" digabung rata) sudah USANG, nggak konsisten lagi sama sitasi yang sudah diperbaiki di docstring `classify_mechanism()` (lihat bag. 2.7 & bag. 4). Kalau suatu saat mau dimunculkan lagi, baca dulu bag. 2.7 biar sitasinya bener, dan pertimbangkan cuma nonjolin baris yang relevan (bukan nampilin ketiganya rata).

### 3.11 Baris 528-541 — Tab 1: Panel Hasil Klasifikasi (`with res:`)
Slope Theil-Sen log(WOR) dan WOR', selang kepercayaan 95%, label mekanisme, peringatan indikatif. (Caption kriteria sudah dihapus — lihat catatan di atas.)

### 3.12 Baris 543-551 — Tab 2: Riwayat Produksi
### 3.13 Baris 553-569 — Tab 3: Tabel Data (+ unduh CSV)

### 3.14 Peta Cepat: "Kalau Mau Ubah X, Edit Bagian Mana?"

| Mau ubah | Bagian |
|---|---|
| Nama/NIM/program studi di header | 3.2 (baris 134-136) — sudah diisi: Muhammad Riyad Litiloly / 202398013 |
| Warna tema | `.streamlit/config.toml` dan konstanta `C_...` (baris 36-43) |
| Parameter default slider | 3.7 (baris 396-424) |
| Rumus perhitungan | **jangan** di app.py, ubah di `wor_engine.py` (bagian 2) |
| Metode baru | fungsi di `wor_engine.py`, cabang `elif` di 3.8, opsi `_METODE_LABEL` di 3.7 |
| Sembunyikan keterangan di bawah parameter | `HINTS = False` (baris 48) |

---

## 4. Tabel Ringkasan Sitasi (buat dibawa pas sidang)

**Peringatan sebelum dibawa ke sidang:** tabel di bawah ini SENGAJA ditulis apa adanya, termasuk rantai sitasi yang berbelit (A mengutip B yang mengadaptasi C) dan satu ketidakkonsistenan literatur yang belum terselesaikan (baris Near-wellbore). Ini bukan kesalahan yang perlu ditutupi — ini justru bahan diskusi kritis-literatur yang baik untuk disampaikan ke dosen pembimbing.

| Bagian Kode | Fungsi di `wor_engine.py` | Jurnal & Halaman |
|---|---|---|
| Hitung Qo, Qw | `compute_qo_qw` | Khan (tesis 2021), hlm. 29, Eq. 3.1 |
| WOR' — Finite Difference | `differentiate_simple` (smoothing=False) | Konsep: Chan (1995), hlm. 757 (kualitatif, tanpa rumus). Rumus diskrit 2-titik: Khan (2021) hlm. 29 Eq. 3.2; Bin Marta et al. (2025) hlm. 8 Eq. 2. Versi central-difference yang dipakai di kode = ADAPTASI, bukan kutipan literal. |
| Smoothing Whittaker-Henderson | `_whittaker_henderson_smooth` | Schmid et al. (2022), hlm. 188, Eq. 9. Generalisasi ke grid tak-seragam = ADAPTASI (paper asumsikan data equidistant). |
| WOR' — TVR | `differentiate_tvr` | Chartrand (2011), hlm. 2 (rumusan) & hlm. 3 (skema iterasi IRLS, dikutip persis). Generalisasi grid tak-seragam = ADAPTASI (paper asumsikan grid seragam). |
| Klasifikasi mekanisme (Channeling/Coning) | `classify_mechanism` | Chan (1995), hlm. 757 (kualitatif) |
| Klasifikasi mekanisme (Near-wellbore/flat) | `classify_mechanism` | Bin Marta et al. (2025) hlm. 9 Table 1 (diadaptasi dari Changalvaie et al. 2012 — belum dibaca langsung); tabel identik juga di Khan (2021) hlm. 38 Table 4.1 (dikutip dari Abdallah et al. 2014). **CATATAN:** Chan (1995) sendiri & studi kasus Bin Marta (2025) sendiri (Gbr. 12) mendeskripsikan near-wellbore sebagai LONJAKAN TAJAM, bukan flat — kode ini hanya menangkap versi flat. |
| Pembersih data (WOR tak terdefinisi, tanggal ganda) | `drop_undefined_wor`, `count_duplicate_dates` | Konsekuensi definisi WOR = Qw/Qo (Khan hlm. 29); bukan metode baru |
| Taksonomi channeling/coning/near-wellbore (latar belakang umum) | (konsep dasar di balik tabel klasifikasi) | Hamdoon et al. (2024), hlm. 151 & 153 |

---

## 5. Saran Latihan Sebelum Sidang

1. **Baca ulang tiap bagian di atas**, lalu tutup dokumen ini dan coba jelasin ke teman/cermin pakai kata-kata sendiri.
2. **Coba ubah 1 angka kecil** di kode (misal ganti `confidence=0.95` jadi `confidence=0.90` di `classify_mechanism`), jalankan aplikasinya, lihat apa yang berubah. Ini melatih intuisi "kode ini ngaruh ke apa".
3. **Latihan jawab pertanyaan jebakan** seperti: *"Kalau Qo di suatu baris nol, apa yang terjadi ke WOR di baris itu?"* (Jawaban: `np.where` di `compute_qo_qw` bikin nilainya jadi `NaN`, bukan error — coba cek baris 49 di `wor_engine.py`.)
4. **Buat 1 halaman ringkasan sendiri** (bukan salinan dokumen ini) — proses menulis ulang dengan kata sendiri itu yang paling efektif melekat di ingatan.
