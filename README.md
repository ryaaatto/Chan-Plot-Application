# Aplikasi Diagnostic Chan's Plot (WOR / WOR')

## Cara Menjalankan
1. Install dependencies: `pip install -r requirements.txt`
2. Jalankan: `streamlit run app.py`

## Penjelasan konsep
- `PENJELASAN_KONSEP_PARAMETER.md`: kenapa/apa/bagaimana parameter Smoothed (λ, orde) dan TVR (α, iterasi), lengkap dengan contoh angka dan latihan pertanyaan dosen

## Pengujian (Tahap 4)
- Tes otomatis: `python -m pip install pytest` lalu `python -m pytest tests -v` (26 lulus, 1 keterbatasan diketahui)
- Validasi terhadap Excel dan data sintetis tersedia di `Laporan_Validasi_Tahap4.xlsx` (dikirim terpisah)

## Tampilan (UI)
- Header identitas (`app.py` baris 134-135): sudah diisi — Muhammad Riyad Litiloly, NIM 202398013
- Tanpa sidebar. Halaman awal: unggah file (Format A: Q liquid + Water cut, Format B: Qo + Qw).
- Setelah data masuk: tombol "Ubah data & kolom" (ganti file, format, pemetaan kolom, filter & periode); metode WOR' dan parameternya ada di panel kanan Chan's Plot.
- Perlu Streamlit >= 1.40 (`python -m pip install -U streamlit`).
- Hasil dibagi 3 tab: Chan's Plot & Klasifikasi, Riwayat Produksi, Tabel Data
- Tema warna diatur di `.streamlit/config.toml` (folder ini harus ikut dibawa)
- Revisi UI tidak mengubah logika kalkulasi (`wor_engine.py` tidak berubah)

## Update besar: setiap proses sekarang bisa ditelusuri ke jurnal spesifik

| Komponen | Metode | Jurnal rujukan |
|---|---|---|
| Kalkulasi Qo, Qw | Qo=QL(1-WC), Qw=QL(WC) | Khan (tesis 2021), Eq. 3.1 hlm. 29 |
| Diferensiasi "Finite Difference" | **Central difference** (titik `i-1` ke `i+1`), actual dt | Konsep: Chan (1995) (kualitatif, tanpa rumus). Rumus dasar 2-titik: Khan (2021) Eq. 3.2; Bin Marta et al. (2025) Eq. 2 -- central difference yang dipakai di kode = **ADAPTASI** (demi akurasi orde-2 & tahan tanggal duplikat di tengah), bukan kutipan literal |
| Smoothing "Simple (Smoothed)" | **Whittaker-Henderson smoother** (generalisasi non-uniform grid, adaptasi), lalu diturunkan pakai selisih 2-titik di atas | Schmid et al. (2022) -- salah satu dari 2 alternatif SG yang direkomendasikan |
| "Advanced (TVR)" | Fixed-point iteration / IRLS -- skema iterasi ASLI dari paper (bukan simplifikasi); operator A & D digeneralisasi ke grid tak-seragam (adaptasi, paper aslinya asumsikan grid seragam) | Chartrand (2011) |
| Klasifikasi mekanisme | Slope WOR & WOR' (Theil-Sen robust regression); "flat" ditentukan lewat selang kepercayaan 95% (uji signifikansi statistik, bukan ambang batas buatan) | Channeling/Coning: Chan (1995), kualitatif. Baris Near-wellbore/flat: Bin Marta et al. (2025) Tabel 1 (dari Changalvaie 2012) / Khan (2021) Tabel 4.1 (dari Abdallah et al. 2014) -- **CATATAN:** Chan (1995) & data lapangan Bin Marta (2025) sendiri justru gambarkan near-wellbore sebagai lonjakan tajam, bukan flat; lihat PETA_KODE.md bag. 4 |

## Perbaikan bug sebelumnya
- Tanggal duplikat/interval nol tidak lagi menyebabkan NaN di metode TVR
- Dropdown pemetaan kolom menebak otomatis berdasarkan nama kolom
- Chan's Plot memisahkan WOR' positif (▲ oranye) vs negatif (▼ hijau) dengan jelas

## Catatan (17 Nov 2026): sempat dicoba rumus 2-titik asli jurnal, kembali ke central difference
- Atas arahan dosen pembimbing, formula `differentiate_simple` sempat diganti dari *central difference* ke PERSIS rumus 2-titik berurutan Khan (2021) Eq. 3.2 / Bin Marta et al. (2025) Eq. 2 (supaya jadi kutipan SUMBER langsung, bukan adaptasi).
- Setelah dibandingkan lewat simulasi, terlihat trade-off-nya: (1) rumus 2-titik berurutan akurasinya orde-1 -- error-nya ~1.8x lebih besar daripada central difference (orde-2) pada grid waktu tak-seragam; (2) rumus 2-titik berurutan juga rusak (hasil `inf`) kalau ada tanggal duplikat DI MANA PUN (bukan cuma di awal/akhir), karena selalu memakai titik tetangga langsung -- sedangkan central difference cukup tahan kalau duplikatnya di tengah (melompat satu titik).
- Mengingat trade-off itu, keputusan akhirnya: **tetap pakai central difference**, dan tetap diberi label **ADAPTASI** (bukan kutipan literal) terhadap rumus 2-titik asli di Khan (2021)/Bin Marta et al. (2025) -- demi akurasi orde-2 dan ketahanan terhadap tanggal duplikat di tengah data. Semua dokumen (`PETA_KODE.md`, `PENJELASAN_KONSEP_PARAMETER.md`, tabel di atas) sudah disinkronkan kembali ke versi ini.
- **Bug fix yang tetap berlaku (independen dari rumus mana yang dipakai):** 1 titik `inf` (misal dari tanggal duplikat di ujung data) tadinya bikin SEMUA segitiga WOR' hilang dari Chan's Plot (bukan cuma 1 titik yang rusak), karena `np.nanmax` di `app.py` tidak mengabaikan `inf` (cuma `NaN`) saat menghitung batas bawah (`floor`) skala log. Sudah diperbaiki -- lihat `PETA_KODE.md` bagian 3 (dekat baris 496-507 di `app.py`).

## Fitur baru: overlay `wor_calc` di Chan's Plot
- Metode Smoothed/TVR sekarang menggambar garis teal tambahan (`wor_calc`) di atas titik WOR mentah -- untuk Finite Difference garis ini disembunyikan (karena `wor_calc` sama persis dengan data mentah).
- Label garis beda tergantung metode: "WOR — Smoothed" vs "WOR — Rekonstruksi TVR" -- sengaja dibedakan karena secara konsep BUKAN hal yang sama (Smoothed menghaluskan WOR dulu baru menurunkan; TVR mencari WOR' dulu, WOR cuma konsekuensi integral-baliknya). Lihat `PENJELASAN_KONSEP_PARAMETER.md` bagian 3.
- Kode: `app.py` baris 476-488.

## Referensi
Chan, K.S. (1995). SPE 30775.
Khan, Kamran (2021). Tesis MSc, Politecnico di Torino.
Hamdoon, A. et al. (2024). Rudarsko-geološko-naftni zbornik (RGN Bulletin).
Bin Marta, E. et al. (2025). Improved Oil and Gas Recovery (peer-reviewed, Scopus/DOAJ-indexed).
Chartrand, R. (2011). ISRN Applied Mathematics.
Schmid, M., Rath, D., Diebold, U. (2022). ACS Measurement Science Au, 2, 185-196. (koreksi: bukan "Analytical Chemistry / Anal. Methods")

Referensi sekunder (disebut tapi belum dibaca langsung -- dikutip lewat Khan 2021 / Bin Marta 2025):
Changalvaie, A.A., Lovimi, K., Khaksar, A. (2012).
Abdallah Abdelhafeez Abakor Mohamed et al. (2014).
