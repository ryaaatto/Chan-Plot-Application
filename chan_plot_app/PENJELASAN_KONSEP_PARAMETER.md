# Penjelasan Konsep ↔ Komputasi: Parameter Smoothed dan TVR

Dokumen ini menjawab tuntutan dosen pembimbing: **setiap yang dikerjakan program harus bisa dijelaskan logika konsepnya.** Contoh yang diminta: parameter pada Smoothed (λ, orde) dan TVR (α, iterasi), yaitu **kenapa, mengapa, dan bagaimana** komputasinya.

Cara memakai: untuk tiap parameter, jawab tiga pertanyaan ini dengan kata-kata sendiri.

| Pertanyaan | Isinya |
|---|---|
| **Kenapa** (alasan) | Masalah apa yang diselesaikan, kenapa metode ini dipilih |
| **Apa** (konsep) | Rumus/tujuan matematisnya, arti tiap suku |
| **Bagaimana** (komputasi) | Langkah hitung di kode, matriks apa yang dibentuk, apa yang diselesaikan |

Semua angka di dokumen ini dihitung dengan fungsi asli `wor_engine.py` pada data mini (bukan karangan). Data mini bisa lu hitung ulang sendiri.

---

## 1. Masalah dasar: kenapa turunan perlu "dijinakkan"

WOR' adalah turunan WOR terhadap waktu. Turunan = selisih antar titik dibagi selisih waktu, jadi **noise ikut terbagi oleh dt yang kecil dan menjadi besar.**

Data mini (7 titik, waktu tidak seragam, WOR naik pelan dengan sedikit noise):

```
t (hari) = 0     1     3     4     6     7     9
WOR      = 1.0   1.3   1.2   1.8   1.9   2.6   2.5
```

Finite Difference murni (rumus Chan 1995):
```
WOR'  = 0.300  0.067  0.167  0.233  0.267  0.200  -0.050
```
Tren sebenarnya naik halus, tapi WOR' meloncat dari 0,30 ke 0,07 dan akhirnya negatif. Itu noise, bukan perubahan fisik.

Kalau WOR dihaluskan dulu (Whittaker-Henderson, λ = 10, orde 2), lalu diturunkan:
```
WOR'  = 0.154  0.151  0.165  0.204  0.207  0.175  0.159
```
Sekarang WOR' tenang dan konsisten naik-turun pelan. Inilah alasan adanya Smoothed dan TVR: **menekan noise sebelum atau saat menurunkan**, dengan parameter yang mengatur seberapa kuat penekanannya.

---

## 2. Metode Smoothed: Whittaker-Henderson

### 2.1 Kenapa

Schmid et al. (2022) menunjukkan bahwa filter Savitzky-Golay (yang umum dipakai) punya kelemahan, dan merekomendasikan penggantinya, salah satunya **Whittaker-Henderson (WH)**. Itu alasan kita memilih WH (bukan SG) dan sumber rumusnya (hlm. 188, Bagian 2.3, Eq. 9).

### 2.2 Apa: rumus dan arti tiap suku (Schmid Eq. 9)

Cari kurva halus `z` yang meminimalkan:

**Σ (zᵢ − yᵢ)²  +  λ · Σ (Δᵖz)ᵢ²**

| Suku | Arti | Menarik ke arah |
|---|---|---|
| Σ (z − y)² | Selisih kurva halus dengan data. Disebut **kesetiaan ke data** | Kurva sama persis dengan data (z = y) |
| λ · Σ (Δᵖz)² | Kekasaran kurva (selisih ke-p). Disebut **penalti kekasaran** | Kurva yang sangat mulus |

**λ adalah tuas keseimbangan** antara dua tarikan itu. Hasil akhirnya kompromi: λ kecil menang data, λ besar menang kemulusan.

### 2.3 Bagaimana: dari rumus menjadi hitungan

Dalam notasi matriks, suku pertama = ‖y − z‖², suku kedua = λ‖D z‖², dengan D matriks yang menghitung selisih. Minimum dicapai saat turunan terhadap z sama dengan nol:

**(I + λ DᵀD) z = y**

Ini sistem persamaan linear biasa. Tidak ada tebakan atau iterasi, hasilnya satu kali selesai (*closed-form*). Di kode (`_whittaker_henderson_smooth`, baris 119-120):

```python
A = np.eye(n) + lam * (D.T @ D)
s = np.linalg.solve(A, y)
```

`I` (matriks identitas) mewakili suku kesetiaan ke data, `λ DᵀD` mewakili penalti. Menjumlahkan keduanya lalu menyelesaikan = mencari kompromi tadi.

### 2.4 Orde: apa yang dianggap "kasar"

Matriks `D` dibuat di baris 99-117. Orde menentukan isinya:

- **Orde 1:** `D` menghitung kemiringan antar dua titik: (zᵢ₊₁ − zᵢ) / dtᵢ. Yang dihukum: **perubahan nilai**. Kurva ditarik ke arah datar.
- **Orde 2:** `D` menghitung kelengkungan di tiap titik tengah. Yang dihukum: **perubahan kemiringan**. Garis lurus miring tidak dihukum.

Untuk waktu tidak seragam, rumus orde 2 (baris 106-117), dengan h₁ = tᵢ − tᵢ₋₁ dan h₂ = tᵢ₊₁ − tᵢ:

**f″ᵢ ≈ 2 · [h₁ fᵢ₊₁ − (h₁+h₂) fᵢ + h₂ fᵢ₋₁] / [h₁ h₂ (h₁+h₂)]**

Pada data mini (t = 0, 1, 3, 4, 6, 7, 9), baris pertama `D` bernilai `[0.667, −1, 0.333, 0, 0, 0, 0]`. Cek: h₁ = 1, h₂ = 2, penyebut = 1·2·3 = 6, jadi 2·2/6 = 0,667; −2·3/6 = −1; 2·1/6 = 0,333. Hasil `D·y` (kelengkungan data mini) = `[−0,23; 0,43; −0,37; 0,43; −0,50]`: naik-turun, tanda noise.

**Bukti orde 2 tidak menghukum garis lurus:** untuk garis lurus, f″ = 0 sehingga penalti = 0.

### 2.5 Lambda (λ): bukti dengan angka

Data mini, orde 2. `Σ(y−s)²` = jarak ke data, `penalti` = kekasaran sisa:

| λ | Kurva halus s | Σ(y−s)² | penalti |
|---|---|---|---|
| 0,1 | 1,01 1,27 1,26 1,74 1,97 2,54 2,51 | 0,015 | 0,453 |
| 10 | 1,02 1,17 1,47 1,67 2,08 2,29 2,61 | 0,250 | 0,002 |
| 10.000 | 0,98 1,16 1,52 1,71 2,07 2,25 2,61 | 0,297 | 0,000 |

Pola yang harus lu hafal:

- **λ → 0:** s → y (kurva = data mentah, noise tetap ada).
- **λ → ∞, orde 2:** s → **garis lurus terbaik** (regresi linier). Garis OLS data mini: `0,98 1,16 1,52 1,71 2,07 2,25 2,61`, sama dengan baris λ = 10.000.
- **λ → ∞, orde 1:** s → **rata-rata data** (garis datar). Pada data mini, λ = 10.000 memberi s ≈ 1,757 di semua titik = rata-rata y (1,757).

Jadi λ bukan angka ajaib: ia menggeser hasil dari "data apa adanya" ke "garis paling sederhana".

### 2.6 Catatan jujur tentang satuan λ (penting untuk sidang)

Di implementasi kita, matriks `D` memakai **dt aktual dalam hari**. Akibatnya nilai λ bergantung pada satuan waktu. Bukti: data mini yang sama, λ = 10, tapi waktunya dikalikan 7 (hari → seolah minggu):

```
t dalam hari  : s = 1.02 1.17 1.47 1.67 2.08 2.29 2.61   (dihaluskan kuat)
t × 7         : s = 1.00 1.30 1.20 1.80 1.90 2.60 2.50   (hampir tidak berubah dari data)
```

Maka λ = 10 di app cocok untuk **data berjarak sekitar harian-mingguan dalam satuan hari**, dan tidak bisa dibandingkan angkanya begitu saja dengan λ dari jurnal lain.

### 2.7 Apa yang berasal dari jurnal dan apa yang adaptasi

| Bagian | Sumber |
|---|---|
| Bentuk fungsional (suku data + λ × penalti selisih ke-p) | Schmid et al. (2022), Eq. 9, hlm. 188 |
| Memilih WH sebagai pengganti SG | Schmid et al. (2022), hlm. 185 dan 186 |
| Perluasan `D` ke waktu **tidak seragam** (memakai dt aktual) | **Adaptasi kita**, memakai rumus beda hingga tak-seragam standar. Schmid tidak membahas grid tak seragam |
| Nilai λ = 10 | **Pilihan default**, bukan dari jurnal. Dasarnya analisis sensitivitas |

Lalu hasil `s` diturunkan dengan central finite difference (`differentiate_simple`, baris 200-203). **Koreksi:** rumus diskritnya bukan dari Chan (1995) — Chan (1995) cuma deskripsi kualitatif tanpa rumus. Rumus 2-titik eksplisit ada di Khan (2021) Eq. 3.2 dan Bin Marta et al. (2025) Eq. 2; versi *central difference* (lompat satu titik) yang dipakai di sini adalah adaptasi kita sendiri.

---

## 3. Metode TVR: Total Variation Regularization

### 3.1 Kenapa

Chartrand (2011) menjelaskan bahwa regularisasi kuadrat (seperti WH) **memaksa hasil mulus**, sehingga gagal menangkap perubahan tajam yang nyata. TVR memakai penalti dengan nilai **absolut**, yang membolehkan lompatan sambil menekan getaran kecil. Itu alasan TVR disediakan sebagai metode "Advanced": data produksi bisa punya perubahan mendadak (misalnya akibat intervensi sumur; ini ilustrasi dari kita, bukan klaim jurnal).

### 3.2 Apa: yang dicari dan arti tiap suku

Berbeda dengan WH, yang dicari TVR adalah **turunannya langsung (x = WOR')**, bukan kurva WOR yang halus. Rumus (Chartrand, bagian 1 dan 2, Eq. 2.1):

**F(x) = ½ ‖A x − b‖²  +  α · Σ |Dx|**

| Simbol | Arti | Di kode |
|---|---|---|
| x | Turunan yang dicari (WOR') | `x` |
| A | Operator integrasi: mengubah turunan x kembali menjadi WOR (aturan trapesium) | baris 205-211 |
| b | Data WOR dikurangi nilai awalnya | `b = wor - wor[0]` (baris 201) |
| ½‖Ax − b‖² | **Kesetiaan ke data**: jika x diintegralkan, hasilnya harus mirip WOR | |
| D | Selisih antar x tetangga | baris 214-217 |
| Σ\|Dx\| | **Variasi total**: jumlah seluruh perubahan x. Penalti | |
| α | Bobot penalti | `alpha` |

Pengecekan bahwa operator `A` benar: untuk turunan konstan x = 0,5, `A·x` = `[0; 0,5; 1,0; 1,5; 2,0 ...]` = 0,5·t. Integral dari 0,5 memang 0,5·t.

**Bedanya dengan WH (inti penjelasan untuk dosen):**

| | WH | TVR |
|---|---|---|
| Yang dicari | Kurva WOR yang halus | Turunan WOR' langsung |
| Penalti | **Kuadrat** (perubahan)² | **Absolut** \|perubahan\| |
| Akibat | Menyebar perubahan jadi mulus | Beberapa lompatan besar boleh, getaran kecil dihapus. Hasil berbentuk **tangga** |

### 3.3 Bagaimana: kenapa harus iterasi

Fungsi nilai absolut |u| punya "tekukan" di nol sehingga tidak bisa diturunkan dan persamaan tidak bisa langsung diselesaikan seperti WH. Chartrand memakai metode **lagged diffusivity** (Vogel dan Oman): di tiap putaran, |perubahan| **diganti pendekatan kuadrat berbobot** memakai hasil putaran sebelumnya.

**Bobot** (baris 230): `w = 1/√((Dx)² + ε)`, yaitu 1/|perubahan|.

Persamaan yang diselesaikan tiap putaran (baris 232-234):

**(AᵀA + α DᵀWD) x = Aᵀb**

Mengapa bobot ini menghasilkan efek absolut? Karena penalti berbobot: w · (perubahan)² = (perubahan)² / |perubahan| = |perubahan|. Jadi tiap putaran yang kuadrat pelan-pelan meniru nilai absolut.

**Verifikasi dengan sumber:** Chartrand menuliskan update-nya sebagai Hₙ sₙ = −gₙ (bentuk Newton), dengan Hₙ = KᵀK + αLₙ. Kita periksa secara numerik: bentuk Newton ini menghasilkan hasil **identik dengan implementasi kita**, selisih maksimum 4e-16 (galat pembulatan). Secara aljabar keduanya sama: xₙ₊₁ = Hₙ⁻¹ Aᵀb.

### 3.4 Alpha (α)

Sama perannya dengan λ: bobot penalti terhadap kesetiaan ke data. Data mini lain (11 titik, turunan sebenarnya **0,5 lalu turun mendadak ke 0** di t = 4,5, ditambah noise kecil), iterasi 30:

```
benar    : 0.50 0.50 0.50 0.50 0.50  0.00 0.00 0.00 0.00 0.00 0.00
α = 0.001: -0.57 0.87 0.55 0.33 0.67 -0.41 0.18 0.03 -0.06 0.70 -0.94   (liar, penuh noise)
α = 0.01 : -0.20 0.61 0.61 0.44 0.44 -0.16 0.02 0.02 0.19 0.19 -0.38
α = 0.1  :  0.42 0.42 0.44 0.44 0.33  0.03 0.03 0.03 0.03 0.03  0.03
α = 0.5  :  0.41 0.41 0.41 0.41 0.35  0.05 0.04 0.04 0.04 0.04  0.04   (tangga: 2 level)
α = 2    :  0.35 0.35 0.35 0.35 0.33  0.11 0.10 0.10 0.10 0.10  0.10   (tangga mulai merapat)
α = 10   :  0.25 0.25 0.24 0.24 0.24  0.24 0.24 0.24 0.24 0.24  0.24   (rata total, lompatan hilang)
```

Pola: α kecil = menuruti data termasuk noise. α sedang = **tangga** yang menangkap lompatan (ini keunggulan TVR). α besar = lompatan dihapus juga dan hasil menjadi satu garis datar. Maka α terlalu besar bisa menghilangkan perubahan nyata.

### 3.5 Jumlah iterasi

Iterasi bukan pengatur kehalusan. Ia hanya menentukan **berapa kali bobot diperbarui**. Pada data mini yang sama (α = 0,5), bobot dan hasil berubah per putaran:

```
iter 0 (awal: finite difference): 0.14 0.44 0.58 0.47 0.39 -0.05 0.00 0.05 0.15 0.19 -0.13
iter 1 : 0.40 0.43 0.42 0.38 0.33  0.06 0.05 0.04 0.04 0.03 -0.02    bobot 2,3 ... 25
iter 3 : 0.41 0.41 0.41 0.39 0.34  0.05 0.05 0.05 0.04 0.04  0.04    bobot sampai 860
iter 10: 0.41 0.41 0.41 0.41 0.35  0.05 0.04 0.04 0.04 0.04  0.04    bobot sampai 1000
```

Yang terjadi: tiap putaran, bagian yang sudah hampir datar mendapat bobot makin besar (hingga 1/√ε = 1000), sehingga **dipaksa makin datar**, sedangkan lompatan tetap bebas. Putaran pertama masih terlihat seperti penghalusan biasa. Bentuk tangga muncul dari putaran ke-2 dan seterusnya.

Dua catatan jujur:

1. **Kode berhenti lebih awal** jika perubahan antar putaran sudah di bawah 1e-8 (baris 237-239). Jadi `n_iter` adalah **batas atas**, bukan jumlah pasti.
2. **Kecepatan konvergensi tergantung data.** Pada Data_tes hasil stabil setelah sekitar 10 putaran. Tapi Chartrand sendiri melaporkan bahwa titik di dekat lompatan bergerak lambat dan butuh ribuan iterasi pada contohnya. Jadi 30 adalah **default praktis**, bukan jaminan. Cara pengecekannya: naikkan iterasi dan lihat apakah grafik berubah.

### 3.6 Epsilon (ε = 10⁻⁶)

Pada bobot `1/√((Dx)² + ε)`, ε mencegah pembagian dengan nol saat perubahan = 0. Chartrand memakai ε dengan peran yang sama (ε = 10⁻⁶ pada salah satu contohnya).

### 3.7 Apa yang berasal dari jurnal dan apa yang adaptasi

| Bagian | Sumber |
|---|---|
| Rumusan F = fidelity + α·penalti dan penggunaan TV | Chartrand (2011), hlm. 1-2 |
| Metode lagged diffusivity (bobot iteratif) | Chartrand (2011), hlm. 3, mengacu ke Vogel dan Oman |
| ε = 10⁻⁶ | Chartrand (2011), hlm. 9-10 |
| Operator `A` trapesium dengan **dt aktual** | Mengikuti konsep Chartrand, diadaptasi ke waktu tidak seragam |
| Nilai α = 0,5 dan 30 iterasi | **Pilihan default**, bukan dari jurnal |

**Perbedaan skala yang perlu lu tahu:** Chartrand menulis penalti dengan faktor lebar grid (Δx · DᵀED) pada grid seragam, dan pada salah satu contohnya memakai α = 10⁻³. Kita tidak memakai faktor Δx (penalti = jumlah selisih mentah). Karena itu **angka α di app tidak bisa dibandingkan langsung dengan α di jurnal.**

**Cara memilih α yang ada di jurnal tapi belum kita pakai:** Chartrand menyebut *discrepancy principle*: pilih α sehingga rata-rata kuadrat selisih (Ax − f) sama dengan varians noise data. Kita saat ini memilih α lewat analisis sensitivitas. Ini bisa disebut sebagai keterbatasan atau pengembangan lanjut.

---

## 4. Peta: bagian kode ↔ konsep

| Baris `wor_engine.py` | Isi | Konsep |
|---|---|---|
| 96-151 | `_whittaker_henderson_smooth` | Minimasi Eq. 9 Schmid, solusi `(I + λDᵀD)s = y` |
| 129-147 | Bentuk matriks `D` orde 1 dan orde 2 | "Kekasaran" = kemiringan atau kelengkungan, dt aktual |
| 149-150 | `A = I + λDᵀD`, `solve` | Kompromi data vs kemulusan |
| 200-203 | Central finite difference | Adaptasi dari rumus 2-titik Khan (2021)/Bin Marta (2025) — **bukan** Chan (1995), lihat koreksi di atas |
| 263 | `b = wor - wor[0]` | Data yang harus dicocokkan integral x |
| 267-274 | Operator `A` trapesium | Integral turunan → WOR |
| 276-279 | Operator `D` selisih pertama | Variasi total |
| 285 | `x = np.gradient(...)` | Tebakan awal (finite difference) |
| 290-302 | Loop iterasi | Lagged diffusivity |
| 292 | `w = 1/np.sqrt(Dx**2 + eps)` | Bobot meniru nilai absolut |
| 296 | `solve(AtA + alpha*L, Atb)` | Persamaan tiap putaran |
| 299 | Penghentian bila konvergen | n_iter = batas atas |
| 304 | `wor[0] + A @ x` | Rekonstruksi WOR dari x |

*(Nomor baris di atas berubah dari versi sebelumnya karena docstring `differentiate_simple`, `differentiate_tvr`, dan `classify_mechanism` diperpanjang untuk memperbaiki ketelitian sitasi — lihat bagian 1 & 4 PETA_KODE.md untuk rinciannya.)*

---

## 5. Latihan: pertanyaan yang mungkin ditanyakan dosen

**1. Kenapa data perlu dihaluskan sebelum diturunkan?**
Turunan = selisih dibagi dt. Noise pada selisih membesar saat dibagi dt yang kecil, sehingga WOR' tidak mencerminkan perubahan fisik. Bukti: data mini, Finite Difference mentah menghasilkan 0,30 lalu 0,07 lalu negatif, sedangkan versi halus konsisten.

**2. Apa yang dilakukan λ?**
Mengatur keseimbangan antara setia ke data dan kemulusan (Eq. 9 Schmid). λ kecil → mendekati data mentah, λ besar → mendekati garis lurus (orde 2) atau rata-rata (orde 1).

**3. Kenapa orde 2 jadi default?**
Orde 2 menghukum kelengkungan, bukan kemiringan, sehingga tren naik-turun yang lurus tidak ikut dihukum. WOR biasanya punya tren.

**4. Bagaimana WH dihitung?**
Meminimalkan fungsional Eq. 9. Hasilnya sistem linear `(I + λDᵀD)s = y` yang diselesaikan sekali (`np.linalg.solve`), tanpa iterasi.

**5. Kenapa TVR butuh iterasi, sedangkan WH tidak?**
Penalti TVR memakai nilai absolut yang tidak bisa diturunkan di nol. Chartrand mengganti penalti itu dengan versi kuadrat berbobot, di mana bobot dihitung dari hasil putaran sebelumnya. Karena bobot bergantung pada hasil, perlu diulang sampai stabil.

**6. Apa beda penalti kuadrat dan absolut?**
Kuadrat menyebar perubahan jadi mulus dan menghukum lompatan besar sangat berat. Absolut menghukum sebanding dengan besarnya, sehingga lompatan besar boleh ada sementara getaran kecil dihapus. Hasilnya tangga.

**7. Apa yang dilakukan α dan apa bedanya dengan iterasi?**
α menentukan kehalusan akhir (mengubahnya mengubah jawaban). Iterasi hanya menentukan apakah hitungan sudah selesai (setelah konvergen, menambahnya tidak mengubah jawaban).

**8. Kenapa λ = 10, α = 0,5, 30 iterasi?**
Itu nilai default yang dipilih lewat analisis sensitivitas pada Data_tes, bukan rumus optimal dari jurnal. Klasifikasi stabil pada 18 dari 20 pengaturan, dan berubah hanya pada penghalusan ekstrem.

**9. Bagian mana yang bukan dari jurnal?**
(a) Perluasan WH ke waktu tidak seragam (adaptasi dengan rumus beda hingga tak-seragam standar), (b) nilai default parameter, (c) penanganan tanggal ganda dan baris WOR tak terdefinisi. Chartrand juga punya cara memilih α (*discrepancy principle*) yang belum kita pakai.

**10. Apa keterbatasan metodenya?**
Parameter tidak punya nilai benar universal. λ bergantung pada satuan waktu. Pada data uji sintetis, TVR salah mengklasifikasi pola Near-wellbore sekitar 13-17%, sehingga hasil diagnosis sebaiknya dibandingkan dengan metode lain.
