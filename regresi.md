# Panduan Lengkap Metrik Evaluasi Regresi & Forecasting

Catatan komprehensif untuk memahami, membandingkan, dan memilih metrik evaluasi pada kasus regresi dan *forecasting*: **MAE**, **RMSE**, **MAPE**, **sMAPE**, **RMSLE**, **$R^2$**, dan **Pinball Loss**.

Misalkan untuk $n$ observasi:
* $y_i$ = nilai aktual
* $\hat{y}_i$ = nilai prediksi
* $e_i = y_i - \hat{y}_i$ = *residual* / error

---

## Daftar Isi
1. [MAE (*Mean Absolute Error*)](#1-mae-mean-absolute-error)
2. [RMSE (*Root Mean Squared Error*)](#2-rmse-root-mean-squared-error)
3. [MAPE (*Mean Absolute Percentage Error*)](#3-mape-mean-absolute-percentage-error)
4. [sMAPE (*Symmetric Mean Absolute Percentage Error*)](#4-smape-symmetric-mean-absolute-percentage-error)
5. [RMSLE (*Root Mean Squared Logarithmic Error*)](#5-rmsle-root-mean-squared-logarithmic-error)
6. [$R^2$ (*Coefficient of Determination*)](#6-r2-coefficient-of-determination)
7. [Pinball Loss (*Quantile Loss*)](#7-pinball-loss-quantile-loss)
8. [Perbandingan Antar Metrik](#8-perbandingan-antar-metrik)
9. [Studi Kasus Pemilihan Metrik](#9-studi-kasus-pemilihan-metrik)
10. [Implementasi Referensi (NumPy)](#10-implementasi-referensi-numpy)
11. [Checklist Keputusan Cepat](#11-checklist-keputusan-cepat)

---

## 1. MAE (*Mean Absolute Error*)

### Rumus
$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

### Intuisi & Cara Kerja
MAE menghitung rata-rata selisih absolut antara nilai aktual dan prediksi tanpa mempedulikan arahnya (kurang atau lebih dihitung sama). Turunan (gradien) dari $|e_i|$ adalah $\operatorname{sign}(e_i)$ (kecuali di titik $0$). Artinya, setiap tambahan error 1 unit memberikan "tarikan" atau hukuman yang **konstan**—tidak peduli error-nya sebesar 2 atau 200.

* **Target optimasi teoretis:** Median bersyarat.
* **Output / Satuan:** Satu angka skalar desimal non-negatif ($\ge 0$) dengan **satuan sama seperti target ($y$)** (rupiah, unit barang, milidetik, dll.). Makin kecil = makin baik.

### Kelebihan & Kekurangan
* **Kelebihan:** Sangat mudah diinterpretasikan dalam satuan asli ("rata-rata model meleset sekian unit") dan tahan banting (*robust*) terhadap *outlier* ekstrem.
* **Kekurangan:** Tidak *differentiable* di $e_i = 0$ (di praktik ditangani dengan subgradien atau Huber loss), serta kurang menghukum kegagalan/lonjakan error besar yang jarang terjadi.

### Kapan Dipakai
Cocok saat error bernilai linier di dunia nyata, data mengandung banyak *outlier*, dan kamu ingin mengetahui dampak operasional/finansial rata-rata dalam satuan asli.

---

## 2. RMSE (*Root Mean Squared Error*)

### Rumus
$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

### Intuisi & Cara Kerja
Setiap error dikuadratkan terlebih dahulu, dirata-ratakan (MSE), lalu diakar kuadratkan kembali agar satuannya kembali ke satuan asli $y$. Karena dikuadratkan, gradiennya proporsional terhadap besarnya error ($2e_i$): **error 10x lebih besar berdampak 100x pada MSE sebelum diakar**.

* **Target optimasi teoretis:** Mean (rata-rata) bersyarat.
* **Output / Satuan:** Satu angka skalar desimal non-negatif ($\ge 0$) dengan **satuan sama seperti target ($y$)**. Makin kecil = makin baik.
* **Hubungan dengan MAE:** Selalu berlaku $\text{RMSE} \ge \text{MAE}$. Selisih $\text{RMSE} - \text{MAE}$ memberi sinyal variansi magnitudo error—jika RMSE jauh lebih besar dari MAE, berarti ada *outlier* atau *spike* error besar.

### Kelebihan & Kekurangan
* **Kelebihan:** Sangat sensitif terhadap error besar (bagus untuk sistem yang sangat menghindari kesalahan fatal) dan secara matematis mulus untuk optimasi.
* **Kekurangan:** Sangat mudah didominasi oleh beberapa titik ekstrem (*outlier*).

### Kapan Dipakai
Cocok saat lonjakan error besar jauh lebih berbahaya daripada beberapa error kecil yang merata, misalnya pada prediksi latensi atau beban (*load*) server.

---

## 3. MAPE (*Mean Absolute Percentage Error*)

### Rumus
$$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

### Intuisi & Cara Kerja
MAPE mengukur rata-rata kesalahan prediksi dalam bentuk **persentase** terhadap nilai aktual ($y_i$). Ini memungkinkan perbandingan kasar lintas skala (misalnya membandingkan error produk berharga ribuan dengan produk berharga jutaan).

* **Output / Satuan:** Persentase (`%`), $\ge 0$. Makin kecil = makin baik.

### Contoh Hitungan
Misalkan penjualan aktual $y = [100, 200]$ dan prediksi $\hat{y} = [90, 250]$:
* Observasi 1: $|100 - 90| / 100 = 10\%$
* Observasi 2: $|200 - 250| / 200 = 25\%$
* **MAPE** = $(10\% + 25\%) / 2 = \mathbf{17.5\%}$

### Bias Asimetris & Jebakan Utama
1. **Masalah pembagi nol:** Jika $y_i = 0$ (atau sangat dekat dengan $0$), rasio meledak ($\infty$) atau *undefined* (`NaN`).
2. **Bias arah error:** Untuk nilai aktual positif, *underprediction* mentok di **100%** (saat $\hat{y}_i = 0$), sedangkan *overprediction* **tidak terbatas** (bisa $200\%$, $500\%$, dst.). Mengoptimalkan MAPE secara langsung cenderung mendorong prediksi model ke bawah.
3. **Tidak simetris secara proporsional:** Meleset 2x lipat ($\hat{y} = 2y$) memberi error $100\%$, sedangkan meleset setengahnya ($\hat{y} = 0.5y$) hanya memberi error $50\%$.

### Kapan Dipakai
Cocok untuk komunikasi bisnis dengan *stakeholder* non-teknis pada data yang **hampir tidak pernah bernilai nol atau sangat kecil**.

---

## 4. sMAPE (*Symmetric Mean Absolute Percentage Error*)

### Rumus
$$\text{sMAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|)/2}$$

> **Catatan:** Beberapa pustaka (*library*) menghilangkan faktor $1/2$ di penyebut sehingga rentang nilainya menjadi $0\text{--}200\%$ alih-alih $0\text{--}100\%$. Selalu cek definisi yang dipakai.

### Perbedaan Utama dengan MAPE
* **MAPE** membagi error dengan nilai aktual saja ($|y_i|$).
* **sMAPE** membagi error dengan **rata-rata magnitudo aktual dan prediksi** ($(|y_i| + |\hat{y}_i|)/2$).
* **Output / Satuan:** Persentase (`%`), terikat di rentang $0\text{--}100\%$ (atau $0\text{--}200\%$ tergantung konvensi). Makin kecil = makin baik.

### Contoh Perbandingan Angka (MAPE vs sMAPE)
1. **Aktual kecil, prediksi melonjak ($y = 10, \hat{y} = 110$):**
   * **MAPE:** $|10 - 110| / 10 = \mathbf{1000\%}$
   * **sMAPE:** $100 / ((10 + 110)/2) = 100 / 60 \approx \mathbf{166.7\%}$ (atau $\approx 83.3\%$ pada skala $0\text{--}100\%$)
2. **Aktual nol, prediksi meleset ($y = 0, \hat{y} = 50$):**
   * **MAPE:** $50 / 0 \rightarrow$ **$\infty$ / NaN**
   * **sMAPE:** $50 / ((0 + 50)/2) = \mathbf{200\%}$ (atau $\mathbf{100\%}$ pada skala $0\text{--}100\%$)
3. **Asimetri yang tetap ada ($y = 100$):**
   * Prediksi $\hat{y} = 50$ (error $-50$): MAPE $= 50\%$, sMAPE $= 50/75 = 66.7\%$
   * Prediksi $\hat{y} = 150$ (error $+50$): MAPE $= 50\%$, sMAPE $= 50/125 = 40\%$
   * *Poin penting:* meski disebut *symmetric*, penalti *underprediction* di sMAPE tetap lebih besar daripada *overprediction* untuk selisih absolut yang sama.

### Kelebihan & Kekurangan
* **Kelebihan:** Lebih stabil daripada MAPE saat $y_i$ kecil atau sesekali nol (selama $\hat{y}_i > 0$).
* **Kekurangan:** Masih rawan $0/0$ (*undefined* tanpa *epsilon*) jika $y_i = 0$ dan $\hat{y}_i = 0$ sekaligus, serta interpretasi bisnisnya kurang lugas dibanding persentase murni.

---

## 5. RMSLE (*Root Mean Squared Logarithmic Error*)

### Rumus
$$\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left(\ln(y_i + 1) - \ln(\hat{y}_i + 1)\right)^2} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left(\ln\frac{y_i + 1}{\hat{y}_i + 1}\right)^2}$$

### Intuisi: Kesalahan Proporsional vs Absolut
RMSLE mengukur **RMSE di ruang logaritmik** (`log1p`), sehingga yang dihukum adalah **kesalahan proporsional (rasio/pengali)**—bukan selisih angka mentahnya.
* **Kesalahan absolut** bertanya: *"Meleset berapa unit/rupiah?"*
* **Kesalahan proporsional** bertanya: *"Prediksinya berapa kali lipat dari aktual?"*

| Kasus | Aktual ($y$) | Prediksi ($\hat{y}$) | Selisih Absolut | Rasio | $\|\ln(y/\hat{y})\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | 10 ms | 20 ms | 10 ms | **2.0x** | **0.693** |
| **B** | 1.000 ms | 1.010 ms | 10 ms | **1.01x** | **0.010** |
| **C** | 1.000 ms | 2.000 ms | 1.000 ms | **2.0x** | **0.693** |

Di **RMSE**, kasus A dan B dianggap sama buruknya (meleset 10 ms). Di **RMSLE**, kasus A dan C dianggap setara (meleset 2x lipat), sedangkan B nyaris diabaikan. Selain itu, rasio logaritmik konsisten bolak-balik: menebak **2x lipat** ($|\ln(1/2)| = 0.693$) setara dengan menebak **setengahnya** ($|\ln(2)| = 0.693$).

### Cara Kerja 4 Langkah
1. **Tambah *offset* $+1$** pada aktual dan prediksi (`log1p`) agar nilai `0` tetap terdefinisi ($\ln(1) = 0$).
2. **Kompresi skala lewat $\ln$** sehingga data *right-skewed* atau *spike* besar tidak langsung membajak rata-rata error.
3. **Hitung selisih kuadrat di ruang log** (setara log-rasio kuadrat).
4. **Rata-ratakan lalu akar kuadratkan.**

### Output / Interpretasi
Satu angka skalar desimal non-negatif ($\ge 0$) **tanpa satuan** (*dimensionless*). Makin kecil = makin baik. Jika nilai aktual tidak terlalu dekat dengan nol, angka RMSLE bisa dibaca secara kasar sebagai **simpangan rasio**:
* **RMSLE $\approx 0.10$** $\rightarrow$ meleset sekitar **10%** (faktor $\approx e^{0.10} \approx 1.10\text{x}$).
* **RMSLE $\approx 0.25$** $\rightarrow$ meleset sekitar **25%–28%** (faktor $\approx e^{0.25} \approx 1.28\text{x}$).
* **RMSLE $\approx 0.69$** $\rightarrow$ rata-rata meleset sekitar **2x lipat** ($e^{0.693} \approx 2.0\text{x}$).

### Asimetri, Pelatihan & Batasan
* **Lebih menghukum *underprediction* di skala asli:** Untuk $y = 100$, menebak $\hat{y} = 50$ memberi error $|\ln(101)-\ln(51)| \approx 0.683$, sedangkan menebak $\hat{y} = 150$ memberi error $|\ln(101)-\ln(151)| \approx 0.402$.
* **Cara melatih model:** Transformasi target dengan `z = np.log1p(y_train)`, latih dengan **MSE**, lalu balikkan dengan `y_pred = np.expm1(z_pred)` (waspadai *retransformation bias* bila varians residual besar).
* **Batasan:** Hanya berlaku untuk target non-negatif ($y_i \ge 0, \hat{y}_i \ge 0$), dan tidak bisa dibaca langsung sebagai "rata-rata meleset sekian rupiah/unit".

---

## 6. $R^2$ (*Coefficient of Determination*)

### Rumus
$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\text{Var}(y)}$$

### Intuisi & Cara Kerja
$R^2$ membandingkan performa (MSE) model terhadap *baseline* naif yang selalu menebak rata-rata data ($\bar{y}$).

### Output & Interpretasi
Angka skalar tanpa satuan (*dimensionless*):
* **$R^2 = 1$:** prediksi sempurna (tidak ada error).
* **$R^2 = 0$:** performa model setara dengan menebak rata-rata $\bar{y}$.
* **$R^2 < 0$:** performa model **lebih buruk** dari menebak rata-rata (sering terjadi pada data uji / *out-of-time* atau model non-linear yang *misspecified*).

### Peringatan
Pada regresi non-linear, data dengan *outlier*, atau *time series* yang didominasi tren, nilai $R^2$ bisa terlihat sangat tinggi meskipun akurasi perubahannya buruk.

---

## 7. Pinball Loss (*Quantile Loss*)

### Rumus
Untuk parameter kuantil $\tau \in (0, 1)$:

$$\text{Pinball Loss} = \frac{1}{n}\sum_{i=1}^{n} L_\tau(y_i, \hat{y}_i)$$

$$L_\tau(y_i, \hat{y}_i) = \begin{cases} \tau (y_i - \hat{y}_i) & \text{jika } y_i \ge \hat{y}_i \quad (\text{tebakan kurang / underprediction}) \\ (1 - \tau)(\hat{y}_i - y_i) & \text{jika } y_i < \hat{y}_i \quad (\text{tebakan lebih / overprediction}) \end{cases}$$

### Intuisi: Apa Itu $\tau$?
$\tau$ (*tau*) adalah **pengatur berat-ringannya hukuman** yang sekaligus menentukan **persentil target**:
* **$\tau$** = pengali hukuman kalau tebakan **kurang** ($y > \hat{y}$).
* **$1 - \tau$** = pengali hukuman kalau tebakan **lebih** ($y < \hat{y}$).

#### Analogi Pesan Porsi Nasi Kuning (aktual laku 10 porsi)
* Jika **$\tau = 0.9$** (sangat takut kurang/kehabisan):
  * Kurang 2 (siapkan 8, laku 10): hukuman $= 0.9 \times 2 = \mathbf{1.8}$ (berat)
  * Lebih 2 (siapkan 12, laku 10): hukuman $= 0.1 \times 2 = \mathbf{0.2}$ (ringan)
  * Karena hukuman kurang 9x lebih berat daripada hukuman lebih, titik paling aman (total hukuman terkecil) tercapai saat tebakan model berada di posisi yang **melampaui ~90% data** (persentil ke-90).
* Jika **$\tau = 0.5$**: hukuman kurang dan lebih sama ($0.5$ vs $0.5$), identik dengan $\frac{1}{2}\text{MAE}$ (mengejar median).
* Jika **$\tau = 0.1$**: hukuman lebih jauh lebih berat ($0.9$ vs $0.1$), mengejar batas bawah konservatif (persentil ke-10).

### Output / Satuan
Satu angka skalar desimal non-negatif ($\ge 0$) dengan **satuan sama seperti target ($y$)**. Makin kecil = makin baik. Nilai Pinball Loss untuk $\tau$ yang berbeda **tidak bisa dibandingkan langsung** satu sama lain.

### Menentukan $\tau$ dari Biaya Bisnis
Jika biaya *underprediction* adalah $C_u$ dan biaya *overprediction* adalah $C_o$:
$$\tau^* = \frac{C_u}{C_u + C_o}$$

Contoh: kehabisan stok merugikan **Rp 90.000/unit** ($C_u$) dan kelebihan stok merugikan **Rp 10.000/unit** ($C_o$), maka $\tau^* = 90 / (90 + 10) = 0.9$.

### Pengecekan Tambahan
* Pastikan tidak terjadi *quantile crossing* bila melatih beberapa kuantil sekaligus ($\hat{y}_{0.1} \le \hat{y}_{0.5} \le \hat{y}_{0.9}$).
* Evaluasi *coverage* di data validasi: untuk $\tau = 0.9$, proporsi sampel dengan $y_i \le \hat{y}_{0.9,i}$ seharusnya mendekati $90\%$.

---

## 8. Perbandingan Antar Metrik

| Metrik | Target Optimasi | Skala / Satuan | Sensitif *Outlier*? | Arah Penalti | Jebakan Utama |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MAE** | Median | Sama dg $y$ | Rendah | Simetris | Kurang menghukum lonjakan error jarang |
| **RMSE** | Mean | Sama dg $y$ | Tinggi | Simetris | Mudah "dibajak" *spike* ekstrem |
| **MAPE** | Rasio (bias bawah) | `%` | Sangat tinggi (dekat 0) | Asimetris | Meledak / *undefined* jika $y_i = 0$ |
| **sMAPE** | Relatif terikat | `%` (0–100 / 0–200) | Sedang | Asimetris di skala asli | Definisi penyebut beda antar *library*; $0/0$ |
| **RMSLE** | Rasio logaritmik | *Dimensionless* (log) | Rendah (kompresi) | Lebih berat *under* | Tidak cocok untuk $y < 0$; sulit dibaca ke Rp/unit |
| **$R^2$** | Varians dijelaskan | *Dimensionless* | Tinggi | Simetris | Bisa tinggi menipu di data bertren; $<0$ di *test* |
| **Pinball Loss** | Kuantil $\tau$ | Sama dg $y$ | Sedang–Tinggi | Asimetris (by $\tau$) | Tidak bisa bandingkan lintas $\tau$ berbeda |

### Pasangan Metrik yang Paling Sering Dipakai Bersama
* **MAE + RMSE:** mengecek apakah error didominasi *noise* merata atau ada *outlier* besar (lihat selisih $\text{RMSE} - \text{MAE}$).
* **RMSLE + MAE:** menjaga keseimbangan rasio pada data *right-skewed* sekaligus tetap tahu dampak absolut di satuan asli.
* **Pinball Loss ($\tau = 0.1, 0.5, 0.9$) + *Coverage*:** menilai akurasi titik tengah sekaligus kalibrasi interval ketidakpastian.

---

## 9. Studi Kasus Pemilihan Metrik

### Kasus A: Auto-Scaling Server API & Kuota *Worker*
* **Karakteristik data:** *right-skewed*, *tail* panjang saat *traffic* melonjak. *Underprediction* menyebabkan *queue* menumpuk, *timeout*, dan SLA jebol.
* **Metrik titik tengah:** **RMSE** (menekan *spike* besar) dan **RMSLE** (meleset 2x di 10 ms vs 2x di 1.000 ms sama-sama serius).
* **Metrik operasional:** **Pinball Loss** ($\tau = 0.9$ atau $0.95$) untuk menjaga batas atas kapasitas yang aman.

### Kasus B: *Safety Stock* Gudang / *F&B* / *Supply Chain*
* **Karakteristik data:** non-negatif, ada hari `0` (libur/tutup), sesekali lonjakan saat promo. *Stockout* jauh lebih mahal dari barang mengendap (atau sebaliknya untuk barang cepat basi).
* **Metrik yang dihindari:** **MAPE** (rusak di hari `0`).
* **Metrik yang disarankan:** **RMSLE** (rasio lintas menu/SKU) + **MAE** (selisih unit riil) + **Pinball Loss** dengan $\tau^* = C_u / (C_u + C_o)$.

### Kasus C: Valuasi Properti / Harga Produk Lintas Kategori
* **Karakteristik data:** rentang harga sangat lebar (ratusan ribu hingga miliaran), *right-skewed*.
* **Metrik yang kurang informatif sendirian:** **$R^2$** (bisa terlihat tinggi hanya karena rentang harga lebar).
* **Metrik yang disarankan:** **RMSLE** (atau RMSE pada target `log1p`) untuk evaluasi rasio, didampingi **MAE** per segmen harga.

### Kasus D: *Probabilistic Forecasting* Listrik & Energi
* **Karakteristik data:** operator butuh rentang ketidakpastian, bukan satu angka tunggal.
* **Metrik yang disarankan:** **Pinball Loss** multi-kuantil ($\tau = 0.1$ batas bawah, $\tau = 0.5$ median, $\tau = 0.9$ batas atas cadangan daya).

### Kasus E: Laporan Eksekutif Lintas *Branch* Berbeda Ukuran
* **Karakteristik data:** cabang besar vs cabang kecil, hampir tidak pernah nol.
* **Metrik yang disarankan:** **MAPE** atau **sMAPE** sebagai ringkasan cepat, tetap lampirkan **MAE** dan cek distribusi *residual* agar tidak terjebak bias *underprediction*.

---

## 10. Implementasi Referensi (NumPy)

```python
import numpy as np

def regression_metrics(y_true, y_pred, tau=0.9, eps=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred

    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err) / np.maximum(np.abs(y_true), eps)) * 100
    smape = np.mean(2.0 * np.abs(err) / np.maximum(np.abs(y_true) + np.abs(y_pred), eps)) * 100
    rmsle = np.sqrt(np.mean((np.log1p(np.maximum(y_true, 0.0)) - np.log1p(np.maximum(y_pred, 0.0))) ** 2))

    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / np.maximum(ss_tot, eps))

    pinball = np.mean(np.maximum(tau * err, (tau - 1.0) * err))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE(%)": mape,
        "sMAPE(%)": smape,
        "RMSLE": rmsle,
        "R2": r2,
        f"Pinball(tau={tau})": pinball,
    }
```

---

## 11. Checklist Keputusan Cepat

1. **Selaraskan *loss* latih dan metrik evaluasi** (misal MSE di `log1p(y)` untuk RMSLE, *quantile loss* untuk Pinball Loss).
2. **Jangan hanya pakai 1 angka:** pasangkan metrik skala absolut (`MAE` / `RMSE`) dengan metrik rasio/distribusi (`RMSLE`, `sMAPE`, atau `Pinball Loss`).
3. **Target bisa negatif?** Hindari **RMSLE** standar.
4. **Target sering `0`?** Hindari **MAPE**.
5. **Biaya *under* dan *over* berbeda?** Gunakan **Pinball Loss** dengan $\tau^* = C_u / (C_u + C_o)$.
6. **Cek *baseline* dulu:** pastikan model mengalahkan *naive persistence* (pada *time series*) atau rata-rata/median latih sebelum membandingkan arsitektur kompleks.