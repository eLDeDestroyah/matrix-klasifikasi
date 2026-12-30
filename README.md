# Panduan Lengkap Metrik Evaluasi Klasifikasi

Dokumen ini menyatukan seluruh pembahasan metrik evaluasi klasifikasi secara utuh: dimulai dari 4 kotak confusion matrix dan bedah lengkap setiap matriks (lengkap dengan contoh angka berdiri sendiri), lalu berlanjut ke perbandingan head-to-head antar-matriks, taksonomi metrik, ROC-AUC, PR-AUC, dan ties, kalibrasi skor (Log Loss & Brier Score), hubungan dengan threshold & arsitektur multi-stage, studi kasus nyata, urutan pipeline, dan cuplikan kode Python (scikit-learn).

---

## Daftar Isi

1. [Pondasi: 4 Kotak Confusion Matrix](#1-pondasi-4-kotak-confusion-matrix)
2. [Bedah Lengkap Setiap Matriks (Dengan Contoh Kasus Sendiri)](#2-bedah-lengkap-setiap-matriks-dengan-contoh-kasus-sendiri)
3. [Perbandingan Head-to-Head Antar-Matriks](#3-perbandingan-head-to-head-antar-matriks)
4. [Taksonomi Metrik & Posisi Terhadap Confusion Matrix](#4-taksonomi-metrik--posisi-terhadap-confusion-matrix)
5. [AUC, ROC-AUC, PR-AUC, dan Ties](#5-auc-roc-auc-pr-auc-dan-ties)
6. [Log Loss, Brier Score, dan Kalibrasi Skor](#6-log-loss-brier-score-dan-kalibrasi-skor)
7. [Hubungan dengan Threshold & Arsitektur Multi-Stage](#7-hubungan-dengan-threshold--arsitektur-multi-stage)
8. [Studi Kasus Nyata & Perbandingan Model](#8-studi-kasus-nyata--perbandingan-model)
9. [Urutan Pengerjaan End-to-End Pipeline](#9-urutan-pengerjaan-end-to-end-pipeline)

---

## 1. Pondasi: 4 Kotak Confusion Matrix

Sebelum membaca matriks apa pun, semua keputusan biner (skor >= threshold -> 1, selain itu 0) jatuh ke empat sel dasar:

* **TP (True Positive):** Aslinya 1, diprediksi 1 (alarm tepat).
* **FP (False Positive):** Aslinya 0, diprediksi 1 (alarm palsu / Type I error).
* **TN (True Negative):** Aslinya 0, diprediksi 0 (lolos tepat).
* **FN (False Negative):** Aslinya 1, diprediksi 0 (kecolongan / Type II error).

---

## 2. Bedah Lengkap Setiap Matriks (Dengan Contoh Kasus Sendiri)

### 2.1 Precision (PPV - Positive Predictive Value)
* **Asal & cara berpikir:** Lahir dari kebutuhan menekan biaya tindakan positif (seperti retrieval atau auto-block). Fokus ke kolom prediksi 1 (TP + FP): dari semua yang ditandai positif, berapa yang benar-benar positif?
* **Rumus:** Precision = TP / (TP + FP)
* **Contoh kasus:** Sistem auto-block kartu kredit memblokir 20 transaksi, ternyata 14 asli fraud (TP = 14) dan 6 nasabah normal (FP = 6) -> Precision = 14 / 20 = 70%.
* **Arah & jebakan:** Naikkan threshold -> FP turun -> Precision naik. Bisa tinggi palsu jika threshold dipaksa ekstrem sampai FN meledak.

### 2.2 Recall (TPR / Sensitivity)
* **Asal & cara berpikir:** Lahir dari diagnostik medis/keselamatan. Fokus ke baris aktual 1 (TP + FN): dari semua kasus asli di lapangan, berapa persen yang berhasil ditangkap?
* **Rumus:** Recall = TP / (TP + FN)
* **Contoh kasus:** Di bangsal ada 25 pasien positif infeksi (TP + FN = 25). Alarm AI menangkap 23 pasien (TP = 23), 2 lolos (FN = 2) -> Recall = 23 / 25 = 92%.
* **Arah & jebakan:** Turunkan threshold -> FN turun -> Recall naik. Bisa 100% dengan menandai semua data sebagai positif, tetapi FP membanjir.

### 2.3 Accuracy
* **Asal & cara berpikir:** Metrik paling awal dan paling polos; menghitung proporsi tebakan benar (TP + TN) terhadap seluruh data dengan bobot rata.
* **Rumus:** Accuracy = (TP + TN) / (TP + TN + FP + FN)
* **Contoh kasus:** 1.000 transaksi (10 fraud, 990 normal). Model naive menebak semuanya normal (TN = 990, FN = 10, TP = 0, FP = 0) -> Accuracy = 990 / 1000 = 99%, padahal deteksi fraud-nya nol.
* **Jebakan:** Menyesatkan pada dataset timpang; TN raksasa bisa menutupi kegagalan menangkap TP.

### 2.4 Specificity (TNR - True Negative Rate)
* **Asal & cara berpikir:** Pasangan historis Sensitivity untuk mengukur seberapa kuat tes meloloskan kelas negatif (TN + FP).
* **Rumus:** Specificity = TN / (TN + FP)
* **Contoh kasus:** Dari 950 transaksi normal, model meloloskan 935 (TN = 935) dan memblokir 15 (FP = 15) -> Specificity = 935 / 950 ~ 98.4%.
* **Jebakan:** Mudah terlihat tinggi saat mayoritas data memang negatif.

### 2.5 FPR (False Positive Rate)
* **Asal & cara berpikir:** Mengukur kebocoran alarm palsu relatif terhadap seluruh populasi negatif (sumbu X pada kurva ROC).
* **Rumus:** FPR = FP / (FP + TN) = 1 - Specificity
* **Contoh kasus:** Dari 950 transaksi normal, 15 salah masuk alarm (FP = 15) -> FPR = 15 / 950 ~ 1.58%.
* **Jebakan:** Bisa tampak kecil saat TN sangat besar, meski puncak antrean masih kotor.

### 2.6 FNR (False Negative Rate)
* **Asal & cara berpikir:** Mengukur proporsi kasus positif yang lolos dari deteksi.
* **Rumus:** FNR = FN / (FN + TP) = 1 - Recall
* **Contoh kasus:** Dari 50 fraud asli, 15 lolos (FN = 15, TP = 35) -> FNR = 15 / 50 = 30%.
* **Jebakan:** Sering diabaikan jika tim hanya melihat Accuracy atau Specificity.

### 2.7 F1-Score & F-beta Score
* **Asal & cara berpikir:** Lahir dari information retrieval (di mana TN tidak relevan dihitung) untuk menyeimbangkan Precision dan Recall lewat rata-rata harmonik.
* **Rumus:** F1 = 2 * P * R / (P + R), sedangkan F-beta = (1 + beta^2) * P * R / (beta^2 * P + R) (beta > 1 menekankan Recall, beta < 1 menekankan Precision).
* **Contoh kasus:** Model punya Precision = 90% dan Recall = 10% -> rata-rata aritmetika 0.50, tetapi F1 = 0.18, F2 = 0.123, dan F0.5 = 0.385.
* **Jebakan:** Mengabaikan TN dan sensitif terhadap definisi kelas positif.

### 2.8 MCC (Matthews Correlation Coefficient)
* **Asal & cara berpikir:** Diperkenalkan Brian Matthews (1975) agar ada satu skor biner simetris yang tetap adil di data timpang dengan membaca seluruh 4 kotak (TP, TN, FP, FN).
* **Rumus:** MCC = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
* **Contoh kasus:** Pada data timpang (100 positif, 9.900 negatif), model dengan TP = 80, FP = 5.000 punya MCC mendekati 0, sedangkan model dengan TP = 80, FP = 10, TN = 9.890, FN = 20 punya MCC tinggi (~0.84).
* **Rentang & jebakan:** -1 sampai +1 (0 = acak). Lebih tahan ketimpangan daripada Accuracy/F1, tetapi kurang intuitif untuk presentasi non-teknis.

---

## 3. Perbandingan Head-to-Head Antar-Matriks

| Pasangan | Akar Matematis / Perbedaan Inti | Kapan Salah Satunya Menipu |
| :--- | :--- | :--- |
| **Precision vs Recall** | Penyebut beda: TP + FP (kolom prediksi) vs TP + FN (baris aktual) | Fokus salah satu saja bisa bikin fraud lolos atau analis tenggelam di FP |
| **Recall (TPR) vs Specificity (TNR)** | Baris aktual 1 vs baris aktual 0 | Di data timpang, TNR tinggi mudah tercapai tanpa menangkap kasus langka |
| **FPR vs (1 - Precision)** | Pembagi FP + TN vs pembagi TP + FP | TN besar mengecilkan FPR, tetapi puncak antrean bisa didominasi FP |
| **Accuracy vs MCC** | Penjumlahan TP + TN vs korelasi silang 4 sel | Accuracy bisa menipu di kelas timpang; MCC tetap sensitif terhadap lonjakan FP/FN |
| **F1 vs MCC** | Harmonik P & R (tanpa TN) vs korelasi 4 kotak | Menukar label 0/1 mengubah sudut pandang F1; MCC simetris |
| **F2 vs F0.5** | Prioritas Recall (beta > 1) vs prioritas Precision (beta < 1) | Dipakai saat biaya FP dan FN asimetris |
| **Threshold Metrics vs ROC-AUC / PR-AUC** | 1 titik potong vs seluruh titik potong | Dua model bisa punya AUC mirip tapi performa nyata di threshold kerja berbeda jauh |
| **AUC vs Log Loss / Brier Score** | Berbasis peringkat (ranking) vs besaran probabilitas | Skor bisa berurutan bagus tapi overconfident (perlu kalibrasi sebelum dikali nominal) |

---

## 4. Taksonomi Metrik & Posisi Terhadap Confusion Matrix

| Kelompok | Metrik | Input Utama | Hubungan dengan Confusion Matrix |
| :--- | :--- | :--- | :--- |
| **Keputusan (Threshold)** | Precision, Recall, Accuracy, TNR, FPR, FNR, F1/F-beta, MCC | Label biner (0/1) | Turunan langsung dari 1 confusion matrix |
| **Urutan (Ranking)** | ROC-AUC, PR-AUC | Skor / probabilitas mentah | Ringkasan lintas banyak confusion matrix |
| **Probabilitas (Calibration)** | Log Loss, Brier Score | Probabilitas mentah per baris | Bukan confusion matrix dan tanpa threshold |

---

## 5. AUC, ROC-AUC, PR-AUC, dan Ties

* **ROC-AUC:** Luas area TPR vs FPR (baseline acak ~0.50); cek sinyal global.
* **PR-AUC:** Luas area Precision vs Recall (baseline acak ~ proporsi positif); cek kualitas puncak antrean saat data timpang. Precision (bersama Recall) adalah bahan bakunya, bukan bagian dari PR-AUC sebagai metrik tunggal. Di scikit-learn, average_precision_score lebih konsisten daripada interpolasi auc(recall, precision) yang kasar.
* **Analogi 10 Permen & 990 Batu:** ROC-AUC (0.94) menilai tumpukan global (30 batu di atas masih tertutup 960 batu di bawah); PR-AUC (0.22) menilai serokan teratas (40 butir berisi 10 permen + 30 batu langsung menurunkan skor).
* **Ties (skor seri):** Pasangan dengan skor identik saat diurutkan; pada ranking sering diberi bobot 0.5 dan menandakan fitur kurang diskriminatif atau granularitas skor terlalu kasar.

---

## 6. Log Loss, Brier Score, dan Kalibrasi Skor

* **Kalibrasi skor:** Menyelaraskan probabilitas model dengan frekuensi nyata (mengatasi overconfident / underconfident, misal dari ~100 kasus berskor 0.70-0.75, idealnya ~70-75 benar-benar True).
* **Log Loss:** Hukuman logaritmik; sangat keras pada prediksi yang yakin tapi salah.
* **Brier Score:** Rata-rata kuadrat selisih probabilitas vs label aktual; lebih stabil secara skala dan cocok dipasangkan dengan reliability diagram.
* **Perbaikan:** Platt scaling atau isotonic regression pada validation set terpisah (penting jika skor dikalikan nominal risiko: p * nominal).

---

## 7. Hubungan dengan Threshold & Arsitektur Multi-Stage

* **Threshold naik:** FP turun, FN naik -> Precision naik, Recall turun.
* **Threshold turun:** FN turun, FP naik -> Recall naik, Precision turun.
* **Two-Stage Risk System:**
  1. **Stage 1 (Soft Flag):** threshold lebih rendah -> fokus Recall & kapasitas review harian.
  2. **Stage 2 (Hard Block):** threshold tinggi -> fokus Precision, FPR rendah, & MCC.

---

## 8. Studi Kasus Nyata & Perbandingan Model

### A. Fraud Detection (1.000 Transaksi: 50 Fraud, 950 Normal)

| Metrik | Model 0: Selalu Normal | Model A: Agresif (Review) | Model B: Ketat (Auto-Block) |
| :--- | :---: | :---: | :---: |
| **TP / FP / TN / FN** | 0 / 0 / 950 / 50 | 45 / 190 / 760 / 5 | 35 / 15 / 935 / 15 |
| **Accuracy** | 95.0% | 80.5% | 97.0% |
| **Precision** | 0.0% | 19.2% | 70.0% |
| **Recall (TPR)** | 0.0% | 90.0% | 70.0% |
| **Specificity (TNR)** | 100.0% | 80.0% | 98.4% |
| **FPR / FNR** | 0.0% / 100.0% | 20.0% / 10.0% | 1.6% / 30.0% |
| **F1 / F2 / F0.5** | 0.00 / 0.00 / 0.00 | 0.32 / 0.52 / 0.23 | 0.70 / 0.70 / 0.70 |
| **MCC** | 0.00 | 0.35 | 0.68 |

### B. Top Ranking (100 Transaksi: 5 Fraud, 95 Normal - Top 20)
* **Model A:** 4 Fraud + 16 Normal (Recall 80%, FPR ~16.8%, Precision 20%).
* **Model B:** 4 Fraud di posisi 1-5 + 1 Normal (Recall 80%, FPR ~1%, Precision 80%).

### C. Global vs Top Ranking (1.000 Transaksi: 10 Fraud, 990 Normal)
* **Model X:** ROC-AUC 0.94, PR-AUC 0.22.
* **Model Y:** ROC-AUC 0.93, PR-AUC 0.58 (lebih bersih di puncak antrean).

### D. Domain Lain
* **Deteksi fraud real-time (auto-block):** Prioritas Precision, FPR, MCC (ranking: PR-AUC).
* **Skrining awal penyakit kritis:** Prioritas Recall, FNR, F2 agar kasus sakit tidak lolos.
* **Filter spam email:** Prioritas Precision, F0.5 agar email penting tidak terbuang.

---

## 9. Urutan Pengerjaan End-to-End Pipeline

1. **Split & Skor Mentah:** Latih di training, ambil predict_proba di validation/test (jangan langsung dibinerkan).
2. **Evaluasi Urutan:** Cek ROC-AUC & PR-AUC (average_precision_score), pantau ties.
3. **Kalibrasi Probabilitas:** Cek Log Loss & Brier Score; kalibrasi bila skor dipakai langsung.
4. **Kunci Threshold:** Pilih batas dari kapasitas operasional atau biaya FP vs FN.
5. **Laporan Keputusan:** Sertakan support (P/N), confusion matrix, Precision, Recall, F1/F-beta, MCC.
