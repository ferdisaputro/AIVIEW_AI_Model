# Panduan Metode Penelitian AIView
**Prediksi Big Five (OCEAN) Multimodal → Rekomendasi Pekerjaan (Person-Job Fit)**

Alur ringkas:

```
Video (.mp4)
 ├─ Visual: 30 frame → face crop 224×224 → VGG-Face FC7 → 30×4096 → Bi-LSTM ─┐
 └─ Audio : segmen 0,96 dtk → log-mel → VGGish → 128-d per segmen → Bi-LSTM ─┤
                                                                              ▼
                                          Late fusion (rata-rata 50-50) → OCEAN 0–1
                                                                              ▼
                              Z-score → T-score → Cosine Similarity → Top-3 pekerjaan
```

---

## 1. Data
- Dataset: **ChaLearn First Impressions V2**, 10.000 video ±15 detik (.mp4).
- Label: lima nilai Big Five (O, C, E, A, N), kontinu pada rentang **0–1**.
- Dataset dibagi menjadi **train / validation / test**.

## 2. Persiapan data (dua alur)

### 2.1 Visual
1. Ekstraksi **30 frame** per video dengan *uniform sampling* (interval konstan).
2. *Face detection & alignment* dengan OpenCV.
3. *Cropping* dan *resizing* wajah menjadi **224 × 224** piksel.
4. Ekstraksi fitur dengan **VGG-Face** (lapisan FC7, 4096-d).
5. Keluaran: matriks **30 × 4096** per video (disimpan sebagai `.npy`).

### 2.2 Audio
1. *Demultiplexing*: pisahkan audio dari video.
2. *Segmentation*: potong menjadi segmen **0,96 detik**.
3. Konversi tiap segmen ke **log-mel spektrogram**.
4. Ekstraksi fitur dengan **VGGish** (TorchVGGish), 128-d per segmen.
5. Keluaran: deret *embedding* 128-d per video.

## 3. Pemodelan
1. **Model visual**: input 30 × 4096 → **Bi-LSTM** → 5 keluaran OCEAN.
2. **Model audio**: input deret embedding 128-d → **Bi-LSTM** → 5 keluaran OCEAN.
3. Kedua model dilatih terpisah (TensorFlow/Keras) dengan *early stopping* dan *learning rate reduction* berbasis `val_loss`; bobot terbaik di-restore.
4. **Late fusion**: prediksi visual dan audio digabung dengan **rata-rata (50 : 50)** per trait.

   ```
   OCEAN_fused = 0,5 × OCEAN_visual + 0,5 × OCEAN_audio
   ```

## 4. Evaluasi
Tiga skenario dievaluasi pada data **test**: **visual**, **audio**, dan **multimodal (late fusion)**.

| Metrik | Arah |
|---|---|
| MAE | semakin rendah semakin baik |
| RMSE | semakin rendah semakin baik |
| R² | semakin tinggi semakin baik |
| PCC (Pearson) | semakin tinggi semakin baik |

Hasil ketiga skenario dibandingkan untuk melihat kontribusi tiap modalitas dan efektivitas late fusion.

## 5. Konversi ke T-score
Skor model (0–1) harus berada pada skala yang sama dengan profil pekerjaan (T-score, M = 50, SD = 10).

1. Hitung **μ** dan **σ** untuk tiap trait dari **label data training**. Nilai ini disimpan sebagai konstanta dan dipakai untuk semua kandidat.
2. **Z-score** (Persamaan 1):

   ```
   Z_i = (X_i − μ_i) / σ_i
   ```

3. **T-score** (Persamaan 2):

   ```
   T_i = (Z_i × 10) + 50
   ```

   `X_i` adalah skor prediksi fused untuk trait ke-*i*.

## 6. Person-Job Fit
1. **Profil kandidat** dan **profil pekerjaan** dibentuk sebagai vektor dengan urutan yang sama (Persamaan 3):

   ```
   P = [N, E, O, A, C]    (profil prediksi, dalam T-score)
   J = [N, E, O, A, C]    (profil pekerjaan, dalam T-score)
   ```

   > Urutan keluaran model (E, N, A, C, O) berbeda dengan urutan tabel pekerjaan (N, E, O, A, C), jadi petakan berdasarkan **nama trait**, bukan indeks.

2. **Cosine Similarity** (Persamaan 4):

   ```
   Similarity(P, J) = (Σ P_i · J_i) / ( √ΣP_i² · √ΣJ_i² )
   ```

   > Catatan: karena T-score berada di sekitar 50, cosine pada nilai mentah hampir selalu mendekati 1. Untuk membedakan pekerjaan, hitung cosine pada `P − 50` dan `J − 50`.

3. Urutkan seluruh pekerjaan berdasarkan nilai similarity dan ambil **Top-N dengan N = 3**.
4. Basis pengetahuan: *Personality Profiles of 263 Occupations* (2024), rata-rata Big Five tiap pekerjaan dalam T-score.

## 7. Deployment (AIView)
1. Pengguna mengunggah video `.mp4` melalui web.
2. Backend memasukkan video ke antrean (*queue*) untuk diproses secara asinkron.
3. Preprocessing audio dan visual berjalan paralel.
4. Prediksi audio dan visual berjalan paralel.
5. Late fusion (rata-rata) menghasilkan skor OCEAN akhir.
6. Skor dikonversi ke T-score dan dihitung kemiripannya dengan profil pekerjaan → **Top-3 rekomendasi**.
7. Dashboard menampilkan skor OCEAN dan rekomendasi pekerjaan.

Keluaran diposisikan sebagai **informasi pendukung keputusan**, bukan alat diagnosis psikologis maupun penentu keputusan otomatis.
