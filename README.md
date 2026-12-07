# Deteksi Emosi Wajah Berbasis Web (FaceNet + AdamW + Grad-CAM)

Final Project UAS **Explainable AI** — klasifikasi emosi pada citra wajah dengan *deep learning* dan *Explainable AI*, diimplementasikan sebagai aplikasi web (Flask + TFLite).

## Identitas Kelompok

| | |
|---|---|
| Kelompok | 2 |
| Kelas | 2023C |
| Program Studi | D4 Manajemen Informatika |
| Fakultas | Vokasi |
| Universitas | Universitas Negeri Surabaya |

| No | Nama | NIM |
|---|---|---|
| 1 | M. Mardlian Nurofiq | 23091397105 |
| 2 | Baharuddin Ziyat Agustian | 23091397094 |
| 3 | Atika Haniifatun Nisa' | 23091397098 |
| 4 | Muhammad Afilla Riya Kefanu | 23091397082 |

## Dataset

- **Nama:** FER2013 (Facial Expression Recognition 2013)
- **Sumber:** [kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)
- **Isi:** citra wajah *grayscale* 48×48 piksel, 7 kelas emosi: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`
- **Pembagian:** folder `train` dibagi *stratified* menjadi 90% train (25.838 citra) dan 10% valid (2.871 citra). Folder `test` (7.178 citra) hanya untuk evaluasi akhir.

## Metode

| Komponen | Yang digunakan |
|---|---|
| Model | FaceNet (`InceptionResnetV1`, bobot pralatih VGGFace2, *embedding* 512 dimensi) + *head* `Dropout(0.5)` dan `Linear(512, 7)` |
| Pendekatan | *Transfer learning* dengan *fine-tuning* seluruh bobot |
| Optimizer | **AdamW** (laju belajar backbone 1e-4, head 1e-3, *weight decay* 1e-2, tanpa *decay* pada bias dan BatchNorm) |
| Scheduler | Cosine Annealing (hingga 1e-6) |
| Loss | Cross Entropy dengan *class weight* dan *label smoothing* 0,1 |
| Preprocessing | Grayscale 3 kanal, *resize* 160×160, normalisasi ke rentang -1 sampai 1 |
| Augmentasi | Flip horizontal, rotasi, translasi, skala, kecerahan dan kontras, *random erasing* |
| Pelatihan | 15 epoch, *batch size* 64, *mixed precision*, PyTorch di Google Colab (GPU T4) |
| XAI (notebook) | **Grad-CAM** pada lapisan `backbone.repeat_2` (peta fitur 8×8) |
| XAI (web) | *Occlusion sensitivity*, karena TFLite tidak menyediakan gradien |
| Evaluasi | Accuracy, Precision, Recall, F1-score, Confusion Matrix |

## Hasil pada Data Uji

| Metrik | Nilai |
|---|---|
| Accuracy | 72,11% |
| Macro F1 | 0,7129 |
| Weighted F1 | 0,7213 |

Akurasi validasi terbaik: 71,75% (epoch 14).

## Struktur Proyek

```
api/index.py        Flask API (/api/predict, /api/health)
public/index.html   Halaman web (Tailwind CSS)
public/app.js       Logika frontend
model/              taruh facenet_fer2013.tflite dan labels.json di sini
requirements.txt
vercel.json
```

## Persiapan

1. Jalankan notebook `Kelompok_2_2023C_Final_Project_UAS_Explainable_AI_FaceNet.ipynb` di Google Colab sampai selesai.
2. Unduh `hasil_fer2013.zip`, lalu salin `facenet_fer2013.tflite` dan `labels.json` ke folder `model/`.
3. Pastikan `requirements.txt` memuat `flask`, `numpy`, `opencv-python-headless`, dan `ai-edge-litert`.

## Menjalankan Lokal

```
pip install -r requirements.txt
python api/index.py
```

Buka http://localhost:5000

## Deploy ke Vercel

```
npm i -g vercel
vercel
vercel --prod
```

Atau unggah folder ini ke GitHub, lalu impor di dashboard Vercel (preset: Other).

## Cara Kerja Aplikasi

1. Pengguna mengunggah gambar atau mengambil foto dari webcam.
2. Wajah terbesar dideteksi dengan Haar Cascade. Jika tidak ada, seluruh gambar dipakai.
3. Wajah diubah ke *grayscale* 48×48, diperbesar ke 160×160, disalin ke 3 kanal, lalu dinormalisasi.
4. Model TFLite menghitung probabilitas 7 emosi (rata-rata gambar asli dan cerminannya).
5. Peta *occlusion sensitivity* dihitung untuk kelas dengan probabilitas tertinggi.
6. Halaman menampilkan emosi, tingkat keyakinan, distribusi probabilitas, dan area wajah yang berpengaruh.

## Catatan

- Peta penjelasan di web memakai oklusi, jadi **berbeda dari Grad-CAM** di notebook.
- Satu analisis dengan peta penjelasan menjalankan model sekitar 19 kali. Matikan opsi itu bila ingin lebih cepat.
- Request di Vercel dibatasi 4,5 MB. Gambar dikecilkan di browser sebelum dikirim.
- Kamera hanya berjalan di HTTPS atau localhost.

## Cek Akurasi TFLite (jalankan di Colab setelah sel ekspor)

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter

interp = Interpreter(model_path="facenet_fer2013.tflite")
interp.allocate_tensors()
inp = interp.get_input_details()[0]["index"]
out = interp.get_output_details()[0]["index"]

benar, total = 0, 0
for xb, yb in test_dl:
    for x, y in zip(xb.numpy(), yb.numpy()):
        interp.set_tensor(inp, x[None].astype("float32"))
        interp.invoke()
        benar += int(interp.get_tensor(out)[0].argmax() == y)
        total += 1
print("Akurasi TFLite:", benar / total)
```

Hasilnya bisa sedikit berbeda dari 72,11% karena evaluasi di notebook merata-ratakan gambar asli dan cerminannya, sedangkan potongan ini memprediksi satu gambar saja.