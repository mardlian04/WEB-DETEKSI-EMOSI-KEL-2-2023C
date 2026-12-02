# Deteksi Emosi Wajah (Flask + TFLite + Tailwind) untuk Vercel

## Struktur
```
api/index.py        Flask API (/api/predict, /api/health)
public/index.html   Halaman web (Tailwind CSS)
public/app.js       Logika frontend
model/              taruh fer_vggface.tflite dan class_names.json di sini
requirements.txt
vercel.json
```

## Persiapan
1. Letakkan `fer_vggface.tflite` dan `class_names.json` (hasil ekspor notebook) di folder `model/`.
2. Pastikan akurasi TFLite mendekati model Keras (lihat bagian di bawah).

## Menjalankan lokal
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
Atau unggah folder ini ke GitHub lalu impor di dashboard Vercel (preset: Other).

## Catatan
- Peta penjelasan memakai oklusi (TFLite tidak bisa menghitung gradien), jadi berbeda dari Grad-CAM di notebook.
- Satu analisis dengan peta penjelasan menjalankan model sekitar 19 kali. Matikan opsi itu bila ingin lebih cepat.
- Request di Vercel dibatasi 4,5 MB. Gambar sudah dikecilkan di browser sebelum dikirim.
- Kamera hanya jalan di HTTPS atau localhost.

## Cek akurasi TFLite (jalankan di Colab setelah sel ekspor)
```python
interp = tf.lite.Interpreter(model_path="/content/fer_vggface.tflite")
interp.allocate_tensors()
inp = interp.get_input_details()[0]["index"]
out = interp.get_output_details()[0]["index"]

benar, total = 0, 0
for xb, yb in test_ds:
    for x, y in zip(xb.numpy(), yb.numpy()):
        interp.set_tensor(inp, x[None].astype("float32"))
        interp.invoke()
        benar += int(interp.get_tensor(out)[0].argmax() == y.argmax())
        total += 1
print("Akurasi TFLite:", benar / total)
```
