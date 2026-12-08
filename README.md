# Klasifikasi Ekspresi Wajah — FaceNet + Transfer Learning + Explainable AI

Tampilan web (Streamlit) untuk Final Project Explainable AI Kelompok 3, kelas 2023F,
D4 Manajemen Informatika, Fakultas Vokasi, Universitas Negeri Surabaya.

Anggota:

1. Mada Permata — 23091397179
2. Putrawin Adha Muzakki — 23091397181
3. Zaidan Mudzaky Juan Kusuma — 23091397194
4. Ardli Kafi Murobby — 23091397196
5. Samuel Alfredo Silla — 23091397209

## Fitur

- **Input fleksibel**: unggah gambar (JPG/PNG/WebP) atau ambil langsung dari kamera.
- **Deteksi multi-wajah** dengan MTCNN (cadangan: Haar Cascade), lengkap dengan kotak
  dan label emosi pada gambar asli; detail tiap wajah bisa dipilih.
- **Klasifikasi 7 emosi** RAF-DB (Surprise, Fear, Disgust, Happy, Sad, Angry, Neutral)
  memakai FaceNet InceptionResnetV1 pretrained VGGFace2 hasil fine-tuning, dengan
  opsi **6-View Test-Time Augmentation** (akurasi test 88,04% → 88,59%).
- **Explainable AI**: Grad-CAM dan Grad-CAM++ pada layer `block8`, serta LIME
  superpixels (fitur pendukung dan positif/negatif) yang dihitung atas permintaan.
- **Probabilitas lengkap** 7 kelas, margin terhadap kelas terdekat, dan unduhan hasil
  (gambar beranotasi PNG, Grad-CAM PNG, probabilitas CSV).
- **Tab evaluasi & dataset**: metrik test set resmi RAF-DB (3.068 gambar), classification
  report per kelas, dan distribusi dataset 15.339 gambar — sesuai notebook
  `Final_Project_Kelompok_3_2023F.ipynb`.

## Cara menjalankan

Butuh Python 3.10–3.12.

```bash
cd streamlit-facenet-xai
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Atau cukup klik dua kali `run.bat` (Windows) / jalankan `./run.sh` (Linux/macOS) —
venv dan dependensi dibuat otomatis pada jalan pertama. Paket `facenet_pytorch/`
disertakan langsung di repo (MIT License, lihat `facenet_pytorch/LICENSE.md`)
karena versi PyPI-nya memaksa torch<2.3 & numpy<2 yang bentrok dengan Streamlit
terbaru; `requirements.txt` memakai torch versi CPU agar ringan di cloud.

Lalu buka alamat yang ditampilkan Streamlit (biasanya http://localhost:8501).

## Publish ke Streamlit Community Cloud (via GitHub)

1. Buat repo GitHub baru (boleh public), lalu upload/push **seluruh isi folder ini**
   ke root repo (`app.py` dan `requirements.txt` harus di root). Jangan commit file
   model `.pth` (±94 MB, sudah diabaikan `.gitignore`) — model diunduh otomatis dari
   Google Drive saat aplikasi pertama kali menganalisis gambar, jadi pastikan file
   Drive-nya dibagikan sebagai "Siapa saja yang memiliki link".
2. Buka https://share.streamlit.io, login dengan akun GitHub, klik **Create app**.
3. Pilih repo, branch `main`, dan main file path `app.py`. Pada **Advanced settings**,
   pilih Python **3.12**.
4. Klik **Deploy**. Build pertama agak lama karena mengunduh torch CPU dan dependensi
   lain; setelah itu aplikasi punya URL publik `https://<nama-app>.streamlit.app`.
5. Setiap `git push` ke branch tersebut akan otomatis men-deploy ulang aplikasi.

Catatan cloud: resource Community Cloud terbatas (CPU), jadi prediksi + TTA +
Grad-CAM butuh beberapa detik dan LIME 400 sampel bisa 1–2 menit. Untuk demo,
turunkan sampel LIME ke 200 di sidebar. Fitur kamera tetap bisa dipakai karena
situsnya HTTPS (pengguna perlu mengizinkan akses kamera di browser).

## Model

Checkpoint `best_facenet_vggface2_rafdb.pth` (±94 MB; metadata file di Drive:
epoch 21, source REG, best val accuracy 86,32% — sedikit berbeda dari output
notebook yang melaporkan epoch 21 EMA 86,73%, jadi pastikan file Drive ini
memang versi yang ingin dipakai) **diunduh otomatis** dari Google Drive kelompok saat analisis
pertama, lalu disimpan di folder `model/`. Pastikan file Drive dibagikan sebagai
“Siapa saja yang memiliki link”.

Alternatif manual:

- letakkan file `.pth` di `model/best_facenet_vggface2_rafdb.pth`, atau
- unggah lewat sidebar aplikasi, atau
- atur environment variable `MODEL_PATH` (path file) / `DRIVE_FILE_ID` (ID file Drive lain).

Checkpoint dimuat dengan `torch.load(..., weights_only=True)` karena isinya hanya tensor
dan metadata sederhana.

## Catatan performa

- Tanpa GPU tetap bisa jalan di CPU; satu gambar biasanya beberapa detik
  (TTA 6 view + Grad-CAM/Grad-CAM++). Matikan TTA/Grad-CAM++ di sidebar bila terasa lambat.
- LIME adalah bagian paling lama (default 400 sampel) sehingga hanya dihitung saat
  tombolnya ditekan. Terukur di VM CPU 1,5 core: analisis+TTA ±3–4 detik,
  Grad-CAM+Grad-CAM++ ±2–8 detik, LIME 400 sampel ±105 detik. Di laptop biasa
  umumnya lebih cepat; untuk demo presentasi, turunkan sampel LIME ke 200.
- Foto terbaik: wajah menghadap kamera, terang, dan cukup besar di frame.

## Struktur

```
streamlit-facenet-xai/
├── app.py                  # aplikasi Streamlit (pipeline sama dengan notebook)
├── requirements.txt
├── run.bat / run.sh        # jalan sekali klik
├── .streamlit/config.toml  # tema
└── model/                  # checkpoint .pth (diunduh otomatis, tidak ikut di repo)
```
