# ShoeSense AI — Klasifikasi Penataan Sepatu (Rapi vs Berantakan)

Sistem klasifikasi penataan sepatu (`rapi` vs `berantakan`) berbasis **Dual-Engine AI** (Deep Learning `ViT-Small` dan Classical Machine Learning `43` fitur domain-invariant) yang dilengkapi **YOLO Human Presence Gate** (`yolo11n.pt`) untuk mencegah pemicu klasifikasi keliru akibat getaran kamera atau keberadaan orang di depan rak sepatu.

Repositori ini mencakup pipeline pelatihan dan perbandingan model ML/DL, modul ekstraksi fitur & utilitas inferensi bersama, server web Flask dengan antarmuka **React 19 + TypeScript + Vite + Tailwind CSS**, integrasi kamera **ESP32-CAM / ESP32-S3 CAM**, aplikasi kamera desktop untuk **Camo Studio**, serta konfigurasi **Docker**.

---

## Fitur Utama

- **Dual-Engine Klasifikasi (dapat dipilih di Web UI)**:
  - **Deep Learning (Default Web UI)**: `ViT-Small (ImageNet-21k)` + Regularized MLP Head + 2-View Horizontal Flip TTA ([dl_model_utils.py](dl_model_utils.py)), dengan akurasi `98.62%` pada `10-Fold StratifiedGroupKFold` (`97.59%` SimLive, ROC AUC `0.9987`).
  - **Classical Machine Learning (Non-Neural Network)**: Ensemble 4 model (`SVM RBF`, `Extra Trees`, `Gradient Boosting`, `Logistic Regression`) berbasis `43` fitur domain-invariant ([feature_extractor.py](feature_extractor.py)), dengan akurasi `89.31%` pada `10-Fold StratifiedGroupKFold` (`87.93%` SimLive, ROC AUC `0.9395`).
- **YOLO Human Presence Gate (`yolo11n.pt`)**: State machine `HumanExitGate` di [human_presence_gate.py](human_presence_gate.py) (`initial -> idle -> person_present -> waiting_exit -> 1x predict -> idle`) mendeteksi kelas `person` sebelum klasifikasi:
  - Menahan prediksi dan alarm audio selama manusia masih berada di frame, lalu menjalankan klasifikasi otomatis satu kali setelah area kosong selama `exit_settle_sec` (default `1.0` detik).
  - Pada endpoint `/predict` dan `/api/esp32/capture-predict`, inferensi ditolak (`HTTP 409`) apabila masih terdeteksi manusia di dalam gambar.
- **Tiga Mode Input di Aplikasi Web** ([app_upload_modern.py](app_upload_modern.py) & [frontend/](frontend/)):
  1. **Upload Foto**: Unggah citra `JPG`/`PNG`/`WEBP` dengan normalisasi orientasi EXIF dan `center-crop 1:1`.
  2. **Kamera Live (Browser / Camo Studio)**: Streaming webcam secara real-time dengan Auto-Scan YOLO Exit-Trigger, overlay bounding box deteksi manusia, riwayat hasil di `localStorage`, dan notifikasi suara otomatis.
  3. **ESP32-CAM / ESP32-S3 CAM**: Koneksi Pull-Mode ke perangkat ESP32 melalui Hotspot AP (`192.168.4.1`), mDNS (`shoesense-cam.local`), maupun **UDP Broadcast Auto-Discovery** (port `4210`), lengkap dengan proxy `/capture`, Auto-Scan YOLO, dan sinkronisasi LED/buzzer indikator status (`on` saat berantakan, `off` saat rapi).
- **Aplikasi Desktop Camo Studio** ([camo_kamera_hp.py](camo_kamera_hp.py)): Preview OpenCV `60 FPS`, pelacakan probabilitas live dengan Temporal Smoothing (EMA), dukungan YOLO Human Exit-Trigger, HUD mode bersih (`Clear View`), snapshot foto, serta alarm suara ElevenLabs.

---

## Ringkasan Metode

### 1. Pipeline Deep Learning (`ViT-Small`) — [train_dl_pipeline.py](train_dl_pipeline.py) & [dl_model_utils.py](dl_model_utils.py)

Backbone `vit_small_patch16_224.augreg_in21k_ft_in1k` mengekstrak embedding `384` dimensi dari citra `center-crop 1:1` yang diubah ukurannya ke `224x224` (interpolasi bicubic, normalisasi `0.5`). Embedding dinormalisasi L2 per baris lalu diklasifikasikan oleh `MLPClassifierHead`:

```
L2-Norm(384) -> LayerNorm -> Dropout(0.45) -> Linear(384 -> 256) -> GELU
             -> LayerNorm -> Dropout(0.315) -> Linear(256 -> 1)
```

- Pelatihan head menggunakan `AdamW` (`lr=1e-3`, `weight_decay=1e-2`), `CosineAnnealingLR` (`35` epoch), dan `BCEWithLogitsLoss` dengan label smoothing (`y * 0.95 + 0.025`).
- Inferensi menggunakan **2-View Horizontal Flip TTA** (rata-rata probabilitas citra asli dan flip horizontal) dengan threshold optimal `0.55` untuk kelas `rapi`.
- Bundle disimpan secara offline penuh ke [model_dl_terbaik_penataan_sepatu.pt](model_dl_terbaik_penataan_sepatu.pt) sehingga inferensi tidak memerlukan koneksi internet.

### 2. Pipeline Classical Machine Learning (Non-Neural Network) — [train_pipeline.py](train_pipeline.py) & [feature_extractor.py](feature_extractor.py)

Seluruh fitur dihitung langsung dari piksel citra tanpa neural network, distandarisasi dengan `StandardScaler`, lalu diklasifikasikan oleh ensemble berbobot:

- Support Vector Machine kernel RBF (`C=1.5`, `gamma='scale'`, bobot `2.0`)
- Extra Trees (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, bobot `2.0`)
- Gradient Boosting (`n_estimators=100`, `learning_rate=0.05`, `max_depth=3`, `min_samples_leaf=5`, `subsample=0.8`, bobot `1.5`)
- Logistic Regression (`C=0.5`, bobot `1.0`)

Prediksi menggunakan soft voting berbobot dengan ambang batas probabilitas `0.48` untuk kelas `rapi` dan disimpan ke [model_terbaik_penataan_sepatu.pkl](model_terbaik_penataan_sepatu.pkl).

---

## Mengapa Pipeline Diperbarui

Pada versi awal (`24` fitur), evaluasi mencatat akurasi validasi silang `97.83%`, tetapi hasil deteksi pada kamera live sering meleset dan cenderung bias ke kondisi ruangan tertentu. Pemeriksaan kode dan dataset menemukan beberapa penyebab:

1. Data augmentasi (`1.200` baris dari `300` foto) dibuat sebelum `StratifiedKFold`, dan terdapat `10` file duplikat identik (hash MD5 sama), sehingga variasi dari foto yang sama bocor ke fold validasi.
2. Sebanyak `9` dari `24` fitur adalah statistik warna RGB global seluruh gambar, sehingga model bergantung pada warna lantai dan pencahayaan ruangan di dataset.
3. Foto dataset sebagian besar berasio `4:3`, sedangkan stream kamera web dan Camo Studio memakai resolusi `1280x720` (`16:9`). Resize langsung ke `512x512` menggepengkan bentuk objek pada feed kamera, dan `3` foto dataset memiliki tag rotasi EXIF yang sebelumnya tidak dinormalisasi.
4. `ExtraTrees` tanpa batas kedalaman dan `SVC(C=10.0)` menghasilkan akurasi training `100%` akibat menghafal variasi spesifik data latih.

Untuk memperbaikinya, duplikat MD5 disaring (`300` berkas menjadi `290` citra unik: `144` rapi dan `146` berantakan), pembacaan gambar dinormalisasi terhadap orientasi EXIF, input dipotong persegi di bagian tengah (`center-crop 1:1`), fitur RGB absolut diganti dengan `43` fitur orientasi dan tekstur, dan evaluasi dipindahkan ke **`10-Fold StratifiedGroupKFold`** berdasarkan grup lokasi/NIM (`164` grup) dengan augmentasi `4x` hanya di dalam fold latih (`baseline`, `flip_horizontal`, `cam_lowlight_jpeg`, `cam_bright_flip`).

---

## Alur Pemrosesan Citra dan 43 Fitur (Classical ML)

```
Input (foto upload EXIF-transposed atau frame kamera 1280x720)
  |
  v
Center-crop 1:1 dan resize ke 256x256
  |
  +--> Kanal HSV dan kontras CLAHE (3 fitur)
  |
  +--> GaussianBlur(3x3, sigma=0.6) + CLAHE(clipLimit=2.0, grid=8x8)
         |
         +--> GLCM 32-level pada d={1,3} dan sudut {0, 45, 90, 135} (9 fitur)
         +--> Gradien Sobel, varians Laplacian, dan Canny adaptif (4 fitur)
         +--> HOG 8-bin global dan varians kuadran 2x2 (11 fitur)
         +--> Deteksi garis HoughLinesP dan kesejajaran sudut (4 fitur)
         +--> Kontur eksternal, solidity convex hull, dan Hu moments (6 fitur)
         +--> Keypoint SIFT dengan batas 300 fitur (6 fitur)
  |
  v
Vektor 43 fitur -> StandardScaler (di-fit pada data latih) -> Soft Voting Ensemble
```

Rincian ke-43 fitur pada [feature_extractor.py](feature_extractor.py):

- **Pencahayaan dan kontras ternormalisasi (3 fitur)**: `hsv_sat_mean`, `hsv_sat_std`, `gray_clahe_std`.
- **Tekstur GLCM multi-arah (9 fitur)**: rata-rata serta selisih nilai ortogonal (`0`, `90` derajat) dan diagonal (`45`, `135` derajat) untuk `contrast`, `correlation`, `energy`, `homogeneity`, ditambah `glcm_entropy`.
- **Tepi struktural (4 fitur)**: `sobel_mean`, `sobel_std`, `laplacian_var`, dan `edge_density` dengan ambang Canny adaptif terhadap median intensitas citra.
- **Orientasi gradien HOG (11 fitur)**: `hog_entropy`, `hog_ortho_ratio`, delapan bin arah gradien (`hog_bin_0` sampai `hog_bin_7`), dan `hog_spatial_var` dari empat kuadran `2x2`.
- **Penyelarasan garis Hough (4 fitur)**: `hough_num_lines`, `hough_len_mean`, `hough_align_2fold`, dan `hough_align_4fold`.
- **Bentuk kontur dan momen Hu (6 fitur)**: `num_contours`, `contour_area_mean`, `contour_area_std`, `contour_solidity`, `hu_moment_1`, dan `hu_moment_2`.
- **Statistik keypoint SIFT (6 fitur)**: `sift_num_kp`, `sift_resp_mean`, `sift_resp_std`, `sift_size_mean`, `sift_size_std`, dan `sift_spatial_spread`.

---

## Hasil Evaluasi (Zero Data Leakage)

Seluruh kandidat dievaluasi pada protokol identik: `290` citra unik terdeduplikasi MD5 dengan **`10-Fold StratifiedGroupKFold`** (`164` grup lokasi/NIM) dan augmentasi `4x` hanya di fold latih (`1.160` sampel latih total). Selain citra asli (`Clean`), fold validasi juga diuji terhadap simulasi kamera live (`SimLive`) berupa crop `16:9` ke `1280x720`, perubahan eksposur & white balance acak, blur ringan, noise sensor, dan kompresi JPEG kualitas `85`.

### Perbandingan Lengkap Deep Learning vs Classical ML ([hasil_perbandingan_deep_learning.csv](hasil_perbandingan_deep_learning.csv))

Tabel perbandingan berikut diukur pada protokol `10-Fold StratifiedGroupKFold` (threshold default `0.50` untuk kandidat DL, dan `0.48` untuk Classical ML Ensemble):

| Metode | Kategori | Dimensi Fitur | Clean Acc | Clean TTA Acc | Clean AUC | Clean F1 | SimLive Acc | SimLive AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Small (IN-21k)** | Pure Vision Transformer (Global Attention) | 384 | 97.93% | **98.28%** | **0.9987** | **0.9827** | **97.24%** | 0.9944 |
| **Swin-Tiny (IN-22k)** | Hierarchical Shifted-Window Transformer | 768 | **98.28%** | 97.93% | 0.9977 | 0.9793 | 96.55% | **0.9951** |
| **ConvNeXt-Tiny (IN-22k)** | Modernized Pure-CNN | 768 | 97.24% | 97.59% | 0.9951 | 0.9758 | 96.21% | 0.9930 |
| **ResNet-50** | Deep Residual CNN | 2048 | 96.21% | 97.24% | 0.9983 | 0.9728 | 96.55% | 0.9906 |
| **MobileNetV3-Large** | Lightweight CNN | 1280 | 97.24% | 97.24% | 0.9940 | 0.9724 | 93.79% | 0.9871 |
| **DenseNet-121** | Dense Feature-Reuse CNN | 1024 | 97.93% | 96.90% | 0.9965 | 0.9689 | 96.55% | 0.9915 |
| **DINOv2-Small (LVD-142M)** | Self-Supervised Foundation ViT | 384 | 96.55% | 96.55% | 0.9956 | 0.9655 | 96.21% | 0.9882 |
| **EfficientNet-B0** | Compound-Scaled CNN | 1280 | 97.24% | 96.55% | 0.9963 | 0.9655 | 93.79% | 0.9779 |
| **Custom CNN (4-Block Conv2D)** | Scratch CNN | 128 | 93.45% | 93.45% | 0.9767 | 0.9338 | 86.55% | 0.9318 |
| **Classical ML Ensemble (SVM+ET+GB+LR)** | Classical ML (Non-NN) | 43 | 89.31% | 89.31% | 0.9395 | 0.8912 | 87.93% | 0.9395 |

### Metrik Model Produksi Aktif

1. **Deep Learning Terbaik — `ViT-Small` ([model_dl_terbaik_penataan_sepatu.pt](model_dl_terbaik_penataan_sepatu.pt), threshold optimal `0.55`)**:
   - **GroupCV Clean (2-View TTA)**: akurasi **`98.62%`**, F1-score `0.9861`, ROC AUC `0.9987`.
   - **GroupCV SimLive (`1280x720`)**: akurasi **`97.59%`**, F1-score `0.9761`, ROC AUC `0.9944`.
   - **ImageCV (`10-Fold StratifiedKFold`)**: akurasi `97.24%`.
   - Grafik evaluasi dan perbandingan tersimpan di [evaluasi_dl_terbaik.png](evaluasi_dl_terbaik.png) dan [komparasi_ml_vs_dl.png](komparasi_ml_vs_dl.png).

2. **Classical ML Terbaik — Weighted Soft Voting ([model_terbaik_penataan_sepatu.pkl](model_terbaik_penataan_sepatu.pkl), threshold optimal `0.48`)**:
   - **GroupCV Clean OOF**: akurasi **`89.31%`**, F1-score `0.8912`, ROC AUC `0.9395` (`berantakan`: precision `0.8859`, recall `0.9041`; `rapi`: precision `0.9007`, recall `0.8819`).
   - **GroupCV SimLive OOF**: akurasi **`87.93%`**, F1-score `0.8736`, ROC AUC `0.9395` (`berantakan`: precision `0.8535`, recall `0.9178`; `rapi`: precision `0.9098`, recall `0.8403`).
   - **ImageCV (`10-Fold StratifiedKFold`)**: akurasi `88.62%` (Clean, ROC AUC `0.9490`) dan `86.90%` (SimLive).
   - **Perbandingan dengan Model ML Lama (`24` fitur, threshold `0.44`) pada GroupCV**: Model lama hanya mencatat `83.25%` Clean (AUC `0.9204`) dan `70.94%` SimLive (AUC `0.7894`).
   - Akurasi tiap model dasar ML pada GroupCV Clean (`threshold=0.50`): SVM RBF `89.31%` (AUC `0.9472`), Gradient Boosting `84.48%` (AUC `0.9167`), Logistic Regression `83.45%` (AUC `0.9137`), Extra Trees `82.76%` (AUC `0.9132`).
   - Grafik evaluasi ML tersimpan di [evaluasi_model_augmentasi.png](evaluasi_model_augmentasi.png) dan [komparasi_evolusi_lengkap.png](komparasi_evolusi_lengkap.png).

---

## Struktur Direktori

```
image-classification-realtime/
├── esp32/
│   ├── shoe_sense_esp32s3.ino               # Firmware universal ESP32-CAM / ESP32-S3 CAM (Pull Mode)
│   ├── config.h                             # Pilihan board, AP/STA Wi-Fi, mDNS, UDP port 4210, pin LED/buzzer
│   └── camera_pins.h                        # Definisi pin kamera AI-Thinker, ESP32-S3 EYE, XIAO ESP32S3
├── frontend/                                # Source React 19, TypeScript, Vite, Tailwind CSS
│   ├── src/
│   │   ├── App.tsx                          # State utama, switcher mode (Upload/Kamera/ESP32) & engine (ML/DL)
│   │   ├── components/                      # Header, UploadZone, CameraZone, Esp32Zone, ResultCard, HumanBoxOverlay, HistoryStrip
│   │   ├── services/                        # REST API client (api.ts) dan pemutar alarm audio (sound.ts)
│   │   └── utils/                           # Utilitas frontend
│   └── package.json
├── app_upload_modern.py                     # Server Flask REST API (ML + DL + YOLO Gate + ESP32 Proxy) & penyaji React SPA
├── camo_kamera_hp.py                        # Aplikasi kamera desktop OpenCV + YOLO Gate + alarm audio
├── feature_extractor.py                     # Ekstraksi 43 fitur domain-invariant & normalisasi EXIF/center-crop
├── dl_model_utils.py                        # Arsitektur CustomCNN, MLPClassifierHead, loader & inferensi ViT-Small + TTA
├── human_presence_gate.py                   # YoloHumanDetector (kelas 'person') & state machine HumanExitGate
├── train_pipeline.py                        # Skrip training & evaluasi GroupCV model Classical ML
├── train_dl_pipeline.py                     # Skrip benchmark 10 metode & training ViT-Small DL terbaik
├── klasifikasi.ipynb                        # Notebook evaluasi pipeline 43 fitur
├── main.ipynb                               # Notebook eksperimen sebelumnya (48 fitur)
├── grayscale-converter.ipynb                # Notebook utilitas konversi grayscale
├── model_dl_terbaik_penataan_sepatu.pt      # Bundle offline model DL terbaik (ViT-Small + MLP Head)
├── model_terbaik_penataan_sepatu.pkl        # Bundle model ML aktif (43 fitur)
├── model_augmented_penataan_sepatu.pkl      # Salinan bundle model ML aktif
├── yolo11n.pt                               # Bobot YOLOv11 Nano untuk deteksi keberadaan manusia
├── hasil_ekstraksi_fitur_augmentasi.csv     # Cache 43 fitur ML (1.160 baris)
├── hasil_perbandingan_deep_learning.csv     # Tabel benchmark 10 metode (ML vs DL)
├── evaluasi_dl_terbaik.png                  # Threshold tuning, confusion matrix, dan ROC model ViT-Small
├── komparasi_ml_vs_dl.png                   # Grafik perbandingan Clean vs SimLive 10 metode
├── evaluasi_model_augmentasi.png            # Kurva threshold, confusion matrix, dan ROC model ML
├── komparasi_evolusi_lengkap.png            # Grafik perbandingan model ML lama vs baru
├── ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3  # Audio notifikasi tidak rapi
├── requirements.txt                         # Dependensi Python lengkap (lokal & notebook)
├── requirements.docker.txt                  # Dependensi Python minimal untuk container Docker
├── Dockerfile & docker-compose.yml          # Konfigurasi container (port host 8093 -> 5000)
├── jalankan_upload_foto.bat                 # Launcher Windows server web
├── jalankan_camo_hp.bat                     # Launcher Windows Camo Studio
└── README.md
```

> **Catatan**: Folder dataset `Citra/` (`rapi/` & `berantakan/`) dan hasil snapshot `tangkapan_kamera/` diabaikan oleh `.gitignore` sehingga tidak ikut tersimpan di repositori Git.

---

## Cara Menjalankan

### 1. Persiapan Lingkungan Python & Frontend

```bash
pip install -r requirements.txt

# Opsional jika ingin memodifikasi atau membangun ulang frontend:
cd frontend && npm install && npm run build && cd ..
```

### 2. Menjalankan Aplikasi Web (Upload Foto, Kamera Live, & ESP32-CAM)

```bash
py -3.13 app_upload_modern.py
```

Di Windows, server juga dapat dijalankan langsung lewat [jalankan_upload_foto.bat](jalankan_upload_foto.bat). Secara default aplikasi berjalan di `http://127.0.0.1:5000` (atau port tersedia berikutnya jika `5000` terpakai) dan otomatis melayani `frontend/dist`.

**Variabel lingkungan opsional untuk server web & YOLO Gate**:
- `HOST` (default `127.0.0.1`), `PORT` (default `5000`), `OPEN_BROWSER` (`1`/`0`)
- `SHOESENSE_YOLO_MODEL` (default `yolo11n.pt`)
- `SHOESENSE_YOLO_CONF` (default `0.25`)
- `SHOESENSE_YOLO_IMGSZ` (default `480`)

### 3. Menjalankan dengan Docker

```bash
docker compose up --build
```

Container `shoesense-ai` membangun frontend React 19 via `node:22-alpine`, menjalankan Flask + Gunicorn (`1` worker, `4` thread agar state `HumanExitGate` konsisten antar-request), dan memetakan port host **`8093`** ke port container **`5000`** (`http://localhost:8093`).

> **Catatan ESP32 di Docker**: Untuk auto-discovery UDP broadcast ESP32 (port `4210`) di Linux, aktifkan `network_mode: host` pada [docker-compose.yml](docker-compose.yml). Di Docker Desktop (Windows/macOS), hubungkan ESP32 langsung menggunakan alamat IP ESP32 (misalnya `http://192.168.x.x` atau `http://192.168.4.1`).

### 4. Setup Kamera ESP32-CAM / ESP32-S3 CAM ([esp32/](esp32/))

1. Buka [esp32/shoe_sense_esp32s3.ino](esp32/shoe_sense_esp32s3.ino) di Arduino IDE (gunakan board package resmi Espressif `esp32`).
2. Sesuaikan pilihan board kamera di [esp32/config.h](esp32/config.h) (`CAMERA_MODEL_AI_THINKER`, `CAMERA_MODEL_ESP32S3_EYE`, atau `CAMERA_MODEL_XIAO_ESP32S3`), lalu flash ke board satu kali.
3. Untuk menghubungkan ke Web UI:
   - Hubungkan laptop ke Wi-Fi Hotspot bawaan ESP32 (`ShoeSense-CAM`, password `shoesense`, IP tetap `http://192.168.4.1`), **atau** atur Wi-Fi ruangan via halaman web `http://192.168.4.1/` (tersimpan di NVS).
   - Buka tab **ESP32-CAM** di Web UI lalu klik **Cari Otomatis** (`UDP Broadcast :4210` + probe `192.168.4.1` dan `shoesense-cam.local`).

### 5. Menjalankan Aplikasi Desktop Camo Studio

```bash
py -3.13 camo_kamera_hp.py
```

Atau jalankan [jalankan_camo_hp.bat](jalankan_camo_hp.bat). Argumen CLI opsional:
- `-c` / `--cam-idx`: indeks kamera (misal `0`, `1`, `2`)
- `-d` / `--durasi-alarm`: durasi status tidak rapi sebelum alarm berbunyi (default `5.0` detik)
- `-a` / `--audio`: path file audio `.mp3` kustom
- `--no-human-gate`: nonaktifkan YOLO Human Exit-Trigger (kembali ke prediksi kontinu tiap frame)

Kontrol keyboard di jendela kamera:
- `SPACE`: bekukan frame (`freeze`) dan simpan snapshot ke `tangkapan_kamera/`
- `C`: toggle mode layar bersih (`Clear View`) / tampilkan HUD serta garis panduan area tengah `1:1`
- `+` / `-`: tambah atau kurangi durasi pemicu alarm saat status tidak rapi (`+1` / `-1` detik)
- `M` / `T`: mute/unmute atau tes suara notifikasi
- `TAB`: ganti indeks kamera
- `Q` / `ESC`: keluar

### 6. Melatih Ulang Model

Pastikan dataset asli berada di folder `Citra/rapi/` dan `Citra/berantakan/`:

```bash
# Melatih ulang model Classical ML (43 fitur) -> model_terbaik_penataan_sepatu.pkl
py -3.13 train_pipeline.py

# Mengevaluasi 10 kandidat & melatih ulang model Deep Learning terbaik (ViT-Small) -> model_dl_terbaik_penataan_sepatu.pt
py -3.13 train_dl_pipeline.py
```

---

## Ringkasan Endpoint REST API ([app_upload_modern.py](app_upload_modern.py))

| Endpoint | Metode | Fungsi |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Status server serta kesiapan modul ML, DL, dan YOLO Gate. |
| `/api/info` | `GET` | Metadata model ML & DL aktif, daftar 43 fitur, dan konfigurasi YOLO Gate. |
| `/predict` | `POST` | Klasifikasi gambar upload (`multipart/form-data` atau JSON base64) dengan parameter `method=dl\|ml` (blokir `409` jika ada manusia). |
| `/api/human-gate/evaluate` | `POST` | Evaluasi state `HumanExitGate` (`initial`, `idle`, `person_present`, `waiting_exit`) dan picu inferensi otomatis saat manusia selesai keluar frame. |
| `/api/human-gate/reset` | `POST` | Reset state `HumanExitGate` untuk `session_id` tertentu. |
| `/api/esp32/discover` | `GET`, `POST` | Cari perangkat ESP32-CAM via UDP broadcast (`4210`), `192.168.4.1`, dan `shoesense-cam.local`. |
| `/api/esp32/status` | `GET`, `POST` | Ambil status perangkat ESP32 (`GET {url}/status`). |
| `/api/esp32/capture` | `GET` | Proxy snapshot JPEG dari ESP32 (`{url}/capture`) bebas CORS. |
| `/api/esp32/led` | `GET`, `POST` | Kontrol LED/buzzer ESP32 (`state=on\|off\|messy\|clean`). |
| `/api/esp32/capture-predict` | `POST` | Ambil frame dari ESP32, cek YOLO Gate, klasifikasi (`ml`/`dl`), dan sinkronkan LED otomatis (`auto_led`). |
| `/audio/notif-tidak-rapi.mp3` | `GET` | Menyajikan berkas audio notifikasi alarm. |
| `/api/launch-camo` | `POST` | Meluncurkan [camo_kamera_hp.py](camo_kamera_hp.py) sebagai proses desktop terpisah. |
