"""
================================================================================
KLASIFIKASI CITRA PENATAAN SEPATU MENGGUNAKAN CAMO STUDIO (KAMERA HP)
METODE: REGULARIZED WEIGHTED SOFT VOTING ENSEMBLE (43 FITUR DOMAIN-INVARIANT)
FITUR: LIVE REAL-TIME PROBABILITY + TEMPORAL SMOOTHING + NOTIFIKASI AUDIO ELEVENLABS
================================================================================
Aplikasi ini membaca stream langsung dari kamera HP melalui Camo Studio (Virtual Camera)
dengan sistem multithreading berkecepatan tinggi:
1. Video Preview Full 60 FPS (tanpa lag / patah-patah).
2. Live Tracking Probabilitas: Terus menghitung persentase secara real-time
   pada area ROI tengah (1:1 aspect-ratio-safe) agar tahan distorsi 16:9.
3. Temporal Smoothing (EMA): Menstabilkan fluktuasi noise sensor kamera agar
   angka akurasi tidak loncat-loncat saat objek diam (mulai dari frame pertama).
4. Notifikasi Audio Otomatis (ElevenLabs): Memutar suara notifikasi jika penataan
   sepatu terdeteksi TIDAK RAPI selama rentang waktu tertentu (default: 5 detik).
5. Durasi Pemicu Fleksibel: Rentang waktu dapat diatur secara live via tombol [+/-]
   maupun parameter command-line (--durasi).
6. Snapshot Kunci [SPACE]: Menjepret, membekukan hasil, dan menyimpan foto.

Kontrol Keyboard:
- [SPACE] : Kunci Hasil Jepretan (Freeze) / Buka Kembali Live Feed (Resume)
- [TAB]   : Beralih ke nomor indeks kamera lain (Camo Studio / Webcam)
- [+] / [=] : Menambah rentang waktu deteksi tidak rapi (+1 detik)
- [-] / [_] : Mengurangi rentang waktu deteksi tidak rapi (-1 detik, min 1 detik)
- [M]     : Toggle Mute / Unmute audio alarm notifikasi
- [T]     : Tes pemutaran suara notifikasi alarm langsung
- [Q/ESC] : Keluar dari aplikasi
================================================================================
"""

import os
import sys
import time
import threading
import argparse
import cv2
import joblib
import numpy as np
import soundfile as sf
import sounddevice as sd
from datetime import datetime

from feature_extractor import center_crop_square_resize, extract_43_features

# Path default file audio notifikasi
DEFAULT_AUDIO_FILENAME = 'ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3'

# ==============================================================================
# 1. MEMUAT BUNDLE MODEL WEIGHTED SOFT VOTING
# ==============================================================================
def load_extratrees_bundle(bundle_path='model_terbaik_penataan_sepatu.pkl'):
    if not os.path.exists(bundle_path):
        if os.path.exists('model_extratrees_penataan_sepatu.pkl'):
            bundle_path = 'model_extratrees_penataan_sepatu.pkl'
        else:
            print(f"[!] Error: File '{bundle_path}' tidak ditemukan.")
            sys.exit(1)
        
    print(f"[+] Memuat model klasifikasi dari '{bundle_path}'...")
    bundle = joblib.load(bundle_path)
    meta = bundle.get('metadata', {})
    name = meta.get('nama_model', bundle.get('method_name', 'Regularized Weighted Soft Voting (SVM:2, ET:2, GB:1.5, LR:1)'))
    acc = bundle.get('accuracy', bundle.get('accuracy_cv', 0.8931))
    auc = bundle.get('roc_auc', 0.9395)
    cols = bundle.get('fitur_cols', [])
    th = bundle.get('optimal_threshold', 0.48)
    print(f"[+] Metode Aktif : {name}")
    print(f"[+] Total Fitur  : {len(cols)} Fitur Domain-Invariant (HSV, GLCM Multi-Arah, Edge, HOG, Hough, Bentuk, SIFT)")
    print(f"[+] Akurasi CV   : {acc:.2%} (GroupCV) | ROC AUC: {auc:.4f} | Threshold: {th:.2f}")
    return bundle

# ==============================================================================
# 2. EKSTRAKSI 43 FITUR DOMAIN-INVARIANT (SHARED MODULE feature_extractor.py)
# ==============================================================================
def extract_features_for_camo(img_bgr, fitur_cols=None, kmeans_bovw=None):
    return extract_43_features(img_bgr, fitur_cols=fitur_cols)

# Alias kompatibilitas
extract_24_features = extract_features_for_camo
extract_48_features = extract_features_for_camo

# ==============================================================================
# 2B. DETEKTOR PERUBAHAN CITRA & SETTLE DELAY (HEMAT CPU SAAT STATIS)
# ==============================================================================
def extract_roi_signature_64(img_bgr: np.ndarray) -> np.ndarray:
    """Ekstrak signature 64x64 grayscale halus dari area ROI 1:1 tengah frame."""
    roi_64 = center_crop_square_resize(img_bgr, size=64)
    gray = cv2.cvtColor(roi_64, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


class MotionSettleGate:
    """
    Gerbang deteksi perubahan citra berbasis pola:
    Initial -> Idle <-> Moving -> Settling -> 1x Inference -> Idle.
    """

    def __init__(
        self,
        pixel_diff_threshold: int = 18,
        changed_ratio_threshold: float = 0.025,
        settle_sec: float = 0.6,
        heartbeat_sec: float = 45.0,
    ):
        self.pixel_diff_threshold = int(pixel_diff_threshold)
        self.changed_ratio_threshold = float(changed_ratio_threshold)
        self.settle_sec = float(settle_sec)
        self.heartbeat_sec = float(heartbeat_sec)
        self.reference_sig: np.ndarray | None = None
        self.prev_sig: np.ndarray | None = None
        self.stable_since: float | None = None
        self.last_predicted_at: float = 0.0
        self.state: str = "initial"

    def reset(self) -> None:
        self.reference_sig = None
        self.prev_sig = None
        self.stable_since = None
        self.last_predicted_at = 0.0
        self.state = "initial"

    def mark_predicted(self, signature: np.ndarray | None, now: float | None = None) -> None:
        if now is None:
            now = time.time()
        if signature is not None:
            self.reference_sig = signature
            self.prev_sig = signature
        self.stable_since = None
        self.last_predicted_at = now
        self.state = "idle"

    def _changed_ratio(self, sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        diff = cv2.absdiff(sig_a, sig_b)
        return float(np.mean(diff > self.pixel_diff_threshold))

    def evaluate(self, frame_bgr: np.ndarray, now: float | None = None):
        if now is None:
            now = time.time()
        sig = extract_roi_signature_64(frame_bgr)

        if self.reference_sig is None:
            self.prev_sig = sig
            self.state = "initial"
            return True, "initial", 1.0, sig

        change_from_ref = self._changed_ratio(sig, self.reference_sig)
        change_from_prev = (
            self._changed_ratio(sig, self.prev_sig)
            if self.prev_sig is not None
            else change_from_ref
        )
        self.prev_sig = sig

        if change_from_prev > self.changed_ratio_threshold:
            self.stable_since = None
            self.state = "moving"
            return False, "moving", change_from_ref, sig

        if change_from_ref > self.changed_ratio_threshold:
            if self.stable_since is None:
                self.stable_since = now
            self.state = "settling"
            settled = (now - self.stable_since) >= self.settle_sec
            return settled, "settling", change_from_ref, sig

        self.stable_since = None
        self.state = "idle"

        if (
            self.heartbeat_sec > 0
            and self.last_predicted_at > 0
            and (now - self.last_predicted_at) >= self.heartbeat_sec
        ):
            return True, "idle", change_from_ref, sig

        return False, "idle", change_from_ref, sig


# ==============================================================================
# 3. DETEKSI KAMERA SISTEM
# ==============================================================================
def find_available_cameras():
    cams = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cams.append((idx, w, h))
            cap.release()
    return cams

# ==============================================================================
# 4. ENGINE NOTIFIKASI AUDIO (ELEVENLABS VOICE ALERT)
# ==============================================================================
class AudioAlarmNotifier:
    """
    Pengelola pemutaran audio notifikasi berbasis background thread non-blocking.
    Mendukung kontrol mute, status pemutaran, dan pencegahan overlap audio.
    """
    def __init__(self, audio_path=None):
        if audio_path is None or not os.path.exists(audio_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(base_dir, DEFAULT_AUDIO_FILENAME)
            if os.path.exists(candidate):
                audio_path = candidate
            else:
                audio_path = DEFAULT_AUDIO_FILENAME

        self.audio_path = audio_path
        self.data = None
        self.fs = 44100
        self.duration = 0.0
        self.is_loaded = False
        self.is_playing = False
        self.is_muted = False
        self._lock = threading.Lock()
        self.load_audio()

    def load_audio(self):
        try:
            if os.path.exists(self.audio_path):
                self.data, self.fs = sf.read(self.audio_path)
                self.duration = len(self.data) / float(self.fs)
                self.is_loaded = True
                print(f"[+] Audio Notifikasi Berhasil Dimuat: '{os.path.basename(self.audio_path)}' ({self.duration:.2f} detik)")
            else:
                print(f"[!] Warning: File audio notifikasi tidak ditemukan di '{self.audio_path}'")
        except Exception as e:
            print(f"[!] Gagal memuat file audio: {e}")

    def play_async(self):
        """Memutar audio notifikasi secara asynchronous di thread terpisah."""
        if self.is_muted or not self.is_loaded:
            return False
        with self._lock:
            if self.is_playing:
                return False
            self.is_playing = True

        def _worker():
            try:
                sd.play(self.data, self.fs)
                sd.wait()
            except Exception as e:
                print(f"[!] Error saat pemutaran audio: {e}")
            finally:
                with self._lock:
                    self.is_playing = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True

    def stop(self):
        """Menghentikan pemutaran audio segera."""
        try:
            sd.stop()
        except Exception:
            pass
        with self._lock:
            self.is_playing = False

    def toggle_mute(self):
        self.is_muted = not self.is_muted
        if self.is_muted:
            self.stop()
        return self.is_muted


# ==============================================================================
# 5. APLIKASI UTAMA LIVE TRACKING, AUDIO ALARM & SNAPSHOT
# ==============================================================================
def run_camo_app(default_cam_idx=None, initial_alarm_duration=5.0, audio_path=None, use_motion_gate=True):
    os.makedirs('tangkapan_kamera', exist_ok=True)
    bundle = load_extratrees_bundle()
    
    model = bundle['model']
    scaler = bundle['scaler']
    fitur_cols = bundle['fitur_cols']
    optimal_th = float(bundle.get('optimal_threshold', 0.48))
    
    # Inisialisasi engine notifikasi audio ElevenLabs
    audio_notifier = AudioAlarmNotifier(audio_path)
    alarm_duration_sec = max(1.0, float(initial_alarm_duration))
    min_duration = 1.0
    max_duration = 60.0
    
    # State tracking durasi tidak rapi
    tidak_rapi_start_time = None
    alarm_triggered = False
    last_alarm_time = 0.0
    repeat_cooldown = 2.5 # Jeda (detik) sebelum memutar ulang suara jika masih tetap tidak rapi
    
    print("\n[+] Mendeteksi kamera pada sistem...")
    available_cams = find_available_cameras()
    if not available_cams:
        print("[!] Tidak ada kamera yang terdeteksi! Pastikan Camo Studio sudah terhubung.")
        return
        
    print("[+] Daftar Kamera Tersedia:")
    camo_candidate = 0
    for idx, w, h in available_cams:
        label = "Camo Studio (HD)" if (w >= 1280 or h >= 720) else "Kamera Standar"
        print(f"    - Index [{idx}] : {w}x{h} ({label})")
        if w >= 1280 and default_cam_idx is None:
            camo_candidate = idx
            
    if default_cam_idx is not None:
        cam_idx = default_cam_idx
    else:
        cam_idx = camo_candidate
        
    print(f"\n[+] Membuka kamera Index [{cam_idx}] (Camo Studio)...")
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print(f"[!] GAGAL membuka kamera Index {cam_idx}. Beralih ke index 0...")
        cam_idx = 0
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("[!] Gagal membuka kamera. Periksa koneksi Camo Studio.")
            return

    win_name = "Klasifikasi Penataan Sepatu - Camo Studio (Live + Audio Alarm)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1080, 720)
    
    # --------------------------------------------------------------------------
    # THREADING BACKGROUND WORKER UNTUK PREDIKSI REAL-TIME TANPA LAG
    # --------------------------------------------------------------------------
    lock = threading.Lock()
    latest_frame = None
    is_running = True
    
    # Status Live Sharing Variables
    has_first_prediction = False
    live_raw_prob_rapi = 0.5
    live_smooth_prob_rapi = 0.5
    live_latency = 0.0
    live_scan_state = "initial" if use_motion_gate else "live"
    alpha_smoothing = 0.35 # Bobot Exponential Moving Average (untuk mode kontinu --no-motion-gate)
    motion_gate = MotionSettleGate(
        pixel_diff_threshold=18,
        changed_ratio_threshold=0.025,
        settle_sec=0.6,
        heartbeat_sec=45.0,
    )

    # Variabel Snapshot [SPACE] & Tampilan Bersih [C]
    is_frozen = False
    is_clean_view = False
    frozen_frame = None
    frozen_header = ""
    frozen_detail = ""
    frozen_color = (0, 200, 0)
    
    def live_predictor_worker():
        nonlocal has_first_prediction, live_raw_prob_rapi, live_smooth_prob_rapi, live_latency, live_scan_state
        while is_running:
            frame_to_process = None
            frozen_now = False
            with lock:
                frozen_now = is_frozen
                if not frozen_now and latest_frame is not None:
                    frame_to_process = latest_frame.copy()
                    
            if frame_to_process is not None:
                sig = None
                should_predict = True
                if use_motion_gate:
                    with lock:
                        should_predict, scan_state, _, sig = motion_gate.evaluate(frame_to_process, time.time())
                        live_scan_state = scan_state

                if should_predict:
                    if use_motion_gate:
                        with lock:
                            live_scan_state = "analyzing"
                    t0 = time.time()
                    try:
                        # Ekstraksi 43 Fitur Domain-Invariant pada ROI 1:1 Tengah Frame
                        x_vec, _ = extract_43_features(frame_to_process, fitur_cols)
                        x_scaled = scaler.transform(x_vec)
                        raw_prob = float(model.predict_proba(x_scaled)[0, 1])
                        dur = time.time() - t0
                        
                        with lock:
                            live_raw_prob_rapi = raw_prob
                            if use_motion_gate or not has_first_prediction:
                                # Pada mode motion-gate, hasil tiap perubahan stabil dipakai langsung agar tidak tertahan EMA frame lama
                                live_smooth_prob_rapi = raw_prob
                                has_first_prediction = True
                            else:
                                live_smooth_prob_rapi = (alpha_smoothing * raw_prob) + ((1.0 - alpha_smoothing) * live_smooth_prob_rapi)
                            live_latency = dur
                            if use_motion_gate:
                                motion_gate.mark_predicted(sig, time.time())
                                live_scan_state = "idle"
                    except Exception as e:
                        if not hasattr(live_predictor_worker, '_has_printed_err'):
                            print(f"[!] Warning di live predictor: {e}")
                            live_predictor_worker._has_printed_err = True
                    
            time.sleep(0.10 if use_motion_gate else 0.08)

    pred_thread = threading.Thread(target=live_predictor_worker, daemon=True)
    pred_thread.start()
    
    print("\n" + "=" * 78)
    print(" 👟 SISTEM DETEKSI PENATAAN SEPATU LIVE AKTIF:")
    print("   - Persentase & Klasifikasi dihitung secara LIVE REAL-TIME.")
    print(f"   - Notifikasi Audio Otomatis : AKTIF (Ambang: {alarm_duration_sec:.1f} detik tidak rapi)")
    print("   - Tombol [C]       : Toggle Mode Layar Bersih (Clear View / Sembunyikan HUD)")
    print("   - Tombol [+] / [=] : Tambah rentang waktu pemicu alarm (+1 detik)")
    print("   - Tombol [-] / [_] : Kurangi rentang waktu pemicu alarm (-1 detik)")
    print("   - Tombol [M]       : Mute / Unmute notifikasi suara alarm")
    print("   - Tombol [T]       : Tes putar suara notifikasi sekarang")
    print("   - Tombol [SPACE]   : Kunci Jepretan (Freeze) & Simpan Foto")
    print("   - Tombol [TAB]     : Beralih ke kamera lain")
    print("   - Tombol [Q / ESC] : Keluar")
    print("=" * 78 + "\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
            
        with lock:
            latest_frame = frame
            curr_ready = has_first_prediction
            curr_smooth_prob = live_smooth_prob_rapi
            curr_raw_prob = live_raw_prob_rapi
            curr_latency = live_latency
            curr_scan_state = live_scan_state

        # Evaluasi Status Klasifikasi (mulai setelah frame pertama diprediksi)
        curr_is_rapi = True if not curr_ready else (curr_smooth_prob >= optimal_th)
        now = time.time()
        
        # ----------------------------------------------------------------------
        # LOGIKA PERHITUNGAN DURASI TIDAK RAPI & PEMICU SUARA ALARM
        # ----------------------------------------------------------------------
        if curr_ready and not is_frozen:
            if not curr_is_rapi:
                # Kondisi: PENATAAN TIDAK RAPI (BERANTAKAN)
                if tidak_rapi_start_time is None:
                    tidak_rapi_start_time = now
                
                elapsed_tidak_rapi = now - tidak_rapi_start_time
                
                if elapsed_tidak_rapi >= alarm_duration_sec:
                    if not alarm_triggered:
                        alarm_triggered = True
                        last_alarm_time = now
                        played = audio_notifier.play_async()
                        if played:
                            print(f"\n[🚨 ALARM AUDIO] Sepatu terdeteksi TIDAK RAPI selama {elapsed_tidak_rapi:.1f}s (>= {alarm_duration_sec:.1f}s)!")
                            print(f"    Memutar suara notifikasi: '{os.path.basename(audio_notifier.audio_path)}'")
                    else:
                        # Jika kondisi berantakan terus berlanjut dan audio sebelumnya telah selesai + cooldown
                        if (not audio_notifier.is_playing) and (now - last_alarm_time >= (audio_notifier.duration + repeat_cooldown)):
                            last_alarm_time = now
                            audio_notifier.play_async()
                            print(f"[🚨 REMINDER] Sepatu masih TIDAK RAPI ({elapsed_tidak_rapi:.1f}s). Mengulang notifikasi...")
            else:
                # Kondisi: PENATAAN KEMBALI RAPI
                if tidak_rapi_start_time is not None:
                    if alarm_triggered:
                        print(f"\n[✅ NORMAL] Penataan sepatu kembali RAPI! Alarm notifikasi direset.")
                        audio_notifier.stop()
                    tidak_rapi_start_time = None
                    alarm_triggered = False

        # ----------------------------------------------------------------------
        # EVENT KEYBOARD CONTROLS
        # ----------------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), ord('Q'), 27]: # Q or ESC
            break
        elif key == 9: # TAB -> Ganti kamera
            cap.release()
            cam_idx = (cam_idx + 1) % len(available_cams)
            print(f"[+] Beralih ke Kamera Index [{cam_idx}]...")
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            with lock:
                motion_gate.reset()
                live_scan_state = "initial" if use_motion_gate else "live"
            continue
        elif key == 32: # SPACE -> Toggle Freeze / Snapshot
            with lock:
                is_frozen = not is_frozen
                if not is_frozen and use_motion_gate:
                    motion_gate.reset()
                    live_scan_state = "initial"
            if is_frozen:
                frozen_frame = frame.copy()
                snap_is_rapi = curr_smooth_prob >= optimal_th
                snap_conf = (curr_smooth_prob if snap_is_rapi else (1.0 - curr_smooth_prob)) * 100
                snap_label = "PENATAAN RAPI" if snap_is_rapi else "PENATAAN BERANTAKAN"
                frozen_color = (0, 220, 0) if snap_is_rapi else (0, 0, 240)
                
                frozen_header = f"📸 [HASIL DIKUNCI] {snap_label} ({snap_conf:.1f}%)"
                frozen_detail = f"Prob Rapi: {curr_smooth_prob:.1%} | Prob Berantakan: {(1-curr_smooth_prob):.1%} | Th: {optimal_th:.2f}"
                
                fname = f"tangkapan_kamera/jepret_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(fname, frozen_frame)
                print(f"[+] {frozen_header}")
                print(f"    Tersimpan ke: {fname}")
            else:
                print("[+] Mode Live Streaming dilanjutkan...")
        elif key in [ord('c'), ord('C')]: # Toggle Clear View (Layar Bersih)
            is_clean_view = not is_clean_view
            v_status = "LAYAR BERSIH (CLEAR VIEW - Tanpa HUD)" if is_clean_view else "LENGKAP (FULL HUD AKTIF)"
            print(f"[+] Tampilan Kamera: {v_status}")
        elif key in [ord('+'), ord('='), 171, 107]: # Tambah durasi (+1 detik)
            alarm_duration_sec = min(max_duration, alarm_duration_sec + 1.0)
            print(f"[+] Durasi Pemicu Alarm Ditambah: {alarm_duration_sec:.1f} detik")
        elif key in [ord('-'), ord('_'), 173, 109]: # Kurangi durasi (-1 detik)
            alarm_duration_sec = max(min_duration, alarm_duration_sec - 1.0)
            print(f"[-] Durasi Pemicu Alarm Dikurangi: {alarm_duration_sec:.1f} detik")
        elif key in [ord('m'), ord('M')]: # Toggle Mute
            is_muted = audio_notifier.toggle_mute()
            status_txt = "DIMATIKAN (MUTE)" if is_muted else "DIAKTIFKAN (UNMUTE)"
            print(f"[🔔] Status Notifikasi Suara: {status_txt}")
        elif key in [ord('t'), ord('T')]: # Tes Pemutaran Suara
            print(f"[🔊] Menguji coba pemutaran audio notifikasi: '{os.path.basename(audio_notifier.audio_path)}'...")
            audio_notifier.play_async()

        # ----------------------------------------------------------------------
        # RENDERING HUD PADA DISPLAY
        # ----------------------------------------------------------------------
        display_frame = frozen_frame.copy() if is_frozen else frame.copy()
        h, w, _ = display_frame.shape

        if not is_clean_view:
            # Panduan sudut area analisis ROI 1:1 di tengah frame (sesuai center-crop model)
            roi_side = min(h, w)
            rx0 = (w - roi_side) // 2
            ry0 = max(130, (h - roi_side) // 2)
            rx1 = rx0 + roi_side
            ry1 = min(h - 40, (h + roi_side) // 2)
            guide_col = (0, 210, 140) if curr_is_rapi else (0, 130, 255)
            b_len = 24
            for (px, py, sx, sy) in [
                (rx0, ry0, 1, 1), (rx1, ry0, -1, 1),
                (rx0, ry1, 1, -1), (rx1, ry1, -1, -1),
            ]:
                cv2.line(display_frame, (px, py), (px + sx * b_len, py), guide_col, 2)
                cv2.line(display_frame, (px, py), (px, py + sy * b_len), guide_col, 2)

            # Banner Transparan Atas (HUD) - Tinggi 125 piksel
            hud_h = 125
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, hud_h), (14, 14, 18), -1)
            cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)
            
            if is_frozen:
                # Tampilan Saat Terkunci (Snapshot Mode)
                cv2.putText(display_frame, frozen_header, (20, 42), cv2.FONT_HERSHEY_DUPLEX, 1.05, frozen_color, 2)
                cv2.putText(display_frame, frozen_detail, (22, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1)
                cv2.putText(display_frame, f"[FOTO DIKUNCI & TERSIMPAN] - TEKAN [SPACE] UNTUK KEMBALI LIVE", (w - 630, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 255), 1)
                cv2.putText(display_frame, f"ALARM AUDIO: DIJEDA SEMENTARA | Rentang Target: {alarm_duration_sec:.1f}s", (22, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
            else:
                # Tampilan Saat Live Scanning
                live_is_rapi = curr_smooth_prob >= optimal_th
                live_conf = (curr_smooth_prob if live_is_rapi else (1.0 - curr_smooth_prob)) * 100
                live_color = (0, 220, 0) if live_is_rapi else (0, 0, 240)
                live_label = "PENATAAN RAPI" if live_is_rapi else "PENATAAN BERANTAKAN"
                
                scan_state_map = {
                    "initial": "INIT",
                    "idle": "IDLE (Hemat CPU)",
                    "moving": "GERAKAN",
                    "settling": "TUNGGU STABIL",
                    "analyzing": "ANALISIS AI",
                    "live": "KONTINU",
                }
                scan_tag = scan_state_map.get(curr_scan_state, curr_scan_state.upper())
                header_text = f"LIVE: {live_label} ({live_conf:.1f}%)"
                sub_text = f"Rapi: {curr_smooth_prob:.1%} | Berantakan: {(1-curr_smooth_prob):.1%} | Th: {optimal_th:.2f} | Lat: {curr_latency:.2f}s | {scan_tag}"
                
                # Baris 1: Status Utama & Titik Deteksi
                cv2.circle(display_frame, (35, 38), 10, live_color, -1)
                cv2.putText(display_frame, header_text, (55, 45), cv2.FONT_HERSHEY_DUPLEX, 0.95, live_color, 2)
                
                # Baris 2: Detail Probabilitas
                cv2.putText(display_frame, sub_text, (25, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1)
                
                # Baris 3: Widget Status Alarm Audio & Countdown Timer
                if audio_notifier.is_muted:
                    alarm_hud_text = f"[ALARM MUTE] Suara dinonaktifkan. Tekan [M] untuk mengaktifkan | Target: {alarm_duration_sec:.1f}s"
                    cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1)
                elif live_is_rapi:
                    alarm_hud_text = f"[ALARM SIAGA] Pemicu: {alarm_duration_sec:.1f}s tidak rapi | Status: RAPI (Aman)"
                    cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 180), 1)
                else:
                    # Keadaan TIDAK RAPI: Hitung sisa waktu dan visualisasikan progress bar
                    elapsed = (now - tidak_rapi_start_time) if tidak_rapi_start_time else 0.0
                    if elapsed < alarm_duration_sec:
                        sisa = max(0.0, alarm_duration_sec - elapsed)
                        alarm_hud_text = f"[PERINGATAN] Tidak Rapi: {elapsed:.1f}s / {alarm_duration_sec:.1f}s -> Audio aktif dalam {sisa:.1f}s!"
                        cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 190, 255), 1)
                        
                        # Mini Progress Bar Countdown
                        pbar_w, pbar_h = 240, 10
                        pbar_x, pbar_y = w - pbar_w - 25, 98
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (40, 40, 45), -1)
                        ratio = min(1.0, elapsed / alarm_duration_sec)
                        fill_w = int(pbar_w * ratio)
                        # Transisi warna: Kuning -> Oranye/Merah
                        bar_b = int(255 * (1.0 - ratio))
                        bar_g = int(180 * (1.0 - ratio * 0.7))
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + fill_w, pbar_y + pbar_h), (0, bar_g, 255), -1)
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (100, 100, 100), 1)
                    else:
                        # Ambang Waktu Tercapai: ALARM AKTIF & BERSUARA
                        blink = (int(now * 3) % 2) == 0
                        alert_color = (0, 0, 255) if blink else (0, 140, 255)
                        audio_state_txt = "MEMUTAR SUARA NOTIFIKASI..." if audio_notifier.is_playing else "MENUNGGU PEMBERSIHAN..."
                        alarm_hud_text = f"[ALARM AKTIF!] Sepatu Tidak Rapi >= {alarm_duration_sec:.1f}s | {audio_state_txt}"
                        cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_DUPLEX, 0.52, alert_color, 2)
                
                # Bar Visual Live Probabilitas di Kanan Atas
                bar_w, bar_h = 240, 18
                bar_x, bar_y = w - bar_w - 25, 28
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), 1)
                fill_w = int(bar_w * curr_smooth_prob)
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), live_color, -1)
                # Garis Ambang Batas (Threshold)
                th_x = int(bar_x + bar_w * optimal_th)
                cv2.line(display_frame, (th_x, bar_y - 4), (th_x, bar_y + bar_h + 4), (255, 255, 255), 2)
                cv2.putText(display_frame, f"Rapi: {curr_smooth_prob*100:.0f}%", (bar_x, bar_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)
                cv2.putText(display_frame, f"Th: {optimal_th:.2f}", (th_x - 18, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

            # Banner Bawah (Footer Kontrol)
            cv2.rectangle(display_frame, (0, h - 35), (w, h), (14, 14, 18), -1)
            mode_str = "STATUS: TERKUNCI" if is_frozen else "STATUS: LIVE"
            footer_txt = f"{mode_str} | [C] Layar Bersih | [SPACE] Jepret | [TAB] Cam | [+/-] Alarm ({alarm_duration_sec:.0f}s) | [M] Mute | [Q] Keluar"
            cv2.putText(display_frame, footer_txt, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 215, 215), 1)
        else:
            # MODE CLEAR VIEW: Layar 100% bersih tanpa banner penutup yang menghalangi sepatu
            # Hanya tampilkan baris indikator minimalis transparan di paling bawah
            live_is_rapi = curr_smooth_prob >= optimal_th
            badge_color = (0, 220, 0) if live_is_rapi else (0, 0, 240)
            status_word = "RAPI" if live_is_rapi else "BERANTAKAN"
            cv2.circle(display_frame, (20, h - 16), 7, badge_color, -1)
            clear_info = f"[CLEAR VIEW] Status: {status_word} ({curr_smooth_prob*100:.0f}%) | Tekan [C] untuk tampilkan HUD penuh | [Q] Keluar"
            cv2.putText(display_frame, clear_info, (35, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        
        cv2.imshow(win_name, display_frame)
        
    is_running = False
    audio_notifier.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("[+] Aplikasi Camo Studio ditutup.")

# ==============================================================================
# 6. ENTRY POINT DENGAN PARSER PARAMETER COMMAND-LINE
# ==============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ShoeSense AI - Klasifikasi Penataan Sepatu Camo Studio dengan Alarm Audio")
    parser.add_argument('kamera', nargs='?', default=None, type=int, help="Index kamera (opsional)")
    parser.add_argument('durasi', nargs='?', default=None, type=float, help="Durasi deteksi tidak rapi dalam detik (opsional, default: 5.0)")
    parser.add_argument('-c', '--cam-idx', type=int, default=None, help="Index nomor kamera (misal 0, 1, 2)")
    parser.add_argument('-d', '--durasi-alarm', type=float, default=5.0, help="Rentang waktu deteksi tidak rapi sebelum alarm berbunyi (default: 5.0 detik)")
    parser.add_argument('-a', '--audio', type=str, default=None, help="Path ke file audio notifikasi mp3 kustom")
    parser.add_argument('--no-motion-gate', action='store_true', help="Nonaktifkan filter perubahan citra (prediksi kontinu tiap frame)")
    
    args, unknown = parser.parse_known_args()
    
    cam_index = args.cam_idx if args.cam_idx is not None else args.kamera
    durasi_alarm = args.durasi if args.durasi is not None else args.durasi_alarm
    
    run_camo_app(
        default_cam_idx=cam_index,
        initial_alarm_duration=durasi_alarm,
        audio_path=args.audio,
        use_motion_gate=not args.no_motion_gate,
    )
