import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Camera,
  VideoOff,
  RefreshCw,
  Play,
  Square,
  ExternalLink,
  Cpu,
  AlertTriangle,
} from 'lucide-react';
import { evaluateHumanGate, launchCamoApp, resetHumanGate } from '../services/api';
import { HumanBoxOverlay } from './HumanBoxOverlay';
import { useMonaAlarm } from '../hooks/useMonaAlarm';
import {
  AlarmStatusCard,
  AlarmDurationControl,
  AlarmAudioButtons,
} from './MonaAlarmPanel';
import type { PredictionResponse, ModelMethod, HumanGateState, HumanBoundingBox } from '../types';

interface CameraZoneProps {
  onCaptureFrame: (file: File) => Promise<void>;
  isLoading: boolean;
  onAutoScanResult?: (isRapi: boolean) => void;
  showToast: (message: string, type?: 'success' | 'error' | 'info') => void;
  latestResult?: PredictionResponse | null;
  modelMethod: ModelMethod;
}

export const CameraZone: React.FC<CameraZoneProps> = ({
  onCaptureFrame,
  isLoading,
  showToast,
  latestResult,
  modelMethod,
}) => {
  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [isAutoScan, setIsAutoScan] = useState<boolean>(false);
  const [scanGateState, setScanGateState] = useState<HumanGateState | 'analyzing'>('initial');
  const [isPersonDetected, setIsPersonDetected] = useState<boolean>(false);
  const [personCount, setPersonCount] = useState<number>(0);
  const [personBoxes, setPersonBoxes] = useState<HumanBoundingBox[]>([]);
  const [frameSize, setFrameSize] = useState<{ width: number; height: number }>({ width: 0, height: 0 });
  const [exitRemainingSec, setExitRemainingSec] = useState<number>(0);
  const [yoloError, setYoloError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const autoScanTimerRef = useRef<number | null>(null);
  const autoScanBusyRef = useRef<boolean>(false);
  const lastYoloErrorToastRef = useRef<number>(0);
  const [gateSessionId] = useState<string>(
    () => `web-camera-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );
  const resetGateNextRef = useRef<boolean>(true);

  const isHumanPresent =
    isCameraActive &&
    (isPersonDetected || personCount > 0 || scanGateState === 'person_present');
  const isGatePaused =
    isHumanPresent ||
    (isCameraActive &&
      isAutoScan &&
      (scanGateState === 'waiting_exit' || scanGateState === 'analyzing'));

  const alarm = useMonaAlarm({
    isActive: isCameraActive,
    isAutoScan,
    isHumanPresent,
    isGatePaused,
    showToast,
  });
  const {
    onScanPrediction: onAlarmScanPrediction,
    onHumanGateUpdate: onAlarmHumanGateUpdate,
    resetAlarm,
  } = alarm;

  // Sinkronisasi status deteksi saat ada hasil baru dari Jepret (Snapshot)
  useEffect(() => {
    if (latestResult) {
      onAlarmScanPrediction(latestResult.is_rapi);
    }
  }, [latestResult, onAlarmScanPrediction]);

  // Deteksi daftar kamera yang tersedia di perangkat
  const fetchDevices = useCallback(async () => {
    try {
      const allDevices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = allDevices.filter((d) => d.kind === 'videoinput');
      setDevices(videoDevices);
      if (videoDevices.length > 0 && !selectedDeviceId) {
        const camoDev = videoDevices.find((d) => d.label.toLowerCase().includes('camo'));
        setSelectedDeviceId(camoDev ? camoDev.deviceId : videoDevices[0].deviceId);
      }
    } catch {
      // Mengabaikan jika belum diizinkan
    }
  }, [selectedDeviceId]);

  useEffect(() => {
    fetchDevices();
  }, [fetchDevices]);

  // Menghentikan stream kamera (riwayat status & bar deteksi terakhir tetap dipertahankan)
  const stopCamera = useCallback(() => {
    if (autoScanTimerRef.current) {
      window.clearInterval(autoScanTimerRef.current);
      autoScanTimerRef.current = null;
    }
    setIsAutoScan(false);
    setScanGateState('initial');
    setIsPersonDetected(false);
    setPersonCount(0);
    setPersonBoxes([]);
    setExitRemainingSec(0);
    setYoloError(null);
    autoScanBusyRef.current = false;
    resetGateNextRef.current = true;
    void resetHumanGate(gateSessionId);
    resetAlarm();

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    showToast('Kamera dimatikan. Riwayat deteksi terakhir tetap tersimpan.', 'info');
  }, [showToast, gateSessionId, resetAlarm]);

  // Menyalakan stream kamera
  const startCamera = async (overrideDeviceId?: string) => {
    try {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }

      const targetDeviceId = overrideDeviceId ?? selectedDeviceId;
      const constraints: MediaStreamConstraints = {
        video: targetDeviceId
          ? { deviceId: { exact: targetDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }

      setIsCameraActive(true);
      resetGateNextRef.current = true;
      setScanGateState('initial');
      setIsPersonDetected(false);
      setPersonCount(0);
      setPersonBoxes([]);
      setExitRemainingSec(0);
      setYoloError(null);
      await fetchDevices();
      showToast('Kamera live berhasil diaktifkan!', 'success');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Gagal mengakses kamera.';
      showToast(`Error kamera: ${msg}. Pastikan izin kamera telah diberikan.`, 'error');
    }
  };

  // Bersihkan kamera saat unmount
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
      if (autoScanTimerRef.current) {
        window.clearInterval(autoScanTimerRef.current);
      }
    };
  }, []);

  // Fungsi capture satu frame dari video ke File JPEG
  const captureFrameToFile = useCallback((): File | null => {
    if (!videoRef.current || !canvasRef.current) return null;
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (video.videoWidth === 0 || video.videoHeight === 0) return null;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);

    const arr = dataUrl.split(',');
    const mime = arr[0].match(/:(.*?);/)?.[1] || 'image/jpeg';
    const bstr = atob(arr[1]);
    let n = bstr.length;
    const u8arr = new Uint8Array(n);
    while (n--) {
      u8arr[n] = bstr.charCodeAt(n);
    }
    return new File([u8arr], `kamera_${Date.now()}.jpg`, { type: mime });
  }, []);

  // Handler klik tombol manual "Jepret & Analisis"
  const handleManualCapture = async () => {
    if (isHumanPresent) {
      alarm.stopAudioNow();
      showToast('Manusia terdeteksi di kamera — klasifikasi dan suara ditunda hingga area kosong.', 'info');
      return;
    }
    const file = captureFrameToFile();
    if (!file) {
      showToast('Gagal menangkap frame kamera. Pastikan video aktif.', 'error');
      return;
    }
    await onCaptureFrame(file);
  };

  // Loop Deteksi Manusia YOLO (Kotak Bounding Box selalu aktif saat kamera menyala;
  // klasifikasi otomatis hanya dijalankan saat Auto-Scan aktif setelah manusia keluar)
  useEffect(() => {
    if (!isCameraActive) {
      if (autoScanTimerRef.current) {
        window.clearInterval(autoScanTimerRef.current);
        autoScanTimerRef.current = null;
      }
      autoScanBusyRef.current = false;
      resetGateNextRef.current = true;
      void resetHumanGate(gateSessionId);
      return;
    }

    if (!isAutoScan) {
      resetGateNextRef.current = true;
      void resetHumanGate(gateSessionId);
    }

    const intervalId = window.setInterval(async () => {
      if (isLoading || autoScanBusyRef.current) return;
      const file = captureFrameToFile();
      if (!file) return;

      autoScanBusyRef.current = true;
      const shouldReset = isAutoScan ? resetGateNextRef.current : false;
      if (isAutoScan) {
        resetGateNextRef.current = false;
      }

      try {
        const evalRes = await evaluateHumanGate(file, {
          sessionId: gateSessionId,
          method: modelMethod,
          autoClassify: isAutoScan,
          reset: shouldReset,
        });

        const humanNow = Boolean(
          evalRes.gate.person_detected ||
            evalRes.gate.person_count > 0 ||
            evalRes.gate.state === 'person_present'
        );
        const gateWaitingNow = isAutoScan && evalRes.gate.state === 'waiting_exit';

        setYoloError(null);
        setIsPersonDetected(Boolean(evalRes.gate.person_detected));
        setPersonCount(evalRes.gate.person_count);
        setPersonBoxes(evalRes.gate.boxes || []);
        setFrameSize({
          width: evalRes.gate.frame_width || 0,
          height: evalRes.gate.frame_height || 0,
        });
        setExitRemainingSec(evalRes.gate.exit_remaining_sec);
        setScanGateState(evalRes.gate.state);

        onAlarmHumanGateUpdate(humanNow, gateWaitingNow);

        if (isAutoScan && !humanNow && evalRes.predicted && evalRes.prediction) {
          onAlarmScanPrediction(evalRes.prediction.is_rapi);
        }
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Deteksi manusia YOLO gagal';
        setYoloError(msg);
        const now = Date.now();
        if (now - lastYoloErrorToastRef.current > 8000) {
          lastYoloErrorToastRef.current = now;
          showToast(
            `${msg}. Pastikan backend Python terbaru (py -3.14 app_upload_modern.py) sudah dijalankan ulang.`,
            'error'
          );
        }
      } finally {
        autoScanBusyRef.current = false;
      }
    }, 350);

    autoScanTimerRef.current = intervalId;
    return () => {
      window.clearInterval(intervalId);
    };
  }, [
    isAutoScan,
    isCameraActive,
    isLoading,
    captureFrameToFile,
    modelMethod,
    gateSessionId,
    showToast,
    onAlarmHumanGateUpdate,
    onAlarmScanPrediction,
  ]);

  // Meluncurkan aplikasi Camo Studio desktop (OpenCV)
  const handleLaunchDesktopCamo = async () => {
    showToast('Membuka aplikasi Camo Studio desktop...', 'info');
    try {
      const res = await launchCamoApp();
      if (res.success) {
        showToast('Jendela Camo Studio desktop berhasil dibuka!', 'success');
      } else {
        showToast('Gagal membuka Camo Studio desktop.', 'error');
      }
    } catch {
      showToast('Gagal menghubungi backend untuk membuka Camo Studio.', 'error');
    }
  };

  return (
    <section className="bg-white/80 backdrop-blur-xl border border-emerald-200/70 rounded-2xl shadow-emerald-soft p-5 sm:p-6 flex flex-col justify-between gap-5 h-full min-h-[460px]">
      {/* Hidden canvas for snapshotting */}
      <canvas ref={canvasRef} className="hidden" />

      <div className="flex flex-col gap-4">
        {/* Header Section */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-base font-bold text-emerald-950 flex items-center gap-2">
              <Camera className="w-5 h-5 text-emerald-600" />
              <span>Live Kamera Penataan Sepatu</span>
            </h2>
            <p className="text-xs text-emerald-900/65 mt-0.5">
              Layar kamera 100% jernih — Status deteksi dan kontrol berada di bawah.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
              <span
                className={`w-2 h-2 rounded-full ${
                  !isCameraActive
                    ? 'bg-slate-400'
                    : yoloError
                    ? 'bg-rose-500 animate-pulse'
                    : personCount > 0 || scanGateState === 'person_present'
                    ? 'bg-amber-500 animate-pulse'
                    : isAutoScan && scanGateState === 'waiting_exit'
                    ? 'bg-sky-500 animate-pulse'
                    : isAutoScan && scanGateState === 'idle'
                    ? 'bg-emerald-500'
                    : 'bg-emerald-500 animate-pulse'
                }`}
              />
              {!isCameraActive
                ? 'Kamera Mati'
                : yoloError
                ? 'YOLO Offline (Restart Backend)'
                : !isAutoScan
                ? personCount > 0
                  ? `Video Siaga • Manusia (${personCount})`
                  : 'Video Siaga • YOLO Aktif'
                : scanGateState === 'analyzing'
                ? 'Memindai AI...'
                : scanGateState === 'person_present'
                ? `Manusia Terdeteksi (${personCount}) • Tunda`
                : scanGateState === 'waiting_exit'
                ? `Manusia Keluar (${exitRemainingSec.toFixed(1)}s)...`
                : scanGateState === 'idle'
                ? 'YOLO Siaga (Kosong)'
                : 'YOLO Memeriksa Awal...'}
            </span>
          </div>
        </div>

        {/* =========================================================================
            VIEWPORT KAMERA UTAMA: 100% CLEAR (BERSIH DARI OVERLAY TEKS / BANNER)
            ========================================================================= */}
        <div className="relative w-full aspect-video sm:h-72 rounded-2xl overflow-hidden bg-white border-2 border-emerald-300/80 shadow-md flex items-center justify-center">
          {/* Video selalu ter-mount agar videoRef.current siap saat kamera pertama kali dinyalakan */}
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={isCameraActive ? 'w-full h-full object-cover rounded-xl' : 'hidden'}
          />
          {isCameraActive && (
            <HumanBoxOverlay
              boxes={personBoxes}
              frameWidth={frameSize.width}
              frameHeight={frameSize.height}
              fit="cover"
            />
          )}
          {!isCameraActive && (
            /* Tampilan Saat Kamera Belum Aktif */
            <div className="flex flex-col items-center justify-center gap-3 p-6 text-center">
              <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-emerald-100 to-teal-100 border border-emerald-200/80 text-emerald-700 flex items-center justify-center text-3xl shadow-sm">
                <Camera className="w-8 h-8" />
              </div>
              <div>
                <p className="text-sm sm:text-base font-semibold text-emerald-950">
                  Kamera Belum Dinyalakan
                </p>
                <p className="text-xs text-emerald-900/65 mt-1 max-w-sm">
                  Klik tombol di bawah untuk menyalakan video streaming kamera yang jernih dan bebas halangan.
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-center gap-2.5 mt-2">
                <button
                  type="button"
                  onClick={() => void startCamera()}
                  className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white font-semibold text-xs shadow-md shadow-emerald-600/30 transition flex items-center gap-2 cursor-pointer"
                >
                  <Camera className="w-4 h-4" />
                  <span>Nyalakan Kamera Web</span>
                </button>
                <button
                  type="button"
                  onClick={handleLaunchDesktopCamo}
                  className="px-4 py-2.5 rounded-xl bg-white hover:bg-emerald-50 text-emerald-800 hover:text-emerald-950 font-semibold text-xs border border-emerald-200 shadow-2xs transition flex items-center gap-1.5 cursor-pointer"
                  title="Buka aplikasi Camo Studio desktop dengan performa tinggi"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Buka Window Camo (60 FPS)</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {/* =========================================================================
            PANEL STATUS & BAR DETEKSI PROBABILITAS LIVE (SELALU TAMPIL DI BAWAH KAMERA)
            ========================================================================= */}
        <div className="flex flex-col gap-3">
          {/* 1. KARTU STATUS PENATAAN & BAR DETEKSI */}
          <AlarmStatusCard
            isActive={isCameraActive}
            lastScanStatus={alarm.lastScanStatus}
            lastScanTime={alarm.lastScanTime}
            isMuted={alarm.isMuted}
            isHumanPresent={isHumanPresent}
            alarmDuration={alarm.alarmDuration}
            displayTidakRapiDuration={alarm.displayTidakRapiDuration}
            displayIsAlarmPlaying={alarm.displayIsAlarmPlaying}
            isTriggered={alarm.isTriggered}
            countdownRatio={alarm.countdownRatio}
          />

          {/* 2. PENGATURAN KAMERA & DURASI ALARM */}
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 p-3 rounded-xl bg-emerald-50/50 border border-emerald-200/70 text-xs">
            {/* Dropdown Pilihan Kamera (Col 6) */}
            <div className="sm:col-span-6 flex items-center gap-2">
              <span className="font-semibold text-emerald-950 shrink-0">Sumber Kamera:</span>
              <select
                value={selectedDeviceId}
                onChange={(e) => {
                  const nextId = e.target.value;
                  setSelectedDeviceId(nextId);
                  if (isCameraActive) {
                    void startCamera(nextId);
                  }
                }}
                className="w-full bg-white border border-emerald-200 rounded-lg px-2.5 py-1.5 text-xs text-emerald-950 outline-none focus:ring-2 focus:ring-emerald-500/20 cursor-pointer"
              >
                {devices.map((d, idx) => (
                  <option key={d.deviceId || idx} value={d.deviceId}>
                    {d.label || `Kamera ${idx + 1}`}
                  </option>
                ))}
              </select>
            </div>

            {/* Pengaturan Durasi Alarm (Col 4) */}
            <div className="sm:col-span-4 flex items-center">
              <AlarmDurationControl
                alarmDuration={alarm.alarmDuration}
                onDecrease={alarm.decreaseAlarmDuration}
                onIncrease={alarm.increaseAlarmDuration}
              />
            </div>

            {/* Tombol Mute & Tes Suara (Col 2) */}
            <div className="sm:col-span-2">
              <AlarmAudioButtons
                isMuted={alarm.isMuted}
                isHumanPresent={isHumanPresent}
                onToggleMute={alarm.handleToggleMute}
                onTestAudio={alarm.handleTestAudio}
              />
            </div>
          </div>

          {/* 3. TOOLBAR TOMBOL KONTROL STREAMING */}
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            <button
              type="button"
              disabled={!isCameraActive}
              onClick={() => {
                const next = !isAutoScan;
                setIsAutoScan(next);
                resetGateNextRef.current = true;
                setScanGateState('initial');
                if (!next) {
                  setPersonCount(0);
                  setExitRemainingSec(0);
                }
              }}
              className={`py-2 px-3 rounded-xl font-semibold text-xs transition flex items-center justify-center gap-2 border cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                isAutoScan
                  ? 'bg-amber-500 hover:bg-amber-600 text-white border-amber-600 shadow-sm'
                  : 'bg-emerald-100/70 hover:bg-emerald-200/80 text-emerald-900 border-emerald-300/80'
              }`}
            >
              {isAutoScan ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isAutoScan ? 'Hentikan Auto-Scan' : 'Mulai Auto-Scan'}</span>
            </button>

            {isCameraActive ? (
              <button
                type="button"
                onClick={stopCamera}
                className="py-2 px-3 rounded-xl bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 hover:border-rose-300 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <VideoOff className="w-3.5 h-3.5" />
                <span>Matikan Kamera</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void startCamera()}
                className="py-2 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white border border-emerald-600 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer shadow-2xs"
              >
                <Camera className="w-3.5 h-3.5" />
                <span>Nyalakan Kamera</span>
              </button>
            )}

            <button
              type="button"
              onClick={handleLaunchDesktopCamo}
              className="col-span-2 sm:col-span-1 py-2 px-3 rounded-xl bg-white hover:bg-emerald-50 text-emerald-800 border border-emerald-200 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer"
              title="Buka jendela Camo Studio desktop untuk performa 60 FPS"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>Camo Desktop</span>
            </button>
          </div>
        </div>
      </div>

      {/* Tombol Utama: Jepret & Analisis AI */}
      <div className="pt-3 border-t border-emerald-100 mt-3">
        <button
          type="button"
          disabled={!isCameraActive || isLoading || isHumanPresent}
          onClick={handleManualCapture}
          className="w-full py-3.5 px-5 rounded-xl bg-gradient-to-r from-emerald-600 via-green-600 to-teal-500 hover:from-emerald-500 hover:via-green-500 hover:to-teal-400 active:scale-[0.99] text-white font-semibold text-sm shadow-md shadow-emerald-600/25 hover:shadow-emerald-glow transition-all duration-200 flex items-center justify-center gap-2.5 disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer"
        >
          {isLoading ? (
            <>
              <RefreshCw className="w-4 h-4 animate-spin" />
              <span>Menganalisis Susunan Sepatu...</span>
            </>
          ) : isHumanPresent ? (
            <>
              <AlertTriangle className="w-4 h-4" />
              <span>Manusia Terdeteksi • Klasifikasi &amp; Suara Ditunda</span>
            </>
          ) : (
            <>
              <Cpu className="w-4 h-4" />
              <span>📸 Jepret &amp; Klasifikasikan Sekarang</span>
            </>
          )}
        </button>
      </div>
    </section>
  );
};
