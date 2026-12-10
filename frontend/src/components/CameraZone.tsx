import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Camera,
  VideoOff,
  RefreshCw,
  Play,
  Square,
  Volume2,
  VolumeX,
  Sliders,
  ExternalLink,
  Cpu,
  AlertTriangle,
  CheckCircle2,
  Music,
} from 'lucide-react';
import { evaluateHumanGate, launchCamoApp, resetHumanGate } from '../services/api';
import { HumanBoxOverlay } from './HumanBoxOverlay';
import {
  playAlertAudio,
  stopAlertAudio,
  setAlertAudioMuted,
  isAlertAudioPlaying,
} from '../services/sound';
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
  const [alarmDuration, setAlarmDuration] = useState<number>(5.0); // Default 5 detik
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [tidakRapiDuration, setTidakRapiDuration] = useState<number>(0);
  const [isAlarmPlaying, setIsAlarmPlaying] = useState<boolean>(false);
  const [lastScanStatus, setLastScanStatus] = useState<'rapi' | 'berantakan' | null>(null);
  const [lastScanTime, setLastScanTime] = useState<string | null>(null);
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
  const unorganizedStartRef = useRef<number | null>(null);
  const hasTriggeredAlarmRef = useRef<boolean>(false);
  const alarmStartedAtRef = useRef<number>(0);

  const isHumanPresent =
    isCameraActive &&
    (isPersonDetected || personCount > 0 || scanGateState === 'person_present');
  const isGatePaused =
    isHumanPresent ||
    (isCameraActive &&
      isAutoScan &&
      (scanGateState === 'waiting_exit' || scanGateState === 'analyzing'));

  const isHumanPresentRef = useRef<boolean>(false);
  useEffect(() => {
    isHumanPresentRef.current = isHumanPresent;
  }, [isHumanPresent]);

  // Sinkronisasi status deteksi saat ada hasil baru dari Jepret (Snapshot)
  useEffect(() => {
    if (latestResult) {
      setLastScanStatus(latestResult.is_rapi ? 'rapi' : 'berantakan');
      setLastScanTime(new Date().toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
      if (latestResult.is_rapi || isHumanPresentRef.current) {
        unorganizedStartRef.current = null;
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        setTidakRapiDuration(0);
        setIsAlarmPlaying(false);
        stopAlertAudio();
      } else {
        // Jika saat jepret terdeteksi berantakan, JANGAN hentikan/potong suara yang sedang berputar.
        // Mulai timer dari 0 bila belum ada timer berjalan atau siklus sebelumnya sudah selesai.
        if (!unorganizedStartRef.current && !isAlertAudioPlaying()) {
          unorganizedStartRef.current = Date.now();
          hasTriggeredAlarmRef.current = false;
          alarmStartedAtRef.current = 0;
          setTidakRapiDuration(0);
        }
      }
    }
  }, [latestResult]);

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
    setTidakRapiDuration(0);
    unorganizedStartRef.current = null;
    hasTriggeredAlarmRef.current = false;
    alarmStartedAtRef.current = 0;
    stopAlertAudio();
    setIsAlarmPlaying(false);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    showToast('Kamera dimatikan. Riwayat deteksi terakhir tetap tersimpan.', 'info');
  }, [showToast, gateSessionId]);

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
      stopAlertAudio();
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
      stopAlertAudio();
      setIsAlarmPlaying(false);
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

  // Tes putar audio alert (dengan anti-dobel)
  const handleTestAudio = () => {
    if (isHumanPresent) {
      stopAlertAudio();
      setIsAlarmPlaying(false);
      showToast('Manusia terdeteksi di kamera — suara dinonaktifkan saat ada manusia.', 'info');
      return;
    }
    const played = playAlertAudio();
    if (played) {
      setIsAlarmPlaying(true);
      showToast('Memutar suara notifikasi alarm Mona...', 'info');
      // Reset status bermain setelah selesai
      setTimeout(() => {
        setIsAlarmPlaying(isAlertAudioPlaying());
      }, 5000);
    } else {
      showToast('Suara alarm sedang aktif berputar.', 'info');
    }
  };

  const handleToggleMute = () => {
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
    setAlertAudioMuted(nextMuted);
    if (nextMuted) {
      setIsAlarmPlaying(false);
      showToast('Suara alarm dinonaktifkan (Mute).', 'info');
    } else {
      showToast('Suara alarm diaktifkan kembali.', 'success');
    }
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

        if (humanNow || gateWaitingNow) {
          unorganizedStartRef.current = null;
          hasTriggeredAlarmRef.current = false;
          alarmStartedAtRef.current = 0;
          setTidakRapiDuration(0);
          if (humanNow) {
            stopAlertAudio();
            setIsAlarmPlaying(false);
          }
        }

        if (isAutoScan && !humanNow && evalRes.predicted && evalRes.prediction) {
          const isRapi = evalRes.prediction.is_rapi;

          // Update status deteksi secara real-time
          setLastScanStatus(isRapi ? 'rapi' : 'berantakan');
          setLastScanTime(
            new Date().toLocaleTimeString('id-ID', {
              hour: '2-digit',
              minute: '2-digit',
              second: '2-digit',
            })
          );

          const now = Date.now();
          if (!isRapi) {
            // Kondisi Tidak Rapi: mulai timer bila belum berjalan & audio tidak sedang aktif
            if (!unorganizedStartRef.current && !hasTriggeredAlarmRef.current && !isAlertAudioPlaying()) {
              unorganizedStartRef.current = now;
            }
          } else {
            // Kondisi Kembali Rapi: Reset waktu dan hentikan alarm seketika
            unorganizedStartRef.current = null;
            hasTriggeredAlarmRef.current = false;
            alarmStartedAtRef.current = 0;
            setTidakRapiDuration(0);
            setIsAlarmPlaying(false);
            stopAlertAudio();
          }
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
  }, [isAutoScan, isCameraActive, isLoading, captureFrameToFile, modelMethod, gateSessionId, showToast]);

  // Timer halus 100ms: hitung 0 -> alarmDuration, putar suara tanpa terpotong, lalu reset ke 0 lagi
  useEffect(() => {
    if (!isCameraActive || lastScanStatus !== 'berantakan' || isGatePaused) {
      if (isGatePaused) {
        unorganizedStartRef.current = null;
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        if (isHumanPresent) {
          stopAlertAudio();
        }
      }
      return;
    }

    if (isAutoScan && !unorganizedStartRef.current && !hasTriggeredAlarmRef.current && !isAlertAudioPlaying()) {
      unorganizedStartRef.current = Date.now();
    }

    const tickerId = window.setInterval(() => {
      if (!unorganizedStartRef.current) {
        setIsAlarmPlaying(isAlertAudioPlaying());
        return;
      }

      const now = Date.now();
      const elapsedSec = (now - unorganizedStartRef.current) / 1000;

      if (elapsedSec < alarmDuration) {
        setTidakRapiDuration(elapsedSec);
        setIsAlarmPlaying(isAlertAudioPlaying());
        return;
      }

      // Waktu mencapai target (alarmDuration)
      setTidakRapiDuration(alarmDuration);

      if (!hasTriggeredAlarmRef.current) {
        hasTriggeredAlarmRef.current = true;
        alarmStartedAtRef.current = now;
        if (!isMuted) {
          playAlertAudio();
          setIsAlarmPlaying(true);
        }
        return;
      }

      // Tunggu hingga audio selesai berputar (jangan dipotong), baru reset ke 0 untuk deteksi berikutnya
      const playing = isAlertAudioPlaying();
      setIsAlarmPlaying(playing);
      const sinceTrigger = now - alarmStartedAtRef.current;

      if (!playing && (isMuted ? sinceTrigger >= 500 : sinceTrigger >= 800)) {
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        setTidakRapiDuration(0);
        if (isAutoScan) {
          unorganizedStartRef.current = Date.now();
        } else {
          unorganizedStartRef.current = null;
        }
      }
    }, 100);

    return () => {
      window.clearInterval(tickerId);
    };
  }, [isCameraActive, lastScanStatus, alarmDuration, isMuted, isAutoScan, isGatePaused, isHumanPresent]);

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

  const displayTidakRapiDuration = isGatePaused ? 0 : tidakRapiDuration;
  const displayIsAlarmPlaying = isHumanPresent ? false : isAlarmPlaying;
  const isTriggered = displayTidakRapiDuration >= alarmDuration || displayIsAlarmPlaying;
  const countdownRatio = Math.min(1.0, displayTidakRapiDuration / alarmDuration);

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
          <div className="p-4 rounded-2xl bg-gradient-to-br from-emerald-50/80 via-white to-teal-50/50 border border-emerald-200/90 shadow-sm flex flex-col gap-3">
            {/* Baris Status Atas: Status Kerapian & Notifikasi Suara */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              {/* Status Deteksi Susunan */}
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-emerald-950">Status Penataan:</span>
                {lastScanStatus === 'rapi' ? (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-300 shadow-2xs">
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                    <span>RAPI (Teratur)</span>
                  </span>
                ) : lastScanStatus === 'berantakan' ? (
                  <span
                    className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-rose-100 text-rose-800 border border-rose-300 shadow-2xs ${
                      isCameraActive ? 'animate-pulse' : ''
                    }`}
                  >
                    <AlertTriangle className="w-4 h-4 text-rose-600" />
                    <span>TIDAK RAPI (Berantakan)</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-700 border border-slate-200">
                    <span>Siaga Pemindaian</span>
                  </span>
                )}
                {lastScanTime && (
                  <span className="text-[11px] font-medium text-emerald-800/70">
                    ({!isCameraActive ? 'Terakhir ' : ''}
                    {lastScanTime})
                  </span>
                )}
              </div>

                {/* Status Notifikasi Suara Mona */}
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-emerald-950">Notifikasi Suara:</span>
                  {isMuted ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-600 border border-slate-300">
                      <VolumeX className="w-3 h-3 text-slate-500" />
                      <span>Muted</span>
                    </span>
                  ) : isHumanPresent ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-100 text-amber-900 border border-amber-300">
                      <VolumeX className="w-3.5 h-3.5 text-amber-700" />
                      <span>Ditunda (Ada Manusia)</span>
                    </span>
                  ) : displayIsAlarmPlaying ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-red-600 text-white border border-red-500 animate-pulse shadow-sm shadow-red-500/30">
                      <Volume2 className="w-3.5 h-3.5" />
                      <span>ALARM AKTIF! MEMUTAR SUARA 🔊</span>
                    </span>
                  ) : isTriggered ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-rose-100 text-rose-800 border border-rose-300">
                      <AlertTriangle className="w-3.5 h-3.5 text-rose-600" />
                      <span>Terpicu ({displayTidakRapiDuration.toFixed(1)}s / {alarmDuration}s)</span>
                    </span>
                  ) : displayTidakRapiDuration > 0 ? (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-100 text-amber-900 border border-amber-300">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
                      <span>
                        Tidak Rapi: {displayTidakRapiDuration.toFixed(1)}s / {alarmDuration}s (Audio dlm{' '}
                        {Math.max(0, alarmDuration - displayTidakRapiDuration).toFixed(1)}s)
                      </span>
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-100/70 text-emerald-800 border border-emerald-300/70">
                      <Volume2 className="w-3.5 h-3.5 text-emerald-600" />
                      <span>Siaga (Target: {alarmDuration}s)</span>
                    </span>
                  )}
                </div>
            </div>

            {/* Progress Bar Waktu Deteksi / Hitung Mundur Alarm (SELALU TAMPIL MESKIPUN RAPI) */}
            <div
              className={`w-full flex flex-col gap-1 pt-2 border-t ${
                displayTidakRapiDuration > 0 && !isMuted
                  ? 'border-amber-200/60'
                  : 'border-emerald-200/70'
              }`}
            >
              <div
                className={`flex flex-wrap justify-between gap-1 text-[11px] font-semibold px-0.5 ${
                  isMuted
                    ? 'text-slate-600'
                    : displayTidakRapiDuration > 0
                    ? 'text-amber-900'
                    : lastScanStatus === 'rapi'
                    ? 'text-emerald-800'
                    : 'text-emerald-900/75'
                }`}
              >
                <span>Hitung Mundur Alarm Notifikasi Mona:</span>
                <span>
                  {isMuted
                    ? `${displayTidakRapiDuration.toFixed(1)}s / ${alarmDuration}s (Suara Muted)`
                    : isHumanPresent
                    ? `0.0s / ${alarmDuration}s (Manusia Terdeteksi • Suara & Klasifikasi Ditunda)`
                    : displayTidakRapiDuration > 0
                    ? countdownRatio >= 1.0
                      ? `${displayTidakRapiDuration.toFixed(1)}s / ${alarmDuration}s (${
                          displayIsAlarmPlaying ? 'Alarm Sedang Berbunyi!' : 'Mempersiapkan Siklus Baru...'
                        })`
                      : `${displayTidakRapiDuration.toFixed(1)}s / ${alarmDuration}s (${Math.max(
                          0,
                          alarmDuration - displayTidakRapiDuration
                        ).toFixed(1)}s tersisa)`
                    : lastScanStatus === 'rapi'
                    ? `0.0s / ${alarmDuration}s (Penataan Rapi • Siaga)`
                    : `0.0s / ${alarmDuration}s (${isCameraActive ? 'Siaga Pemindaian' : 'Kamera Mati'})`}
                </span>
              </div>
              <div
                className={`w-full h-2 rounded-full overflow-hidden border ${
                  lastScanStatus === 'rapi' && displayTidakRapiDuration === 0 && !isMuted
                    ? 'bg-emerald-100/80 border-emerald-200/80'
                    : 'bg-slate-200 border-slate-300/60'
                }`}
              >
                <div
                  className={`h-full transition-all duration-100 ${
                    isMuted
                      ? 'bg-slate-400'
                      : countdownRatio >= 1.0
                      ? displayIsAlarmPlaying
                        ? 'bg-red-600 animate-pulse'
                        : 'bg-rose-600'
                      : countdownRatio > 0.6
                      ? 'bg-amber-500'
                      : 'bg-emerald-500'
                  }`}
                  style={{ width: `${countdownRatio * 100}%` }}
                />
              </div>
            </div>
          </div>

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
            <div className="sm:col-span-4 flex items-center gap-2">
              <Sliders className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
              <span className="font-semibold text-emerald-950 shrink-0">Durasi Alarm:</span>
              <div className="flex items-center gap-1 bg-white border border-emerald-200 rounded-lg p-0.5 shadow-2xs">
                <button
                  type="button"
                  onClick={() => setAlarmDuration((prev) => Math.max(1, prev - 1))}
                  title="Kurangi durasi 1 detik"
                  className="w-6 h-6 flex items-center justify-center rounded hover:bg-emerald-100 text-emerald-800 font-bold transition cursor-pointer"
                >
                  -
                </button>
                <span className="px-2 font-bold text-emerald-950">{alarmDuration}s</span>
                <button
                  type="button"
                  onClick={() => setAlarmDuration((prev) => Math.min(30, prev + 1))}
                  title="Tambah durasi 1 detik"
                  className="w-6 h-6 flex items-center justify-center rounded hover:bg-emerald-100 text-emerald-800 font-bold transition cursor-pointer"
                >
                  +
                </button>
              </div>
            </div>

            {/* Tombol Mute & Tes Suara (Col 2) */}
            <div className="sm:col-span-2 flex items-center justify-end gap-1.5">
              <button
                type="button"
                onClick={handleToggleMute}
                title={isMuted ? 'Nyalakan Suara Alarm' : 'Matikan Suara Alarm (Mute)'}
                className={`p-2 rounded-lg border transition cursor-pointer ${
                  isMuted
                    ? 'bg-rose-50 border-rose-300 text-rose-700'
                    : 'bg-white border-emerald-200 text-emerald-800 hover:bg-emerald-50'
                }`}
              >
                {isMuted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
              </button>

              <button
                type="button"
                disabled={isHumanPresent}
                onClick={handleTestAudio}
                title={
                  isHumanPresent
                    ? 'Suara dinonaktifkan saat ada manusia terdeteksi di kamera'
                    : 'Tes Bunyikan Audio Mona Sekarang'
                }
                className="p-2 rounded-lg bg-white border border-emerald-200 text-emerald-800 hover:bg-emerald-50 hover:text-emerald-900 transition flex items-center gap-1 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Music className="w-4 h-4" />
              </button>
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
