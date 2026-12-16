import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Cpu,
  Wifi,
  Radar,
  RefreshCw,
  Camera,
  Video,
  VideoOff,
  Play,
  Square,
  Download,
  Lightbulb,
  CheckCircle2,
  AlertTriangle,
  Signal,
  Link2,
} from 'lucide-react';
import {
  discoverEsp32,
  fetchEsp32Status,
  fetchEsp32CaptureBlob,
  captureAndPredictEsp32,
  evaluateHumanGate,
  resetHumanGate,
  setEsp32Led,
} from '../services/api';
import { HumanBoxOverlay } from './HumanBoxOverlay';
import { useMonaAlarm } from '../hooks/useMonaAlarm';
import {
  AlarmStatusCard,
  AlarmDurationControl,
  AlarmAudioButtons,
} from './MonaAlarmPanel';
import type {
  Esp32DeviceInfo,
  Esp32StatusResponse,
  PredictionResponse,
  ModelMethod,
  HumanGateState,
  HumanBoundingBox,
} from '../types';

const ESP32_URL_STORAGE_KEY = 'shoesense_esp32_url_v1';
const DEFAULT_ESP32_URL = 'http://192.168.4.1';

function loadSavedEsp32Url(): string {
  try {
    const saved = localStorage.getItem(ESP32_URL_STORAGE_KEY);
    return saved && saved.trim() ? saved.trim() : DEFAULT_ESP32_URL;
  } catch {
    return DEFAULT_ESP32_URL;
  }
}

interface Esp32ZoneProps {
  isLoading: boolean;
  onStartLoading: () => void;
  onStopLoading: () => void;
  onPredictionResult: (result: PredictionResponse, esp32Url: string) => void;
  showToast: (message: string, type?: 'success' | 'error' | 'info') => void;
  latestResult?: PredictionResponse | null;
  modelMethod: ModelMethod;
}

export const Esp32Zone: React.FC<Esp32ZoneProps> = ({
  isLoading,
  onStartLoading,
  onStopLoading,
  onPredictionResult,
  showToast,
  latestResult,
  modelMethod,
}) => {
  const [esp32Url, setEsp32Url] = useState<string>(() => loadSavedEsp32Url());
  const [isDiscovering, setIsDiscovering] = useState<boolean>(false);
  const [isCheckingStatus, setIsCheckingStatus] = useState<boolean>(false);
  const [isPreviewLoading, setIsPreviewLoading] = useState<boolean>(false);
  const [isLedSending, setIsLedSending] = useState<boolean>(false);
  const [autoLedSync, setAutoLedSync] = useState<boolean>(true);

  // State Kamera Realtime & Auto-Scan
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [isAutoScan, setIsAutoScan] = useState<boolean>(false);
  const [streamFps, setStreamFps] = useState<number>(0);
  const [hasLiveFrame, setHasLiveFrame] = useState<boolean>(false);
  const [scanGateState, setScanGateState] = useState<HumanGateState | 'analyzing'>('initial');
  const [isPersonDetected, setIsPersonDetected] = useState<boolean>(false);
  const [personCount, setPersonCount] = useState<number>(0);
  const [personBoxes, setPersonBoxes] = useState<HumanBoundingBox[]>([]);
  const [frameSize, setFrameSize] = useState<{ width: number; height: number }>({ width: 0, height: 0 });
  const [exitRemainingSec, setExitRemainingSec] = useState<number>(0);
  const [yoloError, setYoloError] = useState<string | null>(null);

  const [discoveredDevices, setDiscoveredDevices] = useState<Esp32DeviceInfo[]>([]);
  const [statusInfo, setStatusInfo] = useState<Esp32StatusResponse | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [lastCaptureAt, setLastCaptureAt] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const objectPreviewUrlRef = useRef<string | null>(null);
  const isStreamingRef = useRef<boolean>(false);
  const isAutoScanRef = useRef<boolean>(false);
  const scanGateStateRef = useRef<HumanGateState | 'analyzing'>('initial');
  const streamPausedRef = useRef<boolean>(false);
  const streamAbortRef = useRef<AbortController | null>(null);
  const inFlightFrameRef = useRef<Promise<void> | null>(null);
  const latestFrameBlobRef = useRef<Blob | null>(null);
  const esp32UrlRef = useRef<string>(esp32Url);
  const autoScanBusyRef = useRef<boolean>(false);
  const lastAutoLedStateRef = useRef<'on' | 'off' | null>(null);
  const [gateSessionId] = useState<string>(
    () => `web-esp32-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );
  const resetGateNextRef = useRef<boolean>(true);
  const lastYoloErrorToastRef = useRef<number>(0);

  const isHumanPresent =
    isStreaming &&
    (isPersonDetected || personCount > 0 || scanGateState === 'person_present');
  const isGatePaused =
    isHumanPresent ||
    (isStreaming &&
      isAutoScan &&
      (scanGateState === 'waiting_exit' || scanGateState === 'analyzing'));

  const alarm = useMonaAlarm({
    isActive: isStreaming,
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

  useEffect(() => {
    isAutoScanRef.current = isAutoScan;
  }, [isAutoScan]);

  useEffect(() => {
    scanGateStateRef.current = scanGateState;
  }, [scanGateState]);

  useEffect(() => {
    esp32UrlRef.current = esp32Url;
    try {
      localStorage.setItem(ESP32_URL_STORAGE_KEY, esp32Url);
    } catch {
      // Abaikan jika localStorage tidak tersedia
    }
  }, [esp32Url]);

  const setObjectPreview = useCallback((blob: Blob) => {
    if (objectPreviewUrlRef.current) {
      URL.revokeObjectURL(objectPreviewUrlRef.current);
    }
    const url = URL.createObjectURL(blob);
    objectPreviewUrlRef.current = url;
    setPreviewUrl(url);
  }, []);

  const drawBlobToCanvas = useCallback(async (blob: Blob) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    if (typeof createImageBitmap === 'function') {
      const bitmap = await createImageBitmap(blob);
      try {
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(bitmap, 0, 0);
        }
      } finally {
        bitmap.close();
      }
      return;
    }

    const tempUrl = URL.createObjectURL(blob);
    try {
      await new Promise<void>((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
            canvas.width = img.naturalWidth;
            canvas.height = img.naturalHeight;
          }
          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.drawImage(img, 0, 0);
          }
          resolve();
        };
        img.onerror = () => reject(new Error('Gagal merender frame'));
        img.src = tempUrl;
      });
    } finally {
      URL.revokeObjectURL(tempUrl);
    }
  }, []);

  const stopRealtimeStream = useCallback(
    (preserveLastFrame = true) => {
      isStreamingRef.current = false;
      streamPausedRef.current = false;
      if (streamAbortRef.current) {
        streamAbortRef.current.abort();
        streamAbortRef.current = null;
      }
      setIsStreaming(false);
      setIsAutoScan(false);
      setStreamFps(0);
      setScanGateState('initial');
      setIsPersonDetected(false);
      setPersonCount(0);
      setPersonBoxes([]);
      setExitRemainingSec(0);
      setYoloError(null);
      resetGateNextRef.current = true;
      void resetHumanGate(gateSessionId);
      resetAlarm();

      if (preserveLastFrame && latestFrameBlobRef.current) {
        setObjectPreview(latestFrameBlobRef.current);
      }
    },
    [setObjectPreview, gateSessionId, resetAlarm]
  );

  // Bersihkan resource saat unmount
  useEffect(() => {
    return () => {
      isStreamingRef.current = false;
      if (streamAbortRef.current) {
        streamAbortRef.current.abort();
      }
      if (objectPreviewUrlRef.current) {
        URL.revokeObjectURL(objectPreviewUrlRef.current);
      }
    };
  }, []);

  const pauseStreamAndWait = useCallback(async (): Promise<() => void> => {
    if (!isStreamingRef.current) {
      return () => {};
    }
    streamPausedRef.current = true;
    if (inFlightFrameRef.current) {
      await inFlightFrameRef.current.catch(() => {});
    }
    return () => {
      streamPausedRef.current = false;
    };
  }, []);

  // Loop pengambilan frame ESP32 secara berurutan (stabil & bebas kedip)
  const startRealtimeStream = useCallback(() => {
    if (isStreamingRef.current) return;

    const targetUrl = esp32UrlRef.current.trim() || DEFAULT_ESP32_URL;
    resetAlarm();
    isStreamingRef.current = true;
    streamPausedRef.current = false;
    setIsStreaming(true);
    setHasLiveFrame(false);
    setStreamFps(0);
    showToast(`Kamera realtime ESP32 dimulai (${targetUrl})...`, 'info');

    const runLoop = async () => {
      let consecutiveErrors = 0;
      let fpsWindowStart = performance.now();
      let fpsFrames = 0;

      while (isStreamingRef.current) {
        if (streamPausedRef.current) {
          await new Promise((r) => window.setTimeout(r, 60));
          continue;
        }

        const currentTarget = esp32UrlRef.current.trim() || DEFAULT_ESP32_URL;
        const controller = new AbortController();
        streamAbortRef.current = controller;

        const framePromise = (async () => {
          try {
            const blob = await fetchEsp32CaptureBlob(currentTarget, {
              signal: controller.signal,
              timeoutSec: 4,
            });
            if (!isStreamingRef.current) return;

            latestFrameBlobRef.current = blob;
            await drawBlobToCanvas(blob);
            setHasLiveFrame(true);
            setLastCaptureAt(
              new Date().toLocaleTimeString('id-ID', {
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit',
              })
            );
            consecutiveErrors = 0;

            fpsFrames += 1;
            const now = performance.now();
            const elapsed = now - fpsWindowStart;
            if (elapsed >= 1000) {
              setStreamFps(Number(((fpsFrames * 1000) / elapsed).toFixed(1)));
              fpsFrames = 0;
              fpsWindowStart = now;
            }
          } catch (err: unknown) {
            if (err instanceof DOMException && err.name === 'AbortError') {
              return;
            }
            if (!isStreamingRef.current) return;
            consecutiveErrors += 1;
            if (consecutiveErrors >= 8) {
              const msg = err instanceof Error ? err.message : 'Koneksi ESP32 terputus';
              showToast(`Kamera realtime dihentikan: ${msg}`, 'error');
              stopRealtimeStream(true);
              return;
            }
            await new Promise((r) => window.setTimeout(r, 250));
          } finally {
            if (streamAbortRef.current === controller) {
              streamAbortRef.current = null;
            }
          }
        })();

        inFlightFrameRef.current = framePromise;
        await framePromise;
        inFlightFrameRef.current = null;

        if (!isStreamingRef.current) break;
        // Saat Auto-Scan dalam kondisi area kosong (idle), perlambat polling /capture agar ESP32 hemat daya & Wi-Fi
        const pollDelayMs =
          isAutoScanRef.current && scanGateStateRef.current === 'idle' ? 450 : 35;
        await new Promise((r) => window.setTimeout(r, pollDelayMs));
      }
    };

    void runLoop();
  }, [drawBlobToCanvas, showToast, stopRealtimeStream, resetAlarm]);

  // Loop Deteksi Manusia YOLO (Kotak Bounding Box selalu aktif saat stream berjalan;
  // klasifikasi otomatis hanya dijalankan saat Auto-Scan aktif setelah manusia keluar)
  useEffect(() => {
    if (!isStreaming) {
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
      if (autoScanBusyRef.current || isLoading || streamPausedRef.current) return;
      const blob = latestFrameBlobRef.current;
      if (!blob) return;

      autoScanBusyRef.current = true;
      const shouldReset = isAutoScan ? resetGateNextRef.current : false;
      if (isAutoScan) {
        resetGateNextRef.current = false;
      }

      try {
        const evalRes = await evaluateHumanGate(blob, {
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

        if (!isAutoScan || humanNow || !evalRes.predicted || !evalRes.prediction) return;

        const res = evalRes.prediction;
        onAlarmScanPrediction(res.is_rapi);

        if (autoLedSync) {
          const desiredLed: 'on' | 'off' = res.is_rapi ? 'off' : 'on';
          if (lastAutoLedStateRef.current !== desiredLed) {
            const resume = await pauseStreamAndWait();
            try {
              const targetUrl = esp32UrlRef.current.trim() || DEFAULT_ESP32_URL;
              const ledRes = await setEsp32Led(targetUrl, desiredLed);
              lastAutoLedStateRef.current = desiredLed;
              setStatusInfo((prev) =>
                prev
                  ? { ...prev, connected: true, alert_led: Boolean(ledRes.alert_led ?? desiredLed === 'on') }
                  : { connected: true, url: targetUrl, alert_led: Boolean(ledRes.alert_led ?? desiredLed === 'on') }
              );
            } catch {
              // Abaikan error sementara agar auto-scan tetap berjalan
            } finally {
              resume();
            }
          }
        }
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Deteksi manusia YOLO gagal';
        setYoloError(msg);
        const now = Date.now();
        if (now - lastYoloErrorToastRef.current > 8000) {
          lastYoloErrorToastRef.current = now;
          showToast(
            `${msg}. Pastikan backend Python terbaru sudah dijalankan ulang.`,
            'error'
          );
        }
      } finally {
        autoScanBusyRef.current = false;
      }
    }, 350);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [
    isStreaming,
    isAutoScan,
    isLoading,
    autoLedSync,
    pauseStreamAndWait,
    modelMethod,
    gateSessionId,
    showToast,
    onAlarmHumanGateUpdate,
    onAlarmScanPrediction,
  ]);

  const handleDiscover = async () => {
    setIsDiscovering(true);
    try {
      const res = await discoverEsp32();
      setDiscoveredDevices(res.devices || []);

      if (res.found && res.primary_url) {
        setEsp32Url(res.primary_url);
        const primary = res.devices[0];
        if (primary) {
          setStatusInfo({ connected: true, ...primary });
        }
        showToast(res.message || `ESP32 ditemukan di ${res.primary_url}`, 'success');
      } else {
        showToast(
          res.message || 'ESP32 belum ditemukan di jaringan. Pastikan Wi-Fi terhubung.',
          'error'
        );
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal menjalankan pencarian otomatis';
      showToast(msg, 'error');
    } finally {
      setIsDiscovering(false);
    }
  };

  const handleCheckStatus = async (targetUrl?: string) => {
    const urlToCheck = (targetUrl ?? esp32Url).trim() || DEFAULT_ESP32_URL;
    setIsCheckingStatus(true);
    const resume = await pauseStreamAndWait();
    try {
      const status = await fetchEsp32Status(urlToCheck);
      setStatusInfo(status);
      if (status.url) {
        setEsp32Url(status.url);
      }
      if (status.connected) {
        showToast(
          `Terhubung ke ${status.device_id || 'ESP32-CAM'} (${status.camera_ready ? 'Kamera Siap' : 'Kamera Belum Siap'})`,
          'success'
        );
      } else {
        showToast(status.error || `ESP32 tidak merespons di ${urlToCheck}`, 'error');
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal memeriksa status ESP32';
      setStatusInfo({ connected: false, url: urlToCheck, error: msg });
      showToast(msg, 'error');
    } finally {
      resume();
      setIsCheckingStatus(false);
    }
  };

  const handleRefreshPreview = async () => {
    const targetUrl = esp32Url.trim() || DEFAULT_ESP32_URL;
    setIsPreviewLoading(true);
    const resume = await pauseStreamAndWait();
    try {
      const blob = await fetchEsp32CaptureBlob(targetUrl);
      latestFrameBlobRef.current = blob;
      setObjectPreview(blob);
      if (isStreamingRef.current) {
        await drawBlobToCanvas(blob);
      }
      setLastCaptureAt(
        new Date().toLocaleTimeString('id-ID', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        })
      );
      showToast('Foto terbaru dari ESP32 berhasil diambil.', 'info');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal mengambil preview foto dari ESP32';
      showToast(msg, 'error');
    } finally {
      resume();
      setIsPreviewLoading(false);
    }
  };

  // Simpan snapshot JPEG ke komputer (ambil frame realtime aktif atau tarik /capture)
  const handleDownloadSnapshot = async () => {
    const targetUrl = esp32Url.trim() || DEFAULT_ESP32_URL;
    setIsPreviewLoading(true);
    const resume = await pauseStreamAndWait();
    try {
      let blob = isStreamingRef.current ? latestFrameBlobRef.current : null;
      if (!blob) {
        blob = await fetchEsp32CaptureBlob(targetUrl);
        latestFrameBlobRef.current = blob;
        setObjectPreview(blob);
      }

      const ts = new Date()
        .toISOString()
        .replace(/[-:]/g, '')
        .replace('T', '_')
        .slice(0, 15);
      const downloadUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = `esp32_snapshot_${ts}.jpg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);

      setLastCaptureAt(
        new Date().toLocaleTimeString('id-ID', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        })
      );
      showToast('Snapshot JPEG berhasil disimpan.', 'success');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal menyimpan snapshot ESP32';
      showToast(msg, 'error');
    } finally {
      resume();
      setIsPreviewLoading(false);
    }
  };

  const handleManualLed = async (state: 'on' | 'off') => {
    const targetUrl = esp32Url.trim() || DEFAULT_ESP32_URL;
    setIsLedSending(true);
    const resume = await pauseStreamAndWait();
    try {
      const res = await setEsp32Led(targetUrl, state);
      lastAutoLedStateRef.current = state;
      setStatusInfo((prev) =>
        prev
          ? { ...prev, connected: true, alert_led: Boolean(res.alert_led ?? state === 'on') }
          : { connected: true, url: res.url, alert_led: Boolean(res.alert_led ?? state === 'on') }
      );
      showToast(`Sinyal LED ${state.toUpperCase()} berhasil dikirim ke ESP32.`, 'info');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal mengontrol LED ESP32';
      showToast(msg, 'error');
    } finally {
      resume();
      setIsLedSending(false);
    }
  };

  // Ambil snapshot dari {ESP32_URL}/capture lewat backend Python, jalankan model, & kirim sinyal LED
  const handleCaptureAndPredict = async () => {
    if (isHumanPresent) {
      alarm.stopAudioNow();
      showToast('Manusia terdeteksi di kamera ESP32 — klasifikasi dan suara ditunda hingga area kosong.', 'info');
      return;
    }
    const targetUrl = esp32Url.trim() || DEFAULT_ESP32_URL;
    onStartLoading();
    const resume = await pauseStreamAndWait();
    try {
      const res = await captureAndPredictEsp32(targetUrl, autoLedSync, modelMethod);
      alarm.onScanPrediction(res.is_rapi, { triggerImmediateIfInactive: true });

      if (res.esp32_url) {
        setEsp32Url(res.esp32_url);
      }

      if (res.captured_image_b64) {
        if (objectPreviewUrlRef.current) {
          URL.revokeObjectURL(objectPreviewUrlRef.current);
          objectPreviewUrlRef.current = null;
        }
        setPreviewUrl(`data:image/jpeg;base64,${res.captured_image_b64}`);
      } else if (res.image_b64) {
        setPreviewUrl(`data:image/jpeg;base64,${res.image_b64}`);
      }

      setLastCaptureAt(
        new Date().toLocaleTimeString('id-ID', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        })
      );

      if (res.led_sync?.enabled && res.led_sync.sent) {
        lastAutoLedStateRef.current = res.is_rapi ? 'off' : 'on';
        setStatusInfo((prev) =>
          prev
            ? {
                ...prev,
                connected: true,
                device_id: res.device_id || prev.device_id,
                alert_led: Boolean(res.led_sync?.alert_led ?? !res.is_rapi),
              }
            : {
                connected: true,
                url: res.esp32_url || targetUrl,
                device_id: res.device_id,
                camera_ready: true,
                alert_led: Boolean(res.led_sync?.alert_led ?? !res.is_rapi),
              }
        );
      }

      onPredictionResult(res, res.esp32_url || targetUrl);
      resetGateNextRef.current = true;
      void resetHumanGate(gateSessionId);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal mengambil dan memprediksi foto ESP32';
      showToast(msg, 'error');
    } finally {
      resume();
      onStopLoading();
    }
  };

  const activeLedSync = latestResult?.esp32_url ? latestResult.led_sync : undefined;

  return (
    <section className="bg-white/80 backdrop-blur-xl border border-emerald-200/70 rounded-2xl shadow-emerald-soft p-5 sm:p-6 flex flex-col justify-between gap-4 h-full min-h-[460px]">
      <div className="flex flex-col gap-4">
        {/* Header Panel */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-base font-bold text-emerald-950 flex items-center gap-2">
              <Wifi className="w-5 h-5 text-emerald-600" />
              <span>Kamera Realtime ESP32-CAM</span>
            </h2>
            <p className="text-xs text-emerald-900/65 mt-0.5">
              Streaming frame beruntun via backend Python (bebas CORS) dan ambil snapshot untuk prediksi.
            </p>
          </div>

          <div className="flex items-center gap-2">
            {isStreaming ? (
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-900 border border-emerald-300">
                <span
                  className={`w-2 h-2 rounded-full ${
                    yoloError
                      ? 'bg-rose-500 animate-pulse'
                      : personCount > 0 || (isAutoScan && scanGateState === 'person_present')
                      ? 'bg-amber-500 animate-pulse'
                      : isAutoScan && scanGateState === 'waiting_exit'
                      ? 'bg-sky-500 animate-pulse'
                      : isAutoScan && scanGateState === 'idle'
                      ? 'bg-emerald-600'
                      : 'bg-red-500 animate-pulse'
                  }`}
                />
                {yoloError
                  ? 'YOLO Offline (Restart Backend)'
                  : isAutoScan
                  ? scanGateState === 'analyzing'
                    ? 'Auto-Scan • Memindai AI...'
                    : scanGateState === 'person_present'
                    ? `Auto-Scan • Manusia (${personCount}) Tunda`
                    : scanGateState === 'waiting_exit'
                    ? `Auto-Scan • Keluar (${exitRemainingSec.toFixed(1)}s)...`
                    : scanGateState === 'idle'
                    ? `YOLO Siaga (Kosong)${streamFps > 0 ? ` • ${streamFps} FPS` : ''}`
                    : `YOLO Memeriksa Awal${streamFps > 0 ? ` • ${streamFps} FPS` : ''}`
                  : personCount > 0
                  ? `LIVE • Manusia (${personCount})${streamFps > 0 ? ` • ${streamFps} FPS` : ''}`
                  : `LIVE • YOLO Aktif${streamFps > 0 ? ` • ${streamFps} FPS` : ''}`}
              </span>
            ) : (
              <span
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${
                  statusInfo?.connected
                    ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                    : 'bg-slate-50 text-slate-600 border-slate-200'
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full ${
                    statusInfo?.connected ? 'bg-emerald-500' : 'bg-slate-400'
                  }`}
                />
                {statusInfo?.connected
                  ? statusInfo.device_id || 'ESP32 Siaga'
                  : 'Kamera Mati'}
              </span>
            )}
          </div>
        </div>

        {/* Input URL ESP32 & Tombol Cari Otomatis */}
        <div className="p-3.5 rounded-xl bg-emerald-50/60 border border-emerald-200/80 flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="esp32-url-input"
              className="text-xs font-bold text-emerald-950 flex items-center gap-1.5"
            >
              <Link2 className="w-3.5 h-3.5 text-emerald-700" />
              <span>Alamat URL ESP32-CAM</span>
            </label>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setEsp32Url('http://192.168.4.1')}
                className="text-[11px] font-semibold px-2 py-0.5 rounded-md bg-white hover:bg-emerald-100 text-emerald-800 border border-emerald-200 transition cursor-pointer"
                title="Hotspot AP bawaan ESP32 (ShoeSense-CAM)"
              >
                192.168.4.1
              </button>
              <button
                type="button"
                onClick={() => setEsp32Url('http://shoesense-cam.local')}
                className="text-[11px] font-semibold px-2 py-0.5 rounded-md bg-white hover:bg-emerald-100 text-emerald-800 border border-emerald-200 transition cursor-pointer"
                title="Hostname mDNS pada Wi-Fi kelas"
              >
                shoesense-cam.local
              </button>
            </div>
          </div>

          <div className="flex flex-col sm:flex-row gap-2">
            <input
              id="esp32-url-input"
              type="text"
              value={esp32Url}
              onChange={(e) => setEsp32Url(e.target.value)}
              placeholder="http://192.168.4.1"
              className="flex-1 bg-white border border-emerald-200 rounded-xl px-3 py-2 text-xs sm:text-sm font-mono text-emerald-950 outline-none focus:ring-2 focus:ring-emerald-500/25 focus:border-emerald-500"
            />
            <div className="flex gap-2">
              <button
                type="button"
                disabled={isDiscovering || isLoading}
                onClick={handleDiscover}
                className="px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs transition flex items-center justify-center gap-1.5 shadow-2xs disabled:opacity-60 cursor-pointer shrink-0"
                title="Cari otomatis via UDP broadcast port 4210, 192.168.4.1, dan shoesense-cam.local"
              >
                {isDiscovering ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Radar className="w-3.5 h-3.5" />
                )}
                <span>{isDiscovering ? 'Mencari...' : 'Cari Otomatis'}</span>
              </button>

              <button
                type="button"
                disabled={isCheckingStatus || isLoading}
                onClick={() => handleCheckStatus()}
                className="px-3 py-2 rounded-xl bg-white hover:bg-emerald-50 text-emerald-800 border border-emerald-200 font-semibold text-xs transition flex items-center justify-center gap-1.5 disabled:opacity-60 cursor-pointer shrink-0"
                title="Periksa status GET /status ESP32"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isCheckingStatus ? 'animate-spin' : ''}`} />
                <span>Cek Status</span>
              </button>
            </div>
          </div>

          {discoveredDevices.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1">
              <span className="text-[11px] font-semibold text-emerald-900/70">Ditemukan:</span>
              {discoveredDevices.map((dev) => {
                const isSelected = dev.url === esp32Url;
                return (
                  <button
                    key={`${dev.url}-${dev.device_id}`}
                    type="button"
                    onClick={() => {
                      setEsp32Url(dev.url);
                      setStatusInfo({ connected: true, ...dev });
                    }}
                    className={`text-[11px] font-medium px-2.5 py-1 rounded-lg border transition cursor-pointer ${
                      isSelected
                        ? 'bg-emerald-600 text-white border-emerald-600'
                        : 'bg-white hover:bg-emerald-100 text-emerald-900 border-emerald-200'
                    }`}
                  >
                    {dev.device_id || 'ESP32'} &bull; {dev.url} ({dev.source.toUpperCase()})
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Viewport Kamera Realtime / Snapshot ESP32 (100% jernih saat streaming) */}
        <div className="relative w-full aspect-video sm:h-64 rounded-2xl overflow-hidden bg-white border-2 border-emerald-300/80 shadow-sm flex items-center justify-center">
          <canvas
            ref={canvasRef}
            className={`w-full h-full object-contain bg-slate-950/5 ${
              isStreaming && hasLiveFrame ? 'block' : 'hidden'
            }`}
          />
          {isStreaming && hasLiveFrame && (
            <HumanBoxOverlay
              boxes={personBoxes}
              frameWidth={frameSize.width}
              frameHeight={frameSize.height}
              fit="contain"
            />
          )}

          {isStreaming && !hasLiveFrame && (
            <div className="flex flex-col items-center justify-center gap-2 p-5 text-center">
              <RefreshCw className="w-7 h-7 text-emerald-600 animate-spin" />
              <p className="text-xs sm:text-sm font-semibold text-emerald-950">
                Menghubungkan stream kamera ESP32-CAM...
              </p>
              <p className="text-[11px] text-emerald-900/65">
                Menarik frame JPEG secara beruntun dari {esp32Url}
              </p>
            </div>
          )}

          {!isStreaming && previewUrl && (
            <>
              <img
                src={previewUrl}
                alt="Snapshot kamera ESP32-CAM"
                className="w-full h-full object-contain bg-slate-950/5"
              />
              <div className="absolute top-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-black/65 backdrop-blur-md text-[11px] font-semibold text-white border border-white/10 flex items-center gap-1.5">
                <Camera className="w-3.5 h-3.5 text-emerald-400" />
                <span>Snapshot ESP32 {lastCaptureAt ? `• ${lastCaptureAt}` : ''}</span>
              </div>
              <button
                type="button"
                disabled={isPreviewLoading || isLoading}
                onClick={handleRefreshPreview}
                className="absolute top-2.5 right-2.5 px-2.5 py-1.5 rounded-lg bg-white/95 hover:bg-emerald-50 text-emerald-900 border border-emerald-200 text-xs font-semibold shadow-sm flex items-center gap-1.5 transition cursor-pointer disabled:opacity-60"
                title="Ambil 1 foto terbaru dari /capture tanpa prediksi"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isPreviewLoading ? 'animate-spin' : ''}`} />
                <span>Ambil 1 Foto</span>
              </button>
            </>
          )}

          {!isStreaming && !previewUrl && (
            <div className="flex flex-col items-center justify-center gap-2.5 p-5 text-center">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-emerald-100 to-teal-100 border border-emerald-200/80 text-emerald-700 flex items-center justify-center shadow-sm">
                <Video className="w-7 h-7" />
              </div>
              <div>
                <p className="text-sm font-semibold text-emerald-950">
                  Kamera Realtime ESP32 Siap Dijalankan
                </p>
                <p className="text-xs text-emerald-900/65 mt-1 max-w-sm">
                  Nyalakan <strong>Kamera Realtime</strong> agar gambar terus diperbarui otomatis, lalu ambil snapshot kapan saja untuk klasifikasi.
                </p>
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2 mt-1">
                <button
                  type="button"
                  onClick={startRealtimeStream}
                  className="px-4 py-2 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-white text-xs font-semibold shadow-md shadow-emerald-600/25 transition flex items-center gap-1.5 cursor-pointer"
                >
                  <Video className="w-3.5 h-3.5" />
                  <span>Nyalakan Kamera Realtime</span>
                </button>
                <button
                  type="button"
                  disabled={isPreviewLoading || isLoading}
                  onClick={handleRefreshPreview}
                  className="px-3.5 py-2 rounded-xl bg-white hover:bg-emerald-50 text-emerald-800 border border-emerald-200 text-xs font-semibold transition flex items-center gap-1.5 cursor-pointer disabled:opacity-60"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>{isPreviewLoading ? 'Mengambil...' : 'Ambil 1 Foto'}</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Status Penataan & Hitung Mundur Alarm Notifikasi Mona */}
        <AlarmStatusCard
          isActive={isStreaming}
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

        {/* Pengaturan Durasi Alarm & Kontrol Suara Mona */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 p-3 rounded-xl bg-emerald-50/50 border border-emerald-200/70 text-xs">
          <AlarmDurationControl
            alarmDuration={alarm.alarmDuration}
            onDecrease={alarm.decreaseAlarmDuration}
            onIncrease={alarm.increaseAlarmDuration}
          />
          <AlarmAudioButtons
            isMuted={alarm.isMuted}
            isHumanPresent={isHumanPresent}
            onToggleMute={alarm.handleToggleMute}
            onTestAudio={alarm.handleTestAudio}
          />
        </div>

        {/* Toolbar Kontrol Kamera Realtime & Snapshot */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          {isStreaming ? (
            <button
              type="button"
              onClick={() => stopRealtimeStream(true)}
              className="py-2 px-3 rounded-xl bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 hover:border-rose-300 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <VideoOff className="w-3.5 h-3.5" />
              <span>Matikan Kamera</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={startRealtimeStream}
              className="py-2 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white border border-emerald-600 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer shadow-2xs"
            >
              <Video className="w-3.5 h-3.5" />
              <span>Kamera Realtime</span>
            </button>
          )}

          <button
            type="button"
            disabled={!isStreaming}
            onClick={() =>
              setIsAutoScan((prev) => {
                const next = !prev;
                resetGateNextRef.current = true;
                setScanGateState('initial');
                if (!next) {
                  setPersonCount(0);
                  setExitRemainingSec(0);
                }
                return next;
              })
            }
            className={`py-2 px-3 rounded-xl font-semibold text-xs transition flex items-center justify-center gap-1.5 border cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
              isAutoScan
                ? 'bg-amber-500 hover:bg-amber-600 text-white border-amber-600 shadow-sm'
                : 'bg-emerald-100/70 hover:bg-emerald-200/80 text-emerald-900 border-emerald-300/80'
            }`}
            title="Klasifikasi otomatis berkala saat kamera realtime aktif"
          >
            {isAutoScan ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isAutoScan ? 'Stop Auto-Scan' : 'Mulai Auto-Scan'}</span>
          </button>

          <button
            type="button"
            disabled={isPreviewLoading || isLoading}
            onClick={handleDownloadSnapshot}
            className="py-2 px-3 rounded-xl bg-white hover:bg-emerald-50 text-emerald-800 border border-emerald-200 font-semibold text-xs transition flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            title="Simpan frame snapshot saat ini ke file JPG"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Simpan Snapshot</span>
          </button>
        </div>

        {/* Kartu Status Perangkat & Kontrol LED Indikator */}
        <div className="p-3.5 rounded-xl bg-gradient-to-br from-emerald-50/70 via-white to-teal-50/40 border border-emerald-200/80 flex flex-col gap-2.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-3 text-emerald-950">
              <span className="inline-flex items-center gap-1 font-semibold">
                <Signal className="w-3.5 h-3.5 text-emerald-600" />
                IP:{' '}
                <code className="px-1.5 py-0.5 rounded bg-emerald-100/70 text-emerald-900">
                  {statusInfo?.ip || statusInfo?.sta_ip || statusInfo?.ap_ip || '-'}
                </code>
              </span>
              <span className="text-emerald-900/75">
                RSSI: <strong>{statusInfo?.rssi ? `${statusInfo.rssi} dBm` : '-'}</strong>
              </span>
              {statusInfo && (
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold ${
                    statusInfo.camera_ready
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-rose-100 text-rose-800'
                  }`}
                >
                  {statusInfo.camera_ready ? (
                    <CheckCircle2 className="w-3 h-3" />
                  ) : (
                    <AlertTriangle className="w-3 h-3" />
                  )}
                  {statusInfo.camera_ready ? 'Kamera Siap' : statusInfo.connected ? 'Kamera Gagal' : 'Offline'}
                </span>
              )}
            </div>

            {/* Kontrol LED Manual */}
            <div className="flex items-center gap-1.5">
              <span className="text-emerald-900/75 font-semibold flex items-center gap-1">
                <Lightbulb
                  className={`w-3.5 h-3.5 ${
                    statusInfo?.alert_led ? 'text-rose-600' : 'text-slate-400'
                  }`}
                />
                LED:
              </span>
              <button
                type="button"
                disabled={isLedSending || isLoading}
                onClick={() => handleManualLed('on')}
                className="px-2 py-1 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-800 border border-rose-200 font-semibold transition cursor-pointer disabled:opacity-50"
              >
                ON
              </button>
              <button
                type="button"
                disabled={isLedSending || isLoading}
                onClick={() => handleManualLed('off')}
                className="px-2 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 font-semibold transition cursor-pointer disabled:opacity-50"
              >
                OFF
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-emerald-200/60">
            <label className="inline-flex items-center gap-2 cursor-pointer text-emerald-900/85 font-medium">
              <input
                type="checkbox"
                checked={autoLedSync}
                onChange={(e) => setAutoLedSync(e.target.checked)}
                className="rounded border-emerald-300 text-emerald-600 focus:ring-emerald-500"
              />
              <span>
                Otomatis kirim sinyal LED (<code>state=on</code> jika berantakan, <code>state=off</code> jika normal/rapi)
              </span>
            </label>

            {activeLedSync?.enabled && (
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded-full ${
                  activeLedSync.sent
                    ? activeLedSync.state === 'on'
                      ? 'bg-rose-100 text-rose-800'
                      : 'bg-emerald-100 text-emerald-800'
                    : 'bg-amber-100 text-amber-800'
                }`}
              >
                {activeLedSync.sent
                  ? `LED ESP32 -> ${String(activeLedSync.state).toUpperCase()}`
                  : `Gagal kirim LED: ${activeLedSync.error || 'timeout'}`}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Tombol Utama: Ambil Snapshot & Prediksi dari ESP32 */}
      <div className="pt-3 border-t border-emerald-100">
        <button
          type="button"
          disabled={isLoading || isDiscovering || isHumanPresent}
          onClick={handleCaptureAndPredict}
          className="w-full py-3.5 px-5 rounded-xl bg-gradient-to-r from-emerald-600 via-green-600 to-teal-500 hover:from-emerald-500 hover:via-green-500 hover:to-teal-400 active:scale-[0.99] text-white font-semibold text-sm shadow-md shadow-emerald-600/25 hover:shadow-emerald-glow transition-all duration-200 flex items-center justify-center gap-2.5 disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer"
        >
          {isLoading ? (
            <>
              <RefreshCw className="w-4 h-4 animate-spin" />
              <span>Mengambil Snapshot &amp; Memprediksi...</span>
            </>
          ) : isHumanPresent ? (
            <>
              <AlertTriangle className="w-4 h-4" />
              <span>Manusia Terdeteksi • Klasifikasi &amp; Suara Ditunda</span>
            </>
          ) : (
            <>
              <Cpu className="w-4 h-4" />
              <span>Ambil Foto &amp; Prediksi dari ESP32</span>
            </>
          )}
        </button>
      </div>
    </section>
  );
};
