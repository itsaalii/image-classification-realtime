import type {
  PredictionResponse,
  ModelInfo,
  ModelMethod,
  HumanGateEvalResponse,
  Esp32DiscoveryResponse,
  Esp32StatusResponse,
} from '../types';

const API_BASE = ''; // Uses relative path (handled by Vite proxy in dev or Flask in prod)

async function fetchWithLocalFallback(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    const isLocalHost =
      typeof window !== 'undefined' &&
      ['localhost', '127.0.0.1'].includes(window.location.hostname);
    if (isLocalHost) {
      return await fetch(`http://127.0.0.1:5000${path}`, init);
    }
    throw err;
  }
}

export async function classifyImage(
  file: File,
  method: ModelMethod = 'dl'
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('method', method);

  const startTime = performance.now();
  const res = await fetchWithLocalFallback(`/predict?method=${encodeURIComponent(method)}`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || `Server error: ${res.statusText}`);
  }

  const data: PredictionResponse = await res.json();
  data.inference_time_ms = Math.round(performance.now() - startTime);
  if (!data.prediksi) {
    data.prediksi = data.is_rapi ? 'rapi' : 'berantakan';
  }
  return data;
}

export async function fetchModelInfo(): Promise<ModelInfo> {
  const res = await fetchWithLocalFallback('/api/info');

  if (!res.ok) {
    throw new Error('Gagal memuat metadata model');
  }

  return res.json();
}

export async function launchCamoApp(): Promise<{ success: boolean; message?: string; error?: string }> {
  const res = await fetchWithLocalFallback('/api/launch-camo', { method: 'POST' });
  return res.json();
}

export async function discoverEsp32(): Promise<Esp32DiscoveryResponse> {
  const res = await fetchWithLocalFallback('/api/esp32/discover', {
    method: 'POST',
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || 'Gagal mencari perangkat ESP32-CAM');
  }
  return data;
}

export async function fetchEsp32Status(url: string): Promise<Esp32StatusResponse> {
  const res = await fetchWithLocalFallback(
    `/api/esp32/status?url=${encodeURIComponent(url)}`
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok && typeof data.connected !== 'boolean') {
    throw new Error(data.error || 'Gagal membaca status ESP32-CAM');
  }
  return data;
}

export async function fetchEsp32CaptureBlob(
  url: string,
  options?: { signal?: AbortSignal; timeoutSec?: number }
): Promise<Blob> {
  const params = new URLSearchParams({
    url,
    t: String(Date.now()),
  });
  if (options?.timeoutSec) {
    params.set('timeout', String(options.timeoutSec));
  }
  const res = await fetchWithLocalFallback(`/api/esp32/capture?${params.toString()}`, {
    signal: options?.signal,
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || `Gagal mengambil foto dari ESP32 (${res.status})`);
  }
  return res.blob();
}

export async function captureAndPredictEsp32(
  url: string,
  autoLed = true,
  method: ModelMethod = 'dl'
): Promise<PredictionResponse> {
  const startTime = performance.now();
  const res = await fetchWithLocalFallback('/api/esp32/capture-predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, auto_led: autoLed, method }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || `Gagal memproses foto ESP32 (${res.statusText})`);
  }

  const data: PredictionResponse = await res.json();
  data.inference_time_ms = data.inference_time_ms ?? Math.round(performance.now() - startTime);
  if (!data.prediksi) {
    data.prediksi = data.is_rapi ? 'rapi' : 'berantakan';
  }
  return data;
}

export async function setEsp32Led(
  url: string,
  state: 'on' | 'off'
): Promise<{ success: boolean; url: string; sent: boolean; state: string; alert_led?: boolean; error?: string }> {
  const res = await fetchWithLocalFallback('/api/esp32/led', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, state }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || 'Gagal mengirim perintah LED ke ESP32');
  }
  return data;
}

export async function evaluateHumanGate(
  frame: File | Blob,
  options: {
    sessionId: string;
    method?: ModelMethod;
    autoClassify?: boolean;
    reset?: boolean;
    enterFrames?: number;
    exitSettleSec?: number;
    triggerOnInitial?: boolean;
  }
): Promise<HumanGateEvalResponse> {
  const formData = new FormData();
  const fileObj =
    frame instanceof File
      ? frame
      : new File([frame], `frame_${Date.now()}.jpg`, { type: frame.type || 'image/jpeg' });
  formData.append('file', fileObj);
  formData.append('session_id', options.sessionId);
  formData.append('method', options.method ?? 'dl');
  if (options.autoClassify !== undefined) {
    formData.append('auto_classify', options.autoClassify ? '1' : '0');
  }
  if (options.reset) {
    formData.append('reset', '1');
  }
  if (options.enterFrames !== undefined) {
    formData.append('enter_frames', String(options.enterFrames));
  }
  if (options.exitSettleSec !== undefined) {
    formData.append('exit_settle_sec', String(options.exitSettleSec));
  }
  if (options.triggerOnInitial !== undefined) {
    formData.append('trigger_on_initial', options.triggerOnInitial ? '1' : '0');
  }

  const startTime = performance.now();
  const res = await fetchWithLocalFallback('/api/human-gate/evaluate', {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || `Gagal mengevaluasi deteksi manusia YOLO (${res.status})`);
  }

  const data: HumanGateEvalResponse = await res.json();
  if (data.prediction) {
    data.prediction.inference_time_ms =
      data.prediction.inference_time_ms ?? Math.round(performance.now() - startTime);
    if (!data.prediction.prediksi) {
      data.prediction.prediksi = data.prediction.is_rapi ? 'rapi' : 'berantakan';
    }
  }
  return data;
}

export async function resetHumanGate(sessionId: string): Promise<void> {
  await fetchWithLocalFallback('/api/human-gate/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  }).catch(() => {});
}
