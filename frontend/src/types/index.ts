export type AppMode = 'image' | 'camera' | 'esp32';
export type ModelMethod = 'ml' | 'dl';
export type HumanGateState = 'initial' | 'idle' | 'person_present' | 'waiting_exit';

export interface HumanBoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
}

export interface HumanGateStatus {
  state: HumanGateState;
  previous_state?: HumanGateState;
  triggered: boolean;
  person_detected: boolean;
  person_count: number;
  max_confidence: number;
  boxes: HumanBoundingBox[];
  exit_remaining_sec: number;
  detection_ms: number;
  frame_width: number;
  frame_height: number;
}

export interface HumanGateEvalResponse {
  gate: HumanGateStatus;
  predicted: boolean;
  prediction: PredictionResponse | null;
}

export interface FeatureDictionary {
  [key: string]: number;
}

export interface DlMetrics {
  prob_orig: number;
  prob_flip: number;
  tta_consistency: number;
  embed_dim: number;
}

export interface Esp32LedSync {
  enabled: boolean;
  sent: boolean;
  state?: 'on' | 'off' | string;
  alert_led?: boolean;
  error?: string;
}

export interface PredictionResponse {
  method?: ModelMethod;
  model_name?: string;
  is_rapi: boolean;
  prediksi: 'rapi' | 'berantakan';
  confidence: number;
  prob_rapi: number;
  prob_berantakan: number;
  threshold: number;
  features?: FeatureDictionary;
  dl_metrics?: DlMetrics;
  image_b64?: string;
  captured_image_b64?: string;
  esp32_url?: string;
  device_id?: string;
  led_sync?: Esp32LedSync;
  inference_time_ms?: number;
  summary?: string;
}

export interface Esp32DeviceInfo {
  url: string;
  source: 'udp' | 'ap' | 'mdns' | 'direct' | string;
  service?: string;
  device_id: string;
  board: string;
  camera_ready: boolean;
  ip: string;
  sta_ip?: string;
  ap_ip?: string;
  ap_ssid?: string;
  wifi_connected?: boolean;
  ssid?: string;
  rssi: number;
  hostname?: string;
  port?: number;
  alert_led: boolean;
  capture_count?: number;
}

export interface Esp32DiscoveryResponse {
  found: boolean;
  primary_url: string | null;
  devices: Esp32DeviceInfo[];
  checked: string[];
  message: string;
}

export interface Esp32StatusResponse extends Partial<Esp32DeviceInfo> {
  connected: boolean;
  url: string;
  error?: string;
}

export interface MethodModelSummary {
  method: ModelMethod;
  available?: boolean;
  nama_model: string;
  backbone_name?: string | null;
  akurasi: number;
  akurasi_simlive?: number;
  roc_auc: number;
  roc_auc_simlive?: number;
  threshold: number;
  total_fitur?: number;
  embed_dim?: number;
  fitur_cols?: string[];
  kategori_fitur?: {
    illumination?: number;
    rgb?: number;
    glcm: number;
    edge: number;
    hog?: number;
    hough?: number;
    shape: number;
    sift?: number;
  };
}

export interface ModelInfo {
  nama_model: string;
  akurasi: number;
  akurasi_simlive?: number;
  roc_auc: number;
  threshold: number;
  total_fitur: number;
  fitur_cols: string[];
  kategori_fitur: {
    illumination?: number;
    rgb?: number;
    glcm: number;
    edge: number;
    hog?: number;
    hough?: number;
    shape: number;
    sift?: number;
  };
  default_method?: ModelMethod;
  models?: {
    ml: MethodModelSummary;
    dl: MethodModelSummary;
  };
  yolo_human_gate?: {
    available: boolean;
    model_name?: string | null;
    conf_threshold?: number | null;
    imgsz?: number | null;
    error?: string | null;
  };
}

export interface HistoryItem {
  id: string;
  timestamp: string;
  fileName: string;
  mode: 'image' | 'camera' | 'esp32' | 'text';
  imageUrl?: string;
  result: PredictionResponse;
}
