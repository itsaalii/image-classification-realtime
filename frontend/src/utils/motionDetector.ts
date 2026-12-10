export type MotionScanState = 'initial' | 'idle' | 'moving' | 'settling';

export interface MotionEvalResult {
  shouldPredict: boolean;
  state: MotionScanState;
  changeFromRef: number;
  changeFromPrev: number;
  signature: Uint8Array | null;
}

export interface MotionTrackerOptions {
  /** Minimum intensity difference (0-255) for a 64x64 ROI pixel to count as changed. */
  pixelDiffThreshold?: number;
  /** Fraction (0-1) of ROI pixels that must differ to register a change/motion. */
  changedRatioThreshold?: number;
  /** Milliseconds the ROI must stay steady after motion before triggering inference. */
  settleMs?: number;
  /** Periodic fallback re-check interval in ms while idle (0 disables heartbeat). */
  heartbeatMs?: number;
}

const ROI_SIZE = 64;
const ROI_PIXELS = ROI_SIZE * ROI_SIZE;

function boxBlur3x3(src: Uint8Array, size: number): Uint8Array {
  const dst = new Uint8Array(src.length);
  for (let y = 0; y < size; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y < size - 1 ? y + 1 : size - 1;
    for (let x = 0; x < size; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x < size - 1 ? x + 1 : size - 1;
      let sum = 0;
      let count = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const rowOffset = yy * size;
        for (let xx = x0; xx <= x1; xx++) {
          sum += src[rowOffset + xx];
          count += 1;
        }
      }
      dst[y * size + x] = (sum / count) | 0;
    }
  }
  return dst;
}

/**
 * Extracts a 64x64 smoothed grayscale signature from the center 1:1 square ROI
 * of a video or canvas element, matching the model's center-crop preprocessing.
 */
export function extractCenterGrayscale64(
  source: HTMLVideoElement | HTMLCanvasElement,
  scratchCanvas: HTMLCanvasElement
): Uint8Array | null {
  const srcW = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
  const srcH = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
  if (!srcW || !srcH) return null;

  if (scratchCanvas.width !== ROI_SIZE || scratchCanvas.height !== ROI_SIZE) {
    scratchCanvas.width = ROI_SIZE;
    scratchCanvas.height = ROI_SIZE;
  }

  const ctx = scratchCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  const side = Math.min(srcW, srcH);
  const sx = Math.floor((srcW - side) / 2);
  const sy = Math.floor((srcH - side) / 2);

  ctx.drawImage(source, sx, sy, side, side, 0, 0, ROI_SIZE, ROI_SIZE);
  const { data } = ctx.getImageData(0, 0, ROI_SIZE, ROI_SIZE);

  const gray = new Uint8Array(ROI_PIXELS);
  for (let i = 0, p = 0; i < ROI_PIXELS; i++, p += 4) {
    gray[i] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
  }

  return boxBlur3x3(gray, ROI_SIZE);
}

/**
 * Computes the ratio (0..1) of pixels whose absolute difference exceeds diffThreshold.
 */
export function computeChangedPixelRatio(
  sigA: Uint8Array,
  sigB: Uint8Array,
  diffThreshold: number
): number {
  const len = Math.min(sigA.length, sigB.length);
  if (len === 0) return 0;

  let changed = 0;
  for (let i = 0; i < len; i++) {
    if (Math.abs(sigA[i] - sigB[i]) > diffThreshold) {
      changed += 1;
    }
  }
  return changed / len;
}

/**
 * Tracks ROI frame changes with a settle delay so inference runs once on startup,
 * once after scene changes stabilize, and stays idle while the scene is static.
 */
export class MotionSettleTracker {
  private readonly pixelDiffThreshold: number;
  private readonly changedRatioThreshold: number;
  private readonly settleMs: number;
  private readonly heartbeatMs: number;

  private referenceSig: Uint8Array | null = null;
  private prevSig: Uint8Array | null = null;
  private stableSince: number | null = null;
  private lastPredictedAt = 0;
  private currentState: MotionScanState = 'initial';

  constructor(options: MotionTrackerOptions = {}) {
    this.pixelDiffThreshold = options.pixelDiffThreshold ?? 18;
    this.changedRatioThreshold = options.changedRatioThreshold ?? 0.025;
    this.settleMs = options.settleMs ?? 600;
    this.heartbeatMs = options.heartbeatMs ?? 45000;
  }

  get state(): MotionScanState {
    return this.currentState;
  }

  get lastPredictionTime(): number {
    return this.lastPredictedAt;
  }

  reset(): void {
    this.referenceSig = null;
    this.prevSig = null;
    this.stableSince = null;
    this.lastPredictedAt = 0;
    this.currentState = 'initial';
  }

  markPredicted(signature: Uint8Array | null, nowMs = Date.now()): void {
    if (signature) {
      this.referenceSig = signature;
      this.prevSig = signature;
    }
    this.stableSince = null;
    this.lastPredictedAt = nowMs;
    this.currentState = 'idle';
  }

  evaluateSignature(sig: Uint8Array | null, nowMs = Date.now()): MotionEvalResult {
    if (!sig) {
      return {
        shouldPredict: false,
        state: this.currentState,
        changeFromRef: 0,
        changeFromPrev: 0,
        signature: null,
      };
    }

    if (!this.referenceSig) {
      this.prevSig = sig;
      this.currentState = 'initial';
      return {
        shouldPredict: true,
        state: 'initial',
        changeFromRef: 1,
        changeFromPrev: 1,
        signature: sig,
      };
    }

    const changeFromRef = computeChangedPixelRatio(sig, this.referenceSig, this.pixelDiffThreshold);
    const changeFromPrev = this.prevSig
      ? computeChangedPixelRatio(sig, this.prevSig, this.pixelDiffThreshold)
      : changeFromRef;

    this.prevSig = sig;

    if (changeFromPrev > this.changedRatioThreshold) {
      this.stableSince = null;
      this.currentState = 'moving';
      return {
        shouldPredict: false,
        state: 'moving',
        changeFromRef,
        changeFromPrev,
        signature: sig,
      };
    }

    if (changeFromRef > this.changedRatioThreshold) {
      if (this.stableSince === null) {
        this.stableSince = nowMs;
      }
      this.currentState = 'settling';
      const settled = nowMs - this.stableSince >= this.settleMs;
      return {
        shouldPredict: settled,
        state: 'settling',
        changeFromRef,
        changeFromPrev,
        signature: sig,
      };
    }

    this.stableSince = null;
    this.currentState = 'idle';

    if (this.heartbeatMs > 0 && this.lastPredictedAt > 0 && nowMs - this.lastPredictedAt >= this.heartbeatMs) {
      return {
        shouldPredict: true,
        state: 'idle',
        changeFromRef,
        changeFromPrev,
        signature: sig,
      };
    }

    return {
      shouldPredict: false,
      state: 'idle',
      changeFromRef,
      changeFromPrev,
      signature: sig,
    };
  }

  evaluate(
    source: HTMLVideoElement | HTMLCanvasElement,
    scratchCanvas: HTMLCanvasElement,
    nowMs = Date.now()
  ): MotionEvalResult {
    const sig = extractCenterGrayscale64(source, scratchCanvas);
    return this.evaluateSignature(sig, nowMs);
  }
}
