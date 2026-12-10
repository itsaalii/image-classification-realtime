/**
 * Sound Service - Single Instance Audio Controller
 * Mencegah pemutaran audio ganda / tumpang tindih (overlap audio).
 */

let alertAudioInstance: HTMLAudioElement | null = null;
let isAudioMuted = false;

export function getAlertAudio(): HTMLAudioElement {
  if (!alertAudioInstance) {
    alertAudioInstance = new Audio('/audio/notif-tidak-rapi.mp3');
    alertAudioInstance.preload = 'auto';
  }
  return alertAudioInstance;
}

/**
 * Memutar audio peringatan Mona dengan perlindungan anti-dobel.
 * Jika audio sedang aktif berputar, fungsi ini TIDAK AKAN memulai audio baru.
 */
export function playAlertAudio(): boolean {
  if (isAudioMuted) return false;

  try {
    const audio = getAlertAudio();

    // Pencegahan Suara Dobel: jika audio sedang berputar, jangan timpa / dobelkan
    if (!audio.paused && !audio.ended) {
      return false;
    }

    audio.currentTime = 0;
    audio.play().catch(() => {
      // Browser autoplay restriction handling
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * Menghentikan audio seketika jika penataan kembali rapi.
 */
export function stopAlertAudio(): void {
  if (alertAudioInstance) {
    alertAudioInstance.pause();
    alertAudioInstance.currentTime = 0;
  }
}

/**
 * Cek apakah audio sedang aktif berputar.
 */
export function isAlertAudioPlaying(): boolean {
  if (!alertAudioInstance) return false;
  return !alertAudioInstance.paused && !alertAudioInstance.ended;
}

/**
 * Atur status Mute.
 */
export function setAlertAudioMuted(muted: boolean): void {
  isAudioMuted = muted;
  if (muted) {
    stopAlertAudio();
  }
}

export function getAlertAudioMuted(): boolean {
  return isAudioMuted;
}
