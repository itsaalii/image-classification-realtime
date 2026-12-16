import { useState, useRef, useEffect, useCallback } from 'react';
import {
  playAlertAudio,
  stopAlertAudio,
  setAlertAudioMuted,
  getAlertAudioMuted,
  isAlertAudioPlaying,
  getAlertAudio,
} from '../services/sound';

export type ScanStatus = 'rapi' | 'berantakan' | null;

interface UseMonaAlarmOptions {
  isActive: boolean;
  isAutoScan: boolean;
  isHumanPresent: boolean;
  isGatePaused: boolean;
  showToast: (message: string, type?: 'success' | 'error' | 'info') => void;
}

export function useMonaAlarm({
  isActive,
  isAutoScan,
  isHumanPresent,
  isGatePaused,
  showToast,
}: UseMonaAlarmOptions) {
  const [alarmDuration, setAlarmDuration] = useState<number>(5.0);
  const [isMuted, setIsMuted] = useState<boolean>(() => getAlertAudioMuted());
  const [tidakRapiDuration, setTidakRapiDuration] = useState<number>(0);
  const [isAlarmPlaying, setIsAlarmPlaying] = useState<boolean>(false);
  const [lastScanStatus, setLastScanStatus] = useState<ScanStatus>(null);
  const [lastScanTime, setLastScanTime] = useState<string | null>(null);

  const unorganizedStartRef = useRef<number | null>(null);
  const hasTriggeredAlarmRef = useRef<boolean>(false);
  const alarmStartedAtRef = useRef<number>(0);
  const isHumanPresentRef = useRef<boolean>(isHumanPresent);
  const isActiveRef = useRef<boolean>(isActive);
  const isMutedRef = useRef<boolean>(isMuted);

  useEffect(() => {
    isHumanPresentRef.current = isHumanPresent;
  }, [isHumanPresent]);

  useEffect(() => {
    isActiveRef.current = isActive;
  }, [isActive]);

  useEffect(() => {
    isMutedRef.current = isMuted;
  }, [isMuted]);

  // Sinkronkan state isAlarmPlaying dengan event HTMLAudioElement & bersihkan saat unmount
  useEffect(() => {
    const audio = getAlertAudio();
    const syncPlayingState = () => {
      setIsAlarmPlaying(isAlertAudioPlaying());
    };
    audio.addEventListener('play', syncPlayingState);
    audio.addEventListener('ended', syncPlayingState);
    audio.addEventListener('pause', syncPlayingState);

    return () => {
      audio.removeEventListener('play', syncPlayingState);
      audio.removeEventListener('ended', syncPlayingState);
      audio.removeEventListener('pause', syncPlayingState);
      stopAlertAudio();
    };
  }, []);

  const resetAlarm = useCallback(() => {
    unorganizedStartRef.current = null;
    hasTriggeredAlarmRef.current = false;
    alarmStartedAtRef.current = 0;
    setTidakRapiDuration(0);
    setIsAlarmPlaying(false);
    stopAlertAudio();
  }, []);

  const stopAudioNow = useCallback(() => {
    stopAlertAudio();
    setIsAlarmPlaying(false);
  }, []);

  const onHumanGateUpdate = useCallback((humanNow: boolean, gateWaitingNow: boolean) => {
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
  }, []);

  const onScanPrediction = useCallback(
    (isRapi: boolean, options?: { triggerImmediateIfInactive?: boolean }) => {
      setLastScanStatus(isRapi ? 'rapi' : 'berantakan');
      setLastScanTime(
        new Date().toLocaleTimeString('id-ID', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        })
      );

      if (isRapi || isHumanPresentRef.current) {
        unorganizedStartRef.current = null;
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        setTidakRapiDuration(0);
        setIsAlarmPlaying(false);
        stopAlertAudio();
        return;
      }

      // Jika mode ESP32 snapshot tunggal dipicu saat kamera realtime mati, putar audio langsung seperti mode foto
      if (!isActiveRef.current && options?.triggerImmediateIfInactive) {
        unorganizedStartRef.current = null;
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        setTidakRapiDuration(0);
        if (!isMutedRef.current) {
          const played = playAlertAudio();
          if (played) {
            setIsAlarmPlaying(true);
          }
        }
        return;
      }

      // Jangan potong suara yang sedang berputar; mulai timer jika siklus sebelumnya sudah selesai
      if (!unorganizedStartRef.current && !hasTriggeredAlarmRef.current && !isAlertAudioPlaying()) {
        unorganizedStartRef.current = Date.now();
        hasTriggeredAlarmRef.current = false;
        alarmStartedAtRef.current = 0;
        setTidakRapiDuration(0);
      }
    },
    []
  );

  // Timer halus 100ms: hitung 0 -> alarmDuration, putar suara tanpa terpotong, lalu reset ke 0 lagi
  useEffect(() => {
    if (!isActive || lastScanStatus !== 'berantakan' || isGatePaused) {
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
  }, [isActive, lastScanStatus, alarmDuration, isMuted, isAutoScan, isGatePaused, isHumanPresent]);

  const handleTestAudio = useCallback(() => {
    if (isHumanPresentRef.current) {
      stopAlertAudio();
      setIsAlarmPlaying(false);
      showToast('Manusia terdeteksi di kamera — suara dinonaktifkan saat ada manusia.', 'info');
      return;
    }
    const played = playAlertAudio();
    if (played) {
      setIsAlarmPlaying(true);
      showToast('Memutar suara notifikasi alarm Mona...', 'info');
      window.setTimeout(() => {
        setIsAlarmPlaying(isAlertAudioPlaying());
      }, 5000);
    } else {
      showToast(
        isMutedRef.current ? 'Suara sedang dalam mode Mute.' : 'Suara alarm sedang aktif berputar.',
        'info'
      );
    }
  }, [showToast]);

  const handleToggleMute = useCallback(() => {
    const nextMuted = !isMutedRef.current;
    setIsMuted(nextMuted);
    setAlertAudioMuted(nextMuted);
    if (nextMuted) {
      setIsAlarmPlaying(false);
      showToast('Suara alarm dinonaktifkan (Mute).', 'info');
    } else {
      showToast('Suara alarm diaktifkan kembali.', 'success');
    }
  }, [showToast]);

  const decreaseAlarmDuration = useCallback(() => {
    setAlarmDuration((prev) => Math.max(1, prev - 1));
  }, []);

  const increaseAlarmDuration = useCallback(() => {
    setAlarmDuration((prev) => Math.min(30, prev + 1));
  }, []);

  const displayTidakRapiDuration = isGatePaused ? 0 : tidakRapiDuration;
  const displayIsAlarmPlaying = isHumanPresent ? false : isAlarmPlaying;
  const isTriggered = displayTidakRapiDuration >= alarmDuration || displayIsAlarmPlaying;
  const countdownRatio = Math.min(1.0, displayTidakRapiDuration / alarmDuration);

  return {
    alarmDuration,
    isMuted,
    lastScanStatus,
    lastScanTime,
    displayTidakRapiDuration,
    displayIsAlarmPlaying,
    isTriggered,
    countdownRatio,
    decreaseAlarmDuration,
    increaseAlarmDuration,
    handleTestAudio,
    handleToggleMute,
    onHumanGateUpdate,
    onScanPrediction,
    resetAlarm,
    stopAudioNow,
  };
}
