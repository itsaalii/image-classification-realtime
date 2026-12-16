import React from 'react';
import { Volume2, VolumeX, Sliders, AlertTriangle, CheckCircle2, Music } from 'lucide-react';
import type { ScanStatus } from '../hooks/useMonaAlarm';

interface AlarmStatusCardProps {
  isActive: boolean;
  lastScanStatus: ScanStatus;
  lastScanTime: string | null;
  isMuted: boolean;
  isHumanPresent: boolean;
  alarmDuration: number;
  displayTidakRapiDuration: number;
  displayIsAlarmPlaying: boolean;
  isTriggered: boolean;
  countdownRatio: number;
}

export const AlarmStatusCard: React.FC<AlarmStatusCardProps> = ({
  isActive,
  lastScanStatus,
  lastScanTime,
  isMuted,
  isHumanPresent,
  alarmDuration,
  displayTidakRapiDuration,
  displayIsAlarmPlaying,
  isTriggered,
  countdownRatio,
}) => {
  return (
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
                isActive ? 'animate-pulse' : ''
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
              ({!isActive ? 'Terakhir ' : ''}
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
              <span>
                Terpicu ({displayTidakRapiDuration.toFixed(1)}s / {alarmDuration}s)
              </span>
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

      {/* Progress Bar Waktu Deteksi / Hitung Mundur Alarm */}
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
              : `0.0s / ${alarmDuration}s (${isActive ? 'Siaga Pemindaian' : 'Kamera Mati'})`}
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
  );
};

interface AlarmDurationControlProps {
  alarmDuration: number;
  onDecrease: () => void;
  onIncrease: () => void;
}

export const AlarmDurationControl: React.FC<AlarmDurationControlProps> = ({
  alarmDuration,
  onDecrease,
  onIncrease,
}) => (
  <div className="flex items-center gap-2">
    <Sliders className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
    <span className="font-semibold text-emerald-950 shrink-0">Durasi Alarm:</span>
    <div className="flex items-center gap-1 bg-white border border-emerald-200 rounded-lg p-0.5 shadow-2xs">
      <button
        type="button"
        onClick={onDecrease}
        title="Kurangi durasi 1 detik"
        className="w-6 h-6 flex items-center justify-center rounded hover:bg-emerald-100 text-emerald-800 font-bold transition cursor-pointer"
      >
        -
      </button>
      <span className="px-2 font-bold text-emerald-950">{alarmDuration}s</span>
      <button
        type="button"
        onClick={onIncrease}
        title="Tambah durasi 1 detik"
        className="w-6 h-6 flex items-center justify-center rounded hover:bg-emerald-100 text-emerald-800 font-bold transition cursor-pointer"
      >
        +
      </button>
    </div>
  </div>
);

interface AlarmAudioButtonsProps {
  isMuted: boolean;
  isHumanPresent: boolean;
  onToggleMute: () => void;
  onTestAudio: () => void;
}

export const AlarmAudioButtons: React.FC<AlarmAudioButtonsProps> = ({
  isMuted,
  isHumanPresent,
  onToggleMute,
  onTestAudio,
}) => (
  <div className="flex items-center justify-end gap-1.5">
    <button
      type="button"
      onClick={onToggleMute}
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
      onClick={onTestAudio}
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
);
