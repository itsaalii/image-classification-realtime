import React from 'react';
import { Image, Camera, Wifi, BrainCircuit, Layers } from 'lucide-react';
import type { AppMode, ModelMethod } from '../types';

interface HeaderProps {
  currentMode: AppMode;
  onSwitchMode: (mode: AppMode) => void;
  modelMethod: ModelMethod;
  onSwitchMethod: (method: ModelMethod) => void;
  mlAccuracy: number;
  dlAccuracy: number;
  dlAvailable: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  currentMode,
  onSwitchMode,
  modelMethod,
  onSwitchMethod,
  mlAccuracy,
  dlAccuracy,
  dlAvailable,
}) => {
  const activeAcc = modelMethod === 'dl' ? dlAccuracy : mlAccuracy;

  return (
    <header className="bg-white/80 backdrop-blur-xl border border-emerald-200/70 rounded-2xl shadow-emerald-soft px-4 sm:px-6 py-4 flex flex-col gap-3.5">
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        {/* Kiri: Logo & Judul */}
        <div className="flex items-center gap-3.5">
          <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-700 via-emerald-500 to-teal-400 flex items-center justify-center text-white shadow-md shadow-emerald-600/25 shrink-0 text-xl">
            👟
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="font-display text-lg sm:text-xl font-extrabold tracking-tight bg-gradient-to-r from-emerald-950 via-emerald-700 to-teal-600 bg-clip-text text-transparent">
                Klasifikasi Penataan Sepatu AI
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold border ${
                  modelMethod === 'dl'
                    ? 'bg-gradient-to-r from-sky-100 to-indigo-50 text-sky-900 border-sky-300/80'
                    : 'bg-gradient-to-r from-emerald-100 to-teal-50 text-emerald-800 border-emerald-300/70'
                }`}
              >
                <span className="relative flex h-2 w-2">
                  <span
                    className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${
                      modelMethod === 'dl' ? 'bg-sky-400' : 'bg-emerald-400'
                    }`}
                  ></span>
                  <span
                    className={`relative inline-flex rounded-full h-2 w-2 ${
                      modelMethod === 'dl' ? 'bg-sky-600' : 'bg-emerald-600'
                    }`}
                  ></span>
                </span>
                {modelMethod === 'dl'
                  ? `Deep Learning (ViT-Small) • GroupCV ${(activeAcc * 100).toFixed(2)}%`
                  : `Machine Learning (43 Fitur) • GroupCV ${(activeAcc * 100).toFixed(2)}%`}
              </span>
            </div>
            <p className="text-xs sm:text-sm text-emerald-900/65 mt-0.5">
              Analisis keteraturan penataan susunan sepatu: <strong>Rapi vs Berantakan</strong>
            </p>
          </div>
        </div>

        {/* Kanan: Tab Switcher Mode */}
        <nav
          aria-label="Pilih Mode Klasifikasi"
          className="bg-emerald-100/60 p-1 rounded-xl inline-flex items-center self-start lg:self-auto border border-emerald-200/80 w-full lg:w-auto"
        >
          <button
            type="button"
            onClick={() => onSwitchMode('image')}
            className={`flex-1 lg:flex-none inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-sm transition-all duration-200 cursor-pointer ${
              currentMode === 'image'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-500 text-white font-semibold shadow-sm shadow-emerald-600/20'
                : 'text-emerald-900/75 hover:text-emerald-950 hover:bg-white/60 font-medium'
            }`}
          >
            <Image className="w-4 h-4" />
            <span>Klasifikasi Foto Sepatu</span>
          </button>
          <button
            type="button"
            onClick={() => onSwitchMode('camera')}
            className={`flex-1 lg:flex-none inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-sm transition-all duration-200 cursor-pointer ${
              currentMode === 'camera'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-500 text-white font-semibold shadow-sm shadow-emerald-600/20'
                : 'text-emerald-900/75 hover:text-emerald-950 hover:bg-white/60 font-medium'
            }`}
          >
            <Camera className="w-4 h-4" />
            <span>Live Kamera</span>
          </button>
          <button
            type="button"
            onClick={() => onSwitchMode('esp32')}
            className={`flex-1 lg:flex-none inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-sm transition-all duration-200 cursor-pointer ${
              currentMode === 'esp32'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-500 text-white font-semibold shadow-sm shadow-emerald-600/20'
                : 'text-emerald-900/75 hover:text-emerald-950 hover:bg-white/60 font-medium'
            }`}
          >
            <Wifi className="w-4 h-4" />
            <span>ESP32-CAM</span>
          </button>
        </nav>
      </div>

      {/* Bar Pemilihan Metode Terbaik: Machine Learning vs Deep Learning */}
      <div className="pt-2.5 border-t border-emerald-100/90 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
        <div className="flex items-center gap-2 text-xs text-emerald-950/80">
          <span className="font-bold">Metode Klasifikasi Aktif:</span>
          <span className="text-emerald-800/75 hidden md:inline">
            Pilih metode terbaik antara Machine Learning klasikal atau Deep Learning.
          </span>
        </div>

        <div
          role="group"
          aria-label="Pilih Metode Machine Learning atau Deep Learning"
          className="inline-flex items-center bg-slate-100/90 p-1 rounded-xl border border-slate-200/90 self-start sm:self-auto w-full sm:w-auto"
        >
          <button
            type="button"
            onClick={() => onSwitchMethod('ml')}
            className={`flex-1 sm:flex-none inline-flex items-center justify-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all duration-200 cursor-pointer ${
              modelMethod === 'ml'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-500 text-white shadow-sm'
                : 'text-slate-700 hover:text-emerald-900 hover:bg-white/70'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Machine Learning</span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                modelMethod === 'ml'
                  ? 'bg-white/20 text-white'
                  : 'bg-emerald-100 text-emerald-800'
              }`}
            >
              {(mlAccuracy * 100).toFixed(2)}%
            </span>
          </button>

          <button
            type="button"
            disabled={!dlAvailable}
            onClick={() => onSwitchMethod('dl')}
            title={
              dlAvailable
                ? 'Gunakan model Deep Learning terbaik (ViT-Small)'
                : 'Model Deep Learning belum tersedia di server'
            }
            className={`flex-1 sm:flex-none inline-flex items-center justify-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all duration-200 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
              modelMethod === 'dl'
                ? 'bg-gradient-to-r from-sky-600 to-indigo-600 text-white shadow-sm'
                : 'text-slate-700 hover:text-sky-900 hover:bg-white/70'
            }`}
          >
            <BrainCircuit className="w-3.5 h-3.5" />
            <span>Deep Learning</span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                modelMethod === 'dl'
                  ? 'bg-white/20 text-white'
                  : 'bg-sky-100 text-sky-800'
              }`}
            >
              {dlAvailable ? `${(dlAccuracy * 100).toFixed(2)}%` : 'N/A'}
            </span>
          </button>
        </div>
      </div>
    </header>
  );
};
