import React, { useState } from 'react';
import type { PredictionResponse, ModelMethod } from '../types';
import { Copy, RotateCcw, BrainCircuit, Zap, Layers, Info, Check, CheckCircle2, AlertTriangle, Camera } from 'lucide-react';

interface ResultCardProps {
  result: PredictionResponse | null;
  isLoading: boolean;
  onReset: () => void;
  imageUrl?: string | null;
  activeMethod: ModelMethod;
}

export const ResultCard: React.FC<ResultCardProps> = ({
  result,
  isLoading,
  onReset,
  imageUrl,
  activeMethod,
}) => {
  const [copied, setCopied] = useState(false);

  const resultMethod: ModelMethod = result?.method || (result?.dl_metrics ? 'dl' : 'ml');
  const resultModelLabel =
    result?.model_name ||
    (resultMethod === 'dl'
      ? 'Vision Transformer (ViT-Small • Deep Learning)'
      : 'Weighted Soft Voting (43 Fitur • Machine Learning)');

  const handleCopy = () => {
    if (!result) return;
    const isRapi = result.is_rapi;

    const text = `Hasil Klasifikasi Penataan Sepatu AI
Metode: ${resultMethod === 'dl' ? 'Deep Learning' : 'Machine Learning'}
Model: ${resultModelLabel}
Status: ${isRapi ? 'Penataan Rapi' : 'Penataan Berantakan'}
Confidence: ${result.confidence.toFixed(2)}%
Waktu Inferensi: ${result.inference_time_ms || 0} ms
Ringkasan: ${result.summary || (isRapi ? 'Susunan sepatu rapi berpasangan sejajar dengan orientasi konsisten.' : 'Sepatu berserakan dengan orientasi acak miring atau tali tidak beraturan.')}`;

    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const isRapi = result?.is_rapi ?? true;
  const displayImage =
    imageUrl ||
    (result?.image_b64
      ? result.image_b64.startsWith('data:')
        ? result.image_b64
        : `data:image/jpeg;base64,${result.image_b64}`
      : null);

  return (
    <section className="bg-white/80 backdrop-blur-xl border border-emerald-200/70 rounded-2xl shadow-emerald-soft p-5 sm:p-6 flex flex-col justify-between h-full min-h-[460px]">
      <div>
        {/* Header Panel Kanan */}
        <div className="flex items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="font-display text-base font-bold text-emerald-950">
              Hasil Klasifikasi Penataan
            </h2>
            <p className="text-xs text-emerald-900/65 mt-0.5">
              Prediksi status: <strong>Penataan Rapi</strong> vs <strong>Penataan Berantakan</strong>.
            </p>
          </div>

          {result && !isLoading && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200/80 transition cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Tersalin' : 'Salin Hasil'}</span>
              </button>
              <button
                type="button"
                onClick={onReset}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-white/80 hover:bg-rose-50 text-emerald-900/75 hover:text-rose-600 border border-emerald-200/80 hover:border-rose-200 transition cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            </div>
          )}
        </div>

        {/* STATE 1: KOSONG (AWAL) */}
        {!result && !isLoading && (
          <div className="flex flex-col items-center justify-center text-center py-12 px-4">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-emerald-100/90 to-teal-100/80 text-emerald-600 flex items-center justify-center mb-4 border border-emerald-200/80 shadow-sm text-3xl">
              👟
            </div>
            <h3 className="text-sm font-bold text-emerald-950">Belum Ada Analisis Penataan</h3>
            <p className="text-xs sm:text-sm text-emerald-900/65 max-w-xs mt-1.5 leading-relaxed">
              Unggah foto sepatu di sebelah kiri untuk mendeteksi apakah susunan <strong>Rapi</strong> atau <strong>Berantakan</strong> menggunakan metode{' '}
              <strong>{activeMethod === 'dl' ? 'Deep Learning (ViT-Small)' : 'Machine Learning (43 Fitur)'}</strong>.
            </p>
          </div>
        )}

        {/* STATE 2: MEMPROSES / LOADING */}
        {isLoading && (
          <div className="flex flex-col items-center justify-center text-center py-12 px-4">
            <div className="relative w-16 h-16 flex items-center justify-center mb-4">
              <div className="absolute inset-0 rounded-2xl border-4 border-emerald-100"></div>
              <div
                className={`absolute inset-0 rounded-2xl border-4 animate-spin ${
                  activeMethod === 'dl'
                    ? 'border-sky-600 border-t-indigo-300'
                    : 'border-emerald-600 border-t-lime-400'
                }`}
              ></div>
              <BrainCircuit
                className={`w-7 h-7 animate-pulse ${
                  activeMethod === 'dl' ? 'text-sky-600' : 'text-emerald-600'
                }`}
              />
            </div>
            <h3 className="text-sm font-bold text-emerald-950">
              {activeMethod === 'dl'
                ? 'Menjalankan Inferensi Deep Learning (ViT-Small)...'
                : 'Menganalisis 43 Fitur Domain-Invariant...'}
            </h3>
            <p className="text-xs text-emerald-800/70 mt-1">
              {activeMethod === 'dl'
                ? 'Center-Crop 1:1 -> Vision Transformer Patch-16 Attention + 2-View Flip-TTA'
                : 'Mengekstrak HSV/Kontras, GLCM Multi-Arah, Tepi, HOG, Garis Hough, Kontur, dan SIFT'}
            </p>
            <div className="w-52 h-2 bg-emerald-100 rounded-full overflow-hidden mt-4 border border-emerald-200/70">
              <div
                className={`h-full rounded-full animate-pulse w-3/4 ${
                  activeMethod === 'dl'
                    ? 'bg-gradient-to-r from-sky-600 via-indigo-500 to-cyan-400'
                    : 'bg-gradient-to-r from-emerald-600 via-green-500 to-lime-400'
                }`}
              ></div>
            </div>
          </div>
        )}

        {/* STATE 3: HASIL PREDIKSI */}
        {result && !isLoading && (
          <div className="flex flex-col gap-4">
            {/* Foto Hasil Jepretan / Upload yang Dianalisis */}
            {displayImage && (
              <div className="relative w-full h-44 sm:h-56 rounded-2xl overflow-hidden bg-slate-950/5 border border-emerald-200/90 shadow-sm flex items-center justify-center group">
                <img
                  src={displayImage}
                  alt="Foto Hasil Analisis Sepatu"
                  className="w-full h-full object-cover sm:object-contain transition-transform duration-300 group-hover:scale-102"
                />
                <div className="absolute top-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-black/65 backdrop-blur-md text-[11px] font-semibold text-white border border-white/10 flex items-center gap-1.5 shadow-sm">
                  <Camera className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Foto yang Dianalisis AI</span>
                </div>
                <div
                  className={`absolute top-2.5 right-2.5 px-2.5 py-1 rounded-lg backdrop-blur-md text-[11px] font-bold text-white border border-white/15 shadow-sm ${
                    resultMethod === 'dl' ? 'bg-sky-600/85' : 'bg-emerald-700/85'
                  }`}
                >
                  {resultMethod === 'dl' ? 'Deep Learning' : 'Machine Learning'}
                </div>
              </div>
            )}

            {/* Kartu Prediksi Utama */}
            <div
              className={`rounded-2xl border p-4 sm:p-5 shadow-sm transition-all duration-300 ${
                isRapi
                  ? 'bg-gradient-to-br from-emerald-50 via-teal-50/60 to-white border-emerald-300'
                  : 'bg-gradient-to-br from-rose-50 via-red-50/50 to-white border-rose-300'
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2 mb-1.5">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-800/70">
                      Status Klasifikasi
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${
                        resultMethod === 'dl'
                          ? 'bg-sky-100 text-sky-900 border-sky-300'
                          : 'bg-emerald-100 text-emerald-900 border-emerald-300'
                      }`}
                    >
                      {resultMethod === 'dl' ? 'Deep Learning • ViT-Small' : 'Machine Learning • Ensemble'}
                    </span>
                  </div>
                  <h3
                    className={`font-display text-2xl sm:text-3xl font-extrabold tracking-tight flex items-center gap-2 ${
                      isRapi ? 'text-emerald-800' : 'text-rose-800'
                    }`}
                  >
                    {isRapi ? (
                      <CheckCircle2 className="w-7 h-7 text-emerald-600 shrink-0" />
                    ) : (
                      <AlertTriangle className="w-7 h-7 text-rose-600 shrink-0" />
                    )}
                    <span>{isRapi ? 'Penataan Rapi' : 'Penataan Berantakan'}</span>
                  </h3>
                </div>

                <div className="text-right">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-800/65 block">
                    Confidence
                  </span>
                  <span
                    className={`text-xl font-extrabold ${
                      isRapi ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {result.confidence.toFixed(1)}%
                  </span>
                </div>
              </div>

              {/* Metadata Inferensi */}
              <div className="mt-3.5 pt-3 border-t border-emerald-200/70 flex flex-wrap items-center justify-between gap-2 text-xs text-emerald-900/70">
                <span className="inline-flex items-center gap-1.5">
                  <Zap className="w-3.5 h-3.5 text-emerald-600" />
                  Waktu inferensi: <strong className="text-emerald-950">{result.inference_time_ms || 0} ms</strong>
                </span>
                <span className="inline-flex items-center gap-1.5 text-emerald-900/75 font-medium">
                  {resultMethod === 'dl' ? (
                    <BrainCircuit className="w-3.5 h-3.5 text-sky-600" />
                  ) : (
                    <Layers className="w-3.5 h-3.5 text-teal-600" />
                  )}
                  <span>
                    {resultMethod === 'dl'
                      ? 'ViT-Small + Regularized MLP (TTA)'
                      : 'Weighted Soft Voting (43 Fitur)'}
                  </span>
                </span>
              </div>
            </div>

            {/* Ringkasan Analisis Karakteristik */}
            <div className="rounded-xl bg-emerald-50/70 border border-emerald-200/70 p-3.5 flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-600 to-teal-500 text-white flex items-center justify-center shrink-0 mt-0.5 shadow-sm">
                <Info className="w-4 h-4" />
              </div>
              <div>
                <h4 className="text-xs font-bold text-emerald-950">
                  Ringkasan Analisis Karakteristik Citra
                </h4>
                <p className="text-xs text-emerald-900/80 mt-1 leading-relaxed">
                  {result.summary ||
                    (isRapi
                      ? 'Sepatu berpasangan ditata sejajar berdampingan, sudut orientasi konsisten, tidak saling menumpuk, dan tali sepatu terselip tertib.'
                      : 'Sepatu berserakan dengan orientasi acak miring, letak pasangan terpisah, posisi miring menampakkan sol, atau tali sepatu kusut.')}
                </p>
              </div>
            </div>

            {/* Metrik Fitur Kunci (ML) atau Metrik Deep Learning (DL) */}
            {resultMethod === 'dl' && result.dl_metrics ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
                <div className="p-2.5 rounded-xl bg-sky-50/60 border border-sky-200/70">
                  <span className="text-sky-900/65 block">Prob. Rapi</span>
                  <strong className="text-sky-950 font-bold">
                    {(result.prob_rapi * 100).toFixed(2)}%
                  </strong>
                </div>
                <div className="p-2.5 rounded-xl bg-sky-50/60 border border-sky-200/70">
                  <span className="text-sky-900/65 block">Prob. Berantakan</span>
                  <strong className="text-sky-950 font-bold">
                    {(result.prob_berantakan * 100).toFixed(2)}%
                  </strong>
                </div>
                <div className="p-2.5 rounded-xl bg-sky-50/60 border border-sky-200/70">
                  <span className="text-sky-900/65 block">Konsistensi TTA</span>
                  <strong className="text-sky-950 font-bold">
                    {(result.dl_metrics.tta_consistency * 100).toFixed(1)}%
                  </strong>
                </div>
                <div className="p-2.5 rounded-xl bg-sky-50/60 border border-sky-200/70">
                  <span className="text-sky-900/65 block">Threshold / Embed</span>
                  <strong className="text-sky-950 font-bold">
                    {result.threshold.toFixed(2)} / {result.dl_metrics.embed_dim}D
                  </strong>
                </div>
              </div>
            ) : (
              result.features && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
                  <div className="p-2.5 rounded-xl bg-emerald-50/50 border border-emerald-200/60">
                    <span className="text-emerald-800/60 block">GLCM Entropy</span>
                    <strong className="text-emerald-950 font-bold">
                      {result.features['glcm_entropy']?.toFixed(2) ?? '-'}
                    </strong>
                  </div>
                  <div className="p-2.5 rounded-xl bg-emerald-50/50 border border-emerald-200/60">
                    <span className="text-emerald-800/60 block">Edge Density</span>
                    <strong className="text-emerald-950 font-bold">
                      {result.features['edge_density']?.toFixed(3) ?? '-'}
                    </strong>
                  </div>
                  <div className="p-2.5 rounded-xl bg-emerald-50/50 border border-emerald-200/60">
                    <span className="text-emerald-800/60 block">Num Contours</span>
                    <strong className="text-emerald-950 font-bold">
                      {result.features['num_contours']?.toFixed(0) ?? '-'} kontur
                    </strong>
                  </div>
                  <div className="p-2.5 rounded-xl bg-emerald-50/50 border border-emerald-200/60">
                    <span className="text-emerald-800/60 block">Contour Solidity</span>
                    <strong className="text-emerald-950 font-bold">
                      {result.features['contour_solidity']?.toFixed(2) ?? '-'}
                    </strong>
                  </div>
                </div>
              )
            )}
          </div>
        )}
      </div>
    </section>
  );
};
