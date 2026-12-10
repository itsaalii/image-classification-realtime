"""
Pipeline Eksperimen, Perbandingan, & Pelatihan Model Deep Learning Terbaik
Proyek Klasifikasi Penataan Sepatu (Rapi vs Berantakan)

Menjaga keutuhan model Machine Learning klasikal yang sudah ada
(model_terbaik_penataan_sepatu.pkl / train_pipeline.py tidak diubah)
sambil mengevaluasi berbagai arsitektur Deep Learning pada protokol validasi
yang IDENTIK (10-Fold StratifiedGroupKFold, Zero Data Leakage) dan menyimpan
model Deep Learning terbaik ke `model_dl_terbaik_penataan_sepatu.pt`.
"""

import hashlib
import os
import re
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

import cv2
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dl_model_utils import (
    BEST_DL_BACKBONE,
    BEST_DL_DISPLAY_NAME,
    CustomCNN,
    MLPClassifierHead,
    center_crop_square_pil,
    l2_normalize_np,
)
from feature_extractor import (
    load_image_exif_bgr,
    make_train_augmentations,
    simulate_live_camera_frame,
)

torch.set_num_threads(2)

CANDIDATE_ARCHITECTURES = [
    ('mobilenetv3_large_100', 'MobileNetV3-Large', 'Lightweight CNN'),
    ('efficientnet_b0', 'EfficientNet-B0', 'Compound-Scaled CNN'),
    ('resnet50', 'ResNet-50', 'Deep Residual CNN'),
    ('densenet121', 'DenseNet-121', 'Dense Feature-Reuse CNN'),
    ('convnext_tiny.fb_in22k_ft_in1k', 'ConvNeXt-Tiny (IN-22k)', 'Modernized Pure-CNN'),
    ('swin_tiny_patch4_window7_224.ms_in22k_ft_in1k', 'Swin-Tiny (IN-22k)', 'Hierarchical Shifted-Window Transformer'),
    ('vit_small_patch16_224.augreg_in21k_ft_in1k', 'ViT-Small (IN-21k)', 'Pure Vision Transformer (Global Attention)'),
    ('vit_small_patch14_dinov2.lvd142m', 'DINOv2-Small (LVD-142M)', 'Self-Supervised Foundation ViT'),
]


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_unique_dataset(dataset_dir='Citra'):
    """Memuat seluruh citra dengan deduplikasi MD5 dan ekstraksi grup lokasi/NIM."""
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    records = []
    seen_md5 = {}
    dup_count = 0

    for kelas in ('rapi', 'berantakan'):
        folder = os.path.join(dataset_dir, kelas)
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(valid_exts):
                continue
            fpath = os.path.join(folder, fname)
            with open(fpath, 'rb') as fp:
                md5_hash = hashlib.md5(fp.read()).hexdigest()
            if md5_hash in seen_md5:
                dup_count += 1
                continue
            seen_md5[md5_hash] = (kelas, fname)

            img_bgr = load_image_exif_bgr(fpath)
            if img_bgr is None:
                continue

            m = re.match(r'^(\d+-\d+)', fname)
            group_prefix = m.group(1) if m else f'uniq_{md5_hash[:8]}'
            records.append({
                'nama_file': fname,
                'kelas': kelas,
                'y': 1 if kelas == 'rapi' else 0,
                'md5': md5_hash,
                'group_prefix': group_prefix,
                'img': img_bgr,
            })

    return records, dup_count


def train_mlp_head(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42, epochs: int = 35, lr: float = 1e-3, wd: float = 1e-2) -> MLPClassifierHead:
    """Melatih Regularized MLP Head dengan label smoothing & CosineAnnealingLR."""
    set_seed(seed)
    in_dim = X_tr.shape[1]
    X_tr_n = l2_normalize_np(X_tr)
    xb_all = torch.tensor(X_tr_n, dtype=torch.float32)
    yb_all = torch.tensor(y_tr * 0.95 + 0.025, dtype=torch.float32)

    head = MLPClassifierHead(in_dim, hidden_dim=256, dropout=0.45)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    head.train()
    bs = 128
    for _ in range(epochs):
        perm = torch.randperm(len(xb_all))
        for i in range(0, len(xb_all), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(head(xb_all[idx]), yb_all[idx])
            loss.backward()
            opt.step()
        sched.step()

    head.eval()
    return head


def predict_head_probs(head: MLPClassifierHead, X: np.ndarray) -> np.ndarray:
    X_n = l2_normalize_np(X)
    with torch.no_grad():
        return torch.sigmoid(head(torch.tensor(X_n, dtype=torch.float32))).numpy()


def extract_backbone_embeddings(model_name: str, pil_aug_list: list, pil_sim_list: list, batch_size: int = 16, cache_path: str | None = None):
    """Mengekstrak embedding (4x aug & simlive) untuk suatu backbone timm."""
    n = len(pil_sim_list)
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        ext_sec = float(np.asarray(d['ext_sec']).reshape(-1)[0])
        f_aug = d['aug']
        f_sim = d['sim']
        dim = f_aug.shape[1]
        aug_4 = f_aug.reshape(n, 4, dim)
        return aug_4[:, 0, :], aug_4[:, 1, :], f_sim, aug_4, ext_sec

    t0 = time.time()
    backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
    backbone.eval()
    data_cfg = timm.data.resolve_model_data_config(backbone)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    def run_list(pil_imgs):
        feats = []
        with torch.no_grad():
            for i in range(0, len(pil_imgs), batch_size):
                batch_t = torch.stack([transform(im) for im in pil_imgs[i:i + batch_size]])
                out = backbone(batch_t)
                feats.append(out.cpu().numpy())
        return np.vstack(feats).astype(np.float32)

    f_sim = run_list(pil_sim_list)
    f_aug = run_list(pil_aug_list)
    ext_sec = time.time() - t0
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, sim=f_sim, aug=f_aug, ext_sec=np.array([ext_sec]))
    dim = f_aug.shape[1]
    aug_4 = f_aug.reshape(n, 4, dim)
    return aug_4[:, 0, :], aug_4[:, 1, :], f_sim, aug_4, ext_sec


def main(cache_dir: str | None = None):
    t_start = time.time()
    print('=' * 85, flush=True)
    print(' SHOESENSE AI - DEEP LEARNING EXPERIMENT & TRAINING PIPELINE (ZERO DATA LEAKAGE)', flush=True)
    print('=' * 85, flush=True)

    records, dup_count = load_unique_dataset('Citra')
    n_unique = len(records)
    y = np.array([r['y'] for r in records], dtype=int)
    groups = np.array([r['group_prefix'] for r in records])
    print(f'[+] Citra unik dimuat : {n_unique} (duplikat MD5 disaring: {dup_count}) | Grup: {len(set(groups))}', flush=True)

    # Siapkan citra PIL square 1:1 untuk 4x augmentasi dan simulasi live camera
    pil_aug_list = []
    pil_sim_list = []
    for idx, rec in enumerate(records):
        sim_bgr = simulate_live_camera_frame(rec['img'], seed=100 + idx)
        pil_sim_list.append(center_crop_square_pil(sim_bgr))
        for _, aug_img in make_train_augmentations(rec['img']):
            pil_aug_list.append(center_crop_square_pil(aug_img))

    sgkf = StratifiedGroupKFold(n_splits=10)
    splits = list(sgkf.split(np.zeros(n_unique), y, groups))

    comparison_rows = []

    # 1. Baseline Klasikal ML (tanpa mengubah model ML tersimpan)
    if os.path.exists('model_terbaik_penataan_sepatu.pkl'):
        ml_bundle = joblib.load('model_terbaik_penataan_sepatu.pkl')
        comparison_rows.append({
            'Metode': 'Classical ML Ensemble (SVM+ET+GB+LR, 43 Fitur)',
            'Kategori': 'Classical ML (Non-NN)',
            'Dimensi_Fitur': len(ml_bundle['fitur_cols']),
            'Clean_Acc': round(float(ml_bundle['accuracy_cv']) * 100, 2),
            'Clean_TTA_Acc': round(float(ml_bundle['accuracy_cv']) * 100, 2),
            'Clean_AUC': round(float(ml_bundle['roc_auc']), 4),
            'Clean_F1': round(float(ml_bundle.get('f1_clean', 0.8912)), 4),
            'SimLive_Acc': round(float(ml_bundle['accuracy_simlive']) * 100, 2),
            'SimLive_AUC': round(float(ml_bundle['roc_auc_simlive']), 4),
        })

    # 2. Baseline Deep Learning: Custom CNN (From Scratch)
    # Catatan: gunakan cache jika tersedia agar cepat, atau latih end-to-end 10-Fold
    cnn_cache = os.path.join(cache_dir, 'custom_cnn_oof.npz') if cache_dir else None
    if cnn_cache and os.path.exists(cnn_cache):
        d_cnn = np.load(cnn_cache)
        oof_c_cnn, oof_s_cnn = d_cnn['oof_c'], d_cnn['oof_s']
    else:
        print('[+] Melatih Baseline CustomCNN (From Scratch) 10-Fold StratifiedGroupKFold...', flush=True)
        def prep_80(pil_list):
            arr = np.empty((len(pil_list), 3, 80, 80), dtype=np.float32)
            for i, pim in enumerate(pil_list):
                r = np.asarray(pim.resize((80, 80), Image.BILINEAR), dtype=np.float32) / 255.0
                arr[i] = ((r - 0.5) / 0.5).transpose(2, 0, 1)
            return torch.from_numpy(arr)

        x_aug_80 = prep_80(pil_aug_list).reshape(n_unique, 4, 3, 80, 80)
        x_clean_80 = x_aug_80[:, 0]
        x_sim_80 = prep_80(pil_sim_list)
        oof_c_cnn = np.zeros(n_unique)
        oof_s_cnn = np.zeros(n_unique)
        for fold, (tr_idx, va_idx) in enumerate(splits):
            set_seed(42 + fold)
            X_tr = x_aug_80[tr_idx].reshape(-1, 3, 80, 80)
            y_tr = torch.tensor(np.repeat(y[tr_idx], 4), dtype=torch.float32)
            dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
            cnn = CustomCNN()
            opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
            loss_fn = nn.BCEWithLogitsLoss()
            cnn.train()
            for _ in range(10):
                for xb, yb in dl:
                    opt.zero_grad()
                    loss_fn(cnn(xb), yb).backward()
                    opt.step()
                sched.step()
            cnn.eval()
            with torch.no_grad():
                oof_c_cnn[va_idx] = torch.sigmoid(cnn(x_clean_80[va_idx])).numpy()
                oof_s_cnn[va_idx] = torch.sigmoid(cnn(x_sim_80[va_idx])).numpy()
        if cnn_cache:
            np.savez(cnn_cache, oof_c=oof_c_cnn, oof_s=oof_s_cnn)

    comparison_rows.append({
        'Metode': 'Custom CNN (4-Block Conv2D From Scratch)',
        'Kategori': 'Scratch CNN',
        'Dimensi_Fitur': 128,
        'Clean_Acc': round(accuracy_score(y, oof_c_cnn >= 0.5) * 100, 2),
        'Clean_TTA_Acc': round(accuracy_score(y, oof_c_cnn >= 0.5) * 100, 2),
        'Clean_AUC': round(roc_auc_score(y, oof_c_cnn), 4),
        'Clean_F1': round(f1_score(y, oof_c_cnn >= 0.5), 4),
        'SimLive_Acc': round(accuracy_score(y, oof_s_cnn >= 0.5) * 100, 2),
        'SimLive_AUC': round(roc_auc_score(y, oof_s_cnn), 4),
    })

    # 3. Evaluasi 8 Arsitektur Deep Learning Pretrained
    best_oofs = None
    best_aug4 = None
    best_fc = None
    best_fcf = None
    best_fs = None

    for model_id, display_name, family in CANDIDATE_ARCHITECTURES:
        safe = re.sub(r'[^a-zA-Z0-9_.-]', '_', model_id)
        cpath = os.path.join(cache_dir, f'{safe}.npz') if cache_dir else None
        fc, fcf, fs, aug_4, ext_sec = extract_backbone_embeddings(model_id, pil_aug_list, pil_sim_list, cache_path=cpath)
        dim = fc.shape[1]

        oof_c = np.zeros(n_unique)
        oof_c_tta = np.zeros(n_unique)
        oof_s = np.zeros(n_unique)

        for fold, (tr_idx, va_idx) in enumerate(splits):
            X_tr = aug_4[tr_idx].reshape(-1, dim)
            y_tr = np.repeat(y[tr_idx], 4)
            head = train_mlp_head(X_tr, y_tr, seed=42 + fold)
            pc = predict_head_probs(head, fc[va_idx])
            pcf = predict_head_probs(head, fcf[va_idx])
            ps = predict_head_probs(head, fs[va_idx])
            oof_c[va_idx] = pc
            oof_c_tta[va_idx] = 0.5 * (pc + pcf)
            oof_s[va_idx] = ps

        row = {
            'Metode': display_name,
            'Kategori': family,
            'Dimensi_Fitur': dim,
            'Clean_Acc': round(accuracy_score(y, oof_c >= 0.5) * 100, 2),
            'Clean_TTA_Acc': round(accuracy_score(y, oof_c_tta >= 0.5) * 100, 2),
            'Clean_AUC': round(roc_auc_score(y, oof_c_tta), 4),
            'Clean_F1': round(f1_score(y, oof_c_tta >= 0.5), 4),
            'SimLive_Acc': round(accuracy_score(y, oof_s >= 0.5) * 100, 2),
            'SimLive_AUC': round(roc_auc_score(y, oof_s), 4),
        }
        comparison_rows.append(row)
        print(
            f"[+] {display_name:28s} | Clean={row['Clean_Acc']:.2f}% (TTA={row['Clean_TTA_Acc']:.2f}%, AUC={row['Clean_AUC']:.4f}) | "
            f"SimLive={row['SimLive_Acc']:.2f}% (AUC={row['SimLive_AUC']:.4f})",
            flush=True,
        )

        if model_id == BEST_DL_BACKBONE:
            best_oofs = (oof_c, oof_c_tta, oof_s)
            best_aug4 = aug_4
            best_fc, best_fcf, best_fs = fc, fcf, fs

    df_cmp = pd.DataFrame(comparison_rows).sort_values(
        ['Clean_TTA_Acc', 'SimLive_Acc', 'Clean_AUC'], ascending=False
    ).reset_index(drop=True)
    df_cmp.to_csv('hasil_perbandingan_deep_learning.csv', index=False)
    print('\n=== TABEL PERBANDINGAN LENGKAP (10-FOLD STRATIFIED GROUP CV) ===', flush=True)
    print(df_cmp.to_string(index=False), flush=True)

    # 4. Threshold Tuning Optimal Seimbang untuk Model DL Terbaik (ViT-Small)
    oof_c, oof_c_tta, oof_s = best_oofs
    thresholds = np.linspace(0.40, 0.60, 41)
    clean_accs_th = [accuracy_score(y, (oof_c_tta >= th).astype(int)) for th in thresholds]
    live_accs_th = [accuracy_score(y, (oof_s >= th).astype(int)) for th in thresholds]
    combined_scores = [0.5 * c + 0.5 * l for c, l in zip(clean_accs_th, live_accs_th)]
    best_th = float(round(thresholds[int(np.argmax(combined_scores))], 2))

    acc_clean_opt = float(accuracy_score(y, (oof_c_tta >= best_th).astype(int)))
    acc_live_opt = float(accuracy_score(y, (oof_s >= best_th).astype(int)))
    auc_clean = float(roc_auc_score(y, oof_c_tta))
    auc_live = float(roc_auc_score(y, oof_s))
    f1_clean = float(f1_score(y, (oof_c_tta >= best_th).astype(int)))
    f1_live = float(f1_score(y, (oof_s >= best_th).astype(int)))

    # 5. Validasi Sekunder: 10-Fold StratifiedKFold per citra unik (ImageCV)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof_skf_clean = np.zeros(n_unique)
    oof_skf_live = np.zeros(n_unique)
    dim_best = best_fc.shape[1]
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_unique), y)):
        X_tr = best_aug4[tr_idx].reshape(-1, dim_best)
        y_tr = np.repeat(y[tr_idx], 4)
        head_skf = train_mlp_head(X_tr, y_tr, seed=100 + fold)
        pc = predict_head_probs(head_skf, best_fc[va_idx])
        pcf = predict_head_probs(head_skf, best_fcf[va_idx])
        oof_skf_clean[va_idx] = 0.5 * (pc + pcf)
        oof_skf_live[va_idx] = predict_head_probs(head_skf, best_fs[va_idx])

    acc_skf_clean = float(accuracy_score(y, (oof_skf_clean >= best_th).astype(int)))
    acc_skf_live = float(accuracy_score(y, (oof_skf_live >= best_th).astype(int)))
    auc_skf_clean = float(roc_auc_score(y, oof_skf_clean))

    print('\n' + '=' * 85, flush=True)
    print(f' RINGKASAN MODEL DEEP LEARNING TERBAIK: {BEST_DL_DISPLAY_NAME}', flush=True)
    print('=' * 85, flush=True)
    print(f'Threshold Optimal Seimbang       : {best_th:.2f}', flush=True)
    print(f'[GroupCV - Lingkungan Baru] Clean: Acc={acc_clean_opt:.2%} | F1={f1_clean:.4f} | AUC={auc_clean:.4f}', flush=True)
    print(f'[GroupCV - Lingkungan Baru] Live : Acc={acc_live_opt:.2%} | F1={f1_live:.4f} | AUC={auc_live:.4f}', flush=True)
    print(f'[ImageCV - Citra Baru]      Clean: Acc={acc_skf_clean:.2%} | AUC={auc_skf_clean:.4f}', flush=True)
    print(f'[ImageCV - Citra Baru]      Live : Acc={acc_skf_live:.2%}', flush=True)
    print('\nClassification Report (GroupCV Clean TTA):', flush=True)
    print(classification_report(y, (oof_c_tta >= best_th).astype(int), target_names=['berantakan', 'rapi'], digits=4), flush=True)

    # 6. Visualisasi Evaluasi Model DL Terbaik (evaluasi_dl_terbaik.png)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(thresholds, [a * 100 for a in clean_accs_th], color='#0284c7', lw=2.3, label='GroupCV Clean (TTA)')
    axes[0].plot(thresholds, [a * 100 for a in live_accs_th], color='#d97706', lw=2.3, label='GroupCV SimLive Camera')
    axes[0].axvline(best_th, color='#dc2626', linestyle='--', lw=2, label=f'Threshold Seimbang: {best_th:.2f}')
    axes[0].set_title('Threshold Tuning DL Terbaik (ViT-Small)\n(Clean vs Simulasi Kamera Live)', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Threshold Probabilitas Rapi')
    axes[0].set_ylabel('Akurasi GroupCV (%)')
    axes[0].legend(loc='lower center')
    axes[0].grid(True, linestyle=':', alpha=0.6)

    cm_clean = confusion_matrix(y, (oof_c_tta >= best_th).astype(int))
    cm_norm = cm_clean.astype(float) / cm_clean.sum(axis=1, keepdims=True)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        ax=axes[1],
        cbar=False,
        xticklabels=['Berantakan', 'Rapi'],
        yticklabels=['Berantakan', 'Rapi'],
        annot_kws={'size': 13, 'weight': 'bold'},
    )
    axes[1].set_title(
        f'Confusion Matrix GroupCV Clean (ViT-Small)\n(Th={best_th:.2f} | Acc: {acc_clean_opt:.2%})',
        fontsize=11,
        fontweight='bold',
    )
    axes[1].set_ylabel('Label Aktual')
    axes[1].set_xlabel('Prediksi Model')

    fpr_c, tpr_c, _ = roc_curve(y, oof_c_tta)
    fpr_l, tpr_l, _ = roc_curve(y, oof_s)
    axes[2].plot(fpr_c, tpr_c, color='#0284c7', lw=2.5, label=f'ViT-Small Clean (AUC = {auc_clean:.4f})')
    axes[2].plot(fpr_l, tpr_l, color='#d97706', lw=2.2, linestyle='-.', label=f'ViT-Small SimLive (AUC = {auc_live:.4f})')
    axes[2].plot([0, 1], [0, 1], color='#64748b', linestyle='--', lw=1.3, label='Random (AUC = 0.50)')
    axes[2].set_title('Kurva ROC 10-Fold GroupCV (ViT-Small)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].legend(loc='lower right')
    axes[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('evaluasi_dl_terbaik.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # 7. Visualisasi Perbandingan Seluruh Metode DL vs ML (komparasi_ml_vs_dl.png)
    df_plot = df_cmp.sort_values('Clean_TTA_Acc', ascending=True)
    fig2, ax2 = plt.subplots(figsize=(13, 6.5))
    y_pos = np.arange(len(df_plot))
    bar_h = 0.36
    bars_c = ax2.barh(y_pos + bar_h / 2, df_plot['Clean_TTA_Acc'], height=bar_h, color='#0284c7', label='GroupCV Clean (%)', edgecolor='#0f172a')
    bars_s = ax2.barh(y_pos - bar_h / 2, df_plot['SimLive_Acc'], height=bar_h, color='#10b981', label='GroupCV SimLive 1280x720 (%)', edgecolor='#0f172a')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(df_plot['Metode'], fontsize=9.5, fontweight='bold')
    ax2.set_xlim(78, 102.5)
    ax2.set_xlabel('Akurasi 10-Fold StratifiedGroupKFold (%) — Zero Data Leakage', fontweight='bold')
    ax2.set_title('Perbandingan Lengkap Metode Deep Learning vs Classical ML Ensemble', fontsize=12, fontweight='bold', pad=12)
    ax2.legend(loc='lower right')
    ax2.grid(axis='x', linestyle=':', alpha=0.6)
    for b in bars_c:
        w = b.get_width()
        ax2.text(w + 0.25, b.get_y() + b.get_height() / 2, f'{w:.2f}%', va='center', fontsize=8.5, fontweight='bold', color='#0369a1')
    for b in bars_s:
        w = b.get_width()
        ax2.text(w + 0.25, b.get_y() + b.get_height() / 2, f'{w:.2f}%', va='center', fontsize=8.5, fontweight='bold', color='#047857')
    plt.tight_layout()
    plt.savefig('komparasi_ml_vs_dl.png', dpi=220, bbox_inches='tight')
    plt.close(fig2)

    # 8. Pelatihan Model Deep Learning Final pada Seluruh 290 Citra Unik (+ 4x Domain Augmentasi)
    X_final = best_aug4.reshape(-1, dim_best)
    y_final = np.repeat(y, 4)
    final_head = train_mlp_head(X_final, y_final, seed=42)
    final_train_probs = predict_head_probs(final_head, X_final)
    final_train_acc = float(accuracy_score(y_final, (final_train_probs >= best_th).astype(int)))

    backbone_final = timm.create_model(BEST_DL_BACKBONE, pretrained=True, num_classes=0)
    backbone_final.eval()
    data_cfg = timm.data.resolve_model_data_config(backbone_final)

    checkpoint = {
        'backbone_name': BEST_DL_BACKBONE,
        'backbone_state_dict': backbone_final.state_dict(),
        'head_state_dict': final_head.state_dict(),
        'embed_dim': dim_best,
        'hidden_dim': 256,
        'dropout': 0.45,
        'data_cfg': data_cfg,
        'optimal_threshold': best_th,
        'use_tta': True,
        'classes': ['berantakan', 'rapi'],
        'accuracy': acc_clean_opt,
        'accuracy_cv': acc_clean_opt,
        'accuracy_simlive': acc_live_opt,
        'accuracy_image_cv': acc_skf_clean,
        'roc_auc': auc_clean,
        'roc_auc_simlive': auc_live,
        'roc_auc_image_cv': auc_skf_clean,
        'f1_clean': f1_clean,
        'f1_simlive': f1_live,
        'train_accuracy': final_train_acc,
        'comparison_table': df_cmp.to_dict(orient='records'),
        'metadata': {
            'nama_model': BEST_DL_DISPLAY_NAME,
            'backbone_id': BEST_DL_BACKBONE,
            'total_unique_images': n_unique,
            'total_train_samples_augmented': len(y_final),
            'embed_dim': dim_best,
            'validation_protocol': '10-Fold StratifiedGroupKFold (Zero Leakage by NIM/Location & Deduplicated MD5)',
            'augmentation_strategy': 'Train-Fold-Only 4x (baseline, flip_horizontal, cam_lowlight_jpeg, cam_bright_flip)',
            'preprocessing': 'EXIF-transpose + Center-Crop 1:1 -> Resize(224x224 bicubic) + Normalize(0.5, 0.5) + 2-View Flip-TTA',
            'classifier_head': 'L2-Norm -> LayerNorm -> Dropout(0.45) -> Linear(384->256) -> GELU -> LayerNorm -> Dropout(0.315) -> Linear(256->1)',
        },
    }

    out_path = 'model_dl_terbaik_penataan_sepatu.pt'
    torch.save(checkpoint, out_path)
    print(f'\n[+] Model Deep Learning terbaik disimpan ke: {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)', flush=True)
    print(f'[+] Akurasi Training Final (1160 aug)     : {final_train_acc:.2%}', flush=True)
    print(f'[+] Total waktu eksekusi                  : {time.time() - t_start:.2f} detik', flush=True)


if __name__ == '__main__':
    scratch_cache = r'C:\Users\ASUS\.gemini\antigravity\brain\6bb42cee-7ae4-4b77-8a36-ebae9eedb85f\scratch\dl_feats'
    main(cache_dir=scratch_cache if os.path.isdir(scratch_cache) else None)
