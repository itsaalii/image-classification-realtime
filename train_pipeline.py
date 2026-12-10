"""
Pipeline Pelatihan & Evaluasi Zero Data Leakage (Murni Non-Neural Network)
Proyek Klasifikasi Penataan Sepatu (Rapi vs Berantakan)

Perbaikan utama terhadap versi sebelumnya:
1. Deduplikasi MD5 (300 file -> 290 citra unik) & normalisasi orientasi EXIF.
2. StratifiedGroupKFold (10-Fold) berdasarkan kelompok lokasi/NIM agar foto
   dari lingkungan yang sama maupun variasi augmentasi tidak bocor ke validasi.
3. StandardScaler dan augmentasi domain-kamera (flip, low-light blur JPEG,
   bright flip) diterapkan EKSKLUSIF di dalam training fold.
4. Penggantian 24 fitur lama (raw RGB bias) menjadi 43 fitur domain-invariant
   (HSV normalized contrast, GLCM 4-arah + anisotropi, adaptive Canny/Sobel,
   HOG global + konsistensi kuadran 2x2, Hough line alignment, kontur/Hu, SIFT).
5. Regularisasi seluruh model klasikal ansambel (SVM RBF, Extra Trees,
   Gradient Boosting, Logistic Regression) + pengujian stres simulasi kamera live.
"""

import hashlib
import os
import re
import time
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_extractor import (
    FEATURE_CATEGORY_COUNTS,
    FEATURE_NAMES,
    extract_43_features,
    load_image_exif_bgr,
    make_train_augmentations,
    simulate_live_camera_frame,
)


def build_ensemble():
    """Membangun Weighted Soft Voting Ensemble Klasikal Terregularisasi."""
    model_svm = SVC(kernel='rbf', C=1.5, gamma='scale', probability=True, random_state=42)
    model_et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=42,
    )
    model_gb = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
    )
    model_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42)

    return VotingClassifier(
        estimators=[
            ('svm', model_svm),
            ('et', model_et),
            ('gb', model_gb),
            ('lr', model_lr),
        ],
        voting='soft',
        weights=[2.0, 2.0, 1.5, 1.0],
    )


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


def main():
    t_start = time.time()
    print('=' * 80)
    print(' SHOESENSE AI - ZERO-LEAKAGE CLASSICAL ML TRAINING PIPELINE (43 FITUR)')
    print('=' * 80)

    records, dup_count = load_unique_dataset('Citra')
    n_unique = len(records)
    n_rapi = sum(r['y'] for r in records)
    n_berantakan = n_unique - n_rapi
    n_groups = len(set(r['group_prefix'] for r in records))
    print(f'[+] Citra unik dimuat  : {n_unique} (duplikat identik disaring: {dup_count})')
    print(f'[+] Distribusi kelas   : rapi={n_rapi}, berantakan={n_berantakan}')
    print(f'[+] Grup lingkungan    : {n_groups} grup unik (NIM / lokasi)')

    # Ekstraksi fitur: baseline, 4 augmentasi train, dan simulasi kamera live
    t_ext = time.time()
    clean_rows = []
    aug_rows = []
    aug_per_image = []
    simlive_rows = []

    for idx, rec in enumerate(records):
        _, feat_clean = extract_43_features(rec['img'])
        clean_rows.append(feat_clean)

        per_img_augs = []
        for jenis_aug, aug_img in make_train_augmentations(rec['img']):
            _, feat_aug = extract_43_features(aug_img)
            per_img_augs.append([feat_aug[c] for c in FEATURE_NAMES])
            row_csv = {
                'nama_file': rec['nama_file'],
                'kelas': rec['kelas'],
                'jenis_augmentasi': jenis_aug,
                'group_prefix': rec['group_prefix'],
                'md5': rec['md5'],
            }
            row_csv.update(feat_aug)
            aug_rows.append(row_csv)
        aug_per_image.append(np.array(per_img_augs, dtype=np.float64))

        sim_img = simulate_live_camera_frame(rec['img'], seed=100 + idx)
        _, feat_sim = extract_43_features(sim_img)
        simlive_rows.append(feat_sim)

    df_clean = pd.DataFrame(clean_rows)[FEATURE_NAMES]
    df_simlive = pd.DataFrame(simlive_rows)[FEATURE_NAMES]
    df_aug = pd.DataFrame(aug_rows)
    df_aug.to_csv('hasil_ekstraksi_fitur_augmentasi.csv', index=False)

    X_clean = df_clean.values
    X_simlive = df_simlive.values
    y = np.array([r['y'] for r in records], dtype=int)
    groups = np.array([r['group_prefix'] for r in records])

    print(f'[+] Ekstraksi 43 fitur selesai dalam {time.time() - t_ext:.2f}s')
    print(f'[+] Dataset augmentasi disimpan ke hasil_ekstraksi_fitur_augmentasi.csv ({len(df_aug)} baris)')

    # ==========================================================================
    # Evaluasi Utama: 10-Fold StratifiedGroupKFold (Zero Environment/Aug Leakage)
    # ==========================================================================
    sgkf = StratifiedGroupKFold(n_splits=10)
    oof_clean = np.zeros(n_unique, dtype=np.float64)
    oof_simlive = np.zeros(n_unique, dtype=np.float64)
    train_accs = []

    base_oofs = {k: np.zeros(n_unique, dtype=np.float64) for k in ('svm', 'et', 'gb', 'lr')}

    print('\n--- 10-FOLD STRATIFIED GROUP CV (ZERO LEAKAGE BY LOKASI/NIM) ---')
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_clean, y, groups), 1):
        X_tr = np.vstack([aug_per_image[i] for i in tr_idx])
        y_tr = np.repeat(y[tr_idx], 4)
        X_vc = X_clean[va_idx]
        X_vl = X_simlive[va_idx]

        scaler_fold = StandardScaler().fit(X_tr)
        X_tr_s = scaler_fold.transform(X_tr)
        X_vc_s = scaler_fold.transform(X_vc)
        X_vl_s = scaler_fold.transform(X_vl)

        clf = build_ensemble()
        clf.fit(X_tr_s, y_tr)

        train_accs.append(accuracy_score(y_tr, clf.predict(X_tr_s)))
        p_clean = clf.predict_proba(X_vc_s)[:, 1]
        p_live = clf.predict_proba(X_vl_s)[:, 1]
        oof_clean[va_idx] = p_clean
        oof_simlive[va_idx] = p_live

        for name, est in clf.named_estimators_.items():
            base_oofs[name][va_idx] = est.predict_proba(X_vc_s)[:, 1]

        acc_c = accuracy_score(y[va_idx], (p_clean >= 0.50).astype(int))
        acc_l = accuracy_score(y[va_idx], (p_live >= 0.50).astype(int))
        print(
            f'  [Fold {fold:2d}] Train={len(tr_idx):3d} imgs ({len(X_tr):4d} aug) | '
            f'Val={len(va_idx):2d} | CleanAcc={acc_c:.2%} | SimLiveAcc={acc_l:.2%}'
        )

    # Evaluasi Sekunder: 10-Fold StratifiedKFold per citra unik (train aug tetap di dalam fold)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof_skf_clean = np.zeros(n_unique, dtype=np.float64)
    oof_skf_live = np.zeros(n_unique, dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_clean, y):
        X_tr = np.vstack([aug_per_image[i] for i in tr_idx])
        y_tr = np.repeat(y[tr_idx], 4)
        sc = StandardScaler().fit(X_tr)
        clf = build_ensemble().fit(sc.transform(X_tr), y_tr)
        oof_skf_clean[va_idx] = clf.predict_proba(sc.transform(X_clean[va_idx]))[:, 1]
        oof_skf_live[va_idx] = clf.predict_proba(sc.transform(X_simlive[va_idx]))[:, 1]

    # Pencarian Threshold Optimal Seimbang (memaksimalkan rata-rata akurasi Clean & SimLive OOF)
    thresholds = np.linspace(0.40, 0.60, 41)
    clean_accs_th = [accuracy_score(y, (oof_clean >= th).astype(int)) for th in thresholds]
    live_accs_th = [accuracy_score(y, (oof_simlive >= th).astype(int)) for th in thresholds]
    combined_scores = [0.5 * c + 0.5 * l for c, l in zip(clean_accs_th, live_accs_th)]
    best_idx = int(np.argmax(combined_scores))
    best_th = float(round(thresholds[best_idx], 2))

    acc_clean_opt = float(accuracy_score(y, (oof_clean >= best_th).astype(int)))
    acc_live_opt = float(accuracy_score(y, (oof_simlive >= best_th).astype(int)))
    auc_clean = float(roc_auc_score(y, oof_clean))
    auc_live = float(roc_auc_score(y, oof_simlive))
    f1_clean = float(f1_score(y, (oof_clean >= best_th).astype(int)))
    f1_live = float(f1_score(y, (oof_simlive >= best_th).astype(int)))

    acc_skf_clean = float(accuracy_score(y, (oof_skf_clean >= best_th).astype(int)))
    acc_skf_live = float(accuracy_score(y, (oof_skf_live >= best_th).astype(int)))
    auc_skf_clean = float(roc_auc_score(y, oof_skf_clean))

    print('\n' + '=' * 80)
    print(' RINGKASAN KINERJA MODEL BARU (BEBAS LEAKAGE)')
    print('=' * 80)
    print(f'Threshold Optimal Seimbang       : {best_th:.2f}')
    print(f'Rata-rata Akurasi Train (Fold)   : {np.mean(train_accs):.2%}')
    print(f'[GroupCV - Lingkungan Baru] Clean: Acc={acc_clean_opt:.2%} | F1={f1_clean:.4f} | AUC={auc_clean:.4f}')
    print(f'[GroupCV - Lingkungan Baru] Live : Acc={acc_live_opt:.2%} | F1={f1_live:.4f} | AUC={auc_live:.4f}')
    print(f'[ImageCV - Citra Baru]      Clean: Acc={acc_skf_clean:.2%} | AUC={auc_skf_clean:.4f}')
    print(f'[ImageCV - Citra Baru]      Live : Acc={acc_skf_live:.2%}')
    print('\nKinerja Base Estimators (GroupCV Clean OOF @ 0.50):')
    for name, probs in base_oofs.items():
        print(
            f'  - {name.upper():3s}: Acc={accuracy_score(y, probs >= 0.50):.2%} | '
            f'AUC={roc_auc_score(y, probs):.4f}'
        )

    print('\nClassification Report (GroupCV Clean OOF):')
    print(classification_report(y, (oof_clean >= best_th).astype(int), target_names=['berantakan', 'rapi'], digits=4))
    print('Classification Report (GroupCV SimLive OOF):')
    print(classification_report(y, (oof_simlive >= best_th).astype(int), target_names=['berantakan', 'rapi'], digits=4))

    # ==========================================================================
    # Visualisasi Evaluasi Model (evaluasi_model_augmentasi.png)
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(thresholds, [a * 100 for a in clean_accs_th], color='#1b7a53', lw=2.3, label='GroupCV Clean')
    axes[0].plot(thresholds, [a * 100 for a in live_accs_th], color='#d97706', lw=2.3, label='GroupCV SimLive Camera')
    axes[0].axvline(best_th, color='#dc2626', linestyle='--', lw=2, label=f'Threshold Seimbang: {best_th:.2f}')
    axes[0].set_title('Threshold Tuning Bebas Leakage\n(Clean vs Simulasi Kamera Live)', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Threshold Probabilitas Rapi')
    axes[0].set_ylabel('Akurasi GroupCV (%)')
    axes[0].legend(loc='lower center')
    axes[0].grid(True, linestyle=':', alpha=0.6)

    cm_live = confusion_matrix(y, (oof_simlive >= best_th).astype(int))
    cm_norm = cm_live.astype(float) / cm_live.sum(axis=1, keepdims=True)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2%',
        cmap='Greens',
        ax=axes[1],
        cbar=False,
        xticklabels=['Berantakan', 'Rapi'],
        yticklabels=['Berantakan', 'Rapi'],
        annot_kws={'size': 13, 'weight': 'bold'},
    )
    axes[1].set_title(
        f'Confusion Matrix Simulasi Kamera Live\n(GroupCV Th={best_th:.2f} | Acc: {acc_live_opt:.2%})',
        fontsize=11,
        fontweight='bold',
    )
    axes[1].set_ylabel('Label Aktual')
    axes[1].set_xlabel('Prediksi Model')

    fpr_c, tpr_c, _ = roc_curve(y, oof_clean)
    fpr_l, tpr_l, _ = roc_curve(y, oof_simlive)
    axes[2].plot(fpr_c, tpr_c, color='#059669', lw=2.5, label=f'Clean GroupCV (AUC = {auc_clean:.4f})')
    axes[2].plot(fpr_l, tpr_l, color='#d97706', lw=2.2, linestyle='-.', label=f'SimLive GroupCV (AUC = {auc_live:.4f})')
    axes[2].plot([0, 1], [0, 1], color='#64748b', linestyle='--', lw=1.3, label='Random (AUC = 0.50)')
    axes[2].set_title('Kurva ROC GroupCV (290 Citra Unik)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].legend(loc='lower right')
    axes[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('evaluasi_model_augmentasi.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Visualisasi Perbandingan Sebelum vs Sesudah Perbaikan (komparasi_evolusi_lengkap.png)
    fig2, ax2 = plt.subplots(figsize=(12, 5.5))
    labels = [
        'Model Lama (24 Fitur)\nGroupCV Clean',
        'Model Lama (24 Fitur)\nGroupCV SimLive',
        'Model Baru (43 Fitur)\nGroupCV Clean',
        'Model Baru (43 Fitur)\nGroupCV SimLive',
        'Model Baru (43 Fitur)\n10-Fold ImageCV Clean',
    ]
    vals = [83.25, 70.94, acc_clean_opt * 100, acc_live_opt * 100, acc_skf_clean * 100]
    colors = ['#94a3b8', '#ef4444', '#10b981', '#0d9488', '#047857']
    bars = ax2.bar(labels, vals, color=colors, edgecolor='#0f172a', width=0.52)
    ax2.set_ylim(55, 100)
    ax2.set_ylabel('Akurasi Validasi Bebas Leakage (%)', fontweight='bold')
    ax2.set_title('Perbandingan Generalisasi Sebelum vs Sesudah Perbaikan (Non-Neural Network)', fontweight='bold', pad=12)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f'{h:.2f}%', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig('komparasi_evolusi_lengkap.png', dpi=220, bbox_inches='tight')
    plt.close(fig2)

    # ==========================================================================
    # Pelatihan Model Final pada Seluruh 290 Citra Unik (+ 4x Domain Augmentasi)
    # ==========================================================================
    X_final = np.vstack(aug_per_image)
    y_final = np.repeat(y, 4)
    final_scaler = StandardScaler().fit(X_final)
    X_final_s = final_scaler.transform(X_final)

    final_model = build_ensemble()
    final_model.fit(X_final_s, y_final)
    final_train_acc = float(accuracy_score(y_final, final_model.predict(X_final_s)))

    bundle = {
        'model': final_model,
        'scaler': final_scaler,
        'fitur_cols': FEATURE_NAMES,
        'optimal_threshold': best_th,
        'classes': np.array(['berantakan', 'rapi']),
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
        'metadata': {
            'nama_model': 'Regularized Weighted Soft Voting Ensemble (SVM:2, ET:2, GB:1.5, LR:1)',
            'total_unique_images': n_unique,
            'total_train_samples_augmented': len(y_final),
            'total_features': len(FEATURE_NAMES),
            'kategori_fitur': FEATURE_CATEGORY_COUNTS,
            'validation_protocol': '10-Fold StratifiedGroupKFold (Zero Leakage by NIM/Location & Deduplicated MD5)',
            'augmentation_strategy': 'Train-Fold-Only 4x (baseline, flip_horizontal, cam_lowlight_jpeg, cam_bright_flip)',
            'preprocessing': 'EXIF-transpose + Center-Crop 1:1 (256x256) + GaussianBlur(3x3) + CLAHE',
            'base_models': [
                'SVM RBF (C=1.5, w=2.0)',
                'Extra Trees (max_depth=8, min_samples_leaf=3, w=2.0)',
                'Gradient Boosting (max_depth=3, lr=0.05, min_samples_leaf=5, w=1.5)',
                'Logistic Regression (C=0.5, w=1.0)',
            ],
        },
    }

    joblib.dump(bundle, 'model_terbaik_penataan_sepatu.pkl')
    joblib.dump(bundle, 'model_augmented_penataan_sepatu.pkl')
    print(f'\n[+] Bundle model final disimpan ke model_terbaik_penataan_sepatu.pkl & model_augmented_penataan_sepatu.pkl')
    print(f'[+] Akurasi Training Final (1160 aug): {final_train_acc:.2%}')
    print(f'[+] Total waktu eksekusi: {time.time() - t_start:.2f} detik')


if __name__ == '__main__':
    main()
