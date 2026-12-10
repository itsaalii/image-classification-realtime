"""
Modul Utilitas Deep Learning untuk Klasifikasi Penataan Sepatu (Rapi vs Berantakan).

Digunakan bersama oleh:
- Pipeline pelatihan & perbandingan Deep Learning (train_dl_pipeline.py / klasifikasi.ipynb)
- Server web & REST API (app_upload_modern.py)

Menjamin 100% paritas prapemrosesan (EXIF-normalized + Center-Crop 1:1 + 2-View TTA)
antara tahap evaluasi 10-Fold StratifiedGroupKFold, penyimpanan model, dan inferensi web.
"""

import os
import time
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image


BEST_DL_BACKBONE = 'vit_small_patch16_224.augreg_in21k_ft_in1k'
BEST_DL_DISPLAY_NAME = 'Vision Transformer (ViT-Small, Pretrained ImageNet-21k + Regularized MLP + Flip-TTA)'


class CustomCNN(nn.Module):
    """Baseline 4-block CNN yang dilatih dari awal (from scratch) tanpa bobot pretrained."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


class MLPClassifierHead(nn.Module):
    """Regularized Classification Head (LayerNorm + GELU + Dropout) di atas representasi L2-normalized."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.45):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def center_crop_square_pil(img_bgr: np.ndarray) -> Image.Image:
    """Center-crop citra BGR ke rasio 1:1 lalu konversi ke RGB PIL Image."""
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = img_bgr[y0:y0 + side, x0:x0 + side]
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    """Normalisasi L2 baris per baris pada vektor embedding."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    return arr / norms


def build_dl_transform(data_cfg: dict):
    """Membangun transformasi deterministik timm dari data_cfg tersimpan."""
    return timm.data.create_transform(**data_cfg, is_training=False)


def load_dl_bundle(bundle_path: str, device: str = 'cpu') -> dict:
    """
    Memuat bundle model Deep Learning tersimpan (.pt) secara offline penuh
    tanpa membutuhkan koneksi internet.
    """
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Bundle Deep Learning tidak ditemukan: {bundle_path}")

    ckpt = torch.load(bundle_path, map_location=device, weights_only=False)
    backbone_name = ckpt['backbone_name']
    embed_dim = int(ckpt['embed_dim'])
    hidden_dim = int(ckpt.get('hidden_dim', 256))
    dropout = float(ckpt.get('dropout', 0.45))
    data_cfg = ckpt['data_cfg']

    backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
    backbone.load_state_dict(ckpt['backbone_state_dict'])
    backbone.eval()
    backbone.to(device)

    head = MLPClassifierHead(embed_dim, hidden_dim=hidden_dim, dropout=dropout)
    head.load_state_dict(ckpt['head_state_dict'])
    head.eval()
    head.to(device)

    transform = build_dl_transform(data_cfg)

    return {
        'backbone': backbone,
        'head': head,
        'transform': transform,
        'backbone_name': backbone_name,
        'embed_dim': embed_dim,
        'optimal_threshold': float(ckpt.get('optimal_threshold', 0.55)),
        'use_tta': bool(ckpt.get('use_tta', True)),
        'accuracy': float(ckpt.get('accuracy_cv', 0.9862)),
        'accuracy_cv': float(ckpt.get('accuracy_cv', 0.9862)),
        'accuracy_simlive': float(ckpt.get('accuracy_simlive', 0.9759)),
        'accuracy_image_cv': float(ckpt.get('accuracy_image_cv', 0.9828)),
        'roc_auc': float(ckpt.get('roc_auc', 0.9987)),
        'roc_auc_simlive': float(ckpt.get('roc_auc_simlive', 0.9944)),
        'f1_clean': float(ckpt.get('f1_clean', 0.9861)),
        'f1_simlive': float(ckpt.get('f1_simlive', 0.9756)),
        'metadata': ckpt.get('metadata', {}),
        'device': device,
    }


def predict_dl_bgr(dl_bundle: dict, img_bgr: np.ndarray) -> dict:
    """
    Menjalankan inferensi Deep Learning (ViT-Small + Regularized MLP + 2-View Horizontal Flip TTA)
    pada citra BGR berorientasi EXIF normal.
    """
    t0 = time.time()
    transform = dl_bundle['transform']
    backbone = dl_bundle['backbone']
    head = dl_bundle['head']
    device = dl_bundle.get('device', 'cpu')
    threshold = float(dl_bundle['optimal_threshold'])
    use_tta = bool(dl_bundle.get('use_tta', True))

    pil_orig = center_crop_square_pil(img_bgr)
    if use_tta:
        pil_flip = pil_orig.transpose(Image.FLIP_LEFT_RIGHT)
        batch = torch.stack([transform(pil_orig), transform(pil_flip)]).to(device)
    else:
        batch = transform(pil_orig).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = backbone(batch)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        logits = head(emb)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

    prob_orig = float(probs[0])
    prob_flip = float(probs[1]) if use_tta and len(probs) > 1 else prob_orig
    prob_rapi = float(np.mean(probs))
    prob_berantakan = 1.0 - prob_rapi
    is_rapi = bool(prob_rapi >= threshold)
    confidence = float((prob_rapi if is_rapi else prob_berantakan) * 100.0)
    tta_consistency = float(1.0 - abs(prob_orig - prob_flip))

    return {
        'is_rapi': is_rapi,
        'prediksi': 'rapi' if is_rapi else 'berantakan',
        'confidence': confidence,
        'prob_rapi': prob_rapi,
        'prob_berantakan': prob_berantakan,
        'threshold': threshold,
        'prob_orig': prob_orig,
        'prob_flip': prob_flip,
        'tta_consistency': tta_consistency,
        'embed_dim': dl_bundle['embed_dim'],
        'inference_ms': round((time.time() - t0) * 1000),
    }
