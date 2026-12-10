"""
Ekstraktor 43 Fitur Klasikal Domain-Invariant (Murni Non-Neural Network)
untuk Klasifikasi Penataan Sepatu (Rapi vs Berantakan).

Modul tunggal ini dipakai bersama oleh:
- Pipeline pelatihan & evaluasi (train_pipeline.py / klasifikasi.ipynb)
- Server web & REST API (app_upload_modern.py)
- Aplikasi live camera Camo Studio (camo_kamera_hp.py)

Pemusatan ini menjamin 100% paritas prapemrosesan dan urutan fitur antara
training, validasi, dan inferensi real-time.
"""

import io
import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops

FEATURE_NAMES = [
    # 1. Pencahayaan & Kontras Ternormalisasi (3)
    'hsv_sat_mean', 'hsv_sat_std', 'gray_clahe_std',
    # 2. Tekstur Spasial Multi-Arah GLCM CLAHE (9)
    'glcm_contrast_mean', 'glcm_contrast_aniso',
    'glcm_correlation_mean', 'glcm_correlation_aniso',
    'glcm_energy_mean', 'glcm_energy_aniso',
    'glcm_homogeneity_mean', 'glcm_homogeneity_aniso',
    'glcm_entropy',
    # 3. Tepi Struktural Adaptif (4)
    'sobel_mean', 'sobel_std', 'laplacian_var', 'edge_density',
    # 4. Orientasi Gradien HOG & Konsistensi Spasial 2x2 (11)
    'hog_entropy', 'hog_ortho_ratio',
    'hog_bin_0', 'hog_bin_1', 'hog_bin_2', 'hog_bin_3',
    'hog_bin_4', 'hog_bin_5', 'hog_bin_6', 'hog_bin_7',
    'hog_spatial_var',
    # 5. Penjajaran Garis Hough (4)
    'hough_num_lines', 'hough_len_mean', 'hough_align_2fold', 'hough_align_4fold',
    # 6. Geometri Kontur & Invarian Momen Hu (6)
    'num_contours', 'contour_area_mean', 'contour_area_std',
    'contour_solidity', 'hu_moment_1', 'hu_moment_2',
    # 7. Mikro-Geometri Keypoint SIFT (6)
    'sift_num_kp', 'sift_resp_mean', 'sift_resp_std',
    'sift_size_mean', 'sift_size_std', 'sift_spatial_spread',
]

FEATURE_CATEGORY_COUNTS = {
    'illumination': 3,
    'glcm': 9,
    'edge': 4,
    'hog': 11,
    'hough': 4,
    'shape': 6,
    'sift': 6,
}

_GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
_HOG_BINS = np.linspace(0.0, 180.0, 9)


def load_image_exif_bgr(source) -> np.ndarray | None:
    """Membaca citra dari path atau bytes dengan normalisasi orientasi EXIF."""
    try:
        if isinstance(source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(source))
        else:
            pil_img = Image.open(source)
        pil_img = ImageOps.exif_transpose(pil_img).convert('RGB')
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        if isinstance(source, (bytes, bytearray)):
            nparr = np.frombuffer(source, dtype=np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img = cv2.imread(str(source))
        if img is None:
            img = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        return img


def center_crop_square_resize(img_bgr: np.ndarray, size: int = 256) -> np.ndarray:
    """
    Center-crop ke rasio 1:1 sebelum resize agar aspek rasio kamera 16:9 (1280x720)
    maupun foto 4:3 / 3:4 tidak terdistorsi/gepeng.
    """
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = img_bgr[y0:y0 + side, x0:x0 + side]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)


def extract_43_features(img_bgr: np.ndarray, fitur_cols=None):
    """
    Mengekstrak 43 fitur klasikal multimodal yang tahan terhadap perubahan
    pencahayaan, warna latar ruangan, dan aspek rasio kamera live.
    """
    img_256 = center_crop_square_resize(img_bgr, size=256)
    img_gray = cv2.cvtColor(img_256, cv2.COLOR_BGR2GRAY)

    # Redam noise sensor kamera ringan sebelum penajaman kontras lokal CLAHE
    img_blur = cv2.GaussianBlur(img_gray, (3, 3), 0.6)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_blur)

    fitur_dict = {}

    # 1. Pencahayaan & Kontras Ternormalisasi (tanpa RGB mentah pengikat warna latar)
    hsv = cv2.cvtColor(img_256, cv2.COLOR_BGR2HSV)
    fitur_dict['hsv_sat_mean'] = float(np.mean(hsv[:, :, 1]))
    fitur_dict['hsv_sat_std'] = float(np.std(hsv[:, :, 1]))
    fitur_dict['gray_clahe_std'] = float(np.std(img_clahe))

    # 2. Tekstur Spasial Multi-Arah GLCM (32 level, jarak [1, 3], 4 sudut)
    img_q = (img_clahe >> 3).astype(np.uint8)
    glcm = graycomatrix(
        img_q,
        distances=[1, 3],
        angles=_GLCM_ANGLES,
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ('contrast', 'correlation', 'energy', 'homogeneity'):
        vals = graycoprops(glcm, prop)
        fitur_dict[f'glcm_{prop}_mean'] = float(np.mean(vals))
        # Anisotropi: selisih tekstur ortogonal (0, 90) vs diagonal (45, 135)
        fitur_dict[f'glcm_{prop}_aniso'] = float(np.mean(vals[:, [0, 2]]) - np.mean(vals[:, [1, 3]]))

    p_avg = np.mean(glcm, axis=(2, 3))
    p_norm = p_avg / (np.sum(p_avg) + 1e-15)
    fitur_dict['glcm_entropy'] = float(-np.sum(p_norm * np.log2(p_norm + 1e-15)))

    # 3. Tepi Struktural Adaptif
    sobelx = cv2.Sobel(img_clahe, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_clahe, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx ** 2 + sobely ** 2)
    fitur_dict['sobel_mean'] = float(np.mean(sobel_mag))
    fitur_dict['sobel_std'] = float(np.std(sobel_mag))
    fitur_dict['laplacian_var'] = float(np.var(cv2.Laplacian(img_clahe, cv2.CV_64F)))

    med = float(np.median(img_clahe))
    low_th = int(max(20.0, 0.5 * med))
    high_th = int(min(220.0, 1.3 * med))
    canny = cv2.Canny(img_clahe, low_th, high_th)
    fitur_dict['edge_density'] = float(np.mean(canny > 0))

    # 4. Orientasi Gradien HOG Global & Konsistensi Kuadran 2x2
    ang = cv2.cartToPolar(sobelx, sobely, angleInDegrees=True)[1] % 180.0
    h_hist, _ = np.histogram(ang, bins=_HOG_BINS, weights=sobel_mag)
    h_norm = h_hist / (np.sum(h_hist) + 1e-15)
    fitur_dict['hog_entropy'] = float(-np.sum(h_norm * np.log2(h_norm + 1e-15)))

    ortho_e = h_norm[0] + h_norm[7] + h_norm[3] + h_norm[4]
    diag_e = h_norm[1] + h_norm[2] + h_norm[5] + h_norm[6]
    fitur_dict['hog_ortho_ratio'] = float(ortho_e / (diag_e + 1e-6))
    for b_idx in range(8):
        fitur_dict[f'hog_bin_{b_idx}'] = float(h_norm[b_idx])

    quad_hists = []
    for qi in range(2):
        for qj in range(2):
            sub_a = ang[qi * 128:(qi + 1) * 128, qj * 128:(qj + 1) * 128]
            sub_m = sobel_mag[qi * 128:(qi + 1) * 128, qj * 128:(qj + 1) * 128]
            qh, _ = np.histogram(sub_a, bins=_HOG_BINS, weights=sub_m)
            quad_hists.append(qh / (np.sum(qh) + 1e-15))
    fitur_dict['hog_spatial_var'] = float(np.mean(np.std(np.array(quad_hists), axis=0)))

    # 5. Penjajaran Garis Hough
    lines = cv2.HoughLinesP(canny, 1, np.pi / 180.0, threshold=40, minLineLength=25, maxLineGap=10)
    if lines is not None and len(lines) > 0:
        lines_arr = lines.reshape(-1, 4)
        dx = lines_arr[:, 2] - lines_arr[:, 0]
        dy = lines_arr[:, 3] - lines_arr[:, 1]
        lens = np.hypot(dx, dy)
        thetas = np.degrees(np.arctan2(dy, dx)) % 180.0
        rad2 = np.radians(thetas * 2.0)
        rad4 = np.radians(thetas * 4.0)
        total_len = np.sum(lens) + 1e-15
        r2 = np.hypot(np.sum(lens * np.cos(rad2)), np.sum(lens * np.sin(rad2))) / total_len
        r4 = np.hypot(np.sum(lens * np.cos(rad4)), np.sum(lens * np.sin(rad4))) / total_len
        fitur_dict['hough_num_lines'] = float(len(lines_arr))
        fitur_dict['hough_len_mean'] = float(np.mean(lens))
        fitur_dict['hough_align_2fold'] = float(r2)
        fitur_dict['hough_align_4fold'] = float(r4)
    else:
        fitur_dict['hough_num_lines'] = 0.0
        fitur_dict['hough_len_mean'] = 0.0
        fitur_dict['hough_align_2fold'] = 0.0
        fitur_dict['hough_align_4fold'] = 0.0

    # 6. Geometri Kontur & Invarian Momen Hu
    contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fitur_dict['num_contours'] = float(len(contours))
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 15]
    fitur_dict['contour_area_mean'] = float(np.mean(areas)) if areas else 0.0
    fitur_dict['contour_area_std'] = float(np.std(areas)) if areas else 0.0
    solidities = [
        cv2.contourArea(c) / cv2.contourArea(cv2.convexHull(c))
        for c in contours
        if cv2.contourArea(c) > 20 and cv2.contourArea(cv2.convexHull(c)) > 0
    ]
    fitur_dict['contour_solidity'] = float(np.mean(solidities)) if solidities else 0.0
    hu = cv2.HuMoments(cv2.moments(canny)).flatten()
    fitur_dict['hu_moment_1'] = float(-np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-15))
    fitur_dict['hu_moment_2'] = float(-np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-15))

    # 7. Mikro-Geometri Keypoint SIFT
    sift = cv2.SIFT_create(nfeatures=300)
    kp, _ = sift.detectAndCompute(img_gray, None)
    if kp is not None and len(kp) > 0:
        resps = [k.response for k in kp]
        sizes = [k.size for k in kp]
        xs = [k.pt[0] for k in kp]
        ys = [k.pt[1] for k in kp]
        fitur_dict['sift_num_kp'] = float(len(kp))
        fitur_dict['sift_resp_mean'] = float(np.mean(resps))
        fitur_dict['sift_resp_std'] = float(np.std(resps))
        fitur_dict['sift_size_mean'] = float(np.mean(sizes))
        fitur_dict['sift_size_std'] = float(np.std(sizes))
        fitur_dict['sift_spatial_spread'] = float(np.std(xs) * np.std(ys))
    else:
        for k in (
            'sift_num_kp', 'sift_resp_mean', 'sift_resp_std',
            'sift_size_mean', 'sift_size_std', 'sift_spatial_spread',
        ):
            fitur_dict[k] = 0.0

    cols = FEATURE_NAMES if fitur_cols is None else fitur_cols
    x_vec = np.array([[fitur_dict[c] for c in cols]], dtype=np.float64)
    return x_vec, fitur_dict


def make_train_augmentations(img_bgr: np.ndarray):
    """
    Menghasilkan 4 variasi citra untuk TRAINING FOLD SAJA (zero data leakage):
    1. baseline
    2. flip_horizontal
    3. cam_lowlight_blur_jpeg (simulasi kamera redup + fokus lembut + kompresi)
    4. cam_bright_flip (simulasi pencahayaan terang + pencerminan)
    """
    flipped = cv2.flip(img_bgr, 1)

    low_cam = cv2.GaussianBlur(cv2.convertScaleAbs(img_bgr, alpha=0.85, beta=-12), (3, 3), 0.7)
    _, enc = cv2.imencode('.jpg', low_cam, [cv2.IMWRITE_JPEG_QUALITY, 85])
    low_cam = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    bright_flip = cv2.GaussianBlur(cv2.convertScaleAbs(flipped, alpha=1.15, beta=12), (3, 3), 0.5)

    return [
        ('baseline', img_bgr),
        ('flip_horizontal', flipped),
        ('cam_lowlight_jpeg', low_cam),
        ('cam_bright_flip', bright_flip),
    ]


def simulate_live_camera_frame(img_bgr: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Simulasi stres domain kamera live (16:9 1280x720 + pergeseran pencahayaan,
    white balance, blur ringan, noise sensor, dan kompresi JPEG) untuk uji generalisasi.
    """
    rng = np.random.RandomState(seed)
    h, w = img_bgr.shape[:2]
    target_h = int(w * 9 / 16)
    if target_h <= h:
        y0 = (h - target_h) // 2
        cam = img_bgr[y0:y0 + target_h, :]
    else:
        target_w = int(h * 16 / 9)
        x0 = (w - target_w) // 2
        cam = img_bgr[:, x0:x0 + target_w]

    cam = cv2.resize(cam, (1280, 720), interpolation=cv2.INTER_AREA)
    cam = cv2.convertScaleAbs(cam, alpha=float(rng.uniform(0.82, 1.18)), beta=float(rng.uniform(-18, 18)))
    gains = rng.uniform(0.90, 1.10, size=3).astype(np.float32)
    cam = np.clip(cam.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    cam = cv2.GaussianBlur(cam, (3, 3), 0.7)
    cam = np.clip(cam.astype(np.float32) + rng.normal(0, 4.0, cam.shape), 0, 255).astype(np.uint8)
    _, enc = cv2.imencode('.jpg', cam, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)
