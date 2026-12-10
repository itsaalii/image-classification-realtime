"""
Detektor Keberadaan Manusia Berbasis YOLO & State Machine Exit-Trigger
=====================================================================

Menggantikan pendekatan perbandingan selisih matriks piksel (frame diff)
agar pergerakan kamera, getaran, atau perubahan cahaya tidak memicu
klasifikasi ulang secara keliru.

Klasifikasi penataan sepatu hanya dipicu ketika:
1. Pemeriksaan awal (opsional saat sistem mulai dan area kosong).
2. Seorang manusia terdeteksi masuk ke frame ('person_present'), lalu
   benar-benar meninggalkan frame ('waiting_exit' selama `exit_settle_sec`).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


DEFAULT_YOLO_MODEL = os.environ.get('SHOESENSE_YOLO_MODEL', 'yolo11n.pt')
DEFAULT_YOLO_CONF = float(os.environ.get('SHOESENSE_YOLO_CONF', '0.25'))
DEFAULT_YOLO_IMGSZ = int(os.environ.get('SHOESENSE_YOLO_IMGSZ', '480'))


@dataclass
class HumanDetectionResult:
    person_detected: bool
    person_count: int
    max_confidence: float
    boxes: list[dict[str, float]] = field(default_factory=list)
    inference_ms: int = 0
    frame_width: int = 0
    frame_height: int = 0


@dataclass
class GateEvaluation:
    should_predict: bool
    state: str
    person_detected: bool
    person_count: int
    max_confidence: float
    boxes: list[dict[str, float]] = field(default_factory=list)
    exit_remaining_sec: float = 0.0
    detection_ms: int = 0
    frame_width: int = 0
    frame_height: int = 0


class YoloHumanDetector:
    """
    Wrapper thread-safe Ultralytics YOLO untuk mendeteksi kelas COCO 0 ('person')
    pada frame BGR penuh (sebelum center-crop 1:1 untuk klasifikasi sepatu).
    """

    def __init__(
        self,
        model_path: str | None = None,
        conf_threshold: float = DEFAULT_YOLO_CONF,
        imgsz: int = DEFAULT_YOLO_IMGSZ,
        device: str = 'cpu',
    ) -> None:
        base_dir = os.path.abspath(os.path.dirname(__file__))
        raw_model = model_path or DEFAULT_YOLO_MODEL
        if not os.path.isabs(raw_model):
            candidate = os.path.join(base_dir, raw_model)
            self.model_path = candidate
        else:
            self.model_path = raw_model

        self.model_name = os.path.basename(self.model_path)
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.device = device

        self._model: Any = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from ultralytics import YOLO

            model = YOLO(self.model_path)
            # Warm-up ringan agar frame pertama tidak mengalami lonjakan latensi besar
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            model.predict(
                dummy,
                classes=[0],
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            self._model = model

    def detect_person(self, img_bgr: np.ndarray) -> HumanDetectionResult:
        if img_bgr is None or img_bgr.size == 0:
            return HumanDetectionResult(
                person_detected=False,
                person_count=0,
                max_confidence=0.0,
            )

        h, w = img_bgr.shape[:2]
        self.ensure_loaded()
        t0 = time.time()
        with self._infer_lock:
            results = self._model.predict(
                img_bgr,
                classes=[0],
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        elapsed_ms = round((time.time() - t0) * 1000)

        boxes_out: list[dict[str, float]] = []
        max_conf = 0.0

        if results:
            boxes = getattr(results[0], 'boxes', None)
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                conf_list = boxes.conf.cpu().numpy()
                for coords, conf in zip(xyxy_list, conf_list):
                    conf_f = float(conf)
                    if conf_f > max_conf:
                        max_conf = conf_f
                    boxes_out.append({
                        'x1': float(coords[0]),
                        'y1': float(coords[1]),
                        'x2': float(coords[2]),
                        'y2': float(coords[3]),
                        'conf': conf_f,
                    })

        return HumanDetectionResult(
            person_detected=len(boxes_out) > 0,
            person_count=len(boxes_out),
            max_confidence=max_conf,
            boxes=boxes_out,
            inference_ms=elapsed_ms,
            frame_width=int(w),
            frame_height=int(h),
        )


class HumanExitGate:
    """
    State machine pemicu klasifikasi berbasis deteksi manusia YOLO:
    initial -> idle -> person_present -> waiting_exit -> 1x predict -> idle.

    - Getaran kamera / perubahan pencahayaan tidak mengubah status karena
      hanya keberadaan objek 'person' yang dipantau.
    - Selama manusia berada di frame ('person_present'), klasifikasi ditahan
      agar model tidak menilai sepatu saat masih tertutup orang.
    - Klasifikasi dijalankan sekali setelah manusia hilang dari frame selama
      minimal `exit_settle_sec` detik.
    """

    def __init__(
        self,
        detector: YoloHumanDetector | None = None,
        enter_frames: int = 2,
        exit_settle_sec: float = 1.0,
        trigger_on_initial: bool = True,
    ) -> None:
        self.detector = detector or YoloHumanDetector()
        self.enter_frames = max(1, int(enter_frames))
        self.exit_settle_sec = max(0.1, float(exit_settle_sec))
        self.trigger_on_initial = bool(trigger_on_initial)

        self.state: str = 'initial'
        self.enter_streak: int = 0
        self.missing_since: float | None = None
        self.initial_done: bool = False
        self.last_predicted_at: float = 0.0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.state = 'initial'
            self.enter_streak = 0
            self.missing_since = None
            self.initial_done = False
            self.last_predicted_at = 0.0

    def mark_predicted(self, now: float | None = None) -> None:
        if now is None:
            now = time.time()
        with self._lock:
            self.initial_done = True
            self.enter_streak = 0
            self.missing_since = None
            self.last_predicted_at = now
            self.state = 'idle'

    def evaluate_detection(
        self,
        det: HumanDetectionResult,
        now: float | None = None,
    ) -> GateEvaluation:
        if now is None:
            now = time.time()

        with self._lock:
            return self._evaluate_detection_locked(det, now)

    def _evaluate_detection_locked(
        self,
        det: HumanDetectionResult,
        now: float,
    ) -> GateEvaluation:
        person_now = det.person_detected

        if self.state == 'initial':
            if person_now:
                self.enter_streak += 1
                self.missing_since = None
                if self.enter_streak >= self.enter_frames:
                    self.initial_done = True
                    self.state = 'person_present'
                return GateEvaluation(
                    should_predict=False,
                    state=self.state,
                    person_detected=True,
                    person_count=det.person_count,
                    max_confidence=det.max_confidence,
                    boxes=det.boxes,
                    detection_ms=det.inference_ms,
                    frame_width=det.frame_width,
                    frame_height=det.frame_height,
                )

            self.enter_streak = 0
            if self.trigger_on_initial and not self.initial_done:
                return GateEvaluation(
                    should_predict=True,
                    state='initial',
                    person_detected=False,
                    person_count=0,
                    max_confidence=0.0,
                    boxes=[],
                    detection_ms=det.inference_ms,
                    frame_width=det.frame_width,
                    frame_height=det.frame_height,
                )

            self.initial_done = True
            self.state = 'idle'
            return GateEvaluation(
                should_predict=False,
                state='idle',
                person_detected=False,
                person_count=0,
                max_confidence=0.0,
                boxes=[],
                detection_ms=det.inference_ms,
                frame_width=det.frame_width,
                frame_height=det.frame_height,
            )

        if self.state == 'idle':
            if person_now:
                self.enter_streak += 1
                if self.enter_streak >= self.enter_frames:
                    self.state = 'person_present'
                    self.missing_since = None
            else:
                self.enter_streak = 0
            return GateEvaluation(
                should_predict=False,
                state=self.state,
                person_detected=person_now,
                person_count=det.person_count,
                max_confidence=det.max_confidence,
                boxes=det.boxes,
                detection_ms=det.inference_ms,
                frame_width=det.frame_width,
                frame_height=det.frame_height,
            )

        if self.state == 'person_present':
            if person_now:
                self.missing_since = None
                return GateEvaluation(
                    should_predict=False,
                    state='person_present',
                    person_detected=True,
                    person_count=det.person_count,
                    max_confidence=det.max_confidence,
                    boxes=det.boxes,
                    detection_ms=det.inference_ms,
                    frame_width=det.frame_width,
                    frame_height=det.frame_height,
                )

            self.missing_since = now
            self.state = 'waiting_exit'
            return GateEvaluation(
                should_predict=False,
                state='waiting_exit',
                person_detected=False,
                person_count=0,
                max_confidence=0.0,
                boxes=[],
                exit_remaining_sec=self.exit_settle_sec,
                detection_ms=det.inference_ms,
                frame_width=det.frame_width,
                frame_height=det.frame_height,
            )

        # state == 'waiting_exit'
        if person_now:
            self.missing_since = None
            self.state = 'person_present'
            return GateEvaluation(
                should_predict=False,
                state='person_present',
                person_detected=True,
                person_count=det.person_count,
                max_confidence=det.max_confidence,
                boxes=det.boxes,
                detection_ms=det.inference_ms,
                frame_width=det.frame_width,
                frame_height=det.frame_height,
            )

        if self.missing_since is None:
            self.missing_since = now

        elapsed_absent = now - self.missing_since
        remaining = max(0.0, self.exit_settle_sec - elapsed_absent)
        should_predict = elapsed_absent >= self.exit_settle_sec
        return GateEvaluation(
            should_predict=should_predict,
            state='waiting_exit',
            person_detected=False,
            person_count=0,
            max_confidence=0.0,
            boxes=[],
            exit_remaining_sec=remaining,
            detection_ms=det.inference_ms,
            frame_width=det.frame_width,
            frame_height=det.frame_height,
        )

    def evaluate(self, frame_bgr: np.ndarray, now: float | None = None) -> GateEvaluation:
        det = self.detector.detect_person(frame_bgr)
        return self.evaluate_detection(det, now=now)
