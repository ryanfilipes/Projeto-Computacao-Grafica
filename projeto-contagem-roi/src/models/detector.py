from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import time
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    inside_roi: bool


@dataclass
class DetectionOutput:
    items: List[DetectionItem]
    total_count: int
    inside_roi_count: int
    outside_roi_count: int
    counts_by_class_roi: Dict[str, int]
    inference_ms: float
    roi_px: Tuple[int, int, int, int]


class ObjectROICounter:
    """Detector de objetos com Ultralytics YOLO e filtragem espacial por ROI."""

    def __init__(self, model_name: str = "yolo11n.pt"):
        self.model_name = str(model_name)
        self.model = YOLO(self.model_name)

    @staticmethod
    def normalized_roi_to_pixels(
        roi_norm: Tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> Tuple[int, int, int, int]:
        """Converte ROI normalizada [0..1] (x1, y1, x2, y2) para coordenadas de pixel."""
        w = int(width)
        h = int(height)
        x1_n, y1_n, x2_n, y2_n = [float(v) for v in roi_norm]

        x1 = int(round(min(x1_n, x2_n) * w))
        y1 = int(round(min(y1_n, y2_n) * h))
        x2 = int(round(max(x1_n, x2_n) * w))
        y2 = int(round(max(y1_n, y2_n) * h))

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        return (x1, y1, x2, y2)

    def predict_and_count(
        self,
        image_bgr: np.ndarray,
        roi_norm: Tuple[float, float, float, float],
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        allowed_classes: Optional[List[str]] = None,
    ) -> DetectionOutput:
        h, w = image_bgr.shape[:2]
        roi_px = self.normalized_roi_to_pixels(roi_norm, int(w), int(h))
        rx1, ry1, rx2, ry2 = [int(v) for v in roi_px]

        conf_val = float(conf_threshold)
        iou_val = float(iou_threshold)

        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_bgr,
            conf=conf_val,
            iou=iou_val,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        items: List[DetectionItem] = []
        counts_by_class_roi: Dict[str, int] = {}

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            names = results[0].names

            xyxy_list = boxes.xyxy.cpu().numpy()
            conf_list = boxes.conf.cpu().numpy()
            cls_list = boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
                cls_id_int = int(cls_id)
                cls_name = str(names.get(cls_id_int, f"classe_{cls_id_int}"))
                if allowed_classes and cls_name not in allowed_classes:
                    continue

                x1, y1, x2, y2 = [int(round(float(v))) for v in box]
                cx = int((x1 + x2) // 2)
                cy = int((y1 + y2) // 2)
                inside = bool((rx1 <= cx <= rx2) and (ry1 <= cy <= ry2))

                items.append(
                    DetectionItem(
                        class_id=cls_id_int,
                        class_name=cls_name,
                        confidence=float(conf),
                        bbox_xyxy=(x1, y1, x2, y2),
                        centroid=(cx, cy),
                        inside_roi=inside,
                    )
                )

                if inside:
                    counts_by_class_roi[cls_name] = counts_by_class_roi.get(cls_name, 0) + 1

        inside_count = int(sum(1 for it in items if it.inside_roi))
        outside_count = int(len(items) - inside_count)

        return DetectionOutput(
            items=items,
            total_count=int(len(items)),
            inside_roi_count=inside_count,
            outside_roi_count=outside_count,
            counts_by_class_roi=counts_by_class_roi,
            inference_ms=float(inference_ms),
            roi_px=(rx1, ry1, rx2, ry2),
        )