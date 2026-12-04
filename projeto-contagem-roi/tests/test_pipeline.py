import numpy as np
import pytest
from src.preprocessing.image_prep import run_preprocessing_pipeline
from src.models.detector import ObjectROICounter
from src.metrics.evaluator import compute_metrics


def test_preprocessing_preserves_target_shape():
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    out, meta = run_preprocessing_pipeline(dummy, target_size=(960, 540))
    assert out.shape == (540, 960, 3)
    assert meta.pad_x == 0
    assert meta.pad_y == 0


def test_roi_normalized_mapping():
    rx1, ry1, rx2, ry2 = ObjectROICounter.normalized_roi_to_pixels((0.1, 0.2, 0.8, 0.9), 1000, 500)
    assert (rx1, ry1, rx2, ry2) == (100, 100, 800, 450)


def test_metrics_computation():
    rep = compute_metrics(
        predicted_roi_count=4,
        confidences=[0.8, 0.9],
        total_pipeline_ms=50.0,
        inference_ms=35.0,
        ground_truth_count=5,
    )
    assert rep.absolute_count_error == 1
    assert rep.count_accuracy_pct == 80.0
    assert rep.estimated_fps == 20.0