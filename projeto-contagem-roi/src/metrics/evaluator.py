from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class EvaluationReport:
    predicted_roi_count: int
    ground_truth_count: Optional[int]
    absolute_count_error: Optional[int]
    count_accuracy_pct: Optional[float]
    total_pipeline_ms: float
    inference_ms: float
    estimated_fps: float
    avg_confidence: float


def compute_metrics(
    predicted_roi_count: int,
    confidences: list[float],
    total_pipeline_ms: float,
    inference_ms: float,
    ground_truth_count: Optional[int] = None,
) -> EvaluationReport:
    """Calcula métricas de qualidade e desempenho da execução."""
    fps = 1000.0 / total_pipeline_ms if total_pipeline_ms > 0 else 0.0
    avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0

    abs_err = None
    acc_pct = None
    if ground_truth_count is not None and ground_truth_count >= 0:
        abs_err = abs(predicted_roi_count - ground_truth_count)
        if ground_truth_count == 0:
            acc_pct = 100.0 if predicted_roi_count == 0 else 0.0
        else:
            raw_acc = max(0.0, 1.0 - (abs_err / ground_truth_count))
            acc_pct = round(raw_acc * 100.0, 2)

    return EvaluationReport(
        predicted_roi_count=predicted_roi_count,
        ground_truth_count=ground_truth_count,
        absolute_count_error=abs_err,
        count_accuracy_pct=acc_pct,
        total_pipeline_ms=round(total_pipeline_ms, 2),
        inference_ms=round(inference_ms, 2),
        estimated_fps=round(fps, 2),
        avg_confidence=round(avg_conf, 3),
    )


def summarize_benchmark(records: list[Dict]) -> Dict[str, float]:
    """Agrega resultados de múltiplos casos de teste."""
    if not records:
        return {}
    n = len(records)
    mean_latency = sum(r["total_pipeline_ms"] for r in records) / n
    mean_fps = sum(r["estimated_fps"] for r in records) / n
    valid_errs = [r["absolute_count_error"] for r in records if r["absolute_count_error"] is not None]
    mae = (sum(valid_errs) / len(valid_errs)) if valid_errs else 0.0
    return {
        "amostras": n,
        "latencia_media_ms": round(mean_latency, 2),
        "fps_medio": round(mean_fps, 2),
        "mae_contagem": round(mae, 2),
    }