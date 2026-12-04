import cv2
import numpy as np
from src.models.detector import DetectionOutput


COLOR_INSIDE = (46, 204, 113)     # Verde BGR (dentro da ROI)
COLOR_OUTSIDE = (70, 140, 245)    # Laranja/Azul suave BGR (fora da ROI)
COLOR_ROI_BORDER = (0, 215, 255)  # Amarelo ouro BGR


def render_annotated_scene(
    image_bgr: np.ndarray,
    output: DetectionOutput,
    overlay_alpha: float = 0.22,
    show_outside: bool = True,
) -> np.ndarray:
    """
    Compõe camadas gráficas sobre a imagem:
    1. Máscara semitransparente destacando a Região de Interesse (ROI).
    2. Bounding boxes, centroides e rótulos coloridos por status (dentro/fora da ROI).
    3. Placar/legenda visual no canto superior.
    """
    canvas = image_bgr.copy()
    h, w = [int(v) for v in canvas.shape[:2]]
    rx1, ry1, rx2, ry2 = [int(v) for v in output.roi_px]
    alpha = float(overlay_alpha)

    # Camada 1: Composição por transparência
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (15, 18, 22), -1)
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (35, 95, 65), -1)
    canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)

    # Borda da ROI e título
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), COLOR_ROI_BORDER, 2)
    cv2.putText(
        canvas,
        "AREA DE CONFERENCIA (ROI)",
        (rx1 + 8, max(22, ry1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_ROI_BORDER,
        2,
        cv2.LINE_AA,
    )

    # Camada 2: Caixas, centroides e etiquetas
    for idx, item in enumerate(output.items, start=1):
        inside = bool(item.inside_roi)
        if not inside and not bool(show_outside):
            continue

        color = COLOR_INSIDE if inside else COLOR_OUTSIDE
        x1, y1, x2, y2 = [int(v) for v in item.bbox_xyxy]
        cx, cy = [int(v) for v in item.centroid]
        conf_val = float(item.confidence)
        cls_name = str(item.class_name)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.circle(canvas, (cx, cy), 4, color, -1)

        tag = "ROI" if inside else "FORA"
        label = f"#{idx} {cls_name} ({conf_val:.2f}) [{tag}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tw = int(tw)
        th = int(th)

        ly1 = int(max(0, y1 - th - 8))
        ly2 = int(ly1 + th + 6)
        lx2 = int(x1 + tw + 8)
        cv2.rectangle(canvas, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ly1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Camada 3: Legenda / HUD superior esquerdo
    hud_w, hud_h = 310, 74
    hud_overlay = canvas.copy()
    cv2.rectangle(hud_overlay, (12, 12), (12 + hud_w, 12 + hud_h), (20, 24, 30), -1)
    canvas = cv2.addWeighted(hud_overlay, 0.72, canvas, 0.28, 0.0)
    cv2.rectangle(canvas, (12, 12), (12 + hud_w, 12 + hud_h), (90, 100, 115), 1)

    inside_cnt = int(output.inside_roi_count)
    total_cnt = int(output.total_count)
    inf_ms = float(output.inference_ms)

    cv2.putText(
        canvas,
        f"Na ROI: {inside_cnt} | Total cena: {total_cnt}",
        (22, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 245, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Inferencia: {inf_ms:.1f} ms",
        (22, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 220, 195),
        1,
        cv2.LINE_AA,
    )

    return canvas


def build_triptych_comparison(
    original_bgr: np.ndarray,
    preprocessed_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Gera visualização comparativa lado a lado:
    [Imagem Original] | [Imagem Pré-processada] | [Resultado Anotado]
    """
    h, w = [int(v) for v in annotated_bgr.shape[:2]]
    orig_resized = cv2.resize(original_bgr, (w, h), interpolation=cv2.INTER_AREA)

    panels = [
        (orig_resized, "1. Original"),
        (preprocessed_bgr.copy(), "2. Pre-processada (Aspect + CLAHE + Bilateral)"),
        (annotated_bgr.copy(), "3. Deteccao + ROI"),
    ]

    titled = []
    for img, title in panels:
        bar = np.full((34, w, 3), (28, 32, 38), dtype=np.uint8)
        cv2.putText(
            bar, str(title), (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 245), 1, cv2.LINE_AA
        )
        titled.append(np.vstack([bar, img]))

    return np.hstack(titled)