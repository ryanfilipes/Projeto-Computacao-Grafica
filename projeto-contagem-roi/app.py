from pathlib import Path
import tempfile
import time
import traceback
import cv2
import streamlit as st

from src.acquisition.loader import (
    create_demo_sample,
    load_image_from_bytes,
    load_image_from_path,
    capture_webcam_frame,
    read_video_frame,
)
from src.preprocessing.image_prep import run_preprocessing_pipeline
from src.models.detector import ObjectROICounter
from src.visualization.renderer import render_annotated_scene, build_triptych_comparison
from src.metrics.evaluator import compute_metrics


st.set_page_config(
    page_title="Conferência Visual de Itens e Estoque (YOLO + ROI)",
    layout="wide",
)

SAMPLES_DIR = Path("data_samples")
DEFAULT_DEMO = SAMPLES_DIR / "demo_bancada.png"
if not DEFAULT_DEMO.exists():
    create_demo_sample(DEFAULT_DEMO)


@st.cache_resource
def get_detector(model_name: str) -> ObjectROICounter:
    return ObjectROICounter(model_name=str(model_name))


def bgr_to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def apply_font_scale(scale_pct: int):
    factor = float(scale_pct) / 100.0
    st.markdown(
        f"""
        <style>
            html, body, [class*="css"], .stMarkdown, .stText, .stSelectbox, .stRadio, .stCheckbox, label, p, span, div {{
                font-size: {round(16.5 * factor, 1)}px !important;
            }}
            h1 {{
                font-size: {round(2.2 * factor, 2)}rem !important;
            }}
            h2, [data-testid="stSidebar"] h2 {{
                font-size: {round(1.4 * factor, 2)}rem !important;
            }}
            [data-testid="stMetricValue"] {{
                font-size: {round(2.1 * factor, 2)}rem !important;
            }}
            [data-testid="stMetricLabel"] {{
                font-size: {round(1.05 * factor, 2)}rem !important;
            }}
            button[data-baseweb="tab"] {{
                font-size: {round(1.1 * factor, 2)}rem !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --- Barra Lateral: Interface, Entrada e Parâmetros ---
with st.sidebar:
    st.header("0. Interface e Leitura")
    font_scale = st.select_slider(
        "Tamanho das letras (%):",
        options=[100, 110, 120, 130],
        value=120,
    )
    apply_font_scale(int(font_scale))

    st.header("1. Fonte de Entrada")
    source_mode = st.radio(
        "Selecione a origem visual:",
        ["Amostra de demonstração", "Upload de imagem", "Upload de vídeo", "Webcam (captura)"],
    )

    st.header("2. Modelo e Detecção")
    model_choice = str(st.selectbox("Pesos Ultralytics YOLO:", ["yolo11n.pt", "yolov8n.pt"]))
    conf_thresh = float(st.slider("Limiar de confiança (conf):", 0.10, 0.90, 0.35, 0.05))
    iou_thresh = float(st.slider("Limiar NMS / IoU:", 0.10, 0.90, 0.45, 0.05))

    st.header("3. Pré-processamento")
    clahe_clip = float(st.slider("Contraste adaptativo (CLAHE clip):", 0.0, 5.0, 2.0, 0.5))
    denoise_lvl = int(st.slider("Suavização bilateral (ruído):", 0, 10, 5, 1))

    st.header("4. Região de Interesse (ROI)")
    roi_x1 = float(st.slider("ROI X inicial (%):", 0, 90, 15, 1)) / 100.0
    roi_y1 = float(st.slider("ROI Y inicial (%):", 0, 90, 15, 1)) / 100.0
    roi_x2 = float(st.slider("ROI X final (%):", 10, 100, 85, 1)) / 100.0
    roi_y2 = float(st.slider("ROI Y final (%):", 10, 100, 85, 1)) / 100.0
    overlay_alpha = float(st.slider("Transparência da máscara ROI:", 0.0, 0.60, 0.22, 0.02))
    show_outside = bool(st.checkbox("Exibir objetos fora da ROI", value=True))

    st.header("5. Avaliação (Opcional)")
    use_gt = bool(st.checkbox("Informar contagem esperada (gabarito)"))
    gt_count = int(st.number_input("Quantidade real esperada na ROI:", min_value=0, value=0, step=1)) if use_gt else None


st.title("Sistema Interativo de Contagem e Conferência de Itens (Visão Computacional + CG)")
st.caption(
    "Pipeline: Aquisição → Pré-processamento (Aspect Ratio + CLAHE + Bilateral) → "
    "Detecção YOLO → Filtragem Espacial por ROI → Composição Gráfica e Métricas"
)

# --- Aquisição da Imagem ---
frame_bgr = None
input_error = None

try:
    if source_mode == "Amostra de demonstração":
        available = sorted(
            [p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}]
        )
        selected_sample = st.selectbox(
            "Escolha uma imagem em data_samples/:",
            available,
            format_func=lambda p: p.name,
        )
        frame_bgr = load_image_from_path(selected_sample)

    elif source_mode == "Upload de imagem":
        uploaded = st.file_uploader(
            "Envie uma imagem (JPG, PNG, BMP, WEBP):",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded is not None:
            frame_bgr = load_image_from_bytes(uploaded.getvalue(), uploaded.name)
        else:
            st.info("Aguardando envio de imagem na área acima.")

    elif source_mode == "Upload de vídeo":
        uploaded_vid = st.file_uploader("Envie um vídeo curto (MP4, AVI, MOV):", type=["mp4", "avi", "mov"])
        if uploaded_vid is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp:
                tmp.write(uploaded_vid.getvalue())
                tmp_path = Path(tmp.name)
            _, total_f = read_video_frame(tmp_path, 0)
            frame_idx = int(st.slider("Selecione o quadro do vídeo:", 0, max(0, int(total_f) - 1), 0))
            frame_bgr, _ = read_video_frame(tmp_path, frame_idx)
        else:
            st.info("Aguardando envio de vídeo.")

    elif source_mode == "Webcam (captura)":
        cam_idx = int(st.number_input("Índice da câmera:", min_value=0, max_value=5, value=0, step=1))
        if st.button("Capturar quadro da webcam"):
            frame_bgr = capture_webcam_frame(cam_idx)
        else:
            st.info("Clique em 'Capturar quadro da webcam' para adquirir uma imagem.")

except Exception as exc:
    input_error = str(exc)

if input_error:
    st.error(f"Erro na aquisição da entrada: {input_error}")

# --- Execução da Pipeline ---
if frame_bgr is not None:
    if roi_x1 >= roi_x2 or roi_y1 >= roi_y2:
        st.warning("As coordenadas iniciais da ROI devem ser menores que as finais. Ajuste os controles na barra lateral.")
    else:
        try:
            t_start = time.perf_counter()
            preprocessed_bgr, prep_meta = run_preprocessing_pipeline(
                frame_bgr,
                target_size=(960, 540),
                clahe_clip=clahe_clip,
                denoise_strength=denoise_lvl,
            )

            detector = get_detector(model_choice)
            det_output = detector.predict_and_count(
                preprocessed_bgr,
                roi_norm=(roi_x1, roi_y1, roi_x2, roi_y2),
                conf_threshold=conf_thresh,
                iou_threshold=iou_thresh,
            )

            annotated_bgr = render_annotated_scene(
                preprocessed_bgr,
                det_output,
                overlay_alpha=overlay_alpha,
                show_outside=show_outside,
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0

            report = compute_metrics(
                predicted_roi_count=det_output.inside_roi_count,
                confidences=[it.confidence for it in det_output.items],
                total_pipeline_ms=total_ms,
                inference_ms=det_output.inference_ms,
                ground_truth_count=gt_count,
            )

            # --- Painel de Métricas ---
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Itens na ROI", report.predicted_roi_count)
            c2.metric("Total na Cena", det_output.total_count)
            c3.metric("Latência Total", f"{report.total_pipeline_ms} ms")
            c4.metric("FPS Estimado", f"{report.estimated_fps}")

            if det_output.total_count == 0:
                st.warning(
                    "Nenhum objeto foi detectado com o limiar atual. "
                    "Tente reduzir o 'Limiar de confiança' ou usar uma imagem contendo classes conhecidas pelo modelo COCO."
                )

            if report.ground_truth_count is not None:
                st.info(
                    f"Avaliação com gabarito — Esperado: {report.ground_truth_count} | "
                    f"Detectado na ROI: {report.predicted_roi_count} | "
                    f"Erro Absoluto: {report.absolute_count_error} | "
                    f"Acurácia de Contagem: {report.count_accuracy_pct}%"
                )

            # --- Visualização ---
            tab_res, tab_comp, tab_det = st.tabs(
                ["Resultado Final (ROI)", "Comparativo (Original vs. Pré-proc vs. Final)", "Tabela de Detecções"]
            )

            with tab_res:
                st.image(bgr_to_rgb(annotated_bgr))

            with tab_comp:
                triptych = build_triptych_comparison(frame_bgr, preprocessed_bgr, annotated_bgr)
                st.image(bgr_to_rgb(triptych))

            with tab_det:
                if det_output.items:
                    rows = [
                        {
                            "ID": i,
                            "Classe": it.class_name,
                            "Confiança": round(it.confidence, 3),
                            "Centroide (x, y)": f"({it.centroid[0]}, {it.centroid[1]})",
                            "Status ROI": "Dentro da ROI" if it.inside_roi else "Fora da ROI",
                        }
                        for i, it in enumerate(det_output.items, start=1)
                    ]
                    st.dataframe(rows)
                    if det_output.counts_by_class_roi:
                        st.write("**Resumo por classe dentro da ROI:**", det_output.counts_by_class_roi)
                else:
                    st.write("Nenhuma detecção registrada para exibir na tabela.")

        except Exception as exc:
            st.error(f"Falha durante o processamento da pipeline: {exc}")
            st.code(traceback.format_exc())