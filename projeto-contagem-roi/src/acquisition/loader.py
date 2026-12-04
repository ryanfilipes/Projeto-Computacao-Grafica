from pathlib import Path
from typing import Tuple, Optional
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def create_demo_sample(save_path: Path) -> np.ndarray:
    """Gera uma imagem de demonstração sintética caso data_samples esteja vazio."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((540, 960, 3), (235, 238, 242), dtype=np.uint8)

    # Bancada simulada
    cv2.rectangle(canvas, (40, 60), (920, 480), (205, 212, 220), -1)
    cv2.rectangle(canvas, (40, 60), (920, 480), (130, 140, 150), 2)

    # Caixas/itens simulados para teste visual
    items = [
        ((120, 130), (240, 250), (65, 130, 210)),
        ((310, 150), (430, 270), (65, 130, 210)),
        ((500, 140), (630, 280), (70, 160, 110)),
        ((700, 170), (830, 290), (70, 160, 110)),
        ((200, 310), (330, 430), (190, 110, 60)),
        ((580, 320), (710, 440), (190, 110, 60)),
    ]
    for pt1, pt2, color in items:
        cv2.rectangle(canvas, pt1, pt2, color, -1)
        cv2.rectangle(canvas, pt1, pt2, (40, 40, 40), 2)

    cv2.putText(
        canvas,
        "Amostra Sintetica de Bancada (Adicione fotos reais em data_samples/)",
        (55, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (50, 55, 65),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(save_path), canvas)
    return canvas


def load_image_from_bytes(file_bytes: bytes, filename: str) -> np.ndarray:
    """Valida e decodifica bytes de imagem enviada pelo usuário para BGR (OpenCV)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTS:
        raise ValueError(
            f"Formato de imagem não suportado: '{ext}'. Use: {', '.join(sorted(SUPPORTED_IMAGE_EXTS))}."
        )
    if not file_bytes:
        raise ValueError("O arquivo enviado está vazio.")

    try:
        pil_img = Image.open(Path_or_bytes := __import__("io").BytesIO(file_bytes))
        pil_img.verify()
        pil_img = Image.open(__import__("io").BytesIO(file_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Arquivo de imagem inválido ou corrompido.") from exc

    rgb = np.array(pil_img)
    if rgb.size == 0 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise ValueError("A imagem possui dimensões muito pequenas ou inválidas.")

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_from_path(path: Path) -> np.ndarray:
    """Carrega uma imagem local validando existência e integridade."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    data = path.read_bytes()
    return load_image_from_bytes(data, path.name)


def capture_webcam_frame(camera_index: int = 0) -> np.ndarray:
    """Captura um quadro da webcam com tratamento de indisponibilidade."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Não foi possível acessar a câmera (índice {camera_index}). "
            "Verifique se há webcam conectada e autorizada ou use uma imagem de demonstração."
        )
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None or frame.size == 0:
        raise RuntimeError("A câmera abriu, mas não retornou um quadro válido.")
    return frame


def read_video_frame(video_path: Path, frame_idx: int = 0) -> Tuple[np.ndarray, int]:
    """Lê um quadro específico de um vídeo e retorna (frame_bgr, total_frames)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Não foi possível abrir o arquivo de vídeo.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("O vídeo não contém quadros válidos.")

    safe_idx = max(0, min(frame_idx, total_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, safe_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise ValueError(f"Falha ao ler o quadro {safe_idx} do vídeo.")
    return frame, total_frames