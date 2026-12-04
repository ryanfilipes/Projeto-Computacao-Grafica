from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np


@dataclass
class PrepMetadata:
    orig_width: int
    orig_height: int
    proc_width: int
    proc_height: int
    scale: float
    pad_x: int
    pad_y: int


def resize_with_aspect_ratio(
    image_bgr: np.ndarray,
    target_width: int = 960,
    target_height: int = 540,
    pad_color: Tuple[int, int, int] = (24, 26, 30),
) -> Tuple[np.ndarray, PrepMetadata]:
    """
    Etapa 1: Redimensiona mantendo a proporção (aspect ratio) e aplica padding
    centralizado (letterbox), preservando a geometria sem distorcer objetos.
    """
    tw = int(target_width)
    th = int(target_height)
    orig_h, orig_w = [int(v) for v in image_bgr.shape[:2]]

    scale = float(min(tw / orig_w, th / orig_h))
    new_w = int(max(1, round(orig_w * scale)))
    new_h = int(max(1, round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    p_color = tuple(int(c) for c in pad_color)
    canvas = np.full((th, tw, 3), p_color, dtype=np.uint8)
    pad_x = int((tw - new_w) // 2)
    pad_y = int((th - new_h) // 2)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    meta = PrepMetadata(
        orig_width=orig_w,
        orig_height=orig_h,
        proc_width=tw,
        proc_height=th,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return canvas, meta


def enhance_contrast_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """
    Etapa 2: Converte BGR -> LAB e aplica CLAHE apenas no canal de luminância (L)
    para corrigir sombras e iluminação irregular sem distorcer cores.
    """
    clip = float(clip_limit)
    if clip <= 0.0:
        return image_bgr.copy()
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def denoise_bilateral(image_bgr: np.ndarray, strength: int = 5) -> np.ndarray:
    """
    Etapa 3: Aplica filtro bilateral para atenuar ruído de sensor mantendo
    contornos e bordas dos itens nítidos.
    """
    lvl = int(strength)
    if lvl <= 0:
        return image_bgr.copy()
    d = 5 if lvl <= 5 else 7
    sigma = float(lvl * 10)
    return cv2.bilateralFilter(image_bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)


def run_preprocessing_pipeline(
    image_bgr: np.ndarray,
    target_size: Tuple[int, int] = (960, 540),
    clahe_clip: float = 2.0,
    denoise_strength: int = 5,
) -> Tuple[np.ndarray, PrepMetadata]:
    """Executa as 3 etapas sequenciais de pré-processamento."""
    tw = int(target_size[0])
    th = int(target_size[1])
    step1_resized, meta = resize_with_aspect_ratio(
        image_bgr, target_width=tw, target_height=th
    )
    step2_contrast = enhance_contrast_clahe(step1_resized, clip_limit=float(clahe_clip))
    step3_denoised = denoise_bilateral(step2_contrast, strength=int(denoise_strength))
    return step3_denoised, meta