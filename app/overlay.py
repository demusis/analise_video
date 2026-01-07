"""
overlay.py - Renderização de sobreposição de timestamp para análise forense de vídeo.

Funcionalidades:
- Fonte configurável (TTF ou sistema), tamanho, cor, posição
- Formato de timestamp HH:MM:SS.SSS
- Preenchimento de fundo para legibilidade
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Optional
from dataclasses import dataclass, field
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


@dataclass
class OverlayConfig:
    """Configuração para sobreposição de timestamp."""
    enabled: bool = False
    font_path: Optional[str] = None  # None = fonte padrão
    font_size: int = 24
    color: Tuple[int, int, int] = (255, 255, 255)  # BGR
    bg_color: Tuple[int, int, int] = (0, 0, 0)  # BGR
    bg_opacity: float = 0.7
    position: Tuple[int, int] = (20, 20)  # x, y do canto superior esquerdo
    show_background: bool = True


def format_timestamp(seconds: float) -> str:
    """
    Formata segundos como HH:MM:SS.SSS.
    
    Args:
        seconds: Tempo em segundos (arredondado para milissegundos)
    
    Returns:
        String formatada como "00:01:23.456"
    """
    seconds = max(0.0, seconds)
    seconds = round(seconds * 1000) / 1000  # Arredonda para ms
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def _get_font(config: OverlayConfig) -> ImageFont.FreeTypeFont:
    """Obtém fonte PIL da configuração."""
    try:
        if config.font_path and Path(config.font_path).exists():
            return ImageFont.truetype(config.font_path, config.font_size)
    except Exception as e:
        logger.warning(f"Falha ao carregar fonte {config.font_path}: {e}")
    
    # Tenta fontes comuns do Windows
    common_fonts = [
        "C:/Windows/Fonts/consola.ttf",  # Consolas
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    
    for font_path in common_fonts:
        try:
            if Path(font_path).exists():
                return ImageFont.truetype(font_path, config.font_size)
        except Exception:
            continue
    
    # Fallback para padrão
    try:
        return ImageFont.truetype("arial.ttf", config.font_size)
    except Exception:
        return ImageFont.load_default()


def render_timestamp(
    frame: np.ndarray,
    timestamp_seconds: float,
    config: OverlayConfig
) -> np.ndarray:
    """
    Renderiza sobreposição de timestamp no frame.
    
    Args:
        frame: Imagem BGR (uint8)
        timestamp_seconds: Tempo em segundos
        config: Configuração da sobreposição
    
    Returns:
        Frame com sobreposição de timestamp (BGR uint8)
    """
    if not config.enabled:
        return frame
    
    # Formata timestamp
    timestamp_text = format_timestamp(timestamp_seconds)
    
    # Converte BGR para RGB para PIL
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    # Obtém fonte
    font = _get_font(config)
    
    # Cria contexto de desenho
    draw = ImageDraw.Draw(pil_img, 'RGBA')
    
    # Obtém caixa delimitadora do texto
    bbox = draw.textbbox((0, 0), timestamp_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Calcula posição (garante dentro dos limites)
    x = max(0, min(config.position[0], frame.shape[1] - text_width - 10))
    y = max(0, min(config.position[1], frame.shape[0] - text_height - 10))
    
    # Desenha fundo se habilitado
    if config.show_background:
        padding = 5
        bg_x1 = x - padding
        bg_y1 = y - padding
        bg_x2 = x + text_width + padding
        bg_y2 = y + text_height + padding
        
        # BGR para RGB para cor de fundo
        bg_rgb = (config.bg_color[2], config.bg_color[1], config.bg_color[0])
        bg_alpha = int(config.bg_opacity * 255)
        
        # Cria overlay para fundo semi-transparente
        overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle(
            [bg_x1, bg_y1, bg_x2, bg_y2],
            fill=(*bg_rgb, bg_alpha)
        )
        pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay)
        draw = ImageDraw.Draw(pil_img)
    
    # Desenha texto (BGR para RGB para cor do texto)
    text_rgb = (config.color[2], config.color[1], config.color[0])
    draw.text((x, y), timestamp_text, font=font, fill=text_rgb)
    
    # Converte de volta para BGR
    result = np.array(pil_img.convert('RGB'))
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def get_text_bounds(
    text: str,
    config: OverlayConfig
) -> Tuple[int, int]:
    """
    Obtém largura e altura do texto com a configuração atual.
    
    Returns:
        Tupla (largura, altura)
    """
    font = _get_font(config)
    
    # Cria imagem temporária para medição
    temp_img = Image.new('RGB', (1, 1))
    draw = ImageDraw.Draw(temp_img)
    
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    
    return width, height


def get_timestamp_bounds(config: OverlayConfig) -> Tuple[int, int]:
    """Obtém dimensões para uma string de timestamp típica."""
    return get_text_bounds("00:00:00.000", config)
