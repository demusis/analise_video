"""
filters.py - Filtros forenses de imagem para análise de vídeo.

Todas as funções recebem arrays numpy BGR e retornam arrays numpy BGR.
Filtros são aplicados no canal de luminância onde apropriado.
"""

import cv2
import numpy as np
import logging
from typing import Tuple, List, Optional

logger = logging.getLogger(__name__)


def histogram_percentile(
    frame: np.ndarray,
    percentile: float = 1.0
) -> np.ndarray:
    """
    Esticamento de histograma usando corte por percentil.
    
    Corta sombras e realces em p% e estica o intervalo restante.
    Aplicado no espaço de cor LAB no canal L.
    
    Args:
        frame: Imagem BGR (uint8)
        percentile: Porcentagem para cortar em cada extremidade (0-50)
    
    Returns:
        Imagem BGR processada (uint8)
    """
    if percentile <= 0:
        return frame.copy()
    
    percentile = min(percentile, 49.0)
    
    # Converte para LAB
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)
    
    # Calcula limites do percentil
    low = np.percentile(l_channel, percentile)
    high = np.percentile(l_channel, 100 - percentile)
    
    if high <= low:
        return frame.copy()
    
    # Estica
    l_stretched = (l_channel - low) * (255.0 / (high - low))
    l_stretched = np.clip(l_stretched, 0, 255).astype(np.uint8)
    
    lab[:, :, 0] = l_stretched
    
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe(
    frame: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Equalização Adaptativa de Histograma com Limitação de Contraste (CLAHE).
    
    Aplicado no espaço de cor LAB no canal L.
    
    Args:
        frame: Imagem BGR (uint8)
        clip_limit: Limite de contraste
        tile_grid_size: Tamanho da grade para equalização
    
    Returns:
        Imagem BGR processada (uint8)
    """
    # Converte para LAB
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    
    # Aplica CLAHE ao canal L
    clahe_obj = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )
    lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
    
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def retinex_msr(
    frame: np.ndarray,
    sigmas: List[float] = None
) -> np.ndarray:
    """
    Retinex Multi-Escala para compressão de faixa dinâmica e realce de detalhes.
    
    Implementa: R = sum(log(I) - log(gaussian_blur(I, sigma))) / len(sigmas)
    Aplicado por canal.
    
    Args:
        frame: Imagem BGR (uint8)
        sigmas: Lista de sigmas de blur Gaussiano (padrão: [15, 80, 250])
    
    Returns:
        Imagem BGR processada (uint8)
    """
    if sigmas is None:
        sigmas = [15, 80, 250]
    
    # Converte para float
    img = frame.astype(np.float32) + 1.0  # Adiciona 1 para evitar log(0)
    
    # Processa cada canal
    result = np.zeros_like(img)
    
    for i in range(3):
        channel = img[:, :, i]
        log_channel = np.log(channel)
        
        retinex = np.zeros_like(channel)
        for sigma in sigmas:
            # Blur Gaussiano
            blurred = cv2.GaussianBlur(channel, (0, 0), sigma)
            blurred = np.maximum(blurred, 1.0)  # Evita log(0)
            
            # Retinex escala única
            retinex += log_channel - np.log(blurred)
        
        retinex /= len(sigmas)
        result[:, :, i] = retinex
    
    # Normaliza para 0-255
    for i in range(3):
        channel = result[:, :, i]
        min_val = np.min(channel)
        max_val = np.max(channel)
        
        if max_val > min_val:
            result[:, :, i] = (channel - min_val) / (max_val - min_val) * 255
        else:
            result[:, :, i] = 128
    
    return np.clip(result, 0, 255).astype(np.uint8)


def white_balance(
    frame: np.ndarray,
    intensity: float = 1.0
) -> np.ndarray:
    """
    Algoritmo de balanço de branco Mundo Cinza.
    
    Ajusta ganhos dos canais para equalizar os valores médios, assumindo que
    a cor média deveria ser cinza.
    
    Args:
        frame: Imagem BGR (uint8)
        intensity: Fator de mesclagem (0=original, 1=correção completa)
    
    Returns:
        Imagem BGR processada (uint8)
    """
    intensity = max(0.0, min(1.0, intensity))
    
    if intensity <= 0:
        return frame.copy()
    
    img = frame.astype(np.float32)
    
    # Calcula média de cada canal
    mean_b = np.mean(img[:, :, 0])
    mean_g = np.mean(img[:, :, 1])
    mean_r = np.mean(img[:, :, 2])
    
    # Média global
    global_mean = (mean_b + mean_g + mean_r) / 3.0
    
    if mean_b == 0 or mean_g == 0 or mean_r == 0:
        return frame.copy()
    
    # Calcula ganhos
    gain_b = global_mean / mean_b
    gain_g = global_mean / mean_g
    gain_r = global_mean / mean_r
    
    # Aplica ganhos
    corrected = img.copy()
    corrected[:, :, 0] *= gain_b
    corrected[:, :, 1] *= gain_g
    corrected[:, :, 2] *= gain_r
    
    # Mescla com original
    if intensity < 1.0:
        corrected = img * (1 - intensity) + corrected * intensity
    
    return np.clip(corrected, 0, 255).astype(np.uint8)


def apply_lanczos_resize(
    frame: np.ndarray,
    target_size: Tuple[int, int]
) -> np.ndarray:
    """
    Redimensiona imagem usando interpolação Lanczos.
    
    Args:
        frame: Imagem BGR (uint8)
        target_size: Tupla (largura, altura)
    
    Returns:
        Imagem BGR redimensionada (uint8)
    """
    if target_size[0] <= 0 or target_size[1] <= 0:
        return frame.copy()
    
    return cv2.resize(
        frame,
        target_size,
        interpolation=cv2.INTER_LANCZOS4
    )


def temporal_difference(
    frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    gain: float = 1.0
) -> np.ndarray:
    """
    Calcula a diferença absoluta entre o frame atual e o anterior.
    
    Args:
        frame: Imagem BGR atual (uint8)
        prev_frame: Imagem BGR anterior (uint8)
        gain: Ganho multiplicativo para destacar a diferença
        
    Returns:
        Imagem BGR da diferença (uint8)
    """
    if prev_frame is None or prev_frame.shape != frame.shape:
        return np.zeros_like(frame)
    
    # Diferença absoluta
    diff = cv2.absdiff(frame, prev_frame)
    
    if gain != 1.0:
        # Aplica ganho e clipa para 0-255
        diff = cv2.multiply(diff, np.array([gain]))
        
    return diff
