"""
processing_pipeline.py - Combina filtros, sobreposição e redimensionamento em um pipeline de processamento.

Aplica transformações com base na configuração do AppState.
"""

import cv2
import numpy as np
import logging
from typing import Tuple, Optional
from dataclasses import dataclass, field

from filters import (
    retinex_msr,
    white_balance,
    temporal_difference,
    apply_lanczos_resize
)
from overlay import OverlayConfig, render_timestamp
from macroblock_filter import MacroblockConfig, apply_macroblock_visualization
from annotations import AnnotationManager, render_on_frame

logger = logging.getLogger(__name__)


@dataclass
class FilterConfig:
    """Configuração para todos os filtros."""
    # Percentil de histograma
    histogram_enabled: bool = False
    histogram_percentile: float = 1.0
    
    # CLAHE
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    
    # Retinex MSR
    retinex_enabled: bool = False
    retinex_sigmas: Tuple[float, ...] = (15.0, 80.0, 250.0)
    
    # Balanço de branco
    wb_enabled: bool = False
    wb_intensity: float = 1.0
    
    # Diferença temporal
    temp_diff_enabled: bool = False
    temp_diff_gain: float = 5.0
    temp_diff_step: int = 1


@dataclass
class ResizeConfig:
    """Configuração para redimensionamento."""
    enabled: bool = False
    target_width: int = 1920
    target_height: int = 1080


@dataclass 
class PipelineConfig:
    """Configuração completa do pipeline."""
    filters: FilterConfig = field(default_factory=FilterConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    resize: ResizeConfig = field(default_factory=ResizeConfig)
    macroblock: MacroblockConfig = field(default_factory=MacroblockConfig)


def process_frame(
    frame: np.ndarray,
    timestamp_seconds: float,
    config: PipelineConfig,
    prev_frame: Optional[np.ndarray] = None,
    annotation_manager: Optional[AnnotationManager] = None,
    frame_index: int = 0
) -> np.ndarray:
    """
    Aplica o pipeline completo de processamento a um frame.
    
    Ordem das operações:
    1. Filtros (histograma, CLAHE, retinex, balanço de branco)
    2. Visualização de Macroblocos
    3. Redimensionamento (Lanczos)
    4. Sobreposição (timestamp)
    5. Anotações (retângulos com legendas)
    
    Args:
        frame: Imagem BGR (uint8)
        timestamp_seconds: Timestamp atual para sobreposição
        config: Configuração do pipeline
        prev_frame: Frame anterior (opcional, para análise de macroblocos)
        annotation_manager: Gerenciador de anotações (opcional)
        frame_index: Índice do frame atual (para anotações vinculadas a frames)
    
    Returns:
        Imagem BGR processada (uint8)
    """
    result = frame.copy()
    
    # Aplica filtros de melhoramento
    filter_cfg = config.filters
    
    if filter_cfg.histogram_enabled:
        result = histogram_percentile(result, filter_cfg.histogram_percentile)
    
    if filter_cfg.clahe_enabled:
        result = clahe(
            result,
            filter_cfg.clahe_clip_limit,
            filter_cfg.clahe_tile_grid
        )
    
    if filter_cfg.retinex_enabled:
        result = retinex_msr(result, list(filter_cfg.retinex_sigmas))
    
    if filter_cfg.wb_enabled:
        result = white_balance(result, filter_cfg.wb_intensity)
        
    if filter_cfg.temp_diff_enabled:
        result = temporal_difference(result, prev_frame, filter_cfg.temp_diff_gain)
        
    # Aplica visualização de macroblocos (antes do redimensionamento)
    if config.macroblock.enabled:
        # Se houver frame anterior, aplica os mesmos filtros básicos nele para comparação justa
        # (Isso é opcional e pode ser custoso, por enquanto passamos o raw se disponível ou processado se preferir)
        # Idealmente, a análise de macroblocos deve ser feita no raw, mas aqui estamos no meio do pipeline.
        # Vamos passar o prev_frame como veio (geralmente raw do mainwindow)
        result = apply_macroblock_visualization(result, config.macroblock, prev_frame)
    
    # Aplica anotações ANTES do redimensionamento (coordenadas originais)
    if annotation_manager is not None:
        result = render_on_frame(result, annotation_manager, frame_index)
    
    # Aplica redimensionamento
    if config.resize.enabled:
        result = apply_lanczos_resize(
            result,
            (config.resize.target_width, config.resize.target_height)
        )
    
    # Aplica sobreposição (após redimensionamento para texto nítido)
    if config.overlay.enabled:
        result = render_timestamp(result, timestamp_seconds, config.overlay)
    
    return result


def get_output_size(
    original_width: int,
    original_height: int,
    config: PipelineConfig
) -> Tuple[int, int]:
    """
    Obtém as dimensões de saída após processamento.
    
    Args:
        original_width: Largura original do vídeo
        original_height: Altura original do vídeo
        config: Configuração do pipeline
    
    Returns:
        Tupla (largura, altura)
    """
    if config.resize.enabled:
        return config.resize.target_width, config.resize.target_height
    return original_width, original_height
