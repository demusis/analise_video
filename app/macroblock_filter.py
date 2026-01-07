"""
macroblock_filter.py - Visualização de macroblocos para análise forense.

Este módulo fornece visualização de tipos de macroblocos sobrepostos no vídeo.
A análise é baseada em características locais dos blocos (variância, gradientes, etc.)
para estimar os tipos de codificação usados.

Versão OTIMIZADA usando vetorização NumPy para alta performance.
"""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict
from enum import Enum


class MacroblockType(Enum):
    """Tipos de macroblocos com suas cores e labels em PT-BR."""
    PCM = (0, (128, 128, 128), "PCM (Sem Predição)", "Amostra sem perdas e sem predição.")
    INTRA_16x16 = (1, (0, 255, 255), "INTRA 16x16", "Macrobloco completo codificado com predição intra.")
    INTRA_4x4 = (2, (0, 165, 255), "INTRA 4x4", "Dividido em 4x4 blocos codificados com predição intra.")
    DIRECT = (3, (0, 128, 128), "DIRETO (B-Frames)", "Sem vetores de movimento enviados.")
    GMC_SKIP = (4, (0, 200, 0), "GMC & SALTO", "Salto de macrobloco 16x16.")
    GMC = (5, (0, 100, 0), "GMC", "Compensação de Movimento Global.")
    USES_LIST1 = (6, (255, 200, 100), "LISTA 1 (Passado)", "Referenciado de um frame passado.")
    USES_LIST0 = (7, (255, 150, 50), "LISTA 0 (Futuro)", "Referenciado de um frame futuro.")
    LIST0_LIST1 = (8, (200, 100, 200), "BIDIRECIONAL", "Referenciado de frames passados e futuros.")
    NULL = (9, (50, 100, 150), "NULO", "Macrobloco ignorado (baixa variância).")
    
    @property
    def id(self) -> int:
        return self.value[0]
    
    @property
    def color(self) -> Tuple[int, int, int]:
        return self.value[1] # BGR
        
    @property
    def rgb_color(self) -> Tuple[int, int, int]:
        # Para Qt (RGB)
        c = self.value[1]
        return (c[2], c[1], c[0])
        
    @property
    def label(self) -> str:
        return self.value[2]
        
    @property
    def description(self) -> str:
        return self.value[3]


@dataclass
class MacroblockConfig:
    """Configuração para visualização de macroblocos."""
    enabled: bool = False
    block_size: int = 16          # Tamanho do macrobloco (16x16 padrão)
    opacity: float = 0.4          # Opacidade da sobreposição (0-1)
    show_grid: bool = True        # Mostrar grade dos blocos
    show_legend: bool = False     # Legenda sobreposta desativada (usa janela separada)
    grid_color: Tuple[int, int, int] = (80, 80, 80)  # Cor da grade
    
    # Limiares para classificação
    var_null_thresh: float = 10.0
    var_skip_thresh: float = 30.0
    var_simple_thresh: float = 50.0
    grad_edge_thresh: float = 25.0 # Média magnitude gradiente
    sub_var_std_thresh: float = 100.0


def apply_macroblock_visualization(
    frame: np.ndarray,
    config: MacroblockConfig,
    prev_frame: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Aplica visualização de macroblocos sobre o frame de forma vetorizada.
    """
    if not config.enabled:
        return frame
    
    h, w = frame.shape[:2]
    bs = config.block_size
    
    # Arredonda dimensões para múltiplo do tamanho do bloco
    h_crop = (h // bs) * bs
    w_crop = (w // bs) * bs
    
    # Trabalha em escala de cinza
    gray = cv2.cvtColor(frame[:h_crop, :w_crop], cv2.COLOR_BGR2GRAY)
    
    # 1. Calcula Variância por Bloco
    # Estratégia rápida: (E[x^2] - E[x]^2)
    # Usa boxFilter para calcular médias locais em janelas 16x16
    mean = cv2.boxFilter(gray, cv2.CV_32F, (bs, bs), normalize=True, borderType=cv2.BORDER_REFLECT)
    sq_mean = cv2.boxFilter(gray.astype(np.float32)**2, cv2.CV_32F, (bs, bs), normalize=True, borderType=cv2.BORDER_REFLECT)
    variance_map = sq_mean - mean**2
    
    # Downsample para ter um valor por bloco (pega o centro ou decima)
    # Decimação simples pegando o pixel central de cada bloco
    # O boxFilter já suavizou, então qualquer pixel do bloco representa a média daquele bloco (aproximadamente, mas não exatamente a variância DO bloco)
    # A variância calculada acima é a variância LOCAL ao redor de cada pixel.
    # Queremos a variância DO BLOCO.
    # Correção: reshape para (rows, bs, cols, bs) e calcular var nos eixos (1, 3)
    
    rows = h_crop // bs
    cols = w_crop // bs
    
    gray_reshaped = gray.reshape(rows, bs, cols, bs)
    block_variances = np.var(gray_reshaped, axis=(1, 3))
    
    # 2. Calcula Gradientes (para detectar INTRA)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    
    grad_mag_reshaped = grad_mag.reshape(rows, bs, cols, bs)
    block_grad_means = np.mean(grad_mag_reshaped, axis=(1, 3))
    
    # 3. Analisa Sub-blocos 4x4 (para INTRA 4x4 vs 16x16)
    # Reshape para sub-blocos: (rows*4, 4, cols*4, 4) onde bs=16
    sub_bs = 4
    sub_rows = h_crop // sub_bs
    sub_cols = w_crop // sub_bs
    gray_sub = gray.reshape(sub_rows, sub_bs, sub_cols, sub_bs)
    sub_variances = np.var(gray_sub, axis=(1, 3))
    
    # Agora agrupa sub-variâncias de volta em blocos 16x16 (4x4 sub-blocos)
    # sub_variances shape é (rows*4, cols*4)
    # Queremos std dev dessas variâncias dentro de cada macrobloco
    sub_var_reshaped = sub_variances.reshape(rows, 4, cols, 4)
    block_sub_var_std = np.std(sub_var_reshaped, axis=(1, 3))
    
    # 4. Análise de Movimento
    block_motion_diff = np.zeros((rows, cols), dtype=np.float32)
    
    if prev_frame is not None and prev_frame.shape == frame.shape:
        prev_gray = cv2.cvtColor(prev_frame[:h_crop, :w_crop], cv2.COLOR_BGR2GRAY)
        diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))
        diff_reshaped = diff.reshape(rows, bs, cols, bs)
        block_motion_diff = np.mean(diff_reshaped, axis=(1, 3))
    
    # 5. Classificação Vetorizada
    # Inicializa com padrão
    mb_types = np.full((rows, cols), MacroblockType.INTRA_16x16.id, dtype=np.int32)
    
    # Condições (máscaras booleanas)
    cond_null = block_variances < config.var_null_thresh
    cond_skip = (block_variances < config.var_skip_thresh) & (block_motion_diff < 5)
    
    cond_simple = block_variances < config.var_simple_thresh
    cond_gmc = cond_simple & (block_motion_diff < 10)
    cond_pcm = cond_simple & (~cond_gmc)
    
    cond_high_edge = block_grad_means > config.grad_edge_thresh
    cond_intra_4x4 = cond_high_edge & (block_sub_var_std > config.sub_var_std_thresh)
    cond_intra_16x16 = cond_high_edge & (~cond_intra_4x4)
    
    # Condições de movimento
    cond_motion_low = block_motion_diff < 5
    cond_motion_med = block_motion_diff < 20
    cond_motion_high = block_motion_diff < 50
    
    # Aplica lógica de prioridade usando exclusão
    # Ordem de verificação do código original: NULL -> SKIP -> GMC/PCM -> INTRA -> MOTION -> INTRA16
    
    # Motion logic (default path if not simple/intra)
    mb_types[:] = MacroblockType.LIST0_LIST1.id # Default high motion
    mb_types[cond_motion_high] = MacroblockType.USES_LIST1.id
    mb_types[cond_motion_med] = MacroblockType.USES_LIST0.id
    mb_types[cond_motion_low] = MacroblockType.DIRECT.id
    
    # High edge overrides motion (Intra logic)
    # Correção: Originalmente INTRA logic vinha antes de Motion no "if/elif", mas depois de Simple.
    # Se gradient > 50 retorna INTRA. Se não, cai no Motion.
    # Então INTRA tem prioridade sobre Motion.
    mb_types[cond_intra_16x16] = MacroblockType.INTRA_16x16.id
    mb_types[cond_intra_4x4] = MacroblockType.INTRA_4x4.id
    
    # Simple/Low Variance overrides Intra and Motion
    mb_types[cond_pcm] = MacroblockType.PCM.id
    mb_types[cond_gmc] = MacroblockType.GMC.id
    
    # Skip overrides simple
    mb_types[cond_skip] = MacroblockType.GMC_SKIP.id
    
    # Null overrides everything
    mb_types[cond_null] = MacroblockType.NULL.id
    
    # 6. Geração da Máscara de Cores
    # Cria mapa de cores (lookup table)
    # id -> (B, G, R)
    lut = np.zeros((10, 3), dtype=np.uint8)
    for mb in MacroblockType:
        lut[mb.id] = mb.color
        
    # Mapeia ids para cores
    colored_blocks = lut[mb_types] # (rows, cols, 3)
    
    # Redimensiona para tamanho original (upscale vizinho mais próximo)
    # colored_blocks é pequeno, escalamos para tamanho da imagem
    overlay_small = colored_blocks
    # Repete os pixels para formar os blocos: Kronecker product ou resize NN
    # Resize é mais rápido
    overlay = cv2.resize(overlay_small, (w_crop, h_crop), interpolation=cv2.INTER_NEAREST)
    
    # Cria resultado
    result = frame.copy()
    
    # Se imagem cropada for menor que original, preenche apenas a parte cropada
    roi = result[:h_crop, :w_crop]
    cv2.addWeighted(overlay, config.opacity, roi, 1 - config.opacity, 0, roi)
    result[:h_crop, :w_crop] = roi
    
    # 7. Desenha Grade
    if config.show_grid:
        # Vetorizado: define pixels da grade
        # Linhas horizontais
        result[0:h:bs, :] = config.grid_color
        # Linhas verticais
        result[:, 0:w:bs] = config.grid_color
        
    # 8. Legenda
    if config.show_legend:
        result = draw_legend(result, config)
        
    return result


def draw_legend(frame: np.ndarray, config: MacroblockConfig) -> np.ndarray:
    """Desenha legenda de cores no frame."""
    result = frame.copy()
    
    # Parâmetros
    legend_x, legend_y = 10, 10
    box_size, spacing = 14, 18
    font_scale, font_thick = 0.35, 1
    
    # Fundo
    items = list(MacroblockType)
    h_bg = len(items) * spacing + 10
    w_bg = 120
    
    sub = result[legend_y-5:legend_y+h_bg, legend_x-5:legend_x+w_bg]
    black = np.zeros_like(sub)
    cv2.addWeighted(black, 0.7, sub, 0.3, 0, sub)
    result[legend_y-5:legend_y+h_bg, legend_x-5:legend_x+w_bg] = sub
    
    for i, mb in enumerate(items):
        y = legend_y + i * spacing + box_size
        # Box
        cv2.rectangle(result, (legend_x, y-box_size+2), (legend_x+box_size, y+2), mb.color, -1)
        # Text
        cv2.putText(result, mb.label, (legend_x+20, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), font_thick, cv2.LINE_AA)
                   
    return result
