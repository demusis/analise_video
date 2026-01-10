"""
annotations.py - Gerenciamento de anotações de retângulo vinculadas a frames.

Funcionalidades:
- Anotações de retângulo com texto de legenda
- Vinculação a intervalo de frames (frame_start a frame_end)
- Renderização sobre frames
"""

import cv2
import numpy as np
import uuid
import logging
from typing import List, Optional, Tuple, Union, Dict, Any
from dataclasses import dataclass, field, asdict
import json
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class AnnotationRect:
    """Representa uma anotação de retângulo vinculada a um intervalo de frames."""
    
    # Identificador único
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Coordenadas e dimensões (em relação ao frame original)
    x: int = 0
    y: int = 0
    width: int = 100
    height: int = 100
    
    # Intervalo de frames onde a anotação é visível
    frame_start: int = 0
    frame_end: int = 0  # Inclusive
    
    # Texto da legenda (exibido acima do retângulo)
    label: str = ""

    # Notas adicionais (apenas para consulta)
    notes: str = ""
    
    # Estilo
    color: Tuple[int, int, int] = (0, 255, 0)  # BGR - Verde por padrão
    line_thickness: int = 2
    font_size: int = 16
    
    # Controle de visibilidade
    visible: bool = True
    
    def is_active_at(self, frame_index: int) -> bool:
        """Verifica se a anotação está ativa no frame especificado."""
        return self.visible and self.frame_start <= frame_index <= self.frame_end
    
    def contains_point(self, x: int, y: int) -> bool:
        """Verifica se o ponto (x, y) está dentro do retângulo."""
        return (self.x <= x <= self.x + self.width and 
                self.y <= y <= self.y + self.height)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['type'] = 'rect'
        return data

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AnnotationRect':
        # Remove tipo se existir para não dar erro no init
        if 'type' in data:
            del data['type']
        return AnnotationRect(**data)


@dataclass
class AnnotationLine:
    """Representa uma anotação de linha vinculada a um intervalo de frames."""
    
    # Identificador único
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Coordenadas (pontos inicial e final)
    x1: int = 0
    y1: int = 0
    x2: int = 100
    y2: int = 100
    
    # Intervalo de frames
    frame_start: int = 0
    frame_end: int = 0
    
    # Texto da legenda
    label: str = ""
    # Posição da legenda: 'center', 'start', 'end'
    label_pos: str = "center"
    
    # Notas adicionais
    notes: str = ""
    
    # Estilo
    color: Tuple[int, int, int] = (0, 0, 255)  # BGR - Vermelho por padrão para diferenciar
    line_thickness: int = 2
    font_size: int = 16
    
    # Visibilidade
    visible: bool = True
    
    def is_active_at(self, frame_index: int) -> bool:
        return self.visible and self.frame_start <= frame_index <= self.frame_end

    def contains_point(self, x: int, y: int) -> bool:
        """Verifica se o ponto (x, y) está próximo da linha (com tolerância)."""
        # Distância de ponto a segmento de reta
        p = np.array([x, y])
        a = np.array([self.x1, self.y1])
        b = np.array([self.x2, self.y2])
        
        # Vetor da linha e comprimento ao quadrado
        line_vec = b - a
        len_sq = np.sum(line_vec**2)
        
        if len_sq == 0:
            return np.sum((p - a)**2) < 25  # Próximo do ponto único
            
        # Projeção escalar t
        t = np.dot(p - a, line_vec) / len_sq
        
        # Clampa t ao segmento [0, 1]
        t = max(0, min(1, t))
        
        # Ponto mais próximo na linha
        projection = a + t * line_vec
        
        # Distância quadrática
        dist_sq = np.sum((p - projection)**2)
        
        # Tolerância baseada na espessura
        tolerance = (self.line_thickness + 5) ** 2
        return dist_sq <= tolerance

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['type'] = 'line'
        return data

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AnnotationLine':
        if 'type' in data:
            del data['type']
        return AnnotationLine(**data)


@dataclass
class AnnotationText:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    x: int = 0
    y: int = 0
    frame_start: int = 0
    frame_end: int = 0
    label: str = ""
    notes: str = ""
    color: Tuple[int, int, int] = (255, 255, 255) # White default
    font_size: int = 24
    visible: bool = True
    
    def is_active_at(self, frame_index: int) -> bool:
        return self.visible and self.frame_start <= frame_index <= self.frame_end
    
    def contains_point(self, x: int, y: int) -> bool:
        # Aproximação simples: círculo de raio 20px em volta do ponto central
        return (x - self.x)**2 + (y - self.y)**2 <= 400

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['type'] = 'text'
        return data

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AnnotationText':
        if 'type' in data:
            del data['type']
        return AnnotationText(**data)


class AnnotationManager:
    """Gerencia a coleção de anotações."""
    
    def __init__(self):
        # Union[AnnotationRect, AnnotationLine, AnnotationText]
        self._annotations: List[Union[AnnotationRect, AnnotationLine, AnnotationText]] = [] 
        self._font_cache = {}
    
    def add(self, annotation: Union[AnnotationRect, AnnotationLine, AnnotationText]) -> None:
        """Adiciona uma nova anotação."""
        self._annotations.append(annotation)
        logger.info(f"Anotação adicionada: {annotation.id} [{annotation.frame_start}-{annotation.frame_end}]")
    
    def remove(self, annotation_id: str) -> bool:
        """Remove uma anotação pelo ID. Retorna True se encontrada."""
        for i, ann in enumerate(self._annotations):
            if ann.id == annotation_id:
                del self._annotations[i]
                logger.info(f"Anotação removida: {annotation_id}")
                return True
        return False
    
    def update(self, annotation: Union[AnnotationRect, AnnotationLine]) -> bool:
        """Atualiza uma anotação existente. Retorna True se encontrada."""
        for i, ann in enumerate(self._annotations):
            if ann.id == annotation.id:
                self._annotations[i] = annotation
                logger.info(f"Anotação atualizada: {annotation.id}")
                return True
        return False
    
    def get_by_id(self, annotation_id: str) -> Optional[Union[AnnotationRect, AnnotationLine]]:
        """Obtém uma anotação pelo ID."""
        for ann in self._annotations:
            if ann.id == annotation_id:
                return ann
        return None
    
    def get_all(self) -> List[Union[AnnotationRect, AnnotationLine]]:
        """Retorna todas as anotações."""
        return list(self._annotations)
    
    def get_active_annotations(self, frame_index: int) -> List[Union[AnnotationRect, AnnotationLine]]:
        """Retorna anotações ativas para um frame específico."""
        return [ann for ann in self._annotations if ann.is_active_at(frame_index)]
    
    def get_at_point(self, x: int, y: int, frame_index: int) -> Optional[Union[AnnotationRect, AnnotationLine, AnnotationText]]:
        """Retorna a anotação sob o ponto (x, y) no frame especificado (prioriza as desenhadas por último)."""
        active = self.get_active_annotations(frame_index)
        # Itera de trás para frente (topo para baixo)
        for ann in reversed(active):
            if ann.contains_point(x, y):
                return ann
        return None

    def save_to_file(self, parsed_path: Path) -> bool:
        """Salva anotações em arquivo JSON."""
        try:
            data = [ann.to_dict() for ann in self._annotations]
            with open(parsed_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Anotações salvas em {parsed_path}")
            return True
        except Exception as e:
            logger.error(f"Erro ao salvar anotações: {e}")
            return False

    def load_from_file(self, parsed_path: Path) -> bool:
        """Carrega anotações de arquivo JSON (substitui as atuais?). Vamos adicionar."""
        try:
            with open(parsed_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            new_annotations = []
            for item in data:
                type_ = item.get('type', 'rect')
                if type_ == 'rect':
                    new_annotations.append(AnnotationRect.from_dict(item))
                elif type_ == 'line':
                    new_annotations.append(AnnotationLine.from_dict(item))
                elif type_ == 'text':
                    new_annotations.append(AnnotationText.from_dict(item))
            
            self._annotations.extend(new_annotations)
            logger.info(f"{len(new_annotations)} anotações carregadas de {parsed_path}")
            return True
        except Exception as e:
            logger.error(f"Erro ao carregar anotações: {e}")
            return False
    
    def clear(self) -> None:
        """Remove todas as anotações."""
        self._annotations.clear()
        logger.info("Todas as anotações removidas")
    
    def count(self) -> int:
        """Retorna o número total de anotações."""
        return len(self._annotations)
    
    def _get_font(self, font_size: int) -> ImageFont.FreeTypeFont:
        """Obtém fonte PIL com cache."""
        if font_size in self._font_cache:
            return self._font_cache[font_size]
        
        # Tenta fontes comuns do Windows
        font_paths = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ]
        
        font = None
        for font_path in font_paths:
            try:
                if Path(font_path).exists():
                    font = ImageFont.truetype(font_path, font_size)
                    break
            except Exception:
                continue
        
        if font is None:
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()
        
        self._font_cache[font_size] = font
        return font
    

def render_on_frame(frame: np.ndarray, manager: AnnotationManager, frame_index: int) -> np.ndarray:
    """
    Renderiza as anotações ativas no frame.
    
    Args:
        frame: Frame BGR original (numpy array)
        manager: Gerenciador com as anotações
        frame_index: Índice atual do frame
        
    Returns:
        Frame com anotações desenhadas
    """
    annotations = manager.get_active_annotations(frame_index)
    if not annotations:
        return frame
    
    result = frame.copy()
    
    for ann in annotations:
        if isinstance(ann, AnnotationRect):
            result = _draw_rect(result, ann, manager._font_cache)
        elif isinstance(ann, AnnotationLine):
            result = _draw_line(result, ann, manager._font_cache)
        elif isinstance(ann, AnnotationText):
            result = _draw_text(result, ann, manager._font_cache)
            
    return result


def _draw_rect(frame: np.ndarray, ann: AnnotationRect, font_cache: dict) -> np.ndarray:
    # Desenha retângulo
    p1 = (ann.x, ann.y)
    p2 = (ann.x + ann.width, ann.y + ann.height)
    cv2.rectangle(frame, p1, p2, ann.color, ann.line_thickness)
    
    # Desenha legenda se houver
    if ann.label:
        return _draw_label_rect(frame, ann, font_cache)
    return frame

def _draw_line(frame: np.ndarray, ann: AnnotationLine, font_cache: dict) -> np.ndarray:
    # Desenha linha
    p1 = (ann.x1, ann.y1)
    p2 = (ann.x2, ann.y2)
    cv2.line(frame, p1, p2, ann.color, ann.line_thickness)
    
    if ann.label:
        return _draw_label_line(frame, ann, font_cache)
    return frame

def _draw_label_rect(frame: np.ndarray, ann: AnnotationRect, font_cache: dict) -> np.ndarray:
    # (Lógica original de draw label para retângulo)
    return _draw_text_generic(frame, ann.label, ann.color, ann.font_size, font_cache,
                            x=ann.x, y=ann.y, w=ann.width, h=ann.height, 
                            mode='rect')

def _draw_text(frame: np.ndarray, ann: AnnotationText, font_cache: dict) -> np.ndarray:
    """Desenha texto centralizado."""
    if not ann.label:
        return frame
        
    return _draw_text_generic(frame, ann.label, ann.color, ann.font_size, font_cache,
                            x=ann.x, y=ann.y,
                            mode='point')

def _draw_label_line(frame: np.ndarray, ann: AnnotationLine, font_cache: dict) -> np.ndarray:
    # Calcula bounding box da linha para usar como ref, ou pontos diretos
    return _draw_text_generic(frame, ann.label, ann.color, ann.font_size, font_cache,
                            x1=ann.x1, y1=ann.y1, x2=ann.x2, y2=ann.y2, 
                            mode='line', pos=ann.label_pos)

def _get_font_generic(font_size: int, font_cache: dict) -> ImageFont.FreeTypeFont:
    """Obtém fonte PIL com cache."""
    if font_size in font_cache:
        return font_cache[font_size]
    
    # Tenta fontes comuns do Windows
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    
    font = None
    for font_path in font_paths:
        try:
            if Path(font_path).exists():
                font = ImageFont.truetype(font_path, font_size)
                break
        except Exception:
            continue
    
    if font is None:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()
    
    font_cache[font_size] = font
    return font

def _draw_text_generic(frame: np.ndarray, text: str, color: Tuple[int,int,int], font_size: int,
                      font_cache: dict, **kwargs) -> np.ndarray:
    try:
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        font = _get_font_generic(font_size, font_cache)
            
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        text_x, text_y = 0, 0
        
        if kwargs.get('mode') == 'rect':
            rect_x = kwargs['x']
            rect_y = kwargs['y']
            rect_w = kwargs['w']
            # rect_h = kwargs['h'] # Not used for label positioning
            text_x = rect_x + (rect_w - text_width) // 2
            text_y = rect_y - text_height - 15
        
        elif kwargs.get('mode') == 'line':
            x1, y1 = kwargs['x1'], kwargs['y1']
            x2, y2 = kwargs['x2'], kwargs['y2']
            pos = kwargs.get('pos', 'center')
            
            if pos == 'start':
                text_x = x1 - text_width // 2
                text_y = y1 - text_height - 10
            elif pos == 'end':
                text_x = x2 - text_width // 2
                text_y = y2 - text_height - 10
            else: # center
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                text_x = cx - text_width // 2
                text_y = cy - text_height // 2 - 10

        elif kwargs.get('mode') == 'point':
            px, py = kwargs['x'], kwargs['y']
            text_x = px - text_width // 2
            # Posiciona um pouco acima da linha de base (ponto clicado)
            # Subtrai altura total e um pequeno padding
            text_y = py - text_height - 5

        # Garante que não saia da tela
        text_x = max(0, min(text_x, frame.shape[1] - text_width))
        text_y = max(0, min(text_y, frame.shape[0] - text_height))
        
        # Fundo semi-transparente
        padding = 4
        bg_x1 = text_x - padding
        bg_y1 = text_y - padding
        bg_x2 = text_x + text_width + padding
        bg_y2 = text_y + text_height + padding
        
        overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 0, 0, 180))
        
        pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay)
        draw = ImageDraw.Draw(pil_img)
        
        text_rgb = (color[2], color[1], color[0])
        draw.text((text_x, text_y), text, font=font, fill=text_rgb)
        
        result = np.array(pil_img.convert('RGB'))
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        
    except Exception as e:
        logger.error(f"Erro ao desenhar texto: {e}")
        return frame


def suggest_font_size(video_height: int) -> int:
    """
    Sugere um tamanho de fonte legível baseado na altura do vídeo.
    
    Args:
        video_height: Altura do vídeo em pixels
        
    Returns:
        Tamanho de fonte sugerido
    """
    # 3.5% da altura é uma boa heurística para anotações (legível)
    suggested = max(14, int(video_height * 0.035))
    return min(suggested, 72)  # Limita a 72pt
