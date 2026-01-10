"""
ui_mainwindow.py - Janela principal com viewport, barra de ferramentas, menus e diálogos.

Funcionalidades:
- Viewport de vídeo com QLabel
- Barra de ferramentas com controles de reprodução
- Menus para Arquivo, Ferramentas, Filtros
- Atalhos de teclado
- Diálogos de configuração de filtros
- Sobreposição de timestamp arrastável
- Exportação com diálogo de progresso
"""

import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Union
from collections import deque

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QToolBar, QStatusBar, QMenuBar, QMenu,
    QFileDialog, QDialog, QDialogButtonBox, QFormLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox,
    QColorDialog, QSlider, QGroupBox, QProgressDialog,
    QMessageBox, QLineEdit, QApplication, QFrame, QSizePolicy,
    QGridLayout, QListWidget, QTextEdit
)
from PySide6.QtCore import Qt, QTimer, Signal, QPoint, QSize
from PySide6.QtGui import (
    QImage, QPixmap, QAction, QKeySequence, QColor,
    QIcon, QPainter, QMouseEvent, QFont, QPen
)

from video_engine import VideoEngine, DecodedFrame, format_timestamp
from processing_pipeline import (
    PipelineConfig, FilterConfig, ResizeConfig, process_frame
)
from macroblock_filter import MacroblockType
from overlay import OverlayConfig
from export_ffmpeg import (
    export_video, ExportConfig, ExportPreset, get_export_extension
)
from ffmpeg_tools import check_ffmpeg_available
from styles import (
    DARK_STYLESHEET, PLAYBACK_BUTTON_STYLE, PLAY_BUTTON_STYLE, 
    CAPTURE_BUTTON_STYLE, COLORS
)
from annotations import (
    AnnotationManager, AnnotationRect, AnnotationLine, AnnotationText, suggest_font_size
)

logger = logging.getLogger(__name__)


# ============================================================================
# EstadoApp
# ============================================================================

@dataclass
class AppState:
    """Contêiner de estado da aplicação."""
    # Informações do vídeo
    current_video_path: Optional[str] = None
    fps: float = 30.0
    time_base: float = 0.001
    total_frames: int = 0
    duration: float = 0.0
    width: int = 0
    height: int = 0
    
    # Reprodução
    current_frame_index: int = 0
    playing: bool = False
    
    # Configuração do pipeline
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


# ============================================================================
# Label Arrastável para Sobreposição
# ============================================================================

class DraggableVideoLabel(QLabel):
    """QLabel que suporta arrastar para reposicionar a sobreposição e desenhar anotações."""
    
    overlay_dragged = Signal(int, int)  # x, y
    resized = Signal()  # Emitido ao redimensionar
    
    # Sinais de anotação
    annotation_started = Signal(int, int)  # x, y inicial (em coordenadas do frame)
    annotation_drawing = Signal(int, int, int, int)  # x, y, w, h (em coordenadas do frame)
    annotation_finished = Signal(int, int, int, int)  # x, y, w, h (em coordenadas do frame)
    annotation_double_clicked = Signal(int, int)  # x, y (em coordenadas do frame)
    mouse_moved = Signal(int, int) # Novo sinal para coordenadas x, y
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._dragging = False
        self._drag_start = QPoint()
        self._overlay_enabled = False
        self._overlay_rect = (0, 0, 100, 30)  # x, y, largura, altura
        self._scale_factor = 1.0
        
        # Estado de anotação
        self._annotation_mode = False
        self._annotation_type = 'rect'  # 'rect' ou 'line'
        self._drawing_annotation = False
        self._annotation_start = QPoint()
        self._annotation_current = QPoint()
        self._frame_offset = QPoint()  # Offset do frame dentro do label
    
    def set_overlay_info(self, enabled: bool, rect: Tuple[int, int, int, int], scale: float):
        """Atualiza informações de posição da sobreposição para detecção de arrasto."""
        self._overlay_enabled = enabled
        self._overlay_rect = rect
        self._scale_factor = scale
    
    def set_annotation_mode(self, enabled: bool, type_: str = 'rect'):
        """Ativa/desativa modo de desenho de anotação."""
        self._annotation_mode = enabled
        self._annotation_type = type_
        if enabled:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
            self._drawing_annotation = False
    
    def set_frame_offset(self, offset: QPoint):
        """Define o offset do frame dentro do label (para centralização)."""
        self._frame_offset = offset
    
    def _pos_to_frame_coords(self, pos: QPoint) -> Tuple[int, int]:
        """Converte posição do widget para coordenadas do frame original."""
        if self._scale_factor <= 0:
            return 0, 0
        x = int((pos.x() - self._frame_offset.x()) / self._scale_factor)
        y = int((pos.y() - self._frame_offset.y()) / self._scale_factor)
        return max(0, x), max(0, y)
    
    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position().toPoint()
        
        # Modo de anotação tem prioridade
        if self._annotation_mode and event.button() == Qt.LeftButton:
            self._drawing_annotation = True
            self._annotation_start = pos
            self._annotation_current = pos
            fx, fy = self._pos_to_frame_coords(pos)
            self.annotation_started.emit(fx, fy)
            event.accept()
            return
        
        if event.button() == Qt.LeftButton and self._overlay_enabled:
            # Verifica se o clique está dentro dos limites da sobreposição
            x, y, w, h = self._overlay_rect
            
            # Escala as coordenadas
            sx = int(x * self._scale_factor)
            sy = int(y * self._scale_factor)
            sw = int(w * self._scale_factor)
            sh = int(h * self._scale_factor)
            
            if sx <= pos.x() <= sx + sw and sy <= pos.y() <= sy + sh:
                self._dragging = True
                self._drag_start = pos
                self.setCursor(Qt.ClosedHandCursor)
                event.accept()
                return
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position().toPoint()
        
        if self._drawing_annotation:
            self._annotation_current = pos
            # Calcula geometria em coordenadas do frame
            x1, y1 = self._pos_to_frame_coords(self._annotation_start)
            x2, y2 = self._pos_to_frame_coords(pos)
            
            if self._annotation_type == 'line':
                # Emite coordenadas da ponta atual apenas para feedback se necessário
                self.annotation_drawing.emit(x1, y1, x2, y2)
            elif self._annotation_type == 'text':
                self.annotation_drawing.emit(x2, y2, 0, 0) # x, y do ponto atual
            else:
                rx, ry = min(x1, x2), min(y1, y2)
                rw, rh = abs(x2 - x1), abs(y2 - y1)
                self.annotation_drawing.emit(rx, ry, rw, rh)
            
            self.update()  # Repaint para mostrar desenho temporário
            event.accept()
            return
        
        if self._dragging:
            dx = pos.x() - self._drag_start.x()
            dy = pos.y() - self._drag_start.y()
            
            # Converte para coordenadas originais
            new_x = int(self._overlay_rect[0] + dx / self._scale_factor)
            new_y = int(self._overlay_rect[1] + dy / self._scale_factor)
            
            self.overlay_dragged.emit(new_x, new_y)
            self._drag_start = pos
            event.accept()
            return
            
        # Emite coordenadas sempre que move
        fx, fy = self._pos_to_frame_coords(pos)
        self.mouse_moved.emit(fx, fy)
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._drawing_annotation:
            self._drawing_annotation = False
            # Calcula geometria final
            x1, y1 = self._pos_to_frame_coords(self._annotation_start)
            x2, y2 = self._pos_to_frame_coords(self._annotation_current)
            
            dist = ((x2-x1)**2 + (y2-y1)**2)**0.5
            
            # Só emite se tiver tamanho mínimo (evita cliques acidentais)
            # Só emite se tiver tamanho mínimo (evita cliques acidentais)
            # Para texto, permite clique simples (distancia ~ 0)
            if dist > 5 or self._annotation_type == 'text':
                if self._annotation_type == 'line':
                    # Emite x1, y1, x2, y2 para linha
                    self.annotation_finished.emit(x1, y1, x2, y2)
                elif self._annotation_type == 'text':
                    # Emite x, y (x2, y2 pois é onde soltou)
                    self.annotation_finished.emit(x2, y2, 0, 0)
                else:
                    rx, ry = min(x1, x2), min(y1, y2)
                    rw, rh = abs(x2 - x1), abs(y2 - y1)
                    self.annotation_finished.emit(rx, ry, rw, rh)
            
            self.update()
            event.accept()
            return
        
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.CrossCursor if self._annotation_mode else Qt.ArrowCursor)
            event.accept()
            return
        
        super().mouseReleaseEvent(event)
    
    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Duplo clique para editar anotação."""
        if event.button() == Qt.LeftButton:
            fx, fy = self._pos_to_frame_coords(event.position().toPoint())
            self.annotation_double_clicked.emit(fx, fy)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
    
    def paintEvent(self, event):
        super().paintEvent(event)
        
        # Desenha forma temporária durante arraste
        if self._drawing_annotation:
            painter = QPainter(self)
            
            if self._annotation_type == 'line':
                painter.setPen(QPen(QColor(0, 0, 255, 200), 2))  # Azul para linha
                painter.drawLine(self._annotation_start, self._annotation_current)
            elif self._annotation_type == 'text':
                painter.setPen(QPen(QColor(255, 255, 255, 200), 2))
                painter.drawLine(self._annotation_current.x() - 10, self._annotation_current.y(),
                               self._annotation_current.x() + 10, self._annotation_current.y())
                painter.drawLine(self._annotation_current.x(), self._annotation_current.y() - 10,
                               self._annotation_current.x(), self._annotation_current.y() + 10)
                painter.drawText(self._annotation_current.x() + 5, self._annotation_current.y() - 5, "T")
            else:
                painter.setPen(QColor(0, 255, 0, 200))  # Verde semi-transparente
                painter.setBrush(QColor(0, 255, 0, 50))
                
                x1 = min(self._annotation_start.x(), self._annotation_current.x())
                y1 = min(self._annotation_start.y(), self._annotation_current.y())
                w = abs(self._annotation_current.x() - self._annotation_start.x())
                h = abs(self._annotation_current.y() - self._annotation_start.y())
                
                painter.drawRect(x1, y1, w, h)
            
            painter.end()
    
    def resizeEvent(self, event):
        self.resized.emit()
        super().resizeEvent(event)


# ============================================================================
# Diálogos de Filtros
# ============================================================================

class HistogramDialog(QDialog):
    """Diálogo para configurações do filtro de percentil de histograma."""
    
    def __init__(self, config: FilterConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Percentil de Histograma")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.histogram_enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        self.percentile_spin = QDoubleSpinBox()
        self.percentile_spin.setRange(0.0, 10.0)
        self.percentile_spin.setSingleStep(0.5)
        self.percentile_spin.setValue(self.config.histogram_percentile)
        self.percentile_spin.setSuffix(" %")
        layout.addRow("Percentil de Corte:", self.percentile_spin)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_values(self) -> Tuple[bool, float]:
        return self.enabled_cb.isChecked(), self.percentile_spin.value()


class CLAHEDialog(QDialog):
    """Diálogo para configurações do filtro CLAHE."""
    
    def __init__(self, config: FilterConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("CLAHE")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.clahe_enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(0.5, 10.0)
        self.clip_spin.setSingleStep(0.5)
        self.clip_spin.setValue(self.config.clahe_clip_limit)
        layout.addRow("Limite de Corte:", self.clip_spin)
        
        self.tile_spin = QSpinBox()
        self.tile_spin.setRange(2, 32)
        self.tile_spin.setValue(self.config.clahe_tile_grid[0])
        layout.addRow("Tamanho da Grade:", self.tile_spin)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_values(self) -> Tuple[bool, float, Tuple[int, int]]:
        tile = self.tile_spin.value()
        return (
            self.enabled_cb.isChecked(),
            self.clip_spin.value(),
            (tile, tile)
        )


class RetinexDialog(QDialog):
    """Diálogo para configurações do Retinex Multi-Escala."""
    
    def __init__(self, config: FilterConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Retinex Multi-Escala")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.retinex_enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        sigmas = self.config.retinex_sigmas
        
        self.sigma1_spin = QDoubleSpinBox()
        self.sigma1_spin.setRange(1.0, 100.0)
        self.sigma1_spin.setValue(sigmas[0] if len(sigmas) > 0 else 15.0)
        layout.addRow("Sigma 1 (fino):", self.sigma1_spin)
        
        self.sigma2_spin = QDoubleSpinBox()
        self.sigma2_spin.setRange(10.0, 200.0)
        self.sigma2_spin.setValue(sigmas[1] if len(sigmas) > 1 else 80.0)
        layout.addRow("Sigma 2 (médio):", self.sigma2_spin)
        
        self.sigma3_spin = QDoubleSpinBox()
        self.sigma3_spin.setRange(50.0, 500.0)
        self.sigma3_spin.setValue(sigmas[2] if len(sigmas) > 2 else 250.0)
        layout.addRow("Sigma 3 (grosso):", self.sigma3_spin)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_values(self) -> Tuple[bool, Tuple[float, float, float]]:
        return (
            self.enabled_cb.isChecked(),
            (
                self.sigma1_spin.value(),
                self.sigma2_spin.value(),
                self.sigma3_spin.value()
            )
        )


class WhiteBalanceDialog(QDialog):
    """Diálogo para configurações de balanço de branco."""
    
    def __init__(self, config: FilterConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Balanço de Branco (Mundo Cinza)")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.wb_enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        self.intensity_spin = QDoubleSpinBox()
        self.intensity_spin.setRange(0.0, 1.0)
        self.intensity_spin.setSingleStep(0.1)
        self.intensity_spin.setValue(self.config.wb_intensity)
        layout.addRow("Intensidade:", self.intensity_spin)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_values(self) -> Tuple[bool, float]:
        return self.enabled_cb.isChecked(), self.intensity_spin.value()


class TemporalDiffDialog(QDialog):
    """Diálogo para configurações do filtro de diferença temporal."""
    
    def __init__(self, config: FilterConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Diferença Temporal")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.temp_diff_enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(1.0, 50.0)
        self.gain_spin.setSingleStep(1.0)
        self.gain_spin.setValue(self.config.temp_diff_gain)
        layout.addRow("Ganho (Contraste):", self.gain_spin)
        
        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 100)
        self.step_spin.setValue(self.config.temp_diff_step)
        self.step_spin.setSuffix(" frames")
        layout.addRow("Intervalo de Frames:", self.step_spin)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_values(self) -> Tuple[bool, float, int]:
        return self.enabled_cb.isChecked(), self.gain_spin.value(), self.step_spin.value()


# ============================================================================
# Diálogo de Sobreposição
# ============================================================================

class OverlayDialog(QDialog):
    """Diálogo para configurações de sobreposição de timestamp."""
    
    def __init__(self, config: OverlayConfig, parent=None, video_height: int = 0):
        super().__init__(parent)
        self.config = config
        self.video_height = video_height
        self._color = QColor(*config.color[::-1])  # BGR para RGB
        self.setWindowTitle("Sobreposição de Timestamp")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.enabled)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        # Caminho da fonte
        font_layout = QHBoxLayout()
        self.font_edit = QLineEdit()
        self.font_edit.setText(self.config.font_path or "")
        self.font_edit.setPlaceholderText("Fonte padrão do sistema")
        font_btn = QPushButton("Procurar...")
        font_btn.clicked.connect(self._browse_font)
        font_layout.addWidget(self.font_edit)
        font_layout.addWidget(font_btn)
        layout.addRow("Fonte (TTF):", font_layout)
        
        # Tamanho da fonte
        size_layout = QHBoxLayout()
        self.size_spin = QSpinBox()
        self.size_spin.setRange(8, 256)
        self.size_spin.setValue(self.config.font_size)
        size_layout.addWidget(self.size_spin)
        
        if self.video_height > 0:
            suggest_btn = QPushButton("Sugerir")
            suggest_btn.setToolTip("Ajusta tamanho para ~3.5% da altura do vídeo (legível em 1/3 A4)")
            suggest_btn.clicked.connect(self._suggest_size)
            size_layout.addWidget(suggest_btn)
            
        layout.addRow("Tamanho:", size_layout)
        
        # Cor
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(60, 25)
        self._update_color_button()
        self.color_btn.clicked.connect(self._pick_color)
        color_layout.addWidget(self.color_btn)
        color_layout.addStretch()
        layout.addRow("Cor:", color_layout)
        
        # Posição
        pos_layout = QHBoxLayout()
        self.pos_x_spin = QSpinBox()
        self.pos_x_spin.setRange(0, 10000)
        self.pos_x_spin.setValue(self.config.position[0])
        self.pos_y_spin = QSpinBox()
        self.pos_y_spin.setRange(0, 10000)
        self.pos_y_spin.setValue(self.config.position[1])
        pos_layout.addWidget(QLabel("X:"))
        pos_layout.addWidget(self.pos_x_spin)
        pos_layout.addWidget(QLabel("Y:"))
        pos_layout.addWidget(self.pos_y_spin)
        layout.addRow("Posição:", pos_layout)
        
        # Fundo
        self.bg_cb = QCheckBox()
        self.bg_cb.setChecked(self.config.show_background)
        layout.addRow("Mostrar Fundo:", self.bg_cb)
        
        self.bg_opacity_spin = QDoubleSpinBox()
        self.bg_opacity_spin.setRange(0.0, 1.0)
        self.bg_opacity_spin.setSingleStep(0.1)
        self.bg_opacity_spin.setValue(self.config.bg_opacity)
        layout.addRow("Opacidade do Fundo:", self.bg_opacity_spin)
        
        # Dica
        tip = QLabel("💡 Dica: Você também pode arrastar a sobreposição na visualização")
        tip.setStyleSheet("color: gray; font-style: italic;")
        layout.addRow(tip)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def _browse_font(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar Fonte", "",
            "Fontes TrueType (*.ttf);;Todos os Arquivos (*)"
        )
        if path:
            self.font_edit.setText(path)
    
    def _pick_color(self):
        color = QColorDialog.getColor(self._color, self, "Selecionar Cor")
        if color.isValid():
            self._color = color
            self._update_color_button()
    
    def _update_color_button(self):
        self.color_btn.setStyleSheet(
            f"background-color: {self._color.name()}; border: 1px solid gray;"
        )
    
    def _suggest_size(self):
        """Calcula tamanho de fonte sugerido."""
        if self.video_height > 0:
            # 3.5% da altura é uma boa heurística para legibilidade
            suggested = max(12, int(self.video_height * 0.035))
            self.size_spin.setValue(suggested)

    def get_config(self) -> OverlayConfig:
        return OverlayConfig(
            enabled=self.enabled_cb.isChecked(),
            font_path=self.font_edit.text() or None,
            font_size=self.size_spin.value(),
            color=(self._color.blue(), self._color.green(), self._color.red()),  # RGB para BGR
            position=(self.pos_x_spin.value(), self.pos_y_spin.value()),
            show_background=self.bg_cb.isChecked(),
            bg_opacity=self.bg_opacity_spin.value()
        )


# ============================================================================
# Diálogo de Redimensionamento
# ============================================================================

class ResizeDialog(QDialog):
    """Diálogo para configurações de redimensionamento Lanczos."""
    
    PRESETS = [
        ("Original", 0, 0),
        ("1920x1080 (Full HD)", 1920, 1080),
        ("1280x720 (HD)", 1280, 720),
        ("3840x2160 (4K)", 3840, 2160),
        ("Personalizado", -1, -1),
    ]
    
    def __init__(self, config: ResizeConfig, original_size: Tuple[int, int], parent=None):
        super().__init__(parent)
        self.config = config
        self.original_size = original_size
        self.setWindowTitle("Redimensionar (Lanczos)")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        self.enabled_cb = QCheckBox()
        self.enabled_cb.setChecked(self.config.enabled)
        self.enabled_cb.stateChanged.connect(self._on_enabled_changed)
        layout.addRow("Habilitado:", self.enabled_cb)
        
        self.preset_combo = QComboBox()
        for name, w, h in self.PRESETS:
            self.preset_combo.addItem(name)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        layout.addRow("Predefinição:", self.preset_combo)
        
        size_layout = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(64, 8192)
        self.width_spin.setValue(self.config.target_width)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(64, 8192)
        self.height_spin.setValue(self.config.target_height)
        size_layout.addWidget(QLabel("L:"))
        size_layout.addWidget(self.width_spin)
        size_layout.addWidget(QLabel("A:"))
        size_layout.addWidget(self.height_spin)
        layout.addRow("Tamanho:", size_layout)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
        
        self._on_enabled_changed()
    
    def _on_enabled_changed(self):
        enabled = self.enabled_cb.isChecked()
        self.preset_combo.setEnabled(enabled)
        self.width_spin.setEnabled(enabled)
        self.height_spin.setEnabled(enabled)
    
    def _on_preset_changed(self, index: int):
        _, w, h = self.PRESETS[index]
        if w == 0:  # Original
            self.width_spin.setValue(self.original_size[0])
            self.height_spin.setValue(self.original_size[1])
        elif w > 0:  # Predefinição
            self.width_spin.setValue(w)
            self.height_spin.setValue(h)
        # Personalizado: mantém como está
    
    def get_config(self) -> ResizeConfig:
        return ResizeConfig(
            enabled=self.enabled_cb.isChecked(),
            target_width=self.width_spin.value(),
            target_height=self.height_spin.value()
        )


# ============================================================================
# Diálogo de Exportação
# ============================================================================

class ExportDialog(QDialog):
    """Diálogo para configurações de exportação."""
    
    def __init__(self, parent=None, has_selection: bool = False):
        super().__init__(parent)
        self.has_selection = has_selection
        self.setWindowTitle("Exportar Vídeo")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
        # Opção de Alcance
        self.range_combo = QComboBox()
        self.range_combo.addItem("Vídeo Completo", "full")
        if self.has_selection:
            self.range_combo.addItem("Segmento Selecionado (In/Out)", "selection")
            self.range_combo.setCurrentIndex(1) # Seleciona segmento por padrão se houver
        layout.addRow("Alcance:", self.range_combo)
        
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("MP4 (H.264)", ExportPreset.MP4_H264)
        self.preset_combo.addItem("MKV (FFV1 Sem Perdas)", ExportPreset.MKV_FFV1)
        layout.addRow("Formato:", self.preset_combo)
        
        self.audio_cb = QCheckBox()
        self.audio_cb.setChecked(True)
        layout.addRow("Incluir Áudio:", self.audio_cb)
        
        btn_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addRow(btn_box)
    
    def get_config(self) -> Tuple[ExportConfig, bool]:
        """Retorna config e flag se é apenas seleção."""
        config = ExportConfig(
            preset=self.preset_combo.currentData(),
            include_audio=self.audio_cb.isChecked()
        )
        return config, self.range_combo.currentData() == "selection"


# ============================================================================
# Diálogo de Anotação
# ============================================================================

class AnnotationDialog(QDialog):
    """Diálogo para criar/editar anotações (Retângulo e Linha)."""
    
    # Sinal para solicitar desenho no frame
    request_draw_rect = Signal()
    
    def __init__(self, parent=None, annotation: Optional[Union[AnnotationRect, AnnotationLine]] = None,
                 current_frame: int = 0, total_frames: int = 1, video_height: int = 480,
                 video_width: int = 640, rect: Optional[Tuple[int, int, int, int]] = None):
        super().__init__(parent)
        self.annotation = annotation
        self.current_frame = current_frame
        self.total_frames = total_frames
        self.video_height = video_height
        self.video_width = video_width
        self.rect = rect  # (x, y, w, h) ou (x1, y1, x2, y2) para nova anotação
        self.is_edit_mode = annotation is not None
        
        if self.is_edit_mode:
            self._color = QColor(annotation.color[2], annotation.color[1], annotation.color[0])
            if isinstance(annotation, AnnotationLine):
                self._type = "line"
            elif isinstance(annotation, AnnotationText):
                self._type = "text"
            else:
                self._type = "rect"
        else:
            self._color = QColor(0, 255, 0)  # Verde padrão
            self._type = "rect" # Default
        
        self.setWindowTitle("Editar Anotação" if self.is_edit_mode else "Nova Anotação")
        self.setMinimumWidth(450)
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        layout.setSpacing(10)
        
        # Tipo de Anotação
        self.type_combo = QComboBox()
        self.type_combo.addItem("Retângulo", "rect")
        self.type_combo.addItem("Linha", "line")
        self.type_combo.addItem("Texto", "text")
        if self._type == "line":
            self.type_combo.setCurrentIndex(1)
        elif self._type == "text":
            self.type_combo.setCurrentIndex(2)
            
        if self.is_edit_mode:
            self.type_combo.setEnabled(False) # Não permite mudar tipo de anotação existente
        else:
            self.type_combo.currentIndexChanged.connect(self._on_type_changed)
            
        layout.addRow("Tipo:", self.type_combo)
        
        # Legenda
        self.label_edit = QLineEdit()
        if self.is_edit_mode:
            self.label_edit.setText(self.annotation.label)
        self.label_edit.setPlaceholderText("Texto da legenda (opcional)")
        layout.addRow("Legenda:", self.label_edit)
        
        # Posição da Legenda (apenas para Linha)
        self.label_pos_combo = QComboBox()
        self.label_pos_combo.addItem("Centro", "center")
        self.label_pos_combo.addItem("Início", "start")
        self.label_pos_combo.addItem("Fim", "end")
        if self.is_edit_mode and isinstance(self.annotation, AnnotationLine):
            idx = self.label_pos_combo.findData(self.annotation.label_pos)
            if idx >= 0: self.label_pos_combo.setCurrentIndex(idx)
        layout.addRow("Posição Legenda:", self.label_pos_combo)
        
        # Notas (apenas para consulta)
        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Notas adicionais (não aparecem no vídeo)")
        self.notes_edit.setMaximumHeight(80)
        if self.is_edit_mode:
            self.notes_edit.setText(self.annotation.notes)
        layout.addRow("Notas:", self.notes_edit)
        
        # Separador - Posição
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setFrameShadow(QFrame.Sunken)
        layout.addRow(sep1)
        
        # Grupo de Posição
        self.pos_group = QGroupBox("Geometria")
        pos_layout = QGridLayout(self.pos_group)
        
        # Labels dinâmicos
        self.lbl_1 = QLabel("X:")
        self.lbl_2 = QLabel("Y:")
        self.lbl_3 = QLabel("Largura:")
        self.lbl_4 = QLabel("Altura:")
        
        pos_layout.addWidget(self.lbl_1, 0, 0)
        self.spin_1 = QSpinBox() # X ou X1
        self.spin_1.setRange(0, 9999)
        self.spin_1.setSuffix(" px")
        pos_layout.addWidget(self.spin_1, 0, 1)
        
        pos_layout.addWidget(self.lbl_2, 0, 2)
        self.spin_2 = QSpinBox() # Y ou Y1
        self.spin_2.setRange(0, 9999)
        self.spin_2.setSuffix(" px")
        pos_layout.addWidget(self.spin_2, 0, 3)
        
        pos_layout.addWidget(self.lbl_3, 1, 0)
        self.spin_3 = QSpinBox() # Width ou X2
        self.spin_3.setRange(-9999, 9999) # Pode ser negativo se for coordenada relativa? Não, X2 é absoluto
        self.spin_3.setRange(0, 9999) 
        self.spin_3.setSuffix(" px")
        pos_layout.addWidget(self.spin_3, 1, 1)
        
        pos_layout.addWidget(self.lbl_4, 1, 2)
        self.spin_4 = QSpinBox() # Height ou Y2
        self.spin_4.setRange(0, 9999)
        self.spin_4.setSuffix(" px")
        pos_layout.addWidget(self.spin_4, 1, 3)
        
        # Inicializa valores
        self._init_geometry_values()
        
        # Botão para selecionar na imagem
        self.draw_btn = QPushButton("🎯 Selecionar na Imagem")
        self.draw_btn.setToolTip("Clique e arraste sobre o frame para definir a geometria")
        self.draw_btn.setStyleSheet("QPushButton { padding: 8px; }")
        self.draw_btn.clicked.connect(self._on_draw_clicked)
        pos_layout.addWidget(self.draw_btn, 2, 0, 1, 4)
        
        layout.addRow(self.pos_group)
        
        # Cor
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(60, 25)
        self._update_color_button()
        self.color_btn.clicked.connect(self._pick_color)
        color_layout.addWidget(self.color_btn)
        color_layout.addStretch()
        layout.addRow("Cor:", color_layout)
        
        # Espessura da linha
        # Espessura da linha
        self.thickness_spin = QSpinBox()
        self.thickness_spin.setRange(1, 10)
        line_thickness = 2
        if self.is_edit_mode:
            line_thickness = getattr(self.annotation, 'line_thickness', 2)
        self.thickness_spin.setValue(line_thickness)
        layout.addRow("Espessura:", self.thickness_spin)
        
        # Tamanho da fonte
        font_layout = QHBoxLayout()
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 72)
        if self.is_edit_mode:
            self.font_size_spin.setValue(self.annotation.font_size)
        else:
            self.font_size_spin.setValue(suggest_font_size(self.video_height))
        font_layout.addWidget(self.font_size_spin)
        
        suggest_btn = QPushButton("Sugerir")
        suggest_btn.setToolTip("Sugere um tamanho legível para a altura do vídeo")
        suggest_btn.clicked.connect(self._suggest_font_size)
        font_layout.addWidget(suggest_btn)
        layout.addRow("Tamanho Fonte:", font_layout)
        
        # Separador
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        layout.addRow(separator)
        
        # Intervalo de frames
        frame_group = QGroupBox("Intervalo de Frames")
        frame_layout = QFormLayout(frame_group)
        
        self.frame_start_spin = QSpinBox()
        self.frame_start_spin.setRange(0, self.total_frames - 1)
        if self.is_edit_mode:
            self.frame_start_spin.setValue(self.annotation.frame_start)
        else:
            self.frame_start_spin.setValue(self.current_frame)
        frame_layout.addRow("Frame Inicial:", self.frame_start_spin)
        
        self.frame_end_spin = QSpinBox()
        self.frame_end_spin.setRange(0, self.total_frames - 1)
        if self.is_edit_mode:
            self.frame_end_spin.setValue(self.annotation.frame_end)
        else:
            self.frame_end_spin.setValue(self.current_frame)
        frame_layout.addRow("Frame Final:", self.frame_end_spin)
        
        self.all_frames_cb = QCheckBox("Aplicar a todos os frames")
        self.all_frames_cb.stateChanged.connect(self._on_all_frames_changed)
        frame_layout.addRow(self.all_frames_cb)
        
        layout.addRow(frame_group)
        
        # Botões
        btn_layout = QHBoxLayout()
        
        if self.is_edit_mode:
            delete_btn = QPushButton("Excluir")
            delete_btn.setStyleSheet("background-color: #b91c1c; color: white;")
            delete_btn.clicked.connect(self._delete_annotation)
            btn_layout.addWidget(delete_btn)
        
        btn_layout.addStretch()
        
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ok_btn)
        
        layout.addRow(btn_layout)
        
        # Atualiza labels baseado no tipo inicial
        self._update_type_ui()

    def _init_geometry_values(self):
        v1, v2, v3, v4 = 0, 0, 100, 100
        
        if self.is_edit_mode:
            if isinstance(self.annotation, AnnotationRect):
                v1, v2, v3, v4 = self.annotation.x, self.annotation.y, self.annotation.width, self.annotation.height
            elif isinstance(self.annotation, AnnotationLine):
                v1, v2, v3, v4 = self.annotation.x1, self.annotation.y1, self.annotation.x2, self.annotation.y2
            elif isinstance(self.annotation, AnnotationText):
                v1, v2 = self.annotation.x, self.annotation.y
                v3, v4 = 0, 0 # Não usa
        elif self.rect:
            if len(self.rect) >= 4:
                v1, v2, v3, v4 = self.rect
            else: # Ponto apenas (x, y)
                v1, v2 = self.rect[0], self.rect[1]
                v3, v4 = 0, 0
        else:
            # Default
            v1 = self.video_width // 4
            v2 = self.video_height // 4
            v3 = self.video_width // 2 if self._type == 'rect' else v1 + 100
            v4 = self.video_height // 2 if self._type == 'rect' else v2 + 100
            
        self.spin_1.setValue(v1)
        self.spin_2.setValue(v2)
        self.spin_3.setValue(v3)
        self.spin_4.setValue(v4)
        
    def _on_type_changed(self):
        self._type = self.type_combo.currentData()
        self._update_type_ui()
        
    def _update_type_ui(self):
        if self._type == "rect":
            self.lbl_1.setText("X:")
            self.lbl_2.setText("Y:")
            self.lbl_3.setText("Largura:")
            self.lbl_4.setText("Altura:")
            self.lbl_3.setVisible(True)
            self.lbl_4.setVisible(True)
            self.spin_3.setVisible(True)
            self.spin_4.setVisible(True)
            self.pos_group.setTitle("Retângulo (X, Y, Largura, Altura)")
            self.label_pos_combo.setEnabled(False)
            self.thickness_spin.setEnabled(True)
        elif self._type == "line":
            self.lbl_1.setText("X1:")
            self.lbl_2.setText("Y1:")
            self.lbl_3.setText("X2:")
            self.lbl_4.setText("Y2:")
            self.lbl_3.setVisible(True)
            self.lbl_4.setVisible(True)
            self.spin_3.setVisible(True)
            self.spin_4.setVisible(True)
            self.pos_group.setTitle("Linha (Ponto Inicial -> Ponto Final)")
            self.label_pos_combo.setEnabled(True)
            self.thickness_spin.setEnabled(True)
        else: # text
            self.lbl_1.setText("X:")
            self.lbl_2.setText("Y:")
            self.lbl_3.setVisible(False)
            self.lbl_4.setVisible(False)
            self.spin_3.setVisible(False)
            self.spin_4.setVisible(False)
            self.pos_group.setTitle("Posição (X, Y)")
            self.label_pos_combo.setEnabled(False)
            self.thickness_spin.setEnabled(False) # Texto não tem espessura de linha

    def _pick_color(self):
        color = QColorDialog.getColor(self._color, self, "Selecionar Cor")
        if color.isValid():
            self._color = color
            self._update_color_button()
    
    def _update_color_button(self):
        self.color_btn.setStyleSheet(
            f"background-color: {self._color.name()}; border: 1px solid gray;"
        )
    
    def _suggest_font_size(self):
        suggested = suggest_font_size(self.video_height)
        self.font_size_spin.setValue(suggested)
    
    def _on_all_frames_changed(self, state):
        if state == Qt.Checked:
            self.frame_start_spin.setValue(0)
            self.frame_end_spin.setValue(self.total_frames - 1)
            self.frame_start_spin.setEnabled(False)
            self.frame_end_spin.setEnabled(False)
        else:
            self.frame_start_spin.setEnabled(True)
            self.frame_end_spin.setEnabled(True)
    
    def _delete_annotation(self):
        self._should_delete = True
        self.reject()
    
    def should_delete(self) -> bool:
        return getattr(self, '_should_delete', False)
    
    def get_annotation(self) -> Union[AnnotationRect, AnnotationLine, AnnotationText]:
        color_bgr = (self._color.blue(), self._color.green(), self._color.red())
        frame_start = min(self.frame_start_spin.value(), self.frame_end_spin.value())
        frame_end = max(self.frame_start_spin.value(), self.frame_end_spin.value())
        
        v1 = self.spin_1.value()
        v2 = self.spin_2.value()
        v3 = self.spin_3.value()
        v4 = self.spin_4.value()
        
        common_args = {
            'frame_start': frame_start,
            'frame_end': frame_end,
            'label': self.label_edit.text(),
            'notes': self.notes_edit.toPlainText(),
            'color': color_bgr,
            'font_size': self.font_size_spin.value(),
            'visible': True
        }
        
        if self._type == "rect":
            # Para rect: v1=x, v2=y, v3=w, v4=h
            args = common_args.copy()
            args['line_thickness'] = self.thickness_spin.value()
            args.update({'x': v1, 'y': v2, 'width': v3, 'height': v4})
            if self.is_edit_mode and isinstance(self.annotation, AnnotationRect):
                args['id'] = self.annotation.id
            return AnnotationRect(**args)
        elif self._type == "line":
            # Para line: v1=x1, v2=y1, v3=x2, v4=y2
            args = common_args.copy()
            args['line_thickness'] = self.thickness_spin.value()
            args['label_pos'] = self.label_pos_combo.currentData()
            args.update({'x1': v1, 'y1': v2, 'x2': v3, 'y2': v4})
            if self.is_edit_mode and isinstance(self.annotation, AnnotationLine):
                args['id'] = self.annotation.id
            return AnnotationLine(**args)
        else: # text
            args = common_args.copy()
            # Text não tem thickness ou label_pos
            args.update({'x': v1, 'y': v2})
            if self.is_edit_mode and isinstance(self.annotation, AnnotationText):
                args['id'] = self.annotation.id
            return AnnotationText(**args)
    
    def _on_draw_clicked(self):
        self._wants_redraw = True
        self.reject()
    
    def wants_redraw(self) -> bool:
        return getattr(self, '_wants_redraw', False)
    
    def get_current_state(self) -> dict:
        return {
            'type': self._type,
            'label': self.label_edit.text(),
            'notes': self.notes_edit.toPlainText(),
            'label_pos': self.label_pos_combo.currentData(),
            'color': self._color,
            'thickness': self.thickness_spin.value(),
            'font_size': self.font_size_spin.value(),
            'frame_start': self.frame_start_spin.value(),
            'frame_end': self.frame_end_spin.value(),
            'all_frames': self.all_frames_cb.isChecked(),
            'v1': self.spin_1.value(),
            'v2': self.spin_2.value(),
            'v3': self.spin_3.value(),
            'v4': self.spin_4.value(),
            'annotation_id': self.annotation.id if self.is_edit_mode else None
        }
    
    def restore_state(self, state: dict):
        if 'type' in state:
            self._type = state['type']
            idx = self.type_combo.findData(self._type)
            if idx >= 0: self.type_combo.setCurrentIndex(idx)
            self._update_type_ui()
            
        if 'label' in state: self.label_edit.setText(state['label'])
        if 'notes' in state: self.notes_edit.setText(state['notes'])
        if 'label_pos' in state:
             idx = self.label_pos_combo.findData(state['label_pos'])
             if idx >= 0: self.label_pos_combo.setCurrentIndex(idx)
        if 'color' in state:
            self._color = state['color']
            self._update_color_button()
        if 'thickness' in state: self.thickness_spin.setValue(state['thickness'])
        if 'font_size' in state: self.font_size_spin.setValue(state['font_size'])
        if 'frame_start' in state: self.frame_start_spin.setValue(state['frame_start'])
        if 'frame_end' in state: self.frame_end_spin.setValue(state['frame_end'])
        
        # Geometria
        if 'v1' in state: self.spin_1.setValue(state['v1'])
        if 'v2' in state: self.spin_2.setValue(state['v2'])
        if 'v3' in state: self.spin_3.setValue(state['v3'])
        if 'v4' in state: self.spin_4.setValue(state['v4'])

    def set_geometry(self, v1: int, v2: int, v3: int, v4: int):
        """Atualiza valores geométricos (X/Y/W/H ou X1/Y1/X2/Y2)."""
        self.spin_1.setValue(v1)
        self.spin_2.setValue(v2)
        self.spin_3.setValue(v3)
        self.spin_4.setValue(v4)
        self.show()
        self.raise_()
        self.activateWindow()
    
    # Alias para compatibilidade
    def set_rect(self, x, y, w, h):
        self.set_geometry(x, y, w, h)


# ============================================================================
# Janela Principal
# ============================================================================

class MacroblockLegendDialog(QDialog):
    """Janela flutuante com legenda de macroblocos."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Legenda de Macroblocos")
        self.setWindowFlags(Qt.Tool) # Janela flutuante sempre no topo se quiser, ou Tool
        self.setStyleSheet(f"""
            QDialog {{
                background-color: #1e1e1e;
                color: #e0e0e0;
            }}
            QLabel {{
                color: #e0e0e0;
                font-family: "Segoe UI";
            }}
        """)
        
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        
        title = QLabel("Tipos de Blocos")
        title.setStyleSheet("font-weight: bold; font-size: 14px; margin-bottom: 5px;")
        layout.addWidget(title)
        
        # Grid para itens
        grid = QGridLayout()
        grid.setSpacing(8)
        
        row = 0
        for mb in MacroblockType:
            # Cor
            color_lbl = QLabel()
            color_lbl.setFixedSize(20, 20)
            r, g, b = mb.rgb_color
            color_lbl.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); border: 1px solid #505050;")
            
            # Label
            name_lbl = QLabel(mb.label)
            name_lbl.setStyleSheet("font-weight: bold; font-size: 12px;")
            
            # Descrição
            desc_lbl = QLabel(mb.description)
            desc_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
            
            grid.addWidget(color_lbl, row, 0)
            
            # Layout nome + desc
            vbox = QVBoxLayout()
            vbox.setSpacing(0)
            vbox.setContentsMargins(0,0,0,0)
            vbox.addWidget(name_lbl)
            vbox.addWidget(desc_lbl)
            
            container = QWidget()
            container.setLayout(vbox)
            
            grid.addWidget(container, row, 1)
            
            row += 1
            
        layout.addLayout(grid)
        layout.addStretch()


class AnnotationManagerDialog(QDialog):
    """Janela flutuante para gerenciar anotações - sempre visível."""
    
    # Sinais para comunicar com MainWindow
    annotation_selected = Signal(int)  # frame_start da anotação selecionada
    request_new_annotation = Signal()  # Solicita criar nova anotação
    request_edit_annotation = Signal(str)  # ID da anotação a editar
    request_delete_annotation = Signal(str)  # ID da anotação a excluir
    request_clear_all = Signal()  # Limpar todas as anotações
    
    # Sinais para JSON
    request_export_json = Signal()
    request_import_json = Signal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gerenciador de Anotações")
        self.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setMinimumSize(350, 400)
        self.setStyleSheet(f"""
            QDialog {{
                background-color: #1e1e1e;
                color: #e0e0e0;
            }}
            QListWidget {{
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #3e3e3e;
                font-size: 12px;
            }}
            QListWidget::item {{
                padding: 8px;
                border-bottom: 1px solid #3e3e3e;
            }}
            QListWidget::item:selected {{
                background-color: #0078d4;
            }}
            QPushButton {{
                background-color: #3e3e3e;
                color: #e0e0e0;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
            }}
            QPushButton:hover {{
                background-color: #505050;
            }}
            QPushButton:pressed {{
                background-color: #606060;
            }}
            QPushButton:disabled {{
                background-color: #2d2d2d;
                color: #707070;
            }}
        """)
        
        self._annotation_ids: List[str] = []  # IDs correspondentes aos itens da lista
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        # Título
        title = QLabel("📝 Anotações")
        title.setStyleSheet("font-weight: bold; font-size: 14px; margin-bottom: 5px;")
        layout.addWidget(title)
        
        # Lista de anotações
        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.list_widget.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.list_widget)
        
        # Botões de ação (Edição)
        btn_layout = QHBoxLayout()
        
        self.new_btn = QPushButton("➕ Novo")
        self.new_btn.setToolTip("Criar nova anotação no frame atual")
        self.new_btn.clicked.connect(self._on_new_clicked)
        btn_layout.addWidget(self.new_btn)
        
        self.edit_btn = QPushButton("✏️ Editar")
        self.edit_btn.setToolTip("Editar anotação selecionada")
        self.edit_btn.clicked.connect(self._on_edit_clicked)
        self.edit_btn.setEnabled(False)
        btn_layout.addWidget(self.edit_btn)
        
        self.delete_btn = QPushButton("🗑️ Excluir")
        self.delete_btn.setToolTip("Excluir anotação selecionada")
        self.delete_btn.setStyleSheet("background-color: #8b0000;")
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        self.delete_btn.setEnabled(False)
        btn_layout.addWidget(self.delete_btn)
        
        layout.addLayout(btn_layout)
        
        # Separador
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep)
        
        # Botões de Arquivo (JSON)
        json_layout = QHBoxLayout()
        
        self.import_btn = QPushButton("📂 Importar JSON")
        self.import_btn.clicked.connect(self.request_import_json.emit)
        json_layout.addWidget(self.import_btn)
        
        self.export_btn = QPushButton("💾 Exportar JSON")
        self.export_btn.clicked.connect(self.request_export_json.emit)
        json_layout.addWidget(self.export_btn)
        
        layout.addLayout(json_layout)
        
        # Botão limpar tudo
        self.clear_btn = QPushButton("🧹 Limpar Tudo")
        self.clear_btn.setStyleSheet("background-color: #500000; margin-top: 5px;")
        self.clear_btn.clicked.connect(self.request_clear_all.emit)
        layout.addWidget(self.clear_btn)
        
        # Segunda linha de botões
        btn_layout2 = QHBoxLayout()
        
        self.goto_btn = QPushButton("🎯 Ir para Frame")
        self.goto_btn.setToolTip("Navegar para o frame inicial da anotação")
        self.goto_btn.clicked.connect(self._on_goto_clicked)
        self.goto_btn.setEnabled(False)
        btn_layout2.addWidget(self.goto_btn)
        
        self.clear_btn = QPushButton("🧹 Limpar Tudo")
        self.clear_btn.setToolTip("Remover todas as anotações")
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        self.clear_btn.setStyleSheet(self.clear_btn.styleSheet() + "QPushButton { color: #ff6b6b; }")
        btn_layout2.addWidget(self.clear_btn)
        
        layout.addLayout(btn_layout2)
        
        # Info
        self.info_label = QLabel("Nenhuma anotação")
        self.info_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.info_label)
    
    def update_list(self, annotations: List['AnnotationRect']):
        """Atualiza a lista de anotações."""
        self.list_widget.clear()
        self._annotation_ids.clear()
        
        for ann in annotations:
            # Formata o texto do item
            label = ann.label if ann.label else "(sem legenda)"
            if ann.frame_start == ann.frame_end:
                frame_info = f"Frame {ann.frame_start}"
            else:
                frame_info = f"Frames {ann.frame_start}-{ann.frame_end}"
            
            item_text = f"{label}\n{frame_info}"
            self.list_widget.addItem(item_text)
            self._annotation_ids.append(ann.id)
        
        count = len(annotations)
        self.info_label.setText(f"{count} anotação(ões)" if count > 0 else "Nenhuma anotação")
        self.clear_btn.setEnabled(count > 0)
        self._update_buttons()
    
    def _update_buttons(self):
        """Atualiza estado dos botões baseado na seleção."""
        has_selection = len(self.list_widget.selectedItems()) > 0
        self.edit_btn.setEnabled(has_selection)
        self.delete_btn.setEnabled(has_selection)
        self.goto_btn.setEnabled(has_selection)
    
    def _get_selected_id(self) -> Optional[str]:
        """Retorna o ID da anotação selecionada."""
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._annotation_ids):
            return self._annotation_ids[row]
        return None
    
    def _on_new_clicked(self):
        self.request_new_annotation.emit()
    
    def _on_edit_clicked(self):
        ann_id = self._get_selected_id()
        if ann_id:
            self.request_edit_annotation.emit(ann_id)
    
    def _on_delete_clicked(self):
        ann_id = self._get_selected_id()
        if ann_id:
            self.request_delete_annotation.emit(ann_id)
    
    def _on_goto_clicked(self):
        row = self.list_widget.currentRow()
        if row >= 0:
            # Extrai o frame_start do texto do item
            # (podemos melhorar isso armazenando os dados)
            ann_id = self._get_selected_id()
            if ann_id:
                self.annotation_selected.emit(row)  # MainWindow busca o frame pelo ID
    
    def _on_clear_clicked(self):
        reply = QMessageBox.question(
            self, "Confirmar",
            "Excluir todas as anotações?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.request_clear_all.emit()
    
    def _on_item_double_clicked(self, item):
        """Duplo clique edita a anotação."""
        self._on_edit_clicked()


class MainWindow(QMainWindow):
    """Janela principal da aplicação."""
    
    def __init__(self):
        super().__init__()
        
        self.state = AppState()
        self.video_engine = VideoEngine(self)
        self.current_raw_frame: Optional[np.ndarray] = None
        self.prev_raw_frame: Optional[np.ndarray] = None
        self.frame_buffer: deque = deque(maxlen=101) # Buffer para Diferença Temporal
        self.current_timestamp: float = 0.0
        self.current_pict_type: str = "?"
        
        # Marcadores de Corte
        self.marker_in: Optional[int] = None
        self.marker_out: Optional[int] = None
        self.loop_enabled: bool = False
        
        # Gerenciador de Anotações
        self.annotation_manager = AnnotationManager()
        self._annotation_mode: bool = False
        
        self.setWindowTitle("Visualizador Forense de Vídeo")
        self.setMinimumSize(900, 700)
        
        self._setup_ui()
        self._setup_menus()
        self._setup_toolbar()
        self._setup_shortcuts()
        self._connect_signals()
        
        self._check_ffmpeg()
    
    def _setup_ui(self):
        """Configura o layout principal da interface."""
        # Aplica tema escuro global
        self.setStyleSheet(DARK_STYLESHEET)
        
        central = QWidget()
        self.setCentralWidget(central)
        
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        
        # Viewport de vídeo - estica para preencher janela
        self.viewport = DraggableVideoLabel()
        self.viewport.setAlignment(Qt.AlignCenter)
        self.viewport.setMinimumSize(640, 360)
        self.viewport.setScaledContents(False)  # Mantém proporção (gerenciado manualmente)
        self.viewport.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.viewport.setStyleSheet(f"""
            QLabel {{
                background-color: #0a0a0c;
                border: 1px solid {COLORS['border']};
            }}
        """)
        self.viewport.overlay_dragged.connect(self._on_overlay_dragged)
        self.viewport.resized.connect(self._update_display) # Redimensiona ao mudar tamanho da janela
        layout.addWidget(self.viewport, 1)
        
        # Barra de progresso / Timeline
        timeline_layout = QHBoxLayout()
        timeline_layout.setContentsMargins(0, 4, 0, 0)
        timeline_layout.setSpacing(8)
        
        # Label tempo atual
        self.time_current_label = QLabel("00:00:00")
        self.time_current_label.setFixedWidth(60)
        self.time_current_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        timeline_layout.addWidget(self.time_current_label)
        
        # Slider de timeline
        self.timeline_slider = QSlider(Qt.Horizontal)
        self.timeline_slider.setMinimum(0)
        self.timeline_slider.setMaximum(1000)
        self.timeline_slider.setValue(0)
        self.timeline_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height: 6px;
                background-color: {COLORS['bg_tertiary']};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                width: 14px;
                height: 14px;
                margin: -4px 0;
                background-color: {COLORS['accent']};
                border-radius: 7px;
            }}
            QSlider::handle:horizontal:hover {{
                background-color: {COLORS['accent_hover']};
            }}
            QSlider::sub-page:horizontal {{
                background-color: {COLORS['accent_muted']};
                border-radius: 3px;
            }}
        """)
        self.timeline_slider.sliderPressed.connect(self._on_timeline_pressed)
        self.timeline_slider.sliderReleased.connect(self._on_timeline_released)
        self.timeline_slider.sliderMoved.connect(self._on_timeline_moved)
        self._timeline_dragging = False
        timeline_layout.addWidget(self.timeline_slider, 1)
        
        # Label tempo total
        self.time_total_label = QLabel("00:00:00")
        self.time_total_label.setFixedWidth(60)
        self.time_total_label.setAlignment(Qt.AlignRight)
        self.time_total_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        timeline_layout.addWidget(self.time_total_label)
        
        layout.addLayout(timeline_layout)
        
        # Barra de status
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        self.pict_type_label = QLabel("")
        self.pict_type_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-weight: bold; margin-right: 15px;")
        self.status_bar.addPermanentWidget(self.pict_type_label)

        self.markers_label = QLabel("")
        self.markers_label.setStyleSheet(f"color: {COLORS['accent']}; font-weight: bold; margin-right: 15px;")
        self.status_bar.addPermanentWidget(self.markers_label)

        # Label para coordenadas do cursor
        self.coord_label = QLabel("X: 0 Y: 0")
        self.coord_label.setMinimumWidth(100)
        self.coord_label.setStyleSheet(f"color: {COLORS['text_primary']}; margin-right: 10px;")
        self.coord_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_bar.addPermanentWidget(self.coord_label)

        self.frame_label = QLabel("Nenhum vídeo carregado")
        self.status_bar.addPermanentWidget(self.frame_label)
    
    def _setup_menus(self):
        """Configura a barra de menus."""
        menubar = self.menuBar()
        
        # Menu Arquivo
        file_menu = menubar.addMenu("&Arquivo")
        
        open_action = QAction("&Abrir Vídeo...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._open_video)
        file_menu.addAction(open_action)
        
        file_menu.addSeparator()
        
        export_action = QAction("&Exportar...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self._export_video)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("&Sair", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Menu Ferramentas
        tools_menu = menubar.addMenu("&Ferramentas")
        
        overlay_action = QAction("&Sobreposição de Timestamp...", self)
        overlay_action.triggered.connect(self._show_overlay_dialog)
        tools_menu.addAction(overlay_action)
        
        resize_action = QAction("&Redimensionar (Lanczos)...", self)
        resize_action.triggered.connect(self._show_resize_dialog)
        tools_menu.addAction(resize_action)
        
        # Menu Filtros
        filters_menu = menubar.addMenu("F&iltros")
        
        hist_action = QAction("&Percentil de Histograma...", self)
        hist_action.triggered.connect(self._show_histogram_dialog)
        filters_menu.addAction(hist_action)
        
        clahe_action = QAction("&CLAHE...", self)
        clahe_action.triggered.connect(self._show_clahe_dialog)
        filters_menu.addAction(clahe_action)
        
        retinex_action = QAction("&Retinex MSR...", self)
        retinex_action.triggered.connect(self._show_retinex_dialog)
        filters_menu.addAction(retinex_action)
        
        wb_action = QAction("&Balanço de Branco...", self)
        wb_action.triggered.connect(self._show_wb_dialog)
        filters_menu.addAction(wb_action)
        
        filters_menu.addSeparator()
        
        temp_diff_action = QAction("&Diferença Temporal...", self)
        temp_diff_action.triggered.connect(self._show_temp_diff_dialog)
        filters_menu.addAction(temp_diff_action)
        
        # Menu Análise
        analysis_menu = menubar.addMenu("&Análise")
        
        mb_action = QAction("&Visualizar Macroblocos", self, checkable=True)
        mb_action.triggered.connect(self._toggle_macroblock_filter)
        analysis_menu.addAction(mb_action)
    
    def _setup_toolbar(self):
        """Configura a barra de ferramentas com controles discretos."""
        toolbar = QToolBar("Controles")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(16, 16))
        self.addToolBar(toolbar)
        
        # Retroceder frame
        self.step_back_btn = QPushButton("◀◀")
        self.step_back_btn.setToolTip("Frame Anterior (←)")
        self.step_back_btn.setFixedSize(32, 28)
        self.step_back_btn.setCursor(Qt.PointingHandCursor)
        self.step_back_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.step_back_btn.clicked.connect(self._step_backward)
        toolbar.addWidget(self.step_back_btn)
        
        # Reproduzir/Parar
        self.play_btn = QPushButton("▶")
        self.play_btn.setToolTip("Reproduzir/Parar (Espaço)")
        self.play_btn.setFixedSize(36, 28)
        self.play_btn.setCursor(Qt.PointingHandCursor)
        self.play_btn.setStyleSheet(PLAY_BUTTON_STYLE)
        self.play_btn.clicked.connect(self._toggle_play)
        toolbar.addWidget(self.play_btn)
        
        # Avançar frame
        self.step_fwd_btn = QPushButton("▶▶")
        self.step_fwd_btn.setToolTip("Próximo Frame (→)")
        self.step_fwd_btn.setFixedSize(32, 28)
        self.step_fwd_btn.setCursor(Qt.PointingHandCursor)
        self.step_fwd_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.step_fwd_btn.clicked.connect(self._step_forward)
        toolbar.addWidget(self.step_fwd_btn)
        
        toolbar.addSeparator()
        
        # Marcadores
        in_action = QAction("[", self)
        in_action.setToolTip("Definir Marcador de Entrada ( [ )")
        in_action.triggered.connect(self._set_marker_in)
        in_btn = QPushButton("[")
        in_btn.setFixedSize(28, 28)
        in_btn.setCursor(Qt.PointingHandCursor)
        in_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        in_btn.clicked.connect(self._set_marker_in)
        toolbar.addWidget(in_btn)
        
        out_action = QAction("]", self)
        out_action.setToolTip("Definir Marcador de Saída ( ] )")
        out_action.triggered.connect(self._set_marker_out)
        out_btn = QPushButton("]")
        out_btn.setFixedSize(28, 28)
        out_btn.setCursor(Qt.PointingHandCursor)
        out_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        out_btn.clicked.connect(self._set_marker_out)
        toolbar.addWidget(out_btn)
        
        toolbar.addSeparator()
        
        # Retroceder rápido (J)
        self.rewind_btn = QPushButton("J")
        self.rewind_btn.setToolTip("Retroceder (J) - Pressione várias vezes para acelerar")
        self.rewind_btn.setFixedSize(28, 28)
        self.rewind_btn.setCursor(Qt.PointingHandCursor)
        self.rewind_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.rewind_btn.clicked.connect(self._speed_rewind)
        toolbar.addWidget(self.rewind_btn)
        
        # Pausar (K)
        self.pause_btn = QPushButton("K")
        self.pause_btn.setToolTip("Pausar (K)")
        self.pause_btn.setFixedSize(28, 28)
        self.pause_btn.setCursor(Qt.PointingHandCursor)
        self.pause_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.pause_btn.clicked.connect(self._speed_pause)
        toolbar.addWidget(self.pause_btn)
        
        # Avançar rápido (L)
        self.fastfwd_btn = QPushButton("L")
        self.fastfwd_btn.setToolTip("Avançar (L) - Pressione várias vezes para acelerar")
        self.fastfwd_btn.setFixedSize(28, 28)
        self.fastfwd_btn.setCursor(Qt.PointingHandCursor)
        self.fastfwd_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.fastfwd_btn.clicked.connect(self._speed_forward)
        toolbar.addWidget(self.fastfwd_btn)
        
        # Indicador de velocidade
        self.speed_label = QLabel("1x")
        self.speed_label.setFixedWidth(35)
        self.speed_label.setAlignment(Qt.AlignCenter)
        self.speed_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        toolbar.addWidget(self.speed_label)
        
        toolbar.addSeparator()
        
        # Capturar Frame
        self.capture_btn = QPushButton("⬇")
        self.capture_btn.setToolTip("Capturar Frame (Ctrl+Enter)")
        self.capture_btn.setFixedSize(32, 28)
        self.capture_btn.setCursor(Qt.PointingHandCursor)
        self.capture_btn.setStyleSheet(CAPTURE_BUTTON_STYLE)
        self.capture_btn.clicked.connect(self._capture_frame)
        toolbar.addWidget(self.capture_btn)
        
        toolbar.addSeparator()
        
        # Loop (R)
        self.loop_btn = QPushButton("R")
        self.loop_btn.setToolTip("Repetir Segmento (R)")
        self.loop_btn.setFixedSize(28, 28)
        self.loop_btn.setCheckable(True)
        self.loop_btn.setCursor(Qt.PointingHandCursor)
        self.loop_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.loop_btn.clicked.connect(self._toggle_loop)
        toolbar.addWidget(self.loop_btn)
        
        toolbar.addSeparator()
        
        # Botão de Anotação
        self.annotation_btn = QPushButton("📝")
        self.annotation_btn.setToolTip("Modo Anotação - Desenhar retângulos (A)")
        self.annotation_btn.setFixedSize(32, 28)
        self.annotation_btn.setCheckable(True)
        self.annotation_btn.setCursor(Qt.PointingHandCursor)
        self.annotation_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self.annotation_btn.clicked.connect(self._toggle_annotation_mode)
        toolbar.addWidget(self.annotation_btn)
    
    def _add_action(self, name, shortcut, slot):
        """Método auxiliar para adicionar ações com atalhos."""
        action = QAction(name, self)
        action.setShortcut(shortcut)
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _setup_shortcuts(self):
        """Configura atalhos de teclado."""
        # Espaço para reproduzir/parar
        self._add_action("Play/Pause", Qt.Key_Space, self._toggle_play)
        
        # Setas para navegação frame a frame
        self._add_action("Anterior", Qt.Key_Left, self._step_backward)
        self._add_action("Próximo", Qt.Key_Right, self._step_forward)
        
        # Atalhos de Marcadores ([ e ])
        self._add_action("Set In [", QKeySequence("["), self._set_marker_in)
        self._add_action("Set Out ]", QKeySequence("]"), self._set_marker_out)
        
        # Mantém I e O como alternativos
        self._add_action("Set In (I)", QKeySequence("I"), self._set_marker_in)
        self._add_action("Set Out (O)", QKeySequence("O"), self._set_marker_out)
        
        self._add_action("Toggle Loop", QKeySequence("R"), self._toggle_loop)
        
        self._add_action("Clear Markers", QKeySequence("Ctrl+Shift+X"), self._clear_markers)
        
        # Ctrl+Enter para capturar
        capture_action = QAction(self)
        capture_action.setShortcut(QKeySequence("Ctrl+Return"))
        capture_action.triggered.connect(self._capture_frame)
        self.addAction(capture_action)
        
        # J - Retroceder/acelerar retrocesso
        j_action = QAction(self)
        j_action.setShortcut(Qt.Key_J)
        j_action.triggered.connect(self._speed_rewind)
        self.addAction(j_action)
        
        # K - Pausar
        k_action = QAction(self)
        k_action.setShortcut(Qt.Key_K)
        k_action.triggered.connect(self._speed_pause)
        self.addAction(k_action)
        
        # L - Avançar/acelerar avanço
        l_action = QAction(self)
        l_action.setShortcut(Qt.Key_L)
        l_action.triggered.connect(self._speed_forward)
        self.addAction(l_action)
        
        # A - Toggle modo anotação
        a_action = QAction(self)
        a_action.setShortcut(Qt.Key_A)
        a_action.triggered.connect(self._toggle_annotation_mode)
        self.addAction(a_action)
    
    def _connect_signals(self):
        """Conecta sinais do motor de vídeo e viewport."""
        self.video_engine.frame_ready.connect(self._on_frame_ready)
        self.video_engine.playback_finished.connect(self._on_playback_finished)
        self.video_engine.error_occurred.connect(self._on_error)
        self.video_engine.speed_changed.connect(self._on_speed_changed)
        
        # Sinais de anotação do viewport
        self.viewport.annotation_finished.connect(self._on_annotation_finished)
        self.viewport.annotation_double_clicked.connect(self._on_annotation_double_clicked)
        self.viewport.mouse_moved.connect(self._on_mouse_moved)
    
    def _check_ffmpeg(self):
        """Verifica se o FFmpeg está disponível e mostra aviso se não estiver."""
        ffmpeg_ok, ffprobe_ok = check_ffmpeg_available()
        if not ffmpeg_ok or not ffprobe_ok:
            missing = []
            if not ffmpeg_ok:
                missing.append("ffmpeg.exe")
            if not ffprobe_ok:
                missing.append("ffprobe.exe")
            
            self.status_bar.showMessage(
                f"⚠️ Ausente: {', '.join(missing)} - Exportação desabilitada",
                10000
            )
    
    # ========================================================================
    # Operações de Vídeo
    # ========================================================================
    
    def _open_video(self):
        """Abre um arquivo de vídeo."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir Vídeo",
            "",
            "Arquivos de Vídeo (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm);;Todos os Arquivos (*)"
        )
        
        if not path:
            return
        
        if self.video_engine.open(path):
            self.state.current_video_path = path
            self.frame_buffer.clear() # Limpa buffer ao abrir novo vídeo
            self.marker_in = None # Reseta marcadores
            self.marker_out = None
            self._update_markers_ui()
            self.status_bar.showMessage(f"Vídeo carregado: {Path(path).name}")
            self.state.fps = self.video_engine.fps
            self.state.total_frames = self.video_engine.total_frames
            self.state.duration = self.video_engine.duration
            self.state.width = self.video_engine.width
            self.state.height = self.video_engine.height
            
            # Configura timeline
            self.timeline_slider.setValue(0)
            self.time_current_label.setText("00:00:00")
            self.time_total_label.setText(format_timestamp(self.state.duration).split('.')[0])
            
            # Exibe o primeiro frame
            frame = self.video_engine.get_current_frame()
            if frame:
                self._on_frame_ready(frame)
            
            self.setWindowTitle(f"Visualizador Forense de Vídeo - {Path(path).name}")
        else:
            QMessageBox.critical(
                self, "Erro",
                f"Falha ao abrir o vídeo:\n{path}"
            )
    
    def _toggle_play(self):
        """Alterna reproduzir/parar."""
        if not self.video_engine.is_open():
            return
        
        self.video_engine.toggle_play()
        self.state.playing = self.video_engine.playing
        self.play_btn.setText("⏹" if self.state.playing else "▶")
    
    def _step_forward(self):
        """Avança um frame."""
        if not self.video_engine.is_open():
            return
        
        if self.state.playing:
            self.video_engine.stop()
            self.state.playing = False
            self.play_btn.setText("▶")
        
        self.video_engine.step_forward()
    
    def _step_backward(self):
        """Retrocede um frame."""
        if not self.video_engine.is_open():
            return
        
        if self.state.playing:
            self.video_engine.stop()
            self.state.playing = False
            self.play_btn.setText("▶")
        
        self.video_engine.step_backward()
    
    def _speed_rewind(self):
        """Retrocede ou aumenta velocidade de retrocesso (J)."""
        if not self.video_engine.is_open():
            return
        self.video_engine.increase_reverse_speed()
        self.state.playing = self.video_engine.playing
        self.play_btn.setText("⏹" if self.state.playing else "▶")
    
    def _speed_pause(self):
        """Pausa a reprodução (K)."""
        if not self.video_engine.is_open():
            return
        self.video_engine.pause()
        self.state.playing = False
        self.play_btn.setText("▶")
    
    def _speed_forward(self):
        """Avança ou aumenta velocidade de avanço (L)."""
        if not self.video_engine.is_open():
            return
        self.video_engine.increase_forward_speed()
        self.state.playing = self.video_engine.playing
        self.play_btn.setText("⏹" if self.state.playing else "▶")
    
    def _on_speed_changed(self, speed: float):
        """Atualiza indicador de velocidade."""
        if speed >= 0:
            self.speed_label.setText(f"{abs(speed):.0f}x")
        else:
            self.speed_label.setText(f"{abs(speed):.0f}x◀")
    
    def _on_timeline_pressed(self):
        """Chamado quando o slider de timeline é clicado."""
        self._timeline_dragging = True
        # Pausa durante o arrasto
        if self.video_engine.playing:
            self.video_engine.pause()
            self.state.playing = False
            self.play_btn.setText("▶")
    
    def _on_timeline_released(self):
        """Chamado quando o slider de timeline é solto."""
        self._timeline_dragging = False
        self._seek_to_slider_position()
    
    def _on_timeline_moved(self, value: int):
        """Chamado enquanto o slider de timeline é arrastado."""
        if self._timeline_dragging and self.state.total_frames > 0:
            # Mostra preview do tempo enquanto arrasta
            frame_index = int((value / 1000) * (self.state.total_frames - 1))
            time_seconds = frame_index / self.state.fps if self.state.fps > 0 else 0
            self.time_current_label.setText(format_timestamp(time_seconds).split('.')[0])
    
    def _seek_to_slider_position(self):
        """Navega para a posição indicada pelo slider."""
        if not self.video_engine.is_open() or self.state.total_frames <= 0:
            return
        
        value = self.timeline_slider.value()
        frame_index = int((value / 1000) * (self.state.total_frames - 1))
        frame_index = max(0, min(frame_index, self.state.total_frames - 1))
        self.video_engine.seek_to_frame(frame_index)
    
    def _on_frame_ready(self, decoded_frame: DecodedFrame):
        """Processa novo frame do motor de vídeo."""
        # Salva referência do frame atual como frame anterior
        self.prev_raw_frame = self.current_raw_frame
        
        self.state.current_frame_index = decoded_frame.index
        self.current_raw_frame = decoded_frame.frame.copy()
        self.current_timestamp = decoded_frame.timestamp_seconds
        self.current_pict_type = decoded_frame.pict_type
        
        # Gerencia buffer para Diferença Temporal
        self.frame_buffer.append(self.current_raw_frame.copy())
        
        self._update_display()
    
    def _toggle_macroblock_filter(self, checked: bool):
        """Ativa/desativa visualização de macroblocos."""
        self.state.pipeline.macroblock.enabled = checked
        
        if checked:
            if not hasattr(self, 'mb_legend_dialog'):
                logger.info("Criando janela de legenda de macroblocos...")
                try:
                    # Passa None como parent para garantir janela independente (top-level)
                    # evitando problemas de z-order ou visibilidade com a janela principal
                    self.mb_legend_dialog = MacroblockLegendDialog(None)
                except Exception as e:
                    logger.error(f"Erro ao criar legenda: {e}")
                    QMessageBox.warning(self, "Erro", f"Falha ao criar janela de legenda:\n{str(e)}")
                    return

            self.mb_legend_dialog.show()
            self.mb_legend_dialog.raise_()
            self.mb_legend_dialog.activateWindow()
            
            # Reposiciona ao lado da janela principal e garante tamanho
            geo = self.geometry()
            self.mb_legend_dialog.move(geo.x() + 50, geo.y() + 100)
            self.mb_legend_dialog.resize(300, 400)
            logger.info("Janela de legenda exibida.")
        else:
            if hasattr(self, 'mb_legend_dialog'):
                self.mb_legend_dialog.hide()
        
        self._update_display()


    
    def _on_playback_finished(self):
        """Processa fim do vídeo."""
        self.state.playing = False
        self.play_btn.setText("▶")
        
        # Atualiza estado para refletir última posição real
        if self.video_engine.playback_speed >= 0:
            # Reprodução para frente - estamos no fim
            self.state.current_frame_index = self.state.total_frames - 1
            self.timeline_slider.setValue(1000)
            if self.state.duration > 0:
                self.time_current_label.setText(format_timestamp(self.state.duration).split('.')[0])
        else:
            # Reprodução para trás - estamos no início
            self.state.current_frame_index = 0
            self.timeline_slider.setValue(0)
            self.time_current_label.setText("00:00:00")
    
    def _on_error(self, message: str):
        """Processa erro do motor de vídeo."""
        logger.error(message)
        self.status_bar.showMessage(f"Erro: {message}", 5000)
    
    def _update_display(self):
        """Atualiza o viewport com o frame processado."""
        if self.current_raw_frame is None:
            return
        
        # Seleciona o frame de referência para Diferença Temporal
        ref_frame = self.prev_raw_frame
        filter_cfg = self.state.pipeline.filters
        if filter_cfg.temp_diff_enabled and filter_cfg.temp_diff_step > 1:
            step = filter_cfg.temp_diff_step
            if len(self.frame_buffer) > step:
                # O frame atual é o último (índice -1)
                # O frame step atrás é o de índice -(step + 1)
                ref_frame = self.frame_buffer[-(step + 1)]
            else:
                # Se não tem frames suficientes no buffer, usa o mais antigo disponível
                ref_frame = self.frame_buffer[0]
        
        # Aplica pipeline de processamento
        processed = process_frame(
            self.current_raw_frame,
            self.current_timestamp,
            self.state.pipeline,
            ref_frame,
            annotation_manager=self.annotation_manager,
            frame_index=self.state.current_frame_index
        )
        
        # Converte para QImage
        h, w, c = processed.shape
        bytes_per_line = c * w
        
        # BGR para RGB
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        
        qimg = QImage(
            rgb.data,
            w, h,
            bytes_per_line,
            QImage.Format_RGB888
        ).copy()  # Copia para possuir os dados
        
        # Escala para caber no viewport mantendo proporção
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self.viewport.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.viewport.setPixmap(scaled)
        
        # Calcula offset de centralização (o pixmap é centralizado no label)
        label_w = self.viewport.width()
        label_h = self.viewport.height()
        offset_x = (label_w - scaled.width()) // 2
        offset_y = (label_h - scaled.height()) // 2
        
        # Calcula fator de escala
        scale = scaled.width() / w if w > 0 else 1.0
        
        # Atualiza viewport com informações de escala e offset para anotações
        self.viewport.set_frame_offset(QPoint(offset_x, offset_y))
        self.viewport._scale_factor = scale
        
        # Atualiza informações de sobreposição para arrasto
        if self.state.pipeline.overlay.enabled:
            from overlay import get_timestamp_bounds
            tw, th = get_timestamp_bounds(self.state.pipeline.overlay)
            ox, oy = self.state.pipeline.overlay.position
            self.viewport.set_overlay_info(True, (ox, oy, tw + 10, th + 10), scale)
        else:
            self.viewport.set_overlay_info(False, (0, 0, 0, 0), scale)
        
        # Atualiza barra de status
        
        # Atualiza tipo de frame
        if hasattr(self, 'current_pict_type'):
            pt = self.current_pict_type or "?"
            
            # Cores para cada tipo
            color = "#AAAAAA"
            if pt == 'I': color = "#00BCD4"      # Cyan (I-Frame)
            elif pt == 'P': color = "#8BC34A"    # Verde (P-Frame)
            elif pt == 'B': color = "#FF9800"    # Laranja (B-Frame)
            
            self.pict_type_label.setStyleSheet(f"color: {color}; font-weight: bold; margin-right: 15px;")
            self.pict_type_label.setText(f"[{pt}]")
        else:
             self.pict_type_label.setText("")

        ts = format_timestamp(self.current_timestamp)
        total = self.state.total_frames
        idx = self.state.current_frame_index
        fps = self.state.fps
        
        self.frame_label.setText(
            f"Frame {idx + 1} / {total}  |  {ts}  |  {fps:.2f} FPS  |  {self.state.width}x{self.state.height} px"
        )
        
        # Atualiza timeline (se não estiver sendo arrastada)
        if not self._timeline_dragging and total > 0:
            # Garante que no último frame o slider vai para o final
            if idx >= total - 1:
                slider_pos = 1000
            else:
                slider_pos = int((idx / max(1, total - 1)) * 1000)
            self.timeline_slider.setValue(min(1000, slider_pos))
            self.time_current_label.setText(ts.split('.')[0])  # HH:MM:SS
    
    def _on_overlay_dragged(self, x: int, y: int):
        """Processa arrasto da sobreposição."""
        self.state.pipeline.overlay.position = (
            max(0, x),
            max(0, y)
        )
        self._update_display()
    
    # ========================================================================
    # Captura
    # ========================================================================
    
    def _capture_frame(self):
        """Captura o frame atual em PNG."""
        if self.current_raw_frame is None:
            return
            
        # Aplica processamento (inclui filtros, ferramentas e anotações)
        processed = process_frame(
            self.current_raw_frame,
            self.current_timestamp,
            self.state.pipeline,
            annotation_manager=self.annotation_manager,
            frame_index=self.state.current_frame_index
        )
        
        # Determina nomes e caminhos
        if self.state.current_video_path:
            video_path = Path(self.state.current_video_path)
            video_dir = video_path.parent
            video_name = video_path.stem
        else:
            # Fallback se não houver vídeo carregado (improvável, mas seguro)
            video_dir = Path.cwd()
            video_name = "video_desconhecido"
            
        # Cria subdiretório com mesmo nome do vídeo
        target_dir = video_dir / video_name
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(f"Erro ao criar diretório {target_dir}: {e}")
            self.status_bar.showMessage(f"Erro ao criar diretório de captura: {e}", 5000)
            return

        # Formata nome do arquivo: NomeVideo_Frame_Timestamp
        idx = self.state.current_frame_index
        # format_timestamp retorna HH:MM:SS.SSS, substituímos : por - para ser válido no Windows
        ts = format_timestamp(self.current_timestamp).replace(":", "-")
        
        filename = f"{video_name}_{idx}_{ts}.png"
        final_path = target_dir / filename
        
        try:
            # Salva como RGB (não BGR) e usa Pillow para salvar
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            from PIL import Image
            img = Image.fromarray(rgb)
            img.save(str(final_path))
            
            self.status_bar.showMessage(f"Frame capturado: {filename}", 3000)
            logger.info(f"Frame salvo em: {final_path}")
        except Exception as e:
            logger.error(f"Erro ao salvar frame em {final_path}: {e}")
            self.status_bar.showMessage(f"Erro ao salvar frame: {e}", 5000)
        
    # ========================================================================
    # Diálogos
    # ========================================================================
    
    def _show_overlay_dialog(self):
        """Exibe diálogo de configuração de sobreposição."""
        try:
            logger.info("Abrindo diálogo de sobreposição...")
            height = self.state.height if self.state.height else 0
            dialog = OverlayDialog(self.state.pipeline.overlay, self, height)
            result = dialog.exec()
            logger.info(f"Resultado do diálogo: {result}")
            
            if result == QDialog.Accepted:
                self.state.pipeline.overlay = dialog.get_config()
                logger.info(f"Configuração de sobreposição: habilitado={self.state.pipeline.overlay.enabled}")
                self._update_display()
                
                # Mostra confirmação na barra de status
                if self.state.pipeline.overlay.enabled:
                    self.status_bar.showMessage("✓ Sobreposição de timestamp habilitada", 3000)
                else:
                    self.status_bar.showMessage("Sobreposição de timestamp desabilitada", 3000)
            else:
                self.status_bar.showMessage("Diálogo de sobreposição cancelado", 2000)
        except Exception as e:
            logger.error(f"Erro no diálogo de sobreposição: {e}", exc_info=True)
            self.status_bar.showMessage(f"Erro: {e}", 5000)
    
    def _show_resize_dialog(self):
        """Exibe diálogo de configuração de redimensionamento."""
        original = (self.state.width or 1920, self.state.height or 1080)
        dialog = ResizeDialog(self.state.pipeline.resize, original, self)
        if dialog.exec() == QDialog.Accepted:
            self.state.pipeline.resize = dialog.get_config()
            self._update_display()
    
    def _show_histogram_dialog(self):
        """Exibe diálogo do filtro de histograma."""
        dialog = HistogramDialog(self.state.pipeline.filters, self)
        if dialog.exec() == QDialog.Accepted:
            enabled, percentile = dialog.get_values()
            self.state.pipeline.filters.histogram_enabled = enabled
            self.state.pipeline.filters.histogram_percentile = percentile
            self._update_display()
    
    def _show_clahe_dialog(self):
        """Exibe diálogo do filtro CLAHE."""
        dialog = CLAHEDialog(self.state.pipeline.filters, self)
        if dialog.exec() == QDialog.Accepted:
            enabled, clip, tile = dialog.get_values()
            self.state.pipeline.filters.clahe_enabled = enabled
            self.state.pipeline.filters.clahe_clip_limit = clip
            self.state.pipeline.filters.clahe_tile_grid = tile
            self._update_display()
    
    def _show_retinex_dialog(self):
        """Exibe diálogo do filtro Retinex."""
        dialog = RetinexDialog(self.state.pipeline.filters, self)
        if dialog.exec() == QDialog.Accepted:
            enabled, sigmas = dialog.get_values()
            self.state.pipeline.filters.retinex_enabled = enabled
            self.state.pipeline.filters.retinex_sigmas = sigmas
            self._update_display()
    
    def _show_wb_dialog(self):
        """Exibe diálogo de balanço de branco."""
        dialog = WhiteBalanceDialog(self.state.pipeline.filters, self)
        if dialog.exec() == QDialog.Accepted:
            enabled, intensity = dialog.get_values()
            self.state.pipeline.filters.wb_enabled = enabled
            self.state.pipeline.filters.wb_intensity = intensity
            self._update_display()

    def _show_temp_diff_dialog(self):
        """Exibe diálogo do filtro de diferença temporal."""
        dialog = TemporalDiffDialog(self.state.pipeline.filters, self)
        if dialog.exec() == QDialog.Accepted:
            enabled, gain, step = dialog.get_values()
            self.state.pipeline.filters.temp_diff_enabled = enabled
            self.state.pipeline.filters.temp_diff_gain = gain
            self.state.pipeline.filters.temp_diff_step = step
            self._update_display()

    # ========================================================================
    # Marcadores
    # ========================================================================

    def _set_marker_in(self):
        """Define o frame atual como ponto de início."""
        if not self.video_engine.is_open():
            return
        self.marker_in = self.state.current_frame_index
        self.video_engine.marker_in = self.marker_in
        if self.marker_out is not None and self.marker_out < self.marker_in:
            self.marker_out = None
        self._update_markers_ui()
        self.status_bar.showMessage(f"Início definido: {self.marker_in}", 2000)

    def _set_marker_out(self):
        """Define o frame atual como ponto de fim."""
        if not self.video_engine.is_open():
            return
        self.marker_out = self.state.current_frame_index
        self.video_engine.marker_out = self.marker_out
        if self.marker_in is not None and self.marker_in > self.marker_out:
            self.marker_in = None
        self._update_markers_ui()
        self.status_bar.showMessage(f"Fim definido: {self.marker_out}", 2000)

    def _clear_markers(self):
        """Limpa os marcadores."""
        self.marker_in = None
        self.marker_out = None
        self.video_engine.marker_in = None
        self.video_engine.marker_out = None
        self._update_markers_ui()
        self.status_bar.showMessage("Marcadores limpos", 2000)

    def _update_markers_ui(self):
        """Atualiza a exibição de marcadores."""
        if self.marker_in is None and self.marker_out is None:
            self.markers_label.setText("")
            return
            
        in_str = str(self.marker_in) if self.marker_in is not None else "?"
        out_str = str(self.marker_out) if self.marker_out is not None else "?"
        loop_str = " [LOOP]" if self.loop_enabled else ""
        self.markers_label.setText(f"[ {in_str} ... {out_str} ]{loop_str}")

    def _toggle_loop(self):
        """Alterna o estado de repetição (loop)."""
        self.loop_enabled = not self.loop_enabled
        self.video_engine.loop_enabled = self.loop_enabled
        self.loop_btn.setChecked(self.loop_enabled)
        # Atualiza estilo do botão para destacar quando ativo
        if self.loop_enabled:
            self.loop_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE + "border: 2px solid " + COLORS['accent'] + ";")
        else:
            self.loop_btn.setStyleSheet(PLAYBACK_BUTTON_STYLE)
        self._update_markers_ui()
        self.status_bar.showMessage(f"Loop {'ativado' if self.loop_enabled else 'desativado'}", 2000)
    
    # ========================================================================
    # Exportação
    # ========================================================================
    
    def _export_video(self):
        """Exporta o vídeo processado."""
        if not self.video_engine.is_open():
            QMessageBox.warning(self, "Exportar", "Nenhum vídeo carregado.")
            return
        
        ffmpeg_ok, _ = check_ffmpeg_available()
        if not ffmpeg_ok:
            QMessageBox.critical(
                self, "Erro de Exportação",
                "FFmpeg não encontrado.\n\n"
                "Por favor, coloque ffmpeg.exe em:\n"
                "app/resources/bin/ffmpeg.exe\n\n"
                "Baixe em: https://ffmpeg.org/download.html"
            )
            return
        
        # Exibe diálogo de exportação
        has_selection = (self.marker_in is not None or self.marker_out is not None)
        export_dialog = ExportDialog(self, has_selection)
        if export_dialog.exec() != QDialog.Accepted:
            return
            
        export_config, only_selection = export_dialog.get_config()
        
        # Se for apenas seleção, aplica os marcadores
        if only_selection:
            export_config.start_frame = self.marker_in if self.marker_in is not None else 0
            export_config.end_frame = self.marker_out if self.marker_out is not None else (self.state.total_frames - 1)
        
        # Pede caminho de saída
        ext = get_export_extension(export_config.preset)
        default_name = ""
        if self.state.current_video_path:
            default_name = Path(self.state.current_video_path).stem + "_processado" + ext

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Vídeo", default_name, f"Vídeo (*{ext})"
        )
        
        if not out_path:
            return
        
        # Diálogo de progresso
        progress = QProgressDialog("Exportando vídeo...", "Cancelar", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        
        def progress_callback(current, total):
            if progress.wasCanceled():
                return False
            progress.setValue(int(current / total * 100))
            QApplication.processEvents()
            return True
        
        # Executa exportação
        ok = export_video(
            self.video_engine,
            out_path,
            self.state.pipeline,
            export_config,
            progress_callback,
            annotation_manager=self.annotation_manager
        )
        
        progress.close()
        
        if ok:
            QMessageBox.information(self, "Exportar", f"Vídeo exportado com sucesso para:\n{out_path}")
        else:
            QMessageBox.critical(self, "Exportar", "Ocorreu um erro durante a exportação. Verifique os logs.")
    
    # ========================================================================
    # Anotações
    # ========================================================================
    
    def _toggle_annotation_mode(self):
        """Abre/fecha janela de gerenciamento de anotações."""
        if not self.video_engine.is_open():
            self.status_bar.showMessage("Abra um vídeo primeiro", 3000)
            return
        
        # Cria a janela se não existir
        if not hasattr(self, 'annotation_manager_dialog'):
            self.annotation_manager_dialog = AnnotationManagerDialog(None)  # None para janela independente
            
            # Conecta sinais
            self.annotation_manager_dialog.request_new_annotation.connect(self._on_request_new_annotation)
            self.annotation_manager_dialog.request_edit_annotation.connect(self._on_request_edit_annotation)
            self.annotation_manager_dialog.request_delete_annotation.connect(self._on_request_delete_annotation)
            self.annotation_manager_dialog.request_clear_all.connect(self._on_request_clear_annotations)
            self.annotation_manager_dialog.annotation_selected.connect(self._on_annotation_goto_frame)
            
            # Conecta sinais JSON
            self.annotation_manager_dialog.request_export_json.connect(self._on_request_export_json)
            self.annotation_manager_dialog.request_import_json.connect(self._on_request_import_json)
        
        # Toggle visibilidade
        if self.annotation_manager_dialog.isVisible():
            self.annotation_manager_dialog.hide()
            self.annotation_btn.setChecked(False)
        else:
            self._refresh_annotation_list()
            self.annotation_manager_dialog.show()
            self.annotation_manager_dialog.raise_()
            self.annotation_manager_dialog.activateWindow()
            self.annotation_btn.setChecked(True)
            
            # Posiciona ao lado da janela principal
            geo = self.geometry()
            self.annotation_manager_dialog.move(geo.x() + geo.width() + 10, geo.y())
    
    def _refresh_annotation_list(self):
        """Atualiza a lista de anotações na janela de gerenciamento."""
        if hasattr(self, 'annotation_manager_dialog'):
            self.annotation_manager_dialog.update_list(self.annotation_manager.get_all())
    
    def _on_request_new_annotation(self):
        """Abre diálogo para criar nova anotação no frame atual."""
        if not self.video_engine.is_open():
            return
        
        # Cria retângulo padrão no centro do frame
        default_w = max(100, self.state.width // 4)
        default_h = max(100, self.state.height // 4)
        default_x = (self.state.width - default_w) // 2
        default_y = (self.state.height - default_h) // 2
        
        # Estado para preservar entre iterações
        preserved_state = None
        current_rect = (default_x, default_y, default_w, default_h)
        
        while True:
            dialog = AnnotationDialog(
                parent=self,
                annotation=None,
                current_frame=self.state.current_frame_index,
                total_frames=self.state.total_frames,
                video_height=self.state.height,
                video_width=self.state.width,
                rect=current_rect
            )
            
            # Restaura estado anterior se houver
            if preserved_state:
                dialog.restore_state(preserved_state)
            
            self._active_annotation_dialog = dialog
            result = dialog.exec()
            
            # Verifica se quer redesenhar
            if dialog.wants_redraw():
                # Salva estado atual
                preserved_state = dialog.get_current_state()
                self._active_annotation_dialog = None
                
                # Entra em modo de desenho e aguarda
                self._pending_redraw_state = preserved_state
                self._pending_redraw_is_edit = False
                
                # Determina tipo
                annot_type = preserved_state.get('type', 'rect')
                self.viewport.set_annotation_mode(True, annot_type)
                
                msg = "🎯 Clique e arraste para definir o retângulo"
                if annot_type == 'line':
                    msg = "🎯 Clique e arraste para definir a linha"
                elif annot_type == 'text':
                    msg = "🎯 Clique para definir a posição do texto"
                self.status_bar.showMessage(msg, 0)
                return  # Sai - o fluxo continua em _on_annotation_finished
            
            # Resultado normal
            if result == QDialog.Accepted:
                annotation = dialog.get_annotation()
                self.annotation_manager.add(annotation)
                self._update_display()
                self._refresh_annotation_list()
                self.status_bar.showMessage(
                    f"Anotação criada: '{annotation.label}' [frames {annotation.frame_start}-{annotation.frame_end}]",
                    3000
                )
            
            self._active_annotation_dialog = None
            break  # Sai do loop
    
    def _on_request_edit_annotation(self, ann_id: str):
        """Edita a anotação com o ID especificado."""
        annotation = self.annotation_manager.get_by_id(ann_id)
        if annotation is None:
            return
        
        # Estado para preservar entre iterações
        preserved_state = None
        
        while True:
            dialog = AnnotationDialog(
                parent=self,
                annotation=annotation,
                current_frame=self.state.current_frame_index,
                total_frames=self.state.total_frames,
                video_height=self.state.height,
                video_width=self.state.width
            )
            
            # Restaura estado anterior se houver (inclui novas coordenadas)
            if preserved_state:
                dialog.restore_state(preserved_state)
            
            self._active_annotation_dialog = dialog
            result = dialog.exec()
            
            # Verifica se quer redesenhar
            if dialog.wants_redraw():
                # Salva estado atual
                preserved_state = dialog.get_current_state()
                self._active_annotation_dialog = None
                
                # Entra em modo de desenho e aguarda
                self._pending_redraw_state = preserved_state
                self._pending_redraw_is_edit = True
                
                # Determina tipo
                annot_type = preserved_state.get('type', 'rect')
                self.viewport.set_annotation_mode(True, annot_type)
                
                msg = "🎯 Clique e arraste para definir o retângulo" if annot_type == 'rect' else "🎯 Clique e arraste para definir a linha"
                self.status_bar.showMessage(msg, 0)
                return
            
            # Resultado normal
            if result == QDialog.Accepted:
                updated = dialog.get_annotation()
                self.annotation_manager.update(updated)
                self._update_display()
                self._refresh_annotation_list()
                self.status_bar.showMessage("Anotação atualizada", 2000)
            
            self._active_annotation_dialog = None
            break  # Sai do loop
    
    def _on_request_delete_annotation(self, ann_id: str):
        """Exclui a anotação com o ID especificado."""
        self.annotation_manager.remove(ann_id)
        self._update_display()
        self._refresh_annotation_list()
        self.status_bar.showMessage("Anotação excluída", 2000)
    
    def _on_request_clear_annotations(self):
        """Limpa todas as anotações."""
        self.annotation_manager.clear()
        self._update_display()
        self._refresh_annotation_list()
        self.status_bar.showMessage("Todas as anotações foram removidas", 3000)

    def _on_request_export_json(self):
        """Exporta anotações para JSON."""
        if len(self.annotation_manager.get_all()) == 0:
            QMessageBox.information(self, "Exportar", "Não há anotações para exportar.")
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Anotações", "", "Arquivos JSON (*.json)"
        )
        if not out_path:
            return
            
        if self.annotation_manager.save_to_file(Path(out_path)):
            QMessageBox.information(self, "Sucesso", f"Anotações salvas em:\n{out_path}")
        else:
            QMessageBox.critical(self, "Erro", "Falha ao salvar anotações.")

    def _on_request_import_json(self):
        """Importa anotações de JSON."""
        in_path, _ = QFileDialog.getOpenFileName(
            self, "Importar Anotações", "", "Arquivos JSON (*.json)"
        )
        if not in_path:
            return
            
        if self.annotation_manager.load_from_file(Path(in_path)):
            self._update_display()
            self._refresh_annotation_list()
            QMessageBox.information(self, "Sucesso", "Anotações importadas com sucesso.")
        else:
            QMessageBox.critical(self, "Erro", "Falha ao importar anotações. Verifique o formato do arquivo.")
    
    def _on_annotation_goto_frame(self, row: int):
        """Navega para o frame inicial da anotação selecionada."""
        annotations = self.annotation_manager.get_all()
        if 0 <= row < len(annotations):
            frame = annotations[row].frame_start
            self.video_engine.seek_to_frame(frame)
    
    def _on_annotation_finished(self, x: int, y: int, w: int, h: int):
        """Chamado quando o usuário termina de desenhar (Rect: x,y,w,h | Line: x1,y1,x2,y2)."""
        if not self.video_engine.is_open():
            return
        
        # Desativa modo de desenho
        self.viewport.set_annotation_mode(False)
        
        # Verifica se há um estado pendente de redesenho
        if hasattr(self, '_pending_redraw_state') and self._pending_redraw_state is not None:
            state = self._pending_redraw_state
            is_edit = getattr(self, '_pending_redraw_is_edit', False)
            annotation_id = state.get('annotation_id')
            
            # Limpa flags
            self._pending_redraw_state = None
            self._pending_redraw_is_edit = False
            
            # Atualiza geometria no estado (mapeia args para v1..v4)
            # Para AnnotationDialog: v1,v2,v3,v4 são genéricos
            state['v1'] = x
            state['v2'] = y
            state['v3'] = w
            state['v4'] = h
            
            if is_edit and annotation_id:
                # Reabre diálogo de edição
                annotation = self.annotation_manager.get_by_id(annotation_id)
                if annotation:
                    dialog = AnnotationDialog(
                        parent=self,
                        annotation=annotation,
                        current_frame=self.state.current_frame_index,
                        total_frames=self.state.total_frames,
                        video_height=self.state.height,
                        video_width=self.state.width
                    )
                    dialog.restore_state(state)
                    
                    if dialog.exec() == QDialog.Accepted:
                        updated = dialog.get_annotation()
                        self.annotation_manager.update(updated)
                        self._update_display()
                        self._refresh_annotation_list()
                        self.status_bar.showMessage("Anotação atualizada", 2000)
                    elif dialog.wants_redraw():
                        # Quer redesenhar novamente (recursivo)
                        self._pending_redraw_state = dialog.get_current_state()
                        self._pending_redraw_is_edit = True
                        annot_type = self._pending_redraw_state.get('type', 'rect')
                        self.viewport.set_annotation_mode(True, annot_type)
                        msg = "🎯 Clique e arraste para definir o retângulo"
                        if annot_type == 'line':
                            msg = "🎯 Clique e arraste para definir a linha"
                        elif annot_type == 'text':
                            msg = "🎯 Clique para definir a posição do texto"
                        self.status_bar.showMessage(msg, 0)
            else:
                # Reabre diálogo de nova anotação
                dialog = AnnotationDialog(
                    parent=self,
                    annotation=None,
                    current_frame=self.state.current_frame_index,
                    total_frames=self.state.total_frames,
                    video_height=self.state.height,
                    video_width=self.state.width
                )
                dialog.restore_state(state)
                # Força atualização da UI com valores da geometria recém desenhada
                # (restore_state já faz isso se v1..v4 estiverem no state)
                
                if dialog.exec() == QDialog.Accepted:
                    annotation = dialog.get_annotation()
                    self.annotation_manager.add(annotation)
                    self._update_display()
                    self._refresh_annotation_list()
                    self.status_bar.showMessage(
                        f"Anotação criada: '{annotation.label}' [frames {annotation.frame_start}-{annotation.frame_end}]",
                        3000
                    )
                elif dialog.wants_redraw():
                    # Quer redesenhar novamente
                    self._pending_redraw_state = dialog.get_current_state()
                    self._pending_redraw_is_edit = False
                    annot_type = self._pending_redraw_state.get('type', 'rect')
                    self.viewport.set_annotation_mode(True, annot_type)
                    msg = "🎯 Clique e arraste para definir o retângulo"
                    if annot_type == 'line':
                        msg = "🎯 Clique e arraste para definir a linha"
                    elif annot_type == 'text':
                        msg = "🎯 Clique para definir a posição do texto"
                    self.status_bar.showMessage(msg, 0)
            return
        
        # Fluxo original: abre novo diálogo para anotação criada via desenho direto
        dialog = AnnotationDialog(
            parent=self,
            annotation=None,
            current_frame=self.state.current_frame_index,
            total_frames=self.state.total_frames,
            video_height=self.state.height,
            video_width=self.state.width,
            rect=(x, y, w, h)
        )
        
        self._active_annotation_dialog = dialog
        if dialog.exec() == QDialog.Accepted:
            annotation = dialog.get_annotation()
            self.annotation_manager.add(annotation)
            self._update_display()
            self._refresh_annotation_list()
            self.status_bar.showMessage(
                f"Anotação criada: '{annotation.label}' [frames {annotation.frame_start}-{annotation.frame_end}]",
                3000
            )
        self._active_annotation_dialog = None

    def _on_mouse_moved(self, x: int, y: int):
        """Atualiza a barra de status com as coordenadas do mouse."""
        if hasattr(self, 'coord_label'):
            # Garante que não mostre valores negativos se fora da área
            # A classe DraggableVideoLabel já faz max(0, x), mas apenas na conversão
            # Se a conversão retornar valores válidos dentro do frame, ok.
            # O método _pos_to_frame_coords pode retornar < 0 ou > width se clicar fora da mascara mas dentro do widget?
            # Vamos limitar aqui para garantir
            
            # Precisa saber largura/altura do vídeo?
            # O estado tem
            w, h = 0, 0
            if self.video_engine.is_open():
               w = self.state.width
               h = self.state.height
            
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            
            self.coord_label.setText(f"X: {x} Y: {y}")
    
    def _on_annotation_double_clicked(self, x: int, y: int):
        """Duplo clique no viewport - abre gerenciador se houver anotação no ponto."""
        if not self.video_engine.is_open():
            return
        
        # Verifica se há anotação no ponto
        annotation = self.annotation_manager.get_at_point(
            self.state.current_frame_index, x, y
        )
        
        if annotation:
            # Edita diretamente
            self._on_request_edit_annotation(annotation.id)
        else:
            # Abre o gerenciador
            self._toggle_annotation_mode()
    
    def closeEvent(self, event):
        """Processa fechamento da janela."""
        if hasattr(self, 'mb_legend_dialog'):
            self.mb_legend_dialog.close()
        if hasattr(self, 'annotation_manager_dialog'):
            self.annotation_manager_dialog.close()
        self.video_engine.close()
        super().closeEvent(event)



