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
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QToolBar, QStatusBar, QMenuBar, QMenu,
    QFileDialog, QDialog, QDialogButtonBox, QFormLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox,
    QColorDialog, QSlider, QGroupBox, QProgressDialog,
    QMessageBox, QLineEdit, QApplication, QFrame, QSizePolicy,
    QGridLayout
)
from PySide6.QtCore import Qt, QTimer, Signal, QPoint, QSize
from PySide6.QtGui import (
    QImage, QPixmap, QAction, QKeySequence, QColor,
    QIcon, QPainter, QMouseEvent, QFont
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
    """QLabel que suporta arrastar para reposicionar a sobreposição."""
    
    overlay_dragged = Signal(int, int)  # x, y
    resized = Signal()  # Emitido ao redimensionar

    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._dragging = False
        self._drag_start = QPoint()
        self._overlay_enabled = False
        self._overlay_rect = (0, 0, 100, 30)  # x, y, largura, altura
        self._scale_factor = 1.0
    
    def set_overlay_info(self, enabled: bool, rect: Tuple[int, int, int, int], scale: float):
        """Atualiza informações de posição da sobreposição para detecção de arrasto."""
        self._overlay_enabled = enabled
        self._overlay_rect = rect
        self._scale_factor = scale
    
    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._overlay_enabled:
            # Verifica se o clique está dentro dos limites da sobreposição
            pos = event.position().toPoint()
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
        if self._dragging:
            pos = event.position().toPoint()
            dx = pos.x() - self._drag_start.x()
            dy = pos.y() - self._drag_start.y()
            
            # Converte para coordenadas originais
            new_x = int(self._overlay_rect[0] + dx / self._scale_factor)
            new_y = int(self._overlay_rect[1] + dy / self._scale_factor)
            
            self.overlay_dragged.emit(new_x, new_y)
            self._drag_start = pos
            event.accept()
            return
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        
        super().mouseReleaseEvent(event)
    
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
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Exportar Vídeo")
        self.setup_ui()
    
    def setup_ui(self):
        layout = QFormLayout(self)
        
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
    
    def get_config(self) -> ExportConfig:
        return ExportConfig(
            preset=self.preset_combo.currentData(),
            include_audio=self.audio_cb.isChecked()
        )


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


class MainWindow(QMainWindow):
    """Janela principal da aplicação."""
    
    def __init__(self):
        super().__init__()
        
        self.state = AppState()
        self.video_engine = VideoEngine(self)
        self.current_raw_frame: Optional[np.ndarray] = None
        self.prev_raw_frame: Optional[np.ndarray] = None
        self.current_timestamp: float = 0.0
        self.current_pict_type: str = "?"
        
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
    
    def _setup_shortcuts(self):
        """Configura atalhos de teclado."""
        # Espaço para reproduzir/parar
        play_action = QAction(self)
        play_action.setShortcut(Qt.Key_Space)
        play_action.triggered.connect(self._toggle_play)
        self.addAction(play_action)
        
        # Seta esquerda para retroceder
        back_action = QAction(self)
        back_action.setShortcut(Qt.Key_Left)
        back_action.triggered.connect(self._step_backward)
        self.addAction(back_action)
        
        # Seta direita para avançar
        fwd_action = QAction(self)
        fwd_action.setShortcut(Qt.Key_Right)
        fwd_action.triggered.connect(self._step_forward)
        self.addAction(fwd_action)
        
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
    
    def _connect_signals(self):
        """Conecta sinais do motor de vídeo."""
        self.video_engine.frame_ready.connect(self._on_frame_ready)
        self.video_engine.playback_finished.connect(self._on_playback_finished)
        self.video_engine.error_occurred.connect(self._on_error)
        self.video_engine.speed_changed.connect(self._on_speed_changed)
    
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
        
        # Aplica pipeline de processamento
        processed = process_frame(
            self.current_raw_frame,
            self.current_timestamp,
            self.state.pipeline,
            self.prev_raw_frame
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
        
        # Atualiza informações de sobreposição para arrasto
        if self.state.pipeline.overlay.enabled:
            from overlay import get_timestamp_bounds
            tw, th = get_timestamp_bounds(self.state.pipeline.overlay)
            ox, oy = self.state.pipeline.overlay.position
            scale = scaled.width() / w if w > 0 else 1.0
            self.viewport.set_overlay_info(True, (ox, oy, tw + 10, th + 10), scale)
        else:
            self.viewport.set_overlay_info(False, (0, 0, 0, 0), 1.0)
        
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
        
        # Obtém diretório de saída
        default_dir = ""
        if self.state.current_video_path:
            default_dir = str(Path(self.state.current_video_path).parent)
        
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Salvar Frame",
            default_dir,
            "Imagem PNG (*.png)"
        )
        
        if not save_path:
            return
        
        # Aplica processamento
        processed = process_frame(
            self.current_raw_frame,
            self.current_timestamp,
            self.state.pipeline
        )
        
        # Gera nome do arquivo
        if self.state.current_video_path:
            basename = Path(self.state.current_video_path).stem
        else:
            basename = "frame"
        
        idx = self.state.current_frame_index
        ts = format_timestamp(self.current_timestamp).replace(":", "-")
        
        # Garante extensão .png
        if not save_path.lower().endswith('.png'):
            save_path += '.png'
        
        # Insere informações do frame no nome do arquivo
        save_dir = Path(save_path).parent
        save_name = f"{basename}_frame_{idx}_{ts}.png"
        final_path = save_dir / save_name
        
        # Salva como RGB (não BGR)
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        from PIL import Image
        img = Image.fromarray(rgb)
        img.save(str(final_path))
        
        self.status_bar.showMessage(f"Salvo: {final_path}", 3000)
        logger.info(f"Frame capturado em: {final_path}")
    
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
        export_dialog = ExportDialog(self)
        if export_dialog.exec() != QDialog.Accepted:
            return
        
        export_config = export_dialog.get_config()
        ext = get_export_extension(export_config.preset)
        
        # Obtém caminho de saída
        default_name = ""
        if self.state.current_video_path:
            default_name = Path(self.state.current_video_path).stem + "_processado" + ext
        
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Vídeo",
            default_name,
            f"Vídeo (*{ext})"
        )
        
        if not save_path:
            return
        
        if not save_path.lower().endswith(ext):
            save_path += ext
        
        # Cria diálogo de progresso
        progress = QProgressDialog(
            "Exportando vídeo...",
            "Cancelar",
            0,
            self.state.total_frames,
            self
        )
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        
        cancelled = False
        
        def progress_callback(current: int, total: int) -> bool:
            nonlocal cancelled
            progress.setValue(current)
            
            # Atualiza texto com percentual
            if total > 0:
                percent = int((current / total) * 100)
                progress.setLabelText(f"Exportando vídeo... {percent}%")
                
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True
                return False
            return True
        
        # Executa exportação
        success = export_video(
            self.video_engine,
            save_path,
            self.state.pipeline,
            export_config,
            progress_callback
        )
        
        progress.close()
        
        if cancelled:
            self.status_bar.showMessage("Exportação cancelada", 3000)
        elif success:
            QMessageBox.information(
                self, "Exportação Concluída",
                f"Vídeo exportado para:\n{save_path}"
            )
        else:
            QMessageBox.critical(
                self, "Falha na Exportação",
                "Falha ao exportar o vídeo. Verifique o log para detalhes."
            )
    
    def closeEvent(self, event):
        """Processa fechamento da janela."""
        if hasattr(self, 'mb_legend_dialog'):
            self.mb_legend_dialog.close()
        self.video_engine.close()
        super().closeEvent(event)



