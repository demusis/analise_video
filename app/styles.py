"""
styles.py - Tema visual profissional para o Visualizador Forense de Vídeo.

Design sóbrio e discreto, adequado para ambiente forense/pericial.
"""

# ============================================================================
# Paleta de Cores - Tema Escuro Profissional e Discreto
# ============================================================================

COLORS = {
    'bg_primary': '#1a1a1f',       # Fundo principal (cinza escuro neutro)
    'bg_secondary': '#232328',     # Fundo secundário
    'bg_tertiary': '#2d2d33',      # Fundo de elementos
    'bg_hover': '#38383f',         # Hover sutil
    'bg_active': '#444450',        # Ativo/Pressionado
    
    'accent': '#4a9eff',           # Azul profissional
    'accent_hover': '#6ab0ff',     # Azul mais claro
    'accent_muted': '#3d7ecc',     # Azul discreto
    
    'success': '#5cb85c',          # Verde discreto
    'warning': '#e6a23c',          # Amarelo discreto
    'error': '#dc3545',            # Vermelho discreto
    
    'text_primary': '#e8e8eb',     # Texto principal
    'text_secondary': '#8e8e96',   # Texto secundário
    'text_muted': '#5c5c64',       # Texto desabilitado
    
    'border': '#3a3a42',           # Bordas sutis
    'border_light': '#48484f',     # Bordas claras
}


# ============================================================================
# Stylesheet Principal - Visual Limpo e Profissional
# ============================================================================

DARK_STYLESHEET = f"""
/* ===== Janela Principal ===== */
QMainWindow {{
    background-color: {COLORS['bg_primary']};
    color: {COLORS['text_primary']};
}}

QWidget {{
    background-color: {COLORS['bg_primary']};
    color: {COLORS['text_primary']};
    font-family: 'Segoe UI', -apple-system, sans-serif;
    font-size: 12px;
}}

/* ===== Barra de Menu - Discreta ===== */
QMenuBar {{
    background-color: {COLORS['bg_secondary']};
    color: {COLORS['text_primary']};
    padding: 2px 4px;
    border-bottom: 1px solid {COLORS['border']};
}}

QMenuBar::item {{
    background-color: transparent;
    padding: 5px 10px;
    border-radius: 3px;
}}

QMenuBar::item:selected {{
    background-color: {COLORS['bg_hover']};
}}

QMenu {{
    background-color: {COLORS['bg_secondary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 3px;
}}

QMenu::item:selected {{
    background-color: {COLORS['accent_muted']};
    color: white;
}}

QMenu::separator {{
    height: 1px;
    background-color: {COLORS['border']};
    margin: 4px 8px;
}}

/* ===== Barra de Ferramentas - Compacta ===== */
QToolBar {{
    background-color: {COLORS['bg_secondary']};
    border: none;
    border-bottom: 1px solid {COLORS['border']};
    padding: 4px 8px;
    spacing: 4px;
}}

/* ===== Barra de Status ===== */
QStatusBar {{
    background-color: {COLORS['bg_secondary']};
    color: {COLORS['text_secondary']};
    border-top: 1px solid {COLORS['border']};
    padding: 2px 8px;
    font-size: 11px;
}}

QStatusBar QLabel {{
    color: {COLORS['text_secondary']};
    padding: 2px 6px;
    background-color: transparent;
}}

/* ===== Labels ===== */
QLabel {{
    color: {COLORS['text_primary']};
    background-color: transparent;
}}

/* ===== Inputs ===== */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {COLORS['bg_tertiary']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 5px 8px;
    min-height: 18px;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {COLORS['accent_muted']};
}}

/* ===== ComboBox ===== */
QComboBox::drop-down {{
    border: none;
    padding-right: 6px;
}}

QComboBox::down-arrow {{
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {COLORS['text_secondary']};
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS['bg_secondary']};
    border: 1px solid {COLORS['border']};
    selection-background-color: {COLORS['accent_muted']};
    selection-color: white;
    padding: 2px;
}}

/* ===== CheckBox ===== */
QCheckBox {{
    color: {COLORS['text_primary']};
    spacing: 6px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {COLORS['border']};
    border-radius: 3px;
    background-color: {COLORS['bg_tertiary']};
}}

QCheckBox::indicator:checked {{
    background-color: {COLORS['accent_muted']};
    border-color: {COLORS['accent_muted']};
}}

/* ===== Botões de Diálogo ===== */
QPushButton {{
    background-color: {COLORS['bg_tertiary']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 6px 14px;
    min-width: 70px;
}}

QPushButton:hover {{
    background-color: {COLORS['bg_hover']};
    border-color: {COLORS['border_light']};
}}

QPushButton:pressed {{
    background-color: {COLORS['bg_active']};
}}

QPushButton:default {{
    background-color: {COLORS['accent_muted']};
    border-color: {COLORS['accent_muted']};
    color: white;
}}

/* ===== GroupBox ===== */
QGroupBox {{
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    margin-top: 12px;
    padding-top: 12px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}}

/* ===== Progress ===== */
QProgressBar {{
    background-color: {COLORS['bg_tertiary']};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: transparent; /* Oculta texto interno (barra muito fina) */
}}

QProgressBar::chunk {{
    background-color: {COLORS['accent_muted']};
    border-radius: 3px;
}}

/* ===== ScrollBar ===== */
QScrollBar:vertical {{
    background-color: {COLORS['bg_secondary']};
    width: 10px;
}}

QScrollBar::handle:vertical {{
    background-color: {COLORS['bg_hover']};
    border-radius: 5px;
    min-height: 20px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

/* ===== Tooltips ===== */
QToolTip {{
    background-color: {COLORS['bg_tertiary']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 4px 8px;
}}
"""


# ============================================================================
# Botões de Reprodução - Compactos e Discretos
# ============================================================================

PLAYBACK_BUTTON_STYLE = f"""
QPushButton {{
    background-color: {COLORS['bg_tertiary']};
    color: {COLORS['text_secondary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    font-size: 14px;
    padding: 0px;
}}

QPushButton:hover {{
    background-color: {COLORS['bg_hover']};
    color: {COLORS['text_primary']};
    border-color: {COLORS['border_light']};
}}

QPushButton:pressed {{
    background-color: {COLORS['bg_active']};
}}
"""

PLAY_BUTTON_STYLE = f"""
QPushButton {{
    background-color: {COLORS['accent_muted']};
    color: white;
    border: none;
    border-radius: 4px;
    font-size: 14px;
    padding: 0px;
}}

QPushButton:hover {{
    background-color: {COLORS['accent']};
}}

QPushButton:pressed {{
    background-color: {COLORS['accent_muted']};
}}
"""

CAPTURE_BUTTON_STYLE = f"""
QPushButton {{
    background-color: {COLORS['bg_tertiary']};
    color: {COLORS['text_secondary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    font-size: 14px;
    padding: 0px;
}}

QPushButton:hover {{
    background-color: {COLORS['bg_hover']};
    color: {COLORS['success']};
    border-color: {COLORS['success']};
}}

QPushButton:pressed {{
    background-color: {COLORS['success']};
    color: white;
}}
"""
