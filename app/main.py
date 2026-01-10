"""
main.py - Ponto de entrada da aplicação Visualizador Forense de Vídeo.

Configura logging, tratamento de exceções e inicia a janela principal.
"""

import sys
import os
import logging
from pathlib import Path
from datetime import datetime


def setup_logging():
    """Configura logging para arquivo e console."""
    # Determina o diretório de log
    if hasattr(sys, '_MEIPASS'):
        # Bundle do PyInstaller - usa diretório do executável
        log_dir = Path(sys.executable).parent
    else:
        # Desenvolvimento - usa AppData no Windows
        appdata = os.environ.get('LOCALAPPDATA', os.path.expanduser('~'))
        log_dir = Path(appdata) / 'VideoForensicsViewer'
    
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / 'app.log'
    
    # Configura logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='a', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"Visualizador Forense de Vídeo iniciado em {datetime.now()}")
    logger.info(f"Arquivo de log: {log_file}")
    
    return logger


def exception_handler(exc_type, exc_value, exc_tb):
    """Manipulador global de exceções."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    
    logger = logging.getLogger(__name__)
    logger.critical("Exceção não capturada", exc_info=(exc_type, exc_value, exc_tb))


def main():
    """Ponto de entrada principal."""
    logger = setup_logging()
    sys.excepthook = exception_handler
    
    try:
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QPalette, QColor, QFont
        
        # Suporte a High DPI
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        
        app = QApplication(sys.argv)
        app.setApplicationName("Visualizador Forense de Vídeo")
        app.setOrganizationName("POLITEC")
        
        # Define estilo Fusion para melhor compatibilidade com temas
        app.setStyle("Fusion")
        
        # Configura fonte moderna
        font = QFont("Segoe UI", 10)
        font.setWeight(QFont.Normal)
        app.setFont(font)
        
        # Configura paleta dark base
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.Window, QColor(30, 30, 46))
        dark_palette.setColor(QPalette.WindowText, QColor(248, 250, 252))
        dark_palette.setColor(QPalette.Base, QColor(42, 42, 62))
        dark_palette.setColor(QPalette.AlternateBase, QColor(54, 54, 80))
        dark_palette.setColor(QPalette.ToolTipBase, QColor(54, 54, 80))
        dark_palette.setColor(QPalette.ToolTipText, QColor(248, 250, 252))
        dark_palette.setColor(QPalette.Text, QColor(248, 250, 252))
        dark_palette.setColor(QPalette.Button, QColor(54, 54, 80))
        dark_palette.setColor(QPalette.ButtonText, QColor(248, 250, 252))
        dark_palette.setColor(QPalette.BrightText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.Link, QColor(124, 58, 237))
        dark_palette.setColor(QPalette.Highlight, QColor(124, 58, 237))
        dark_palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
        app.setPalette(dark_palette)
        
        # Importa e cria janela principal
        from ui_mainwindow import MainWindow
        
        window = MainWindow()
        window.show()
        
        logger.info("Janela da aplicação aberta")
        
        sys.exit(app.exec())
        
    except Exception as e:
        logger.critical(f"Falha ao iniciar aplicação: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
