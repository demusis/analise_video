# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Video Forensics Viewer.

Bundles:
- Application code
- FFmpeg/FFprobe binaries
- Icon resources
"""

import os
from pathlib import Path

block_cipher = None

# Get the app directory
app_dir = Path('app')
resources_dir = app_dir / 'resources'

# Collect data files
datas = []

# Add icons if they exist
icons_dir = resources_dir / 'icons'
if icons_dir.exists():
    for icon in icons_dir.glob('*.png'):
        datas.append((str(icon), 'icons'))
    for icon in icons_dir.glob('*.svg'):
        datas.append((str(icon), 'icons'))

# Collect binaries (ffmpeg, ffprobe)
binaries = []
bin_dir = resources_dir / 'bin'
if bin_dir.exists():
    ffmpeg = bin_dir / 'ffmpeg.exe'
    if ffmpeg.exists():
        binaries.append((str(ffmpeg), 'bin'))
    
    ffprobe = bin_dir / 'ffprobe.exe'
    if ffprobe.exists():
        binaries.append((str(ffprobe), 'bin'))

# Hidden imports for PyAV and PySide6
hiddenimports = [
    'av',
    'av.audio',
    'av.video',
    'cv2',
    'numpy',
    'PIL',
    'PIL.Image',
    'PIL.ImageDraw',
    'PIL.ImageFont',
]

a = Analysis(
    ['app/main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='VideoForensicsViewer',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # No console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # Add icon path here if available: icon='app/resources/icons/app.ico'
)
