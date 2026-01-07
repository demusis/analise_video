"""
ffmpeg_tools.py - Detecção de binários FFmpeg/FFprobe e wrappers de subprocesso.

Localiza binários em:
1. resources/bin/ (desenvolvimento)
2. sys._MEIPASS (bundle PyInstaller)
3. PATH do sistema (fallback)
"""

import os
import sys
import json
import subprocess
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


def get_resource_path(relative_path: str) -> Path:
    """Obtém caminho absoluto para recurso, funciona para dev e PyInstaller."""
    if hasattr(sys, '_MEIPASS'):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).parent / "resources"
    return base_path / relative_path


def find_ffmpeg() -> Optional[Path]:
    """Localiza binário ffmpeg.exe."""
    candidates = [
        get_resource_path("bin/ffmpeg.exe"),
        Path(__file__).parent / "resources" / "bin" / "ffmpeg.exe",
    ]
    
    for path in candidates:
        if path.exists():
            logger.info(f"FFmpeg encontrado em: {path}")
            return path
    
    # Tenta PATH do sistema
    try:
        result = subprocess.run(
            ["where", "ffmpeg"],
            capture_output=True,
            text=True,
            shell=True
        )
        if result.returncode == 0:
            path = Path(result.stdout.strip().split('\n')[0])
            if path.exists():
                logger.info(f"FFmpeg encontrado no PATH: {path}")
                return path
    except Exception:
        pass
    
    logger.warning("ffmpeg.exe não encontrado")
    return None


def find_ffprobe() -> Optional[Path]:
    """Localiza binário ffprobe.exe."""
    candidates = [
        get_resource_path("bin/ffprobe.exe"),
        Path(__file__).parent / "resources" / "bin" / "ffprobe.exe",
    ]
    
    for path in candidates:
        if path.exists():
            logger.info(f"FFprobe encontrado em: {path}")
            return path
    
    # Tenta PATH do sistema
    try:
        result = subprocess.run(
            ["where", "ffprobe"],
            capture_output=True,
            text=True,
            shell=True
        )
        if result.returncode == 0:
            path = Path(result.stdout.strip().split('\n')[0])
            if path.exists():
                logger.info(f"FFprobe encontrado no PATH: {path}")
                return path
    except Exception:
        pass
    
    logger.warning("ffprobe.exe não encontrado")
    return None


def get_video_metadata(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Obtém metadados do vídeo usando ffprobe.
    
    Retorna dict com:
    - width, height: dimensões do frame
    - fps: frames por segundo (float)
    - duration: duração em segundos
    - nb_frames: total de frames (pode ser estimado)
    - codec_name: codec de vídeo
    - has_audio: booleano
    - audio_codec: codec de áudio se presente
    """
    ffprobe = find_ffprobe()
    if not ffprobe:
        logger.error("ffprobe não disponível")
        return None
    
    cmd = [
        str(ffprobe),
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode != 0:
            logger.error(f"Erro do ffprobe: {result.stderr}")
            return None
        
        data = json.loads(result.stdout)
        
        # Encontra stream de vídeo
        video_stream = None
        audio_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video" and video_stream is None:
                video_stream = stream
            elif stream.get("codec_type") == "audio" and audio_stream is None:
                audio_stream = stream
        
        if not video_stream:
            logger.error("Nenhum stream de vídeo encontrado")
            return None
        
        # Analisa FPS do r_frame_rate (ex: "30000/1001")
        fps_str = video_stream.get("r_frame_rate", "30/1")
        try:
            num, den = map(int, fps_str.split("/"))
            fps = num / den if den != 0 else 30.0
        except ValueError:
            fps = 30.0
        
        # Obtém duração
        duration = float(data.get("format", {}).get("duration", 0))
        if duration == 0:
            duration = float(video_stream.get("duration", 0))
        
        # Obtém contagem de frames
        nb_frames = video_stream.get("nb_frames")
        if nb_frames:
            nb_frames = int(nb_frames)
        else:
            nb_frames = int(duration * fps) if duration > 0 else 0
        
        metadata = {
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "fps": fps,
            "duration": duration,
            "nb_frames": nb_frames,
            "codec_name": video_stream.get("codec_name", "desconhecido"),
            "has_audio": audio_stream is not None,
            "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
            "time_base": video_stream.get("time_base", "1/1000"),
        }
        
        logger.info(f"Metadados do vídeo: {metadata}")
        return metadata
        
    except subprocess.TimeoutExpired:
        logger.error("ffprobe expirou tempo limite")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"Falha ao analisar saída do ffprobe: {e}")
        return None
    except Exception as e:
        logger.error(f"Erro do ffprobe: {e}")
        return None


def run_ffmpeg(args: List[str], stdin_pipe: bool = False) -> subprocess.Popen:
    """
    Executa ffmpeg com os argumentos dados.
    
    Args:
        args: Argumentos de linha de comando (sem caminho do ffmpeg)
        stdin_pipe: Se True, cria pipe stdin para entrada de vídeo bruto
    
    Returns:
        Objeto Popen para o processo
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg.exe não encontrado. Por favor, coloque-o em app/resources/bin/")
    
    cmd = [str(ffmpeg)] + args
    logger.info(f"Executando ffmpeg: {' '.join(cmd[:10])}...")
    
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_pipe else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    )


def check_ffmpeg_available() -> tuple[bool, bool]:
    """Verifica se ffmpeg e ffprobe estão disponíveis."""
    return find_ffmpeg() is not None, find_ffprobe() is not None
