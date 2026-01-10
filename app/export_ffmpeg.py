"""
export_ffmpeg.py - Exportação de vídeo usando FFmpeg com pipeline de processamento.

Funcionalidades:
- Envia frames BGR24 brutos via pipe para FFmpeg
- Predefinições: MP4/H.264, MKV/FFV1 (sem perdas)
- Tratamento de áudio: copiar ou desabilitar
- Callback de progresso para interface
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional, Callable, Generator
from dataclasses import dataclass
from enum import Enum

from ffmpeg_tools import find_ffmpeg
from processing_pipeline import PipelineConfig, process_frame, get_output_size
from video_engine import VideoEngine, DecodedFrame

logger = logging.getLogger(__name__)


class ExportPreset(Enum):
    """Predefinições de formato de exportação."""
    MP4_H264 = "mp4_h264"
    MKV_FFV1 = "mkv_ffv1"


@dataclass
class ExportConfig:
    """Configuração de exportação."""
    preset: ExportPreset = ExportPreset.MP4_H264
    include_audio: bool = True
    crf: int = 18  # Qualidade H.264 (menor = melhor)
    start_frame: int = 0
    end_frame: Optional[int] = None


def get_ffmpeg_args(
    input_path: str,
    output_path: str,
    width: int,
    height: int,
    fps: float,
    config: ExportConfig
) -> list:
    """
    Constrói argumentos de linha de comando do FFmpeg.
    
    Args:
        input_path: Caminho do vídeo original (para áudio)
        output_path: Caminho do arquivo de saída
        width: Largura do frame de saída
        height: Altura do frame de saída
        fps: Taxa de frames de saída
        config: Configuração de exportação
    
    Returns:
        Lista de argumentos de linha de comando
    """
    args = [
        # Entrada via pipe (vídeo bruto)
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]
    
    # Adiciona arquivo original para áudio se necessário
    if config.include_audio:
        # Recorta o áudio para coincidir com a seleção
        if config.start_frame > 0:
            start_time = config.start_frame / fps
            args.extend(["-ss", f"{start_time:.3f}"])
        
        if config.end_frame is not None:
            duration = (config.end_frame - config.start_frame + 1) / fps
            args.extend(["-t", f"{duration:.3f}"])
            
        args.extend(["-i", input_path])
    
    if config.preset == ExportPreset.MP4_H264:
        args.extend([
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", str(config.crf),
            "-pix_fmt", "yuv420p",
        ])
        
        if config.include_audio:
            args.extend([
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:a", "aac",
                "-b:a", "192k",
            ])
        
    elif config.preset == ExportPreset.MKV_FFV1:
        args.extend([
            "-c:v", "ffv1",
            "-level", "3",
            "-coder", "1",
            "-context", "1",
            "-slicecrc", "1",
        ])
        
        if config.include_audio:
            args.extend([
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:a", "copy",
            ])
    
    # Opções de saída
    args.extend([
        "-y",  # Sobrescreve saída
        output_path
    ])
    
    return args


def export_video(
    video_engine: VideoEngine,
    output_path: str,
    pipeline_config: PipelineConfig,
    export_config: ExportConfig,
    progress_callback: Optional[Callable[[int, int], bool]] = None,
    annotation_manager: Optional['AnnotationManager'] = None
) -> bool:
    """
    Exporta vídeo com pipeline de processamento aplicado.
    
    Args:
        video_engine: Motor de vídeo com vídeo aberto
        output_path: Caminho do arquivo de saída
        pipeline_config: Configuração do pipeline de processamento
        export_config: Configuração de exportação
        progress_callback: Callback opcional(frame_atual, total_frames) -> deve_continuar
        annotation_manager: Gerenciador de anotações (opcional)
    
    Returns:
        True em sucesso, False em falha/cancelamento
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        logger.error("FFmpeg não encontrado")
        return False
    
    if not video_engine.is_open():
        logger.error("Nenhum vídeo aberto")
        return False
    
    input_path = video_engine.container.name
    
    # Obtém dimensões de saída
    out_width, out_height = get_output_size(
        video_engine.width,
        video_engine.height,
        pipeline_config
    )
    
    # Constrói comando FFmpeg
    args = get_ffmpeg_args(
        input_path,
        output_path,
        out_width,
        out_height,
        video_engine.fps,
        export_config
    )
    
    cmd = [str(ffmpeg)] + args
    logger.info(f"Iniciando exportação: {' '.join(cmd[:15])}...")
    
    log_file = open("ffmpeg_export.log", "w")
    try:
        # Inicia processo FFmpeg
        # IMPORTANTE: Usar arquivo para stderr evita deadlock se o buffer do pipe encher
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
            creationflags=subprocess.CREATE_NO_WINDOW
        )
        
        total_frames = video_engine.total_frames
        if export_config.end_frame is not None:
            target_total = export_config.end_frame - export_config.start_frame + 1
        else:
            target_total = total_frames - export_config.start_frame
            
        frame_count = 0
        
        # Processa e envia frames via pipe
        prev_raw_frame = None
        
        # Decodifica apenas o intervalo solicitado
        for decoded_frame in video_engine.decode_all_frames(
            export_config.start_frame, 
            export_config.end_frame
        ):
            # Aplica pipeline de processamento (inclui anotações)
            processed = process_frame(
                decoded_frame.frame,
                decoded_frame.timestamp_seconds,
                pipeline_config,
                prev_raw_frame,
                annotation_manager=annotation_manager,
                frame_index=decoded_frame.index
            )
            
            # Atualiza frame anterior para próxima iteração
            prev_raw_frame = decoded_frame.frame.copy()
            
            # Redimensiona se necessário (pipeline já lida com isso, mas garante tamanho correto)
            if processed.shape[1] != out_width or processed.shape[0] != out_height:
                import cv2
                processed = cv2.resize(processed, (out_width, out_height))
            
            # Escreve no stdin do FFmpeg
            try:
                process.stdin.write(processed.tobytes())
            except BrokenPipeError:
                logger.error("Pipe do FFmpeg quebrado")
                break
            
            frame_count += 1
            
            # Callback de progresso
            if progress_callback:
                should_continue = progress_callback(frame_count, target_total)
                if not should_continue:
                    logger.info("Exportação cancelada pelo usuário")
                    process.terminate()
                    process.wait()
                    # Limpa arquivo parcial
                    try:
                        Path(output_path).unlink()
                    except Exception:
                        pass
                    return False
        
        # Fecha stdin e aguarda FFmpeg terminar
        # Fecha stdin e aguarda FFmpeg terminar
        process.stdin.close()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            log_file.close()
            return False
            
        log_file.close()
        
        if process.returncode != 0:
            try:
                with open("ffmpeg_export.log", "r") as f:
                    # Lê últimas linhas do log
                    lines = f.readlines()
                    err_msg = "".join(lines[-20:]) if len(lines) > 20 else "".join(lines)
            except:
                err_msg = "Erro desconhecido (log indisponível)"
                
            logger.error(f"Erro do FFmpeg: {err_msg}")
            return False
        
        logger.info(f"Exportação concluída: {output_path}")
        return True
        
    except subprocess.TimeoutExpired:
        logger.error("FFmpeg expirou tempo limite")
        process.kill()
        return False
    except Exception as e:
        logger.error(f"Erro de exportação: {e}")
        return False


def get_export_extension(preset: ExportPreset) -> str:
    """Obtém extensão de arquivo para predefinição de exportação."""
    if preset == ExportPreset.MP4_H264:
        return ".mp4"
    elif preset == ExportPreset.MKV_FFV1:
        return ".mkv"
    return ".mp4"
