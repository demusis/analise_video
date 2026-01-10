"""
video_engine.py - Decodificador de vídeo baseado em PyAV com cache de frames e navegação precisa.

Funcionalidades:
- Cache de frames (±30 frames) para avanço/retrocesso rápido
- Busca reversa robusta (seek antes + decodificação adiante)
- Cálculo de timestamp baseado em PTS
- Integração do loop de reprodução com sinais Qt
"""

import av
import numpy as np
import logging
import time
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from fractions import Fraction

from PySide6.QtCore import QObject, Signal, QTimer

logger = logging.getLogger(__name__)

PICT_TYPE_MAP = {
    1: 'I',
    2: 'P',
    3: 'B',
    4: 'S',
    5: 'SI',
    6: 'SP',
    7: 'BI'
}


@dataclass
class DecodedFrame:
    """Contêiner para um frame de vídeo decodificado."""
    index: int
    pts: int
    time_base: Fraction
    frame: np.ndarray  # Formato BGR
    pict_type: str = '?'  # Tipo de frame (I, P, B, etc)
    
    @property
    def timestamp_seconds(self) -> float:
        """Obtém timestamp em segundos a partir do PTS."""
        if self.pts is None:
            return 0.0
        seconds = float(self.pts * self.time_base)
        return round(seconds * 1000) / 1000  # Arredonda para milissegundos


class VideoEngine(QObject):
    """
    Motor de decodificação de vídeo com cache de frames e navegação precisa.
    
    Sinais:
        frame_ready(DecodedFrame): Emitido quando um novo frame está pronto
        playback_finished(): Emitido quando o vídeo chega ao fim
        error_occurred(str): Emitido em erros
    """
    
    frame_ready = Signal(object)  # DecodedFrame
    playback_finished = Signal()
    speed_changed = Signal(float)  # Emitido quando velocidade muda
    error_occurred = Signal(str)
    
    CACHE_SIZE = 120  # Tamanho total do cache (mais frames para velocidade alta)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.container: Optional[av.container.InputContainer] = None
        self.video_stream = None
        self.time_base: Fraction = Fraction(1, 1000)
        
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.duration: float = 0.0
        self.width: int = 0
        self.height: int = 0
        
        self.current_index: int = 0
        self.frame_cache: Dict[int, DecodedFrame] = {}
        self.cache_start: int = 0
        
        self.playing: bool = False
        self.playback_speed: float = 1.0  # Multiplicador de velocidade (negativo = reverso)
        
        # Controle de Loop e Recorte
        self.loop_enabled: bool = False
        self.marker_in: Optional[int] = None
        self.marker_out: Optional[int] = None
        
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_tick)
    
    def open(self, video_path: str) -> bool:
        """
        Abre um arquivo de vídeo.
        
        Retorna True em sucesso, False em falha.
        """
        self.close()
        
        try:
            self.container = av.open(video_path)
            self.video_stream = self.container.streams.video[0]
            
            # Obtém time base
            self.time_base = self.video_stream.time_base
            
            # Obtém FPS
            if self.video_stream.average_rate:
                self.fps = float(self.video_stream.average_rate)
            elif self.video_stream.base_rate:
                self.fps = float(self.video_stream.base_rate)
            else:
                self.fps = 30.0
            
            # Obtém dimensões
            self.width = self.video_stream.width
            self.height = self.video_stream.height
            
            # Obtém duração e contagem de frames
            if self.video_stream.duration:
                self.duration = float(self.video_stream.duration * self.time_base)
            elif self.container.duration:
                self.duration = self.container.duration / av.time_base
            else:
                self.duration = 0.0
            
            if self.video_stream.frames:
                self.total_frames = self.video_stream.frames
            else:
                self.total_frames = int(self.duration * self.fps)
            
            # Preenche cache desde o início
            self._fill_cache_from(0)
            self.current_index = 0
            
            logger.info(f"Vídeo aberto: {video_path}")
            logger.info(f"  Tamanho: {self.width}x{self.height}, FPS: {self.fps:.2f}")
            logger.info(f"  Duração: {self.duration:.2f}s, Frames: {self.total_frames}")
            
            return True
            
        except Exception as e:
            logger.error(f"Falha ao abrir vídeo: {e}")
            self.error_occurred.emit(f"Falha ao abrir vídeo: {e}")
            self.close()
            return False
    
    def close(self):
        """Fecha o vídeo atual e reseta o estado."""
        self.stop()
        
        if self.container:
            self.container.close()
            self.container = None
        
        self.video_stream = None
        self.frame_cache.clear()
        self.current_index = 0
        self.total_frames = 0
        
        # Reseta loop
        self.loop_enabled = False
        self.marker_in = None
        self.marker_out = None
    
    def is_open(self) -> bool:
        """Verifica se um vídeo está atualmente aberto."""
        return self.container is not None
    
    def get_current_frame(self) -> Optional[DecodedFrame]:
        """Obtém o frame atual do cache."""
        return self.frame_cache.get(self.current_index)
    
    def seek_to_frame(self, target_index: int) -> Optional[DecodedFrame]:
        """
        Navega para um índice de frame específico.
        
        Usa cache se disponível, caso contrário faz seek e decodifica.
        """
        if not self.is_open():
            return None
        
        target_index = max(0, min(target_index, self.total_frames - 1))
        
        # Se estiver reproduzindo, reseta o tempo de base para o novo frame
        if self.playing:
            self._playback_start_time = None
            self._playback_start_frame = target_index
        
        # Verifica se está no cache
        if target_index in self.frame_cache:
            self.current_index = target_index
            frame = self.frame_cache[target_index]
            self.frame_ready.emit(frame)
            
            # Estende cache preventivamente se estamos perto do fim (reprodução adiante)
            cache_indices = list(self.frame_cache.keys())
            if cache_indices:
                max_cached = max(cache_indices)
                min_cached = min(cache_indices)
                # Estende para frente se necessário
                if target_index >= max_cached - 15 and self.playback_speed >= 0:
                    self._extend_cache_forward(max_cached + 1, 30)
            
            return frame
        
        # Frame não está no cache - precisa fazer seek e decodificar
        # Durante reprodução rápida, tenta encontrar frame mais próximo no cache primeiro
        if self.playing and self.frame_cache:
            cache_indices = sorted(self.frame_cache.keys())
            # Procura frame mais próximo na direção certa
            if self.playback_speed > 0:
                # Reprodução para frente - pega próximo frame disponível
                for idx in cache_indices:
                    if idx >= target_index:
                        self.current_index = idx
                        frame = self.frame_cache[idx]
                        self.frame_ready.emit(frame)
                        return frame
            else:
                # Reprodução para trás - pega frame anterior disponível
                for idx in reversed(cache_indices):
                    if idx <= target_index:
                        self.current_index = idx
                        frame = self.frame_cache[idx]
                        self.frame_ready.emit(frame)
                        return frame
        
        # Precisa fazer seek e decodificar
        self._fill_cache_from(max(0, target_index - self.CACHE_SIZE // 2))
        self.current_index = target_index
        
        frame = self.frame_cache.get(target_index)
        if frame:
            self.frame_ready.emit(frame)
        return frame
    
    def step_forward(self) -> Optional[DecodedFrame]:
        """Avança exatamente um frame."""
        return self.seek_to_frame(self.current_index + 1)
    
    def step_backward(self) -> Optional[DecodedFrame]:
        """Retrocede exatamente um frame."""
        return self.seek_to_frame(self.current_index - 1)
    
    def play(self):
        """Inicia reprodução com sincronização baseada em tempo."""
        if not self.is_open() or self.playing:
            return
        
        self.playing = True
        self._playback_start_time = None  # Será definido no primeiro tick
        self._playback_start_frame = self.current_index
        
        # Usa timer mais rápido (10ms) para controle de timing mais preciso
        self.play_timer.start(10)
        logger.info("Reprodução iniciada")
    
    def stop(self):
        """Para a reprodução e reseta velocidade."""
        self.playing = False
        self.play_timer.stop()
        self._playback_start_time = None
        self.playback_speed = 1.0
        self.speed_changed.emit(1.0)
        logger.info("Reprodução parada")
    
    def toggle_play(self):
        """Alterna entre reproduzir e parar."""
        if self.playing:
            self.stop()
        else:
            self.play()
    
    def set_speed(self, speed: float):
        """Define velocidade de reprodução (negativo = reverso)."""
        self.playback_speed = speed
        self._playback_start_time = None  # Reseta timing
        self._playback_start_frame = self.current_index
        self.speed_changed.emit(speed)
        logger.info(f"Velocidade: {speed}x")
    
    def increase_forward_speed(self):
        """Aumenta velocidade para frente (tecla L)."""
        if not self.is_open():
            return
        
        # Velocidades: 1x, 2x, 4x, 8x
        if self.playback_speed <= 0:
            self.set_speed(1.0)
        elif self.playback_speed < 8.0:
            self.set_speed(self.playback_speed * 2)
        
        if not self.playing:
            self.play()
    
    def increase_reverse_speed(self):
        """Aumenta velocidade para trás (tecla J)."""
        if not self.is_open():
            return
        
        # Velocidades: -1x, -2x, -4x, -8x
        if self.playback_speed >= 0:
            self.set_speed(-1.0)
        elif self.playback_speed > -8.0:
            self.set_speed(self.playback_speed * 2)
        
        if not self.playing:
            self.play()
    
    def pause(self):
        """Pausa sem resetar velocidade (tecla K)."""
        if self.playing:
            self.playing = False
            self.play_timer.stop()
            self._playback_start_time = None
            logger.info("Pausado")
    
    def _play_tick(self):
        """Chamado pelo timer durante reprodução - usa sincronização baseada em tempo para velocidade precisa."""
        import time
        
        # Define limites considerando marcadores de loop
        start_limit = self.marker_in if self.marker_in is not None else 0
        end_limit = self.marker_out if self.marker_out is not None else (self.total_frames - 1)
        
        # Verificação de loop ANTES de qualquer outra coisa - se o loop está ativo
        # e o current_index já passou do end_limit, reinicia imediatamente
        if self.loop_enabled and self.marker_out is not None:
            if self.playback_speed > 0 and self.current_index >= end_limit:
                self.seek_to_frame(start_limit)
                self._playback_start_time = time.perf_counter()
                self._playback_start_frame = start_limit
                return
            elif self.playback_speed < 0 and self.current_index <= start_limit:
                self.seek_to_frame(end_limit)
                self._playback_start_time = time.perf_counter()
                self._playback_start_frame = end_limit
                return
        
        # Verifica limites absolutos do vídeo - só para se NÃO estiver em modo loop
        if self.playback_speed > 0 and self.current_index >= self.total_frames - 1:
            # Chegou no fim absoluto do vídeo
            if self.loop_enabled:
                # Loop está ativo - reinicia no início do loop
                self.seek_to_frame(start_limit)
                self._playback_start_time = time.perf_counter()
                self._playback_start_frame = start_limit
                return
            # Garante que estamos no último frame e para
            self.current_index = self.total_frames - 1
            if self.current_index in self.frame_cache:
                self.frame_ready.emit(self.frame_cache[self.current_index])
            self.stop()
            self.playback_finished.emit()
            return
        elif self.playback_speed < 0 and self.current_index <= 0:
            # Chegou no início absoluto do vídeo
            if self.loop_enabled:
                # Loop está ativo - reinicia no fim do loop
                self.seek_to_frame(end_limit)
                self._playback_start_time = time.perf_counter()
                self._playback_start_frame = end_limit
                return
            # Garante que estamos no primeiro frame e para
            self.current_index = 0
            if self.current_index in self.frame_cache:
                self.frame_ready.emit(self.frame_cache[self.current_index])
            self.stop()
            self.playback_finished.emit()
            return
        
        current_time = time.perf_counter()
        
        # Inicializa timing no primeiro tick
        if self._playback_start_time is None:
            self._playback_start_time = current_time
            self._playback_start_frame = self.current_index
            if self.playback_speed > 0:
                self.step_forward()
            else:
                self.step_backward()
            return
        
        # Calcula qual frame deveria estar exibindo baseado no tempo decorrido e velocidade
        elapsed = current_time - self._playback_start_time
        frame_delta = int(elapsed * self.fps * abs(self.playback_speed))
        
        if self.playback_speed > 0:
            expected_frame = self._playback_start_frame + frame_delta
            
            # Lógica de Loop/Fim - verifica se passou do end_limit
            if expected_frame >= end_limit:
                if self.loop_enabled:
                    # Reinicia no início do loop
                    self.seek_to_frame(start_limit)
                    # Reset o tempo base para o novo ciclo
                    self._playback_start_time = time.perf_counter()
                    self._playback_start_frame = start_limit
                    return
                else:
                    # Comportamento padrão: para no fim
                    expected_frame = min(expected_frame, self.total_frames - 1)
                    if expected_frame >= self.total_frames - 1:
                        self.seek_to_frame(self.total_frames - 1)
                        self.stop()
                        self.playback_finished.emit()
                        return
        else:
            expected_frame = self._playback_start_frame - frame_delta
            
            # Lógica de Loop/Início (Reverso)
            if expected_frame <= start_limit:
                if self.loop_enabled:
                    self.seek_to_frame(end_limit)
                    self._playback_start_time = time.perf_counter()
                    self._playback_start_frame = end_limit
                    return
                else:
                    expected_frame = max(0, expected_frame)
                    if expected_frame <= 0:
                        self.seek_to_frame(0)
                        self.stop()
                        self.playback_finished.emit()
                        return
        
        # Limita o expected_frame aos limites do loop quando ativo
        if self.loop_enabled:
            expected_frame = max(start_limit, min(expected_frame, end_limit))
        
        # Só faz seek se o frame mudou significativamente
        if expected_frame != self.current_index:
            self.seek_to_frame(expected_frame)
    
    def _fill_cache_from(self, start_index: int):
        """
        Preenche o cache a partir do índice de frame dado.
        
        Isso executa um seek e decodifica frames no cache.
        """
        if not self.is_open():
            return
        
        # Limpa cache antigo
        self.frame_cache.clear()
        self.cache_start = start_index
        
        try:
            # Calcula timestamp para seek
            if start_index > 0:
                # Faz seek para uma posição antes do alvo
                target_pts = int((start_index / self.fps) / self.time_base)
                self.container.seek(target_pts, stream=self.video_stream)
            else:
                self.container.seek(0, stream=self.video_stream)
            
            # Decodifica frames
            frame_idx = 0
            frames_decoded = 0
            skip_until = start_index
            
            for packet in self.container.demux(self.video_stream):
                for av_frame in packet.decode():
                    # Pula frames antes do início alvo
                    if frame_idx < skip_until:
                        frame_idx += 1
                        continue
                    
                    # Converte para numpy BGR
                    img = av_frame.to_ndarray(format='bgr24')
                    
                    # Obtém tipo de frame
                    pt = av_frame.pict_type
                    pt_str = PICT_TYPE_MAP.get(pt, str(pt)) if isinstance(pt, int) else (str(pt) if pt else '?')

                    decoded = DecodedFrame(
                        index=frame_idx,
                        pts=av_frame.pts if av_frame.pts is not None else 0,
                        time_base=self.time_base,
                        frame=img,
                        pict_type=pt_str
                    )
                    
                    self.frame_cache[frame_idx] = decoded
                    frame_idx += 1
                    frames_decoded += 1
                    
                    if frames_decoded >= self.CACHE_SIZE:
                        return
                    
        except Exception as e:
            logger.error(f"Erro ao preencher cache: {e}")
            self.error_occurred.emit(f"Erro de decodificação: {e}")
    
    def _extend_cache_forward(self, start_index: int, count: int):
        """
        Estende o cache para frente decodificando mais frames.
        
        Diferente de _fill_cache_from, isso continua decodificando da posição atual
        sem fazer seek, o que é muito mais rápido para reprodução sequencial.
        Também limpa entradas antigas do cache para prevenir crescimento de memória.
        """
        if not self.is_open():
            return
        
        try:
            frames_decoded = 0
            frame_idx = start_index
            
            for packet in self.container.demux(self.video_stream):
                for av_frame in packet.decode():
                    # Para se temos frames novos suficientes
                    if frames_decoded >= count:
                        # Limpa entradas antigas do cache (mantém últimos CACHE_SIZE frames)
                        self._prune_cache()
                        return
                    
                    # Para no fim do vídeo
                    if frame_idx >= self.total_frames:
                        return
                    
                    # Pula se já está no cache
                    if frame_idx in self.frame_cache:
                        frame_idx += 1
                        continue
                    
                    # Converte para numpy BGR
                    img = av_frame.to_ndarray(format='bgr24')
                    
                    # Obtém tipo de frame
                    pt = av_frame.pict_type
                    pt_str = PICT_TYPE_MAP.get(pt, str(pt)) if isinstance(pt, int) else (str(pt) if pt else '?')

                    decoded = DecodedFrame(
                        index=frame_idx,
                        pts=av_frame.pts if av_frame.pts is not None else 0,
                        time_base=self.time_base,
                        frame=img,
                        pict_type=pt_str
                    )
                    
                    self.frame_cache[frame_idx] = decoded
                    frame_idx += 1
                    frames_decoded += 1
            
            self._prune_cache()
                    
        except av.error.EOFError:
            # Fim do arquivo - situação normal, não é erro
            self._prune_cache()
        except Exception as e:
            # Ignora erros de fim de arquivo (código 541478725 = AVERROR_EOF)
            if "End of file" in str(e) or "541478725" in str(e):
                self._prune_cache()
            else:
                logger.error(f"Erro ao estender cache: {e}")
    
    def _prune_cache(self):
        """Remove entradas antigas do cache para prevenir crescimento de memória."""
        if len(self.frame_cache) <= self.CACHE_SIZE:
            return
        
        # Mantém frames em torno da posição atual
        indices = sorted(self.frame_cache.keys())
        keep_start = max(0, self.current_index - 10)
        
        for idx in indices:
            if idx < keep_start and len(self.frame_cache) > self.CACHE_SIZE:
                del self.frame_cache[idx]
    
    def decode_all_frames(self, start_frame: int = 0, end_frame: Optional[int] = None):
        """
        Gerador que retorna frames em ordem dentro de um intervalo.
        
        Args:
            start_frame: Índice do frame inicial
            end_frame: Índice do frame final (inclusive). Se None, até o fim.
        """
        if not self.is_open():
            return
        
        video_path = self.container.name
        if end_frame is None:
            end_frame = self.total_frames - 1
        
        try:
            export_container = av.open(video_path)
            export_stream = export_container.streams.video[0]
            time_base = export_stream.time_base
            
            # Faz seek para o frame inicial (ou um pouco antes se não for keyframe)
            if start_frame > 0:
                # Seek para uma posição segura (um pouco antes do alvo)
                target_pts = int((start_frame / self.fps) / time_base)
                export_container.seek(target_pts, stream=export_stream)
            
            frame_idx = 0
            # Precisamos contar frames a partir do zero após o seek, mas saber qual o index real
            # O PyAV não diz o index absoluto fácil após seek, então pulamos até o start_frame
            
            for packet in export_container.demux(export_stream):
                for av_frame in packet.decode():
                    # O index absoluto do frame pode ser estimado ou obtido
                    # Infelizmente, após seek, o av_frame.index reseta ou é incerto.
                    # Vamos usar uma lógica de contagem baseada no primeiro frame encontrado
                    
                    # Heurística para sincronizar o index após o seek
                    if frame_idx == 0 and start_frame > 0:
                        # Estima o index inicial baseado no PTS
                        if av_frame.pts is not None:
                            frame_idx = int(round(float(av_frame.pts * time_base) * self.fps))
                    
                    if frame_idx < start_frame:
                        frame_idx += 1
                        continue
                    
                    if frame_idx > end_frame:
                        export_container.close()
                        return
                    
                    img = av_frame.to_ndarray(format='bgr24')
                    
                    # Obtém tipo de frame
                    pt = av_frame.pict_type
                    pt_str = PICT_TYPE_MAP.get(pt, str(pt)) if isinstance(pt, int) else (str(pt) if pt else '?')
                    
                    decoded = DecodedFrame(
                        index=frame_idx,
                        pts=av_frame.pts if av_frame.pts is not None else 0,
                        time_base=time_base,
                        frame=img,
                        pict_type=pt_str
                    )
                    
                    yield decoded
                    frame_idx += 1
            
            export_container.close()
            
        except Exception as e:
            logger.error(f"Erro durante exportação de frames: {e}")
            raise


def format_timestamp(seconds: float) -> str:
    """
    Formata segundos como HH:MM:SS.SSS.
    
    Args:
        seconds: Tempo em segundos
    
    Returns:
        String formatada como "00:01:23.456"
    """
    seconds = max(0, seconds)
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
