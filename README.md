# Visualizador Forense de Vídeo

[![GitHub](https://img.shields.io/badge/GitHub-Repo-black)](https://github.com/demusis/analise_video)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PySide6](https://img.shields.io/badge/GUI-PySide6-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

Uma aplicação desktop profissional para análise forense de vídeo com navegação passo-a-passo, filtros de imagem forenses, sobreposição de timestamp configurável e exportação baseada em FFmpeg.

## Funcionalidades

### Navegação de Vídeo
- **Avanço quadro-a-quadro preciso** (Setas Esquerda/Direita)
- **Play/Pause** (Barra de Espaço)
- **Cache de frames** para navegação fluida em ambas as direções
- **Timestamps baseados em PTS** para precisão temporal (HH:MM:SS.SSS)
- **Visualização de Tipo de Frame** (I, P, B) na barra de status

### Filtros Forenses
- **Histograma (Percentil)**: Realce de contraste cortando sombras/luzes
- **CLAHE**: Equalização de Histograma Adaptativa Limitada por Contraste
- **Retinex Multi-Escala (MSR)**: Compressão de alcance dinâmico e realce de detalhes
- **Balanço de Branco (Mundo Cinza)**: Correção de color cast
- **Visualização de Macroblocos**: Exibição de vetores de movimento e tipos de blocos

### Sobreposição de Timestamp
- Fonte (TTF ou sistema), tamanho e cor configuráveis
- **Tamanho Sugerido**: Ajuste automático para 3.5% da altura (legível em impressão)
- Posição ajustável via diálogo ou **arrastando na pré-visualização**
- Fundo semitransparente para legibilidade
- Formato: HH:MM:SS.SSS (precisão de milissegundos)

### Opções de Exportação
- **MP4 (H.264)**: Saída comprimida padrão
- **MKV (FFV1 Lossless)**: Preservação forense sem perdas (Lossless)
- Barra de progresso com percentual e opção de cancelamento

### Captura de Frame
- **Ctrl+Enter**: Salva frame atual como PNG
- **Organização Automática**: Cria um subdiretório com o nome do vídeo
- **Nomenclatura Padronizada**: `NomeVideo_FrameNum_HH-MM-SS.SSS.png`
- Preserva todos os filtros e análises aplicados na imagem salva

## Instalação

### Requisitos
- Windows 10/11 x64
- Python 3.10 ou superior
- FFmpeg (para funcionalidade de exportação)

### Configuração de Desenvolvimento

1. **Clone ou baixe o projeto**

2. **Crie o ambiente virtual e instale dependências**:
   ```powershell
   cd "caminho\para\analise_video"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Instale o FFmpeg** (necessário para exportar):
   - Baixe em [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/) (versão essentials)
   - Extraia `ffmpeg.exe` e `ffprobe.exe`
   - Coloque-os em `app/resources/bin/`

4. **Execute a aplicação**:
   ```powershell
   python -m app.main
   ```

### Criando o Executável

Execute o script de build:
```powershell
.\build_windows.ps1
```

O executável será criado em `dist/VideoForensicsViewer.exe`.

#### Opções de Build
- `-CleanBuild`: Remove artefatos de builds anteriores antes de compilar
- `-SkipVenv`: Usa o Python do sistema em vez de criar um ambiente virtual

## Uso

### Abrindo um Vídeo
- **Arquivo > Abrir Vídeo** ou **Ctrl+O**
- Formatos suportados: MP4, AVI, MKV, MOV, WMV, FLV, WebM

### Navegação
| Ação | Atalho |
|--------|----------|
| Play/Stop | Espaço |
| Frame Anterior | ← (Seta Esquerda) |
| Próximo Frame | → (Seta Direita) |
| Capturar Frame | Ctrl+Enter |

### Aplicando Filtros
1. Vá ao menu **Filtros**
2. Selecione um filtro (Histograma, CLAHE, Retinex, etc.)
3. Configure os parâmetros ou habilite
4. A pré-visualização atualiza imediatamente

### Adicionando Timestamp
1. Vá em **Ferramentas > Sobreposição de Timestamp**
2. Configure fonte, tamanho, cor
3. Use o botão **"Sugerir"** para tamanho ideal
4. Marque **Habilitado** e clique em **OK**
5. **Arraste o timestamp** na tela para reposicionar

### Exportando
1. Vá em **Arquivo > Exportar Vídeo** ou **Ctrl+E**
2. Selecione formato (MP4 ou MKV Lossless)
3. Defina o caminho de saída
4. Aguarde a conclusão (barra de progresso indica status)

## Estrutura do Projeto

```
analise_video/
├── app/
│   ├── __init__.py
│   ├── main.py              # Ponto de entrada
│   ├── ui_mainwindow.py     # Interface principal
│   ├── video_engine.py      # Decodificador PyAV com cache
│   ├── filters.py           # Filtros de imagem
│   ├── overlay.py           # Renderização de texto
│   ├── processing_pipeline.py  # Pipeline de filtros
│   ├── export_ffmpeg.py     # Exportação FFmpeg
│   ├── ffmpeg_tools.py      # Utilitários FFmpeg
│   └── resources/
│       ├── icons/           # Ícones
│       └── bin/             # Binários FFmpeg (usuário fornece)
├── requirements.txt
├── video_forensics.spec     # Configuração PyInstaller
├── build_windows.ps1        # Script de build
└── README.md
```

## Notas Técnicas

### Frame Rate Variável (VFR)
- Timestamps são derivados do PTS (Presentation Time Stamp), garantindo precisão.
- Índices de frames são sequenciais e podem não corresponder a intervalos de tempo constantes em vídeos VFR.

### Cache de Frames
- A aplicação mantém um cache de ±30 frames para navegação fluida.
- Navegação "para trás" (rewind) redecodifica a partir do keyframe anterior mais próximo.

## Solução de Problemas

### Erro "FFmpeg não encontrado"
- Certifique-se de que `ffmpeg.exe` e `ffprobe.exe` estão em `app/resources/bin/`.

### Vídeo não abre
- Verifique se o arquivo não está corrompido.
- Verifique o log em `app.log` (pasta AppData/VideoForensicsViewer ou local).

### Exportação Falha
- Verifique espaço em disco.
- Se travar, verifique se há erros no log.

## Licença

Este projeto é fornecido para fins de análise forense. Use com responsabilidade e de acordo com as leis aplicáveis.

## Dependências

- [PySide6](https://doc.qt.io/qtforpython/)
- [PyAV](https://github.com/PyAV-Org/PyAV)
- [OpenCV](https://opencv.org/)
- [NumPy](https://numpy.org/)
- [Pillow](https://pillow.readthedocs.io/)
- [PyInstaller](https://pyinstaller.org/)
