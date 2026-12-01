import os
from pathlib import Path
import scipy
import librosa
import numpy as np
import cv2
import shutil

# ============================================================================
# Detecção de ambiente headless (servidor/SSH sem display gráfico).
# No Linux sem DISPLAY/WAYLAND_DISPLAY, desliga janelas (cv2/plt) e usa o
# backend 'Agg' do matplotlib. No Windows mantém o comportamento visual.
# ============================================================================
SEM_DISPLAY = os.name != 'nt' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))

if SEM_DISPLAY:
    # MPLBACKEND garante o backend 'Agg' mesmo se outro módulo importar
    # matplotlib.pyplot antes de helpers (o env var vale a partir da importação).
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import random as rand
import soundfile as sf

from dataset_path import PATH_SAIDA

SAIDA_TESTE = Path(PATH_SAIDA)

#Em Hertz
SR_PADRAO = 32000

LIMITE_MIN_FREQ = 0
LIMITE_MAX_FREQ = 15999

#Em segunodos
TEMPO_PADRAO_AUDIO = 40

# Duração (s) do fade-in/fade-out aplicado antes do np.tile (evita artefatos de emenda)
TAPER_SEG = 0.05

# Quando True, o pipeline não abre/aguarda janelas (headless).
# Por padrão acompanha o ambiente: sem display => headless.
MODO_NAO_BLOQUEANTE = SEM_DISPLAY

def _aplicar_taper(audio: np.array, taper_seg: float = TAPER_SEG, sr: int = SR_PADRAO) -> np.array:
    """
        Aplica um fade-in (início) e fade-out (fim) no áudio com cosseno elevado
        (sin²/cos²), suavizando as bordas para que, ao repetir o áudio com
        np.tile, as emendas fiquem contínuas (sem clique) e a amplitude do
        miolo seja mantida.

        n é limitado à metade do comprimento para evitar sobreposição dos dois
        fades em áudios muito curtos. Preserva o dtype do áudio.
    """
    n = int(taper_seg * sr)
    n = min(n, len(audio) // 2)

    if n <= 0:
        return audio.copy()

    janela = np.ones(len(audio), dtype=audio.dtype)

    # fade-in: 0 -> 1 (sin²)
    janela[:n] = np.sin(np.linspace(0.0, np.pi / 2, n)) ** 2

    # fade-out: 1 -> 0 (cos²)
    janela[-n:] = np.cos(np.linspace(0.0, np.pi / 2, n)) ** 2

    return audio * janela


def _padronizar_tempo_audio(audio: np.array) -> np.array:

    """
        Entra com o vetor de áudio e sai com o vetor de áudio padronizado a 40 segundos.
    """

    target_samples = int(TEMPO_PADRAO_AUDIO * SR_PADRAO)

    if len(audio) >= target_samples:
        return audio[:target_samples]

    # Aplica taper antes de repetir, para suavizar as emendas do np.tile
    audio_taper = _aplicar_taper(audio)

    repeticoes = int(np.ceil(target_samples / len(audio_taper)))
    return np.tile(audio_taper, repeticoes)[:target_samples]


def _exibir_e_salvar(spec, title="Spectrogram", path=SAIDA_TESTE):
    """
        Exibe os espectrogramas e os salva em uma pasta padrão
    """
    plt.figure(figsize=(10,4))

    librosa.display.specshow(spec, cmap="magma")

    plt.savefig(f"{str(path)}/{title}.png", dpi=300, bbox_inches="tight", pad_inches=0)
    plt.tight_layout()

    if not MODO_NAO_BLOQUEANTE:
        plt.show()
    plt.close()

    print(f"{title} Salvo com sucesso em {path}!")


def _carregar_imagem_cinza(caminho: str) -> np.ndarray:
    """
        Carrega uma imagem em tons de cinza.
    """
    imagem = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if imagem is None:
        raise ValueError(f"Imagem não encontrada: {caminho}")
    return imagem


def _criar_mascara_binaria(imagem_cinza: np.ndarray, limiar: int = 0) -> np.ndarray:
    """
        Remove o fundo por subtração de mediana (frequência e tempo) e
        retorna uma máscara binária estrita (0 ou 255).
    """
    img_float = np.float32(imagem_cinza)

    fundo_frequencia = np.median(img_float, axis=1, keepdims=True)
    img_sem_fundo_freq = img_float - fundo_frequencia
    img_sem_fundo_freq[img_sem_fundo_freq < 0] = 0

    fundo_tempo = np.median(img_sem_fundo_freq, axis=0, keepdims=True)
    img_limpa = img_sem_fundo_freq - fundo_tempo
    img_limpa[img_limpa < 0] = 0

    img_final = np.uint8(img_limpa)
    _, img_final = cv2.threshold(img_final, limiar, 255, cv2.THRESH_TOZERO)

    _, mascara_binaria = cv2.threshold(img_final, 0, 255, cv2.THRESH_BINARY)

    return mascara_binaria


def _exibir_multiplas(imagens: dict):
    """
        Exibe um conjunto de imagens em janelas modais (cv2).

        Se MODO_NAO_BLOQUEANTE estiver ativo, não abre nenhuma janela.
        imagens: dict {titulo: imagem}.
    """
    if MODO_NAO_BLOQUEANTE:
        return

    for titulo, imagem in imagens.items():
        cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(titulo, 800, 600)
        cv2.imshow(titulo, imagem)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _exibir_imagem(imagem: np.ndarray, titulo: str = "Imagem"):
    """
        Exibe uma imagem em uma janela modal (cv2).
    """
    _exibir_multiplas({titulo: imagem})


def _limpar_e_garantir_diretorio(caminho: Path) -> Path:
    """
        Garante que o diretório exista e esteja vazio,
        apagando todo o conteúdo anterior (sobrescrita).
    """
    caminho = Path(caminho)

    if caminho.exists():
        shutil.rmtree(caminho)

    caminho.mkdir(parents=True, exist_ok=True)

    return caminho


def _aplicar_mascara_colorida(imagem_cinza: np.ndarray, caminho_imagem_colorida: str) -> np.ndarray:
    """
        Carrega a imagem colorida original (BGR), aplica a máscara binária
        derivada de imagem_cinza via cv2.bitwise_and e devolve o resultado
        convertido para tons de cinza (uint8, 2D).
    """
    img_colorida = cv2.imread(caminho_imagem_colorida, cv2.IMREAD_COLOR)
    if img_colorida is None:
        raise ValueError(f"Imagem colorida não encontrada: {caminho_imagem_colorida}")

    altura_col, largura_col = img_colorida.shape[:2]
    altura_masc, largura_masc = imagem_cinza.shape

    # 4. Transforma em máscara binária estrita
    _, mascara_binaria = cv2.threshold(imagem_cinza, 0, 255, cv2.THRESH_BINARY)

    # 5. Se os shapes forem diferentes, redimensiona a MÁSCARA
    if (altura_col, largura_col) != (altura_masc, largura_masc):
        mascara_binaria = cv2.resize(mascara_binaria, (largura_col, altura_col), interpolation=cv2.INTER_NEAREST)

    # 6. Aplica o 'AND' lógico
    img_filtrada = cv2.bitwise_and(img_colorida, img_colorida, mask=mascara_binaria)

    kernel_dilatacao = np.ones((3, 3), np.uint8)
    mascara_binaria = cv2.dilate(mascara_binaria, kernel_dilatacao, iterations=1)

    img_filtrada = cv2.bitwise_and(img_colorida, img_colorida, mask=mascara_binaria)

    return cv2.cvtColor(img_filtrada, cv2.COLOR_BGR2GRAY)