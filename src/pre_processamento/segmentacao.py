from pathlib import Path
import sys
import numpy as np
import scipy.signal
import cv2

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers

from dataset_path import PATH_SAIDA

# ============================ CONSTANTES ============================
# Parâmetros de detecção de picos de energia (soma das colunas da máscara)
DISTANCIA_PICOS = 125          # Distância mínima (em pixels) entre picos
PERCENTUAL_ALTURA = 0.65       # Altura mínima do pico = % do valor máximo de energia

# Tamanho de cada janela de recorte em relação ao pico (em pixels)
PIXELS_ESQ = 62
PIXELS_DIR = 63

# Imagem de entrada e máscara
CAMINHO_IMAGEM = Path(PATH_SAIDA) / 'mel_spectrograma.png'
LIMIAR_MASCARA = 10

# Controle de exibição
MOSTRAR_IMAGEM = True

# Recorte e salvamento das janelas
DIRETORIO_JANELAS = Path(PATH_SAIDA) / 'janelas'
SALVAR_JANELAS = True
NOME_BASE_JANELA = 'janela'
CAMINHO_IMAGEM_COLORIDA = Path(PATH_SAIDA) / 'mel_spectrograma.png'


def _somar_colunas(mascara: np.ndarray) -> np.ndarray:
    """
        Soma as colunas da máscara binária, retornando um vetor de energia por coluna.
    """
    return np.sum(mascara, axis=0)


def _encontrar_picos(somas: np.ndarray):
    """
        Descobre os picos de energia do vetor de somas de colunas.

        Retorna (picos, propriedades) — ver scipy.signal.find_peaks.
    """
    altura_minima = PERCENTUAL_ALTURA * np.max(somas)

    picos, propriedades = scipy.signal.find_peaks(
        somas,
        distance=DISTANCIA_PICOS,
        height=altura_minima
    )

    return picos, propriedades


def _calcular_janelas(picos: np.ndarray, largura: int) -> list:
    """
        Para cada pico, calcula a janela de recorte [pico - PIXELS_ESQ, pico + PIXELS_DIR],
        limitada às bordas da imagem.
    """
    janelas = []

    for pico in picos:
        esquerda = max(0, int(pico) - PIXELS_ESQ)
        direita = min(largura - 1, int(pico) + PIXELS_DIR)
        janelas.append((esquerda, direita))

    return janelas


def segmentar_janelas(imagem_segmentacao: np.ndarray):
    """
        Orquestra a segmentação sobre a imagem já filtrada (bitwise),
        calculando picos de energia e janelas de recorte.

        Retorna (somas, picos, janelas, propriedades_dos_picos).
    """
    somas = _somar_colunas(imagem_segmentacao)

    picos, propriedades = _encontrar_picos(somas)

    janelas = _calcular_janelas(picos, imagem_segmentacao.shape[1])

    return somas, picos, janelas, propriedades


def _marcar_janelas(imagem: np.ndarray, janelas: list) -> np.ndarray:
    """
        Desenha linhas verticais nas bordas de cada janela de recorte:
        verde = borda esquerda, vermelho = borda direita.
    """
    colorida = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)

    altura, largura = imagem.shape

    for esquerda, direita in janelas:
        cv2.line(colorida, (esquerda, 0), (esquerda, altura - 1), (0, 255, 0), 2)
        cv2.line(colorida, (direita, 0), (direita, altura - 1), (0, 0, 255), 2)

    return colorida


def recortar_janelas(imagem_filtrada_cinza: np.ndarray, janelas: list) -> list:
    """
        Recorta cada janela da imagem em tons de cinza e devolve em memória.

        Retorna lista de (nome, recorte) — nome no formato janela_{i}.
    """
    recortes = []

    for i, (esquerda, direita) in enumerate(janelas):
        recorte = imagem_filtrada_cinza[:, esquerda:direita + 1].copy()
        recortes.append((f"{NOME_BASE_JANELA}_{i}", recorte))

    return recortes


def recortar_e_salvar_janelas(imagem_filtrada_cinza: np.ndarray, janelas: list, diretorio: Path = DIRETORIO_JANELAS) -> list:
    """
        Recorta cada janela da imagem colorida filtrada (convertida para cinza),
        sobrescrevendo o diretório anterior, e salva como janela_{i}.png.

        Retorna a lista de caminhos salvos.
    """
    diretorio = helpers._limpar_e_garantir_diretorio(diretorio)

    caminhos = []

    for i, (esquerda, direita) in enumerate(janelas):
        recorte = imagem_filtrada_cinza[:, esquerda:direita + 1].copy()

        caminho = diretorio / f"{NOME_BASE_JANELA}_{i}.png"
        cv2.imwrite(str(caminho), recorte)

        caminhos.append(caminho)

    return caminhos


if __name__ == "__main__":
    print(f"Carregando imagem de entrada: {CAMINHO_IMAGEM}")

    imagem_cinza = helpers._carregar_imagem_cinza(CAMINHO_IMAGEM)

    print("Gerando máscara binária...")
    mascara = helpers._criar_mascara_binaria(imagem_cinza, LIMIAR_MASCARA)

    print("Aplicando máscara bitwise na imagem colorida original...")
    imagem_filtrada_cinza = helpers._aplicar_mascara_colorida(mascara, str(CAMINHO_IMAGEM_COLORIDA))

    somas, picos, janelas, _ = segmentar_janelas(imagem_filtrada_cinza)

    print(f"Energia máxima por coluna: {np.max(somas)}")
    print(f"Altura mínima para pico ({PERCENTUAL_ALTURA * 100:.0f}% do máximo): {PERCENTUAL_ALTURA * np.max(somas)}")
    print(f"Total de picos encontrados: {len(picos)}")

    for i, (pico, janela) in enumerate(zip(picos, janelas)):
        print(f"  Pico {i + 1}: coluna {pico} | janela de recorte: colunas {janela[0]} a {janela[1]}")

    if SALVAR_JANELAS:
        print(f"Salvando {len(janelas)} janelas de recorte em {DIRETORIO_JANELAS}...")
        caminhos_salvos = recortar_e_salvar_janelas(imagem_filtrada_cinza, janelas)
        for caminho in caminhos_salvos:
            print(f"  Salvo: {caminho}")

    print("Marcando janelas de recorte na imagem...")
    imagem_marcada = _marcar_janelas(imagem_filtrada_cinza, janelas)

    if MOSTRAR_IMAGEM:
        helpers._exibir_imagem(imagem_marcada, "Janelas de Recorte")