from pathlib import Path
import sys
import numpy as np
import cv2

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers

from dataset_path import PATH_SAIDA

# ============================ CONSTANTES ============================
# Diretório com as janelas recortadas por segmentacao.py
DIRETORIO_JANELAS = Path(PATH_SAIDA) / 'janelas'

# Morfologia vertical (remoção de ruído)
KERNEL_VERTICAL = (120, 1)        # Formato do kernel (altura, largura)
ITERACOES_MORFOLOGIA = 10         # N iterações aplicadas de uma vez
LIMIAR_RUIDO = 5                # Limiar interno de limpeza (THRESH_TOZERO)

# Classificação por energia
PERCENTUAL_ENERGIA = 0.80        # X = % da energia máxima global das janelas

# Exibição
EXIBIR_JANELAS = True            # Mostra cada janela individualmente rotulada
MOSTRAR_VISAO_GERAL = True       # Mostra mosaico com todas as janelas


def _carregar_janelas(diretorio: Path = DIRETORIO_JANELAS) -> list:
    """
        Lê as imagens .png do diretório de janelas, ordenadas numericamente.

        Retorna lista de (nome_arquivo, imagem_em_cinza).
    """
    diretorio = Path(diretorio)

    if not diretorio.exists():
        raise FileNotFoundError(f"Diretório de janelas não encontrado: {diretorio}")

    arquivos = sorted(diretorio.glob('*.png'), key=lambda p: int(p.stem.split('_')[-1]))

    if not arquivos:
        raise FileNotFoundError(f"Nenhuma janela (.png) encontrada em {diretorio}")

    janelas = []

    for arquivo in arquivos:
        imagem = cv2.imread(str(arquivo), cv2.IMREAD_GRAYSCALE)
        if imagem is not None:
            janelas.append((arquivo.name, imagem))

    return janelas


def _aplicar_morfologia_vertical(imagem: np.ndarray, kernel: tuple = KERNEL_VERTICAL, iteracoes: int = ITERACOES_MORFOLOGIA) -> np.ndarray:
    """
        Aplica N iterações de abertura morfológica vertical,
        subtraindo o ruído de fundo em cada iteração.
    """
    kernel_v = np.ones(kernel, np.uint8)

    for _ in range(iteracoes):
        ruido_fundo = cv2.morphologyEx(imagem, cv2.MORPH_OPEN, kernel_v)
        imagem = cv2.subtract(imagem, ruido_fundo)
        _, imagem = cv2.threshold(imagem, LIMIAR_RUIDO, 255, cv2.THRESH_TOZERO)

    return imagem


def _energia_janela(imagem: np.ndarray) -> float:
    """
        Energia da janela = soma de todos os pixels.
    """
    return float(np.sum(imagem))


def _classificar_janelas(janelas: list, percentual: float = PERCENTUAL_ENERGIA):
    """
        Aplica as N iterações de morfologia em cada janela, calcula a energia final
        e define o threshold X como um percentual da energia máxima global.

        Retorna (resultados, threshold_x), onde resultados é uma lista de
        (nome, imagem_limpa, energia, status) com status 'MANTIDA' ou 'REMOVIDA'.
    """
    limpas = [(nome, _aplicar_morfologia_vertical(imagem)) for nome, imagem in janelas]

    energias = [_energia_janela(imagem) for _, imagem in limpas]

    energia_maxima = max(energias) if energias else 0.0
    threshold_x = percentual * energia_maxima

    resultados = [
        (nome, imagem, energia, 'MANTIDA' if energia >= threshold_x else 'REMOVIDA')
        for (nome, imagem), energia in zip(limpas, energias)
    ]

    return resultados, threshold_x


def _exibir_janela_rotulada(imagem: np.ndarray, titulo: str, status: str, energia: float, threshold_x: float):
    """
        Mostra a janela individual com overlay de texto (status + energia + limiar).
    """
    colorida = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)

    cor = (0, 200, 0) if status == 'MANTIDA' else (0, 0, 255)
    texto = f"{status} | E={energia:.0f} | X={threshold_x:.0f}"

    cv2.putText(colorida, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)

    helpers._exibir_imagem(colorida, titulo)


def _exibir_visao_geral(resultados: list):
    """
        Monta um mosaico com todas as janelas rotuladas e exibe em uma única janela.
    """
    if not resultados:
        return

    largura_mini = 160
    altura_mini = 100
    colunas = 4

    n = len(resultados)
    linhas = int(np.ceil(n / colunas))

    mosaico = np.zeros((linhas * altura_mini, colunas * largura_mini, 3), dtype=np.uint8)

    for i, (nome, imagem_limpa, energia, status) in enumerate(resultados):
        mini = cv2.resize(imagem_limpa, (largura_mini, altura_mini))
        colorida = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)

        cor = (0, 200, 0) if status == 'MANTIDA' else (0, 0, 255)
        cv2.putText(colorida, status, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1)

        linha = (i // colunas) * altura_mini
        coluna = (i % colunas) * largura_mini

        mosaico[linha:linha + altura_mini, coluna:coluna + largura_mini] = colorida

    helpers._exibir_imagem(mosaico, "Visão Geral das Janelas")


if __name__ == "__main__":
    print(f"Carregando janelas de {DIRETORIO_JANELAS}...")

    janelas = _carregar_janelas(DIRETORIO_JANELAS)

    print(f"Total de janelas carregadas: {len(janelas)}")
    print(f"Aplicando {ITERACOES_MORFOLOGIA} iterações de abertura morfológica vertical (kernel {KERNEL_VERTICAL})...")

    resultados, threshold_x = _classificar_janelas(janelas)

    print(f"Threshold X ({PERCENTUAL_ENERGIA * 100:.0f}% da energia máxima): {threshold_x:.0f}")
    print()
    print(f"{'Janela':<20} {'Energia':<12} {'Status':<10}")
    print("-" * 46)

    for nome, _, energia, status in resultados:
        print(f"{nome:<20} {energia:<12.0f} {status:<10}")

    mantidas = sum(1 for _, _, _, status in resultados if status == 'MANTIDA')
    removidas = len(resultados) - mantidas

    print()
    print(f"Total: {len(resultados)} janelas | Mantidas: {mantidas} | Removidas: {removidas}")

    if EXIBIR_JANELAS:
        for i, (nome, imagem_limpa, energia, status) in enumerate(resultados):
            _exibir_janela_rotulada(imagem_limpa, f"Janela {i} - {nome}", status, energia, threshold_x)

    if MOSTRAR_VISAO_GERAL:
        _exibir_visao_geral(resultados)