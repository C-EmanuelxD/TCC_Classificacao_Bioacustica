import numpy as np
from skimage.feature import local_binary_pattern

# ============================ PARÂMETROS ============================
RAIO = 3
PONTOS = 8 * RAIO            # P = 24
METODO = 'uniform'           # uniforme e invariante à rotação -> P + 2 bins
NORMALIZAR_HISTOGRAMA = False


def extrair_lbp(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        Extrai o histograma LBP da imagem uint8.
        Com METODO='uniform' os rótulos vão de 0 a P+1 -> P + 2 bins.
    """
    n_bins = PONTOS + 2

    lbp = local_binary_pattern(imagem_uint8, P=PONTOS, R=RAIO, method=METODO)

    histograma = np.bincount(lbp.astype(np.int64).ravel(), minlength=n_bins)[:n_bins]

    if NORMALIZAR_HISTOGRAMA:
        soma = histograma.sum()
        if soma > 0:
            histograma = histograma / soma

    return histograma.astype(np.float64)


def nome_colunas_lbp() -> list:
    """
        Nomes das colunas na mesma ordem do vetor retornado por extrair_lbp.
    """
    return [f'lbp_{i}' for i in range(PONTOS + 2)]
