import numpy as np
from skimage.feature import graycomatrix, graycoprops

# ============================ PARÂMETROS ============================
DISTANCIAS = [1, 3, 5]
ANGULOS_GRAUS = [0, 45, 90, 135]
PROPRIEDADES = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
NIVEIS_CINZA = 256
SIMETRICO = True
NORMALIZADO = True

_ANGULOS_RAD = [np.deg2rad(a) for a in ANGULOS_GRAUS]


def extrair_glcm(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        Extrai as características GLCM da imagem uint8 (0-255):
        PROPRIEDADES x DISTANCIAS x ANGULOS, achatadas em um vetor.
        Ordem: para cada propriedade, para cada distância, para cada ângulo.
    """
    glcm = graycomatrix(
        imagem_uint8,
        distances=DISTANCIAS,
        angles=_ANGULOS_RAD,
        levels=NIVEIS_CINZA,
        symmetric=SIMETRICO,
        normed=NORMALIZADO,
    )

    caracteristicas = [graycoprops(glcm, prop).ravel() for prop in PROPRIEDADES]

    return np.concatenate(caracteristicas).astype(np.float64)


def nome_colunas_glcm() -> list:
    """
        Nomes das colunas na mesma ordem do vetor retornado por extrair_glcm.
    """
    return [
        f'glcm_{prop}_d{dist}_a{ang}'
        for prop in PROPRIEDADES
        for dist in DISTANCIAS
        for ang in ANGULOS_GRAUS
    ]
