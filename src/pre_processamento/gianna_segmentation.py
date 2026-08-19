from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks
import scipy.ndimage

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

# ============================ CONSTANTES ============================
SIGMA_HISTOGRAMA = 2          # Suavização gaussiana dos histogramas
CONSTANTE_TRESHOLD = 5        # Peso na equação de limiar de Giannakopoulos


def _aplicar_decaimento_suave(imagem_cinza: np.ndarray, peso_minimo: float = 0.1, inicio_queda: float = 0.80) -> np.ndarray:
    """
    Aplica um decaimento linear apenas na porção final (base) da imagem.
    O topo da imagem até o 'inicio_queda' mantém 100% da energia (1.0).
    A partir desse ponto, cai gradativamente até 'peso_minimo'.
    """
    altura = imagem_cinza.shape[0]
    
    # 1. Cria um vetor inicial onde todas as linhas têm peso 1.0 (Intacto)
    pesos = np.ones(altura)
    
    # 2. Calcula em qual pixel o decaimento deve começar
    linha_corte = int(altura * inicio_queda)
    tamanho_queda = altura - linha_corte
    
    # 3. Aplica a rampa de queda apenas na fatia final do vetor
    if tamanho_queda > 0:
        pesos[linha_corte:] = np.linspace(1.0, peso_minimo, tamanho_queda)
    
    # 4. Adiciona a dimensão extra e multiplica pela imagem
    pesos_coluna = pesos[:, None]
    
    return imagem_cinza.astype(np.float64) * pesos_coluna

def _equacao_gianna(m1: float, m2: float) -> float:
    """
        Limiar de Giannakopoulos com base nos dois máximos do histograma.
    """
    return ((CONSTANTE_TRESHOLD * m1) + m2) / (CONSTANTE_TRESHOLD + 1)


def _energia_colunas(imagem: np.ndarray) -> np.ndarray:
    """
        Soma dos pixels de cada coluna da imagem (análogo à energia por quadro).
    """
    return np.sum(imagem, axis=0)


def _centroide_colunas(imagem: np.ndarray) -> np.ndarray:
    """
        Centroide de frequência por coluna: média ponderada do índice de linha
        (eixo de frequência). Colunas totalmente pretas recebem centroide 0.
    """
    imagem_float = imagem.astype(np.float64)

    frequencias = np.arange(imagem.shape[0])[:, None]

    numerador = np.sum(frequencias * imagem_float, axis=0)
    denominador = np.sum(imagem_float, axis=0)

    centroides = np.divide(
        numerador,
        denominador,
        out=np.zeros_like(numerador),
        where=denominador > 0
    )

    return centroides


def _limiar_do_histograma(vetor: np.ndarray) -> float:
    """
        Calcula o limiar do método de Giannakopoulos para um vetor de características:
        histograma (regra de Freedman-Diaconis), suavização gaussiana, picos e equação.

        Guardas: se não houver picos (vetor constante/todo zero), retorna 0.0.
    """
    valores_hist, limites_bins = np.histogram(vetor, bins='fd')

    hist_suavizado = scipy.ndimage.gaussian_filter1d(valores_hist, sigma=SIGMA_HISTOGRAMA)

    indices_picos, propriedades = find_peaks(hist_suavizado, height=0)

    if len(indices_picos) == 0:
        return 0.0

    indices_picos_altos = np.argsort(propriedades['peak_heights'])[::-1]

    posicoes_dos_picos = indices_picos[indices_picos_altos[:2]]

    centros_dos_bins = (limites_bins[:-1] + limites_bins[1:]) / 2

    m1 = centros_dos_bins[posicoes_dos_picos[0]]
    m2 = centros_dos_bins[posicoes_dos_picos[1]] if len(posicoes_dos_picos) > 1 else m1

    return _equacao_gianna(m1, m2)


def calcular_limite_energia(vetor_energias: np.ndarray) -> float:
    """
        Limiar L1 de energia pelo método de Giannakopoulos.
    """
    return _limiar_do_histograma(vetor_energias)


def calcular_limite_centroide(vetor_centroides: np.ndarray) -> float:
    """
        Limiar L2 de centroide pelo método de Giannakopoulos.
    """
    return _limiar_do_histograma(vetor_centroides)


def calcular_limiares_globais(imagem: np.ndarray):
    """
        Calcula os limiares globais de Giannakopoulos sobre a imagem inteira
        (a imagem original final cinza), uma única vez.

        Retorna (limite_energia, limite_centroide).
    """
    energias = _energia_colunas(imagem)
    centroides = _centroide_colunas(imagem)

    limite_energia = calcular_limite_energia(energias)
    limite_centroide = calcular_limite_centroide(centroides)

    return limite_energia, limite_centroide


def classificar_janela(imagem_janela: np.ndarray, limite_energia: float, limite_centroide: float) -> bool:
    """
        Classifica uma janela pelos limiares globais de Giannakopoulos,
        sem modificar a imagem.

        Retorna True se a média de energia por coluna > limite_energia
        E a média de centroide por coluna > limite_centroide.
    """
    energia_media = float(np.mean(_energia_colunas(imagem_janela)))

    janela_copia = imagem_janela.copy()

    janela_ponderada = _aplicar_decaimento_suave(janela_copia, peso_minimo=0.1)

    centroide_medio = float(np.mean(_centroide_colunas(janela_ponderada)))

    passou_energia = energia_media > limite_energia
    passou_centroide = centroide_medio > limite_centroide

    return passou_energia or passou_centroide #Segunda condição não precisa necessariamente ser verdadeira, já que o centroide pode ser dominado por ruidos
