from pathlib import Path
import os
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import LabelEncoder

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_EXTRACAO

# ============================ PARÂMETROS ============================
MIN_AMOSTRAS_POR_CLASSE = 20


def _carregar_npz(caminho):
    """
        Lê um único .npz e retorna (vetor, rotulo, nomes).
    """
    with np.load(caminho, allow_pickle=True) as dados:
        return (
            dados['vetor'].astype(np.float32),
            str(dados['rotulo']),
            [str(n) for n in dados['nomes']],
        )


def carregar_dados(diretorio=PATH_SAIDA_EXTRACAO, max_workers=None):
    """
        Carrega os vetores de características de dataset_extracao/*.npz,
        lendo os arquivos em paralelo (ThreadPoolExecutor).

        Retorna (X, y, nomes, encoder):
        - X: np.ndarray (N, n_features) com os vetores;
        - y: np.ndarray (N,) com rótulos codificados (int);
        - nomes: list de str com os nomes das características;
        - encoder: LabelEncoder (y_original = encoder.inverse_transform(y)).
    """
    arquivos = sorted(Path(diretorio).glob('*.npz'))

    if not arquivos:
        raise FileNotFoundError(f"Nenhum .npz encontrado em {diretorio}")

    if max_workers is None:
        max_workers = os.cpu_count()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        resultados = list(executor.map(_carregar_npz, arquivos))

    vetores = [r[0] for r in resultados]
    rotulos = [r[1] for r in resultados]
    nomes = resultados[0][2]

    X = np.array(vetores)
    encoder = LabelEncoder()
    y = encoder.fit_transform(rotulos)

    return X, y, nomes, encoder


def filtrar_classes(X, y, nomes, min_amostras=MIN_AMOSTRAS_POR_CLASSE, encoder=None):
    """
        Remove as classes com menos de `min_amostras` amostras.

        Retorna (X_filtrado, y_filtrado, encoder_atualizado) e imprime as
        classes removidas. O encoder é re-fitado sobre as classes restantes.
    """
    rotulos_originais = encoder.inverse_transform(y) if encoder is not None else y.astype(str)

    contagem = {}
    for rotulo in rotulos_originais:
        contagem[rotulo] = contagem.get(rotulo, 0) + 1

    classes_mantidas = [r for r, n in contagem.items() if n >= min_amostras]
    classes_removidas = [r for r, n in contagem.items() if n < min_amostras]

    if classes_removidas:
        print(f"Classes removidas (<{min_amostras} amostras): {classes_removidas}")

    mascara = np.array([r in classes_mantidas for r in rotulos_originais])

    X_f = X[mascara]
    rotulos_f = np.array([r for r, m in zip(rotulos_originais, mascara) if m])

    novo_encoder = LabelEncoder()
    y_f = novo_encoder.fit_transform(rotulos_f)

    print(f"Amostras: {len(X)} -> {len(X_f)} | Classes: {len(contagem)} -> {len(classes_mantidas)}")

    return X_f, y_f, novo_encoder


def resumo_vetor(nomes) -> str:
    """
        Texto informativo com o tamanho do vetor de características e os
        descritores presentes nos nomes das colunas realmente carregados.
    """
    descritores = sorted({str(n).split('_')[1] for n in nomes})
    return f"Vetor de características: {len(nomes)} ({' + '.join(descritores)})"