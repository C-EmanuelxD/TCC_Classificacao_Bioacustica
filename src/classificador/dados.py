from pathlib import Path
import sys
import numpy as np
from sklearn.preprocessing import LabelEncoder

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_EXTRACAO

# ============================ PARÂMETROS ============================
MIN_AMOSTRAS_POR_CLASSE = 20


def carregar_dados(diretorio=PATH_SAIDA_EXTRACAO):
    """
        Carrega os vetores de características de dataset_extracao/*.npz.

        Retorna (X, y, nomes, encoder):
        - X: np.ndarray (N, n_features) com os vetores;
        - y: np.ndarray (N,) com rótulos codificados (int);
        - nomes: list de str com os nomes das características;
        - encoder: LabelEncoder (y_original = encoder.inverse_transform(y)).
    """
    arquivos = sorted(Path(diretorio).glob('*.npz'))

    if not arquivos:
        raise FileNotFoundError(f"Nenhum .npz encontrado em {diretorio}")

    vetores = []
    rotulos = []
    nomes = None

    for arquivo in arquivos:
        with np.load(arquivo, allow_pickle=True) as dados:
            vetores.append(dados['vetor'].astype(np.float32))
            rotulos.append(str(dados['rotulo']))
            if nomes is None:
                nomes = [str(n) for n in dados['nomes']]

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