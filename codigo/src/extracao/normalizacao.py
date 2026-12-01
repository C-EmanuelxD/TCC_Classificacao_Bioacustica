from pathlib import Path
import sys
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_EXTRACAO
import extracao.extrator as extrator

# ============================ PARÂMETROS ============================
NOME_SCALER = 'scaler.joblib'


def _listar_vetores(diretorio):
    """
        Retorna (arquivos, matriz, chaves_preservar) — carrega o vetor de cada
        .npz e guarda o restante (nomes, rotulo, audio) para reescrever o arquivo.
    """
    arquivos = sorted(Path(diretorio).glob('*.npz'))

    if not arquivos:
        raise FileNotFoundError(f"Nenhum .npz encontrado em {diretorio}")

    matriz = []
    metadados = []

    for arquivo in arquivos:
        with np.load(arquivo, allow_pickle=True) as dados:
            vetor = dados['vetor'].astype(np.float64)
            matriz.append(vetor)

            extra = {k: dados[k] for k in dados.files if k != 'vetor'}
            metadados.append(extra)

    return arquivos, np.array(matriz), metadados


def ajustar_e_normalizar(diretorio=PATH_SAIDA_EXTRACAO):
    """
        Fita o StandardScaler (Z-score) sobre todos os vetores de características
        de um diretório e reescreve cada .npz com o vetor normalizado (substitui
        o bruto). Persiste o scaler em <diretorio>/scaler.joblib.
    """
    diretorio = Path(diretorio)
    arquivos, matriz, metadados = _listar_vetores(diretorio)

    if matriz.shape[0] < 2:
        raise ValueError(
            f"Normalização entre amostras exige >= 2 vetores "
            f"(encontrados: {matriz.shape[0]}). Acumule mais extrações primeiro."
        )

    scaler = StandardScaler()
    matriz_normalizada = scaler.fit_transform(matriz).astype(np.float32)

    print(f"[Descritores] {extrator.resumo_descritores()}")
    print(f"Normalizando {len(arquivos)} vetores | shape={matriz.shape}")

    for arquivo, vetor_norm, extra in zip(arquivos, matriz_normalizada, metadados):
        with np.load(arquivo, allow_pickle=True) as dados:
            conteudo = {k: dados[k] for k in dados.files if k != 'vetor'}
        conteudo['vetor'] = vetor_norm
        np.savez_compressed(arquivo, **conteudo)

    caminho_scaler = diretorio / NOME_SCALER
    joblib.dump(scaler, caminho_scaler)
    print(f"Scaler salvo em {caminho_scaler}")

    return scaler


def carregar_scaler(diretorio=PATH_SAIDA_EXTRACAO):
    """
        Carrega o scaler salvo (ou None se não existir).
    """
    caminho_scaler = Path(diretorio) / NOME_SCALER

    if not caminho_scaler.exists():
        return None

    return joblib.load(caminho_scaler)


def normalizar_vetor(vetor, scaler) -> np.ndarray:
    """
        Aplica o scaler a um único vetor (Z-score) -> (vetor - media) / escala.
    """
    vetor_2d = np.asarray(vetor, dtype=np.float64).reshape(1, -1)
    return scaler.transform(vetor_2d).reshape(-1).astype(np.float32)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    print(f"Normalizando vetores de {PATH_SAIDA_EXTRACAO}...")
    scaler = ajustar_e_normalizar(PATH_SAIDA_EXTRACAO)

    if scaler is not None:
        print("Normalização concluída. Vetores reescritos (apenas normalizados).")