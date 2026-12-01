from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import LabelEncoder

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_EXTRACAO, PATH_SAIDA_EXTRACAO_AUDIO

# ============================ PARÂMETROS ============================
MIN_AMOSTRAS_POR_CLASSE = 20

# Subamostragem de labels para o treino:
#   None -> usa todas as labels (comportamento atual).
#   int  -> sorteia N labels (com SUBSAMPLE_SEED) e treina só nelas.
N_LABELS_TREINO = None

# Seed do sorteio de labels (reprodutibilidade entre execuções).
SUBSAMPLE_SEED = 42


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


def subamostrar_labels(X, y, encoder, n_labels=None, seed=SUBSAMPLE_SEED):
    """
        Sorteia `n_labels` classes (seed fixa) e mantém apenas as amostras
        dessas classes, re-ajustando o LabelEncoder.

        Se `n_labels` for None (ou >= total de classes), retorna intacto.
    """
    if n_labels is None:
        return X, y, encoder

    rotulos_originais = encoder.inverse_transform(y)
    unicos = np.unique(rotulos_originais)
    n_labels = min(int(n_labels), len(unicos))

    rng = np.random.default_rng(seed)
    escolhidos = rng.choice(unicos, size=n_labels, replace=False)
    escolhidos_set = set(escolhidos.tolist())

    mascara = np.array([r in escolhidos_set for r in rotulos_originais])

    X_f = X[mascara]
    rotulos_f = rotulos_originais[mascara]

    novo_encoder = LabelEncoder()
    y_f = novo_encoder.fit_transform(rotulos_f)

    print(f"Subamostragem: {n_labels} labels escolhidas de {len(unicos)} (seed={seed}) "
          f"| Amostras: {len(X)} -> {len(X_f)}")
    print(f"  Labels: {sorted(escolhidos.tolist())}")

    return X_f, y_f, novo_encoder


def nome_npz(caminho_relativo) -> str:
    """
        Nome do .npz de uma amostra a partir do `caminho_arq` dos CSVs
        (<rotulo>/<stem>.png) -> '<rotulo>_<stem>.npz'. Convenção comum a
        todos os extratores (main.py, lpq_rlbp.py, extrair_deep_features.py).
    """
    caminho = Path(caminho_relativo)
    return f"{caminho.parent.name}_{caminho.stem}.npz"


def _carregar_npz_csv(caminho_relativo, diretorio: Path):
    """
        Lê o .npz de uma amostra do CSV. Retorna (vetor, nomes) ou None se o
        arquivo não existir (a ausência é reportada em carregar_por_csv).
    """
    caminho = Path(diretorio) / nome_npz(caminho_relativo)
    if not caminho.exists():
        return None

    with np.load(caminho, allow_pickle=True) as dados:
        return dados['vetor'].astype(np.float32), dados['nomes']


def carregar_por_csv(csv_path, diretorio, max_workers=None):
    """
        Carrega os vetores (.npz de `diretorio`) das amostras listadas num CSV
        de split (colunas caminho_arq, rotulo, rotulo_id), PRESERVANDO a ordem
        do CSV (ThreadPoolExecutor.map).

        O rótulo vem da coluna `rotulo_id` do CSV — o MESMO mapeamento para
        todos os modelos do protocolo unificado (sem LabelEncoder local).

        Retorna (X, y, rotulos, caminhos, nomes):
        - X:        np.ndarray (N, n_features) float32;
        - y:        np.ndarray (N,) int64 (rotulo_id);
        - rotulos:  np.ndarray (N,) str (taxon id / primary_label);
        - caminhos: list de str (caminho_arq, chave de junção entre modelos);
        - nomes:    list de str com os nomes das características.

        Lança FileNotFoundError listando exemplos se faltar algum .npz.
    """
    df = pd.read_csv(csv_path, dtype={'rotulo': str})
    caminhos = df['caminho_arq'].tolist()

    if max_workers is None:
        max_workers = min(os.cpu_count() or 1, 14)

    print(f"[dados] Carregando {len(caminhos)} vetores de {diretorio} ({Path(csv_path).name})...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        resultados = list(executor.map(lambda c: _carregar_npz_csv(c, diretorio), caminhos))

    faltando = [c for c, r in zip(caminhos, resultados) if r is None]
    if faltando:
        raise FileNotFoundError(
            f"{len(faltando)} .npz ausentes em {diretorio} (ex.: "
            f"{[nome_npz(c) for c in faltando[:3]]}). Rode a extração correspondente "
            f"ou regenere os folds (gerar_folds.py checa a interseção)."
        )

    X = np.stack([r[0] for r in resultados])
    nomes = [str(n) for n in resultados[0][1]]
    y = df['rotulo_id'].to_numpy(dtype=np.int64)
    rotulos = df['rotulo'].to_numpy(dtype=str)

    return X, y, rotulos, caminhos, nomes


def resumo_vetor(nomes) -> str:
    """
        Texto informativo com o tamanho do vetor de características e os
        descritores presentes nos nomes das colunas realmente carregados.
    """
    descritores = sorted({str(n).split('_')[1] for n in nomes})
    return f"Vetor de características: {len(nomes)} ({' + '.join(descritores)})"


def carregar_dados_multimodais(dir_img=PATH_SAIDA_EXTRACAO,
                               dir_audio=PATH_SAIDA_EXTRACAO_AUDIO,
                               max_workers=None):
    """
        Carrega e ALINHA as duas modalidades pela chave do nome do arquivo
        (<rotulo>_<nome>), idêntico nos dois diretórios (ambas as extrações usam
        listar_audios_label). Usa a interseção: a amostra só entra se existir
        nas duas modalidades.

        Retorna (X_img, X_audio, y, nomes_img, encoder):
        - X_img:   (N, 3384) LPQ+RLBP (4 visões de imagem);
        - X_audio: (N, 150)  características de áudio;
        - y/encoder: rótulos codificados a partir do rótulo da imagem.
    """
    arquivos_img = {p.stem: p for p in Path(dir_img).glob('*.npz')}
    arquivos_audio = {p.stem: p for p in Path(dir_audio).glob('*.npz')}

    if not arquivos_img:
        raise FileNotFoundError(f"Nenhum .npz de imagem em {dir_img}. Rode lpq_rlbp.py antes.")
    if not arquivos_audio:
        raise FileNotFoundError(f"Nenhum .npz de áudio em {dir_audio}. Rode todacpu_extracao_audio.py antes.")

    chaves = sorted(arquivos_img.keys() & arquivos_audio.keys())
    if not chaves:
        raise FileNotFoundError("Nenhuma amostra em comum entre imagem e áudio.")

    if max_workers is None:
        max_workers = os.cpu_count()

    def _carregar_par(chave):
        with np.load(arquivos_img[chave], allow_pickle=True) as img, \
             np.load(arquivos_audio[chave], allow_pickle=True) as aud:
            return (
                img['vetor'].astype(np.float32),
                aud['vetor'].astype(np.float32),
                str(img['rotulo']),
                [str(n) for n in img['nomes']],
            )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        resultados = list(executor.map(_carregar_par, chaves))

    X_img = np.array([r[0] for r in resultados])
    X_audio = np.array([r[1] for r in resultados])
    rotulos = [r[2] for r in resultados]
    nomes_img = resultados[0][3]

    encoder = LabelEncoder()
    y = encoder.fit_transform(rotulos)

    return X_img, X_audio, y, nomes_img, encoder


def filtrar_multimodal(X_img, X_audio, y, encoder):
    """
        Aplica filtrar_classes (min amostras) + subamostrar_labels (N_LABELS_TREINO)
        na dupla alinhada, com UMA máscara aplicada às duas matrizes. Re-ajusta o
        LabelEncoder sobre as classes mantidas.

        Retorna (X_img_f, X_audio_f, y_f, encoder_novo).
    """
    rotulos = encoder.inverse_transform(y)

    contagem = {}
    for r in rotulos:
        contagem[r] = contagem.get(r, 0) + 1

    mantidas = {r for r, n in contagem.items() if n >= MIN_AMOSTRAS_POR_CLASSE}
    removidas = [r for r, n in contagem.items() if n < MIN_AMOSTRAS_POR_CLASSE]
    if removidas:
        print(f"Classes removidas (<{MIN_AMOSTRAS_POR_CLASSE} amostras): {removidas}")

    mascara = np.array([r in mantidas for r in rotulos])

    if N_LABELS_TREINO is not None:
        unicos = np.unique(rotulos[mascara])
        n = min(int(N_LABELS_TREINO), len(unicos))
        rng = np.random.default_rng(SUBSAMPLE_SEED)
        escolhidos = set(rng.choice(unicos, size=n, replace=False).tolist())
        mascara = mascara & np.array([r in escolhidos for r in rotulos])
        print(f"Subamostragem: {n} labels escolhidas de {len(unicos)} (seed={SUBSAMPLE_SEED}) "
              f"| Amostras: {int(mascara.sum())} mantidas")

    novo_encoder = LabelEncoder()
    y_f = novo_encoder.fit_transform(rotulos[mascara])

    print(f"Amostras: {len(X_img)} -> {len(X_img[mascara])} | "
          f"Classes: {len(contagem)} -> {len(novo_encoder.classes_)}")

    return X_img[mascara], X_audio[mascara], y_f, novo_encoder