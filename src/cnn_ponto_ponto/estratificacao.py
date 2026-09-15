"""
Estratificação intra-classe do dataset de composições RGB (PNGs).

Gera três CSVs em rotulos_cnn/ (raiz do repo):
    treino.csv  (70% por classe)
    val.csv     (15% por classe)
    test.csv    (15% por classe)

Colunas: caminho_arq, rotulo, rotulo_id

    - caminho_arq: caminho relativo à pasta dataset_cnn_comp (<rotulo>/<stem>.png).
    - rotulo: taxon_id (= nome da pasta).
    - rotulo_id: inteiro 0..N-1 mapeado em ordem alfabética ANTES do split
      (garante o mesmo id em todos os splits).

Roda via: integrado ao final de gerar_dataset_comp.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_CNN_COMP, RAIZ_REPO

# ============================ PARÂMETROS ============================

# Semente para divisão reproduzível (mesmo valor sempre → mesmos splits).
SEED = 42

# Fração de cada classe que vai para teste (validação recebe o mesmo valor).
# split 1:  train = 70%  |  resto = 30%
# split 2:  val   = 15%  |  test = 15%
FRACAO_TESTE = 0.15

# Classes com MENOS de N amostras são REMOVIDAS do dataset (não entram em
# treino/val/teste). 5 evita o erro do train_test_split com split vazio
# (ocorre com 1-2 amostras: o treino fica com 0). Não poda em 20.
MIN_AMOSTRAS_POR_CLASSE = 5

# Pasta onde os CSVs são salvos (dentro do repo, saída pequena).
DIRETORIO_CSV = RAIZ_REPO / 'rotulos_cnn'


def escanear_dataset(diretorio_dataset: Path) -> list:
    """
        Varrer <diretorio_dataset> e coletar todos os .pngs existentes.

        Retorna [(caminho_relativo, rotulo), ...], onde:
          - caminho_relativo = "<rotulo>/<stem>.png" (relativo ao dataset)
          - rotulo = nome da subpasta (taxon_id)
    """
    pares = []
    for pasta_rotulo in sorted(diretorio_dataset.iterdir()):
        if not pasta_rotulo.is_dir():
            continue
        rotulo = pasta_rotulo.name
        for png in sorted(pasta_rotulo.glob('*.png')):
            pares.append((f"{rotulo}/{png.name}", rotulo))
    return pares


def dividir_e_salvar(pares: list,
                     diretorio_csv: Path = DIRETORIO_CSV) -> None:
    """
        Divisão intra-classe 70/15/15 e salva treino.csv, val.csv, test.csv.

        Lógica por classe:
          split 1: train_test_split(test_size=0.30) → treino (70%) vs resto (30%)
          split 2: train_test_split(test_size=0.50) → validação (15%) vs teste (15%)

        Classes com menos de MIN_AMOSTRAS_POR_CLASSE são REMOVIDAS do dataset
        (evita split vazio). Os rotulo_id são re-mapeados para 0..M-1 contíguos
        sobre as classes mantidas, para casar com a cabeça softmax da CNN.

        Retorna None (salva arquivos no disco).
    """
    # Agrupa os arquivos por classe
    por_classe = {}
    for caminho, rotulo in pares:
        por_classe.setdefault(rotulo, []).append(caminho)

    # Filtra classes com poucas amostras (remove do dataset)
    classes_mantidas = {
        rotulo: caminhos
        for rotulo, caminhos in por_classe.items()
        if len(caminhos) >= MIN_AMOSTRAS_POR_CLASSE
    }

    removidas = {r: len(c) for r, c in por_classe.items()
                 if len(c) < MIN_AMOSTRAS_POR_CLASSE}
    if removidas:
        print(f"[Estratificação] {len(removidas)} classe(s) removida(s) "
              f"(<{MIN_AMOSTRAS_POR_CLASSE} amostras):")
        for rotulo, n in sorted(removidas.items()):
            print(f"  {rotulo}: {n}")
        print(f"  -> {sum(removidas.values())} amostras descartadas do dataset")

    if not classes_mantidas:
        raise ValueError(
            "Nenhuma classe com >= MIN_AMOSTRAS_POR_CLASSE amostras. "
            "Verifique os PNGs gerados em PATH_SAIDA_CNN_COMP."
        )

    # Re-mapeia rotulo_id contíguo 0..M-1 sobre as classes mantidas (ordem
    # alfabética do rótulo, igual ao LabelEncoder original).
    rotulos_ordenados = sorted(classes_mantidas.keys())
    novo_mapa_id = {rotulo: i for i, rotulo in enumerate(rotulos_ordenados)}

    listas_split = {'treino': [], 'validacao': [], 'teste': []}

    for rotulo, caminhos in sorted(classes_mantidas.items()):
        # Embaralha para separação aleatória (mesmo random_state → reproduzível)
        rng = np.random.RandomState(SEED)
        caminhos_arr = np.array(caminhos)
        rng.shuffle(caminhos_arr)

        treino, resto = train_test_split(
            caminhos_arr, test_size=0.30, random_state=SEED, shuffle=False
        )
        # resto tem 30%; metade vai para val, metade para test
        val, test = train_test_split(
            resto, test_size=0.50, random_state=SEED, shuffle=False
        )

        rotulo_id = novo_mapa_id[rotulo]

        for caminho in treino:
            listas_split['treino'].append((caminho, rotulo, rotulo_id))
        for caminho in val:
            listas_split['validacao'].append((caminho, rotulo, rotulo_id))
        for caminho in test:
            listas_split['teste'].append((caminho, rotulo, rotulo_id))

    # Embaralha cada split (mantém semente para reproduzibilidade)
    for chave in listas_split:
        rng_split = np.random.RandomState(SEED)
        arr = np.array(listas_split[chave])
        indices = rng_split.permutation(len(arr))
        listas_split[chave] = arr[indices].tolist()

    # Salva CSVs
    diretorio_csv = Path(diretorio_csv)
    diretorio_csv.mkdir(parents=True, exist_ok=True)

    colunas = ['caminho_arq', 'rotulo', 'rotulo_id']
    for nome_arquivo, chave in [('treino.csv', 'treino'),
                                 ('val.csv', 'validacao'),
                                 ('test.csv', 'teste')]:
        df = pd.DataFrame(listas_split[chave], columns=colunas)
        df.to_csv(diretorio_csv / nome_arquivo, index=False)

    # Resumo
    total = sum(len(v) for v in listas_split.values())
    print(f"\nEstratificação intra-classe (seed={SEED}):")
    print(f"  Classes: {len(classes_mantidas)} (após remover <{MIN_AMOSTRAS_POR_CLASSE})")
    for nome_arquivo, chave in [('treino.csv', 'treino'),
                                 ('val.csv', 'validacao'),
                                 ('test.csv', 'teste')]:
        n = len(listas_split[chave])
        pct = n / total * 100 if total else 0
        print(f"  {nome_arquivo}: {n} amostras ({pct:.1f}%)")
    print(f"  Total: {total} amostras")
    print(f"  CSVs salvos em: {diretorio_csv}")


def executar_estratificacao(diretorio_dataset: Path = PATH_SAIDA_CNN_COMP,
                            diretorio_csv: Path = DIRETORIO_CSV) -> None:
    """
        Orquestra a estratificação completa: escaneia os PNGs e divide em
        treino/val/teste (com remoção de classes pequenas), salvando os CSVs.
    """
    print(f"\nEscaneando PNGs em {diretorio_dataset}...")
    pares = escanear_dataset(diretorio_dataset)

    if not pares:
        print(f"[AVISO] Nenhum PNG encontrado em {diretorio_dataset}. "
              "Execute gerar_dataset_comp.py antes.")
        return

    dividir_e_salvar(pares, diretorio_csv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    executar_estratificacao()
