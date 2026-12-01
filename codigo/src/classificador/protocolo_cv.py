"""
Protocolo de avaliação UNIFICADO da análise comparativa (5-fold).

Todos os cenários (clássico, híbrido, ponta-a-ponta) usam os MESMOS folds,
gerados uma única vez por cnn_ponto_ponto/gerar_folds.py em rotulos_cv/:

    rotulos_cv/todos.csv            todas as amostras (caminho_arq, rotulo, rotulo_id)
    rotulos_cv/folds.csv            idem + coluna fold (0..K-1)
    rotulos_cv/fold_<k>/treino.csv  treino do fold k (todos os modelos treinam aqui)
    rotulos_cv/fold_<k>/val.csv     validação (SÓ a CNN usa, p/ escolher checkpoint)
    rotulos_cv/fold_<k>/teste.csv   teste do fold k (= fold k inteiro)

Cada script, com `--fold k`, treina em treino.csv, prediz em teste.csv e grava
em avaliacoes/cv/<ID_MODELO>/fold_<k>/ (resumo.txt, metricas.json,
predicoes.csv). O comparar.py consolida tudo.

Uso (dentro dos scripts):
    from classificador import protocolo_cv
    args = protocolo_cv.argumentos("descrição")
    ...
    protocolo_cv.avaliar_fold('C1', args.fold, 'XGB+RF', y_te, y_pred, caminhos_te,
                              tempo_treino, tempo_inf, parametros, scores, ids)
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_ROTULOS_CV, csvs_fold
from classificador import dados as dados_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod

# ============================ PARÂMETROS ============================
NOME_CSV_TODOS = 'todos.csv'
NOME_CSV_FOLDS = 'folds.csv'


# ============================ ARGUMENTOS ============================

def argumentos(descricao: str, id_padrao: str = None, extra=None) -> argparse.Namespace:
    """
        Parser padrão dos scripts: `--fold k` (None = comportamento antigo do
        script) e `--id` (ID do modelo na pasta avaliacoes/cv/<ID>/).

        extra: função opcional f(parser) para acrescentar argumentos próprios.
    """
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument('--fold', type=int, default=None,
                        help='Fold do protocolo unificado (rotulos_cv/fold_<k>). '
                             'Omitido = comportamento antigo do script.')
    parser.add_argument('--id', type=str, default=id_padrao,
                        help=f'ID do modelo em avaliacoes/cv/<ID>/ (padrão: {id_padrao}).')
    if extra is not None:
        extra(parser)
    return parser.parse_args()


# ============================ CLASSES / CSVs ============================

def exigir_folds(fold: int) -> dict:
    """
        Retorna os CSVs do fold, encerrando com instrução se não existirem.
    """
    csvs = csvs_fold(fold)
    faltando = [str(c) for c in (csvs['treino'], csvs['teste']) if not c.exists()]
    if faltando:
        print(f"[ERRO] CSVs do fold {fold} não encontrados: {faltando}")
        print("       Rode antes:  python src/cnn_ponto_ponto/gerar_folds.py")
        sys.exit(1)
    return csvs


def ler_classes(raiz: Path = PATH_ROTULOS_CV) -> list:
    """
        Lista de classes (taxon id / primary_label, str) na posição do
        rotulo_id global (0..M-1), lida de rotulos_cv/todos.csv.
    """
    caminho = Path(raiz) / NOME_CSV_TODOS
    if not caminho.exists():
        print(f"[ERRO] {caminho} não encontrado. Rode gerar_folds.py antes.")
        sys.exit(1)

    df = pd.read_csv(caminho, dtype={'rotulo': str})
    mapa = df.drop_duplicates('rotulo_id').set_index('rotulo_id')['rotulo'].to_dict()
    return [str(mapa[i]) for i in range(len(mapa))]


def carregar_fold(fold: int, diretorio):
    """
        Carrega treino e teste de um fold a partir de uma pasta de .npz.

        Retorna (X_tr, y_tr, X_te, y_te, caminhos_te, nomes).
    """
    csvs = exigir_folds(fold)
    X_tr, y_tr, _, _, nomes = dados_mod.carregar_por_csv(csvs['treino'], diretorio)
    X_te, y_te, _, caminhos_te, _ = dados_mod.carregar_por_csv(csvs['teste'], diretorio)
    return X_tr, y_tr, X_te, y_te, caminhos_te, nomes


# ============================ AVALIAÇÃO ============================

def avaliar_fold(id_modelo: str, fold: int, nome_modelo: str,
                 y_true, y_pred, caminhos,
                 tempo_treino: float, tempo_inferencia: float,
                 parametros: dict = None, scores=None, ids_classes=None,
                 classes: list = None) -> Path:
    """
        Calcula as métricas do teste do fold e grava em
        avaliacoes/cv/<id_modelo>/fold_<k>/: resumo.txt, metricas.json e
        predicoes.csv. Os tempos vão em parametros (tempo_treino_s,
        tempo_inferencia_s) para a tabela de custo do comparar.py.

        Retorna a pasta.
    """
    classes = classes or ler_classes()
    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)

    parametros = dict(parametros or {})
    parametros['protocolo'] = f'5-fold unificado (rotulos_cv), fold={fold}'
    parametros['n_amostras_teste'] = int(len(y_true))
    parametros['tempo_treino_s'] = round(float(tempo_treino), 2)
    parametros['tempo_inferencia_s'] = round(float(tempo_inferencia), 2)

    pasta = avaliacao_mod.pasta_cv(id_modelo, fold)
    avaliacao_mod.salvar_avaliacao(
        pasta, f"[{id_modelo}] {nome_modelo}", metricas,
        acuracias_fold=[metricas['accuracy']],
        tempo=tempo_treino + tempo_inferencia,
        parametros=parametros, eh_cv=False,
    )
    avaliacao_mod.salvar_predicoes(pasta, caminhos, y_true, y_pred, scores, ids_classes)

    print(f"\n[{id_modelo}] fold {fold}: acurácia={metricas['accuracy']:.4f} | "
          f"F1-macro={metricas['f1_macro']:.4f} | recall-macro={metricas['recall_macro']:.4f}")
    print(f"[{id_modelo}] salvo em: {pasta}")

    return pasta


def folds_disponiveis(raiz: Path = PATH_ROTULOS_CV) -> list:
    """
        Lista ordenada dos folds existentes em rotulos_cv/ (fold_0, fold_1, ...).
    """
    return sorted(
        int(p.name.split('_')[1]) for p in Path(raiz).glob('fold_*')
        if p.is_dir() and (p / 'teste.csv').exists()
    )

