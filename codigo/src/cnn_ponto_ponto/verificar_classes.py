"""
Diagnóstico da distribuição de classes nos CSVs de rotulos_cnn/ (treino/val/teste).

Script READ-ONLY: lê apenas os CSVs gerados por estratificacao.py e imprime
no terminal um relatório para investigar por que o treino da CNN pode estar
estagnado (ex.: muitas classes com poucas amostras, desbalanceamento, ids
inconsistentes).

Relatório por split:
  1. Visão geral (nº de amostras e classes);
  2. Histograma de contagens por classe (faixas pequenas em destaque);
  3. Classes mais raras e mais abundantes;
  4. Desbalanceamento do treino (min/mediana/média/máx/desvio);
  5. Consistência dos rotulo_id (contíguos 0..M-1, sem fora de faixa);
  6. Proporção 70/15/15 por classe em classes pequenas.

Roda via:  python src/cnn_ponto_ponto/verificar_classes.py   (raiz do repo, VPS)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO

# ============================ PARÂMETROS ============================

# Pasta com os CSVs de estratificação.
DIRETORIO_CSV = RAIZ_REPO / 'rotulos_cnn'

# Nome dos arquivos e chave de cada split.
SPLITS = [('treino.csv', 'treino'), ('val.csv', 'val'), ('test.csv', 'teste')]

# Faixas de contagem que queremos destacar no histograma (classes pequenas).
FAIXAS_PEQUENAS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Top N classes mais raras / abundantes a exibir.
TOP_RARAS = 20
TOP_ABUNDANTES = 5


def carregar(caminho: Path) -> pd.DataFrame:
    """Lê um CSV de rotulos_cnn e retorna o DataFrame."""
    return pd.read_csv(caminho)


def contar_por_classe(df: pd.DataFrame) -> pd.Series:
    """Conta amostras por rotulo (taxon_id). Retorna Series indexada por rotulo."""
    return df['rotulo'].value_counts()


def histograma(contagens: pd.Series) -> dict:
    """Conta quantas classes têm 1, 2, ..., N amostras. Retorna dict {n: qtd}."""
    hist = {}
    for n in FAIXAS_PEQUENAS:
        hist[n] = int((contagens == n).sum())
    # Classes com mais que a maior faixa
    restante = int((contagens > max(FAIXAS_PEQUENAS)).sum())
    hist['>max'] = restante
    return hist


def checar_ids(df: pd.DataFrame) -> None:
    """
        Verifica consistência dos rotulo_id:
        - contiguidade (0..M-1, sem buracos);
        - nenhum valor fora de [0, M-1];
        - M == max(id)+1.
    """
    ids = df['rotulo_id'].astype(int)
    m = ids.nunique()

    problemas = []

    if ids.min() < 0:
        problemas.append(f"rotulo_id negativo encontrado (min={ids.min()})")

    if ids.max() >= m:
        problemas.append(
            f"rotulo_id fora de faixa: max={ids.max()} mas nº de classes únicas={m}"
        )

    # Contiguidade: o conjunto dos ids deve ser exatamente {0..m-1}
    conjunto = set(ids.unique())
    esperado = set(range(m))
    faltantes = esperado - conjunto
    if faltantes:
        problemas.append(f"ids não contíguos — faltam: {sorted(faltantes)[:20]}")

    if problemas:
        print(f"    [PROBLEMA] {'; '.join(problemas)}")
    else:
        print(f"    OK: ids contíguos 0..{m - 1} ({m} classes)")


def imprimir_relatorio_split(nome: str, df: pd.DataFrame) -> None:
    """Imprime o relatório de um split."""
    print(f"\n===== Split '{nome}' =====")
    print(f"Amostras: {len(df)} | Classes: {df['rotulo'].nunique()}")

    contagens = contar_por_classe(df)

    # Histograma
    print("\nHistograma de classes por nº de amostras:")
    hist = histograma(contagens)
    for n in FAIXAS_PEQUENAS:
        print(f"  {n:>3} amostra(s): {hist[n]:>4} classe(s)")
    print(f"  >{max(FAIXAS_PEQUENAS)} amostras: {hist['>max']:>4} classe(s)")

    # Mais raras / abundantes
    print("\nClasses mais RARAS (menos amostras):")
    for rotulo, n in contagens.nsmallest(min(TOP_RARAS, len(contagens))).items():
        print(f"  {rotulo}: {n}")
    print("\nClasses mais ABUNDANTES:")
    for rotulo, n in contagens.nlargest(TOP_ABUNDANTES).items():
        print(f"  {rotulo}: {n}")

    # Desbalanceamento (só para o treino)
    if nome == 'treino':
        arr = contagens.values
        print("\nDesbalanceamento (amostras por classe):")
        print(f"  min={arr.min()} | mediana={np.median(arr):.0f} | "
              f"média={arr.mean():.1f} | máx={arr.max()} | desvio={arr.std():.1f}")

    # Consistência de ids
    print("\nConsistência dos rotulo_id:")
    checar_ids(df)


def imprimir_proporcoes_por_classe() -> None:
    """
        Para classes pequenas (<=10 amostras no treino), confere a proporção
        aproximada entre treino/val/teste (esperado ~70/15/15).
    """
    try:
        df_t = pd.read_csv(DIRETORIO_CSV / 'treino.csv')
        df_v = pd.read_csv(DIRETORIO_CSV / 'val.csv')
        df_e = pd.read_csv(DIRETORIO_CSV / 'test.csv')
    except FileNotFoundError:
        print("\n[AVISO] Não foi possível ler os 3 splits p/ checar proporções.")
        return

    contagens_t = df_t['rotulo'].value_counts()
    contagens_v = df_v['rotulo'].value_counts()
    contagens_e = df_e['rotulo'].value_counts()

    # Classes pequenas no treino (hipótese do problema)
    pequenas = contagens_t[contagens_t <= 10].sort_values().index

    print("\n===== Proporção por classe (treino/val/teste) em classes pequenas =====")
    for rotulo in pequenas[:15]:
        total = len(df_t[df_t['rotulo'] == rotulo])
        v = len(df_v[df_v['rotulo'] == rotulo])
        e = len(df_e[df_e['rotulo'] == rotulo])
        print(f"  {rotulo}: treino={total} val={v} teste={e}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    print(f"=== Diagnóstico de classes — {DIRETORIO_CSV} ===")

    for nome_arquivo, nome in SPLITS:
        caminho = DIRETORIO_CSV / nome_arquivo
        if not caminho.exists():
            print(f"\n[AVISO] {caminho} não encontrado — rode estratificacao.py antes.")
            continue
        df = carregar(caminho)
        imprimir_relatorio_split(nome, df)

    imprimir_proporcoes_por_classe()

    print("\n=== Diagnóstico concluído ===")