"""
Gera os folds da CNN nas 206 classes, com os áudios aumentados no treino (E206).

As 170 classes do protocolo atual COPIAM fold, treino e validação de rotulos_cv/:
os testes ficam idênticos e a comparação com o E1 continua pareada.

As 36 classes novas (< 20 áudios) são distribuídas assim:
  1 áudio     sempre no treino, nunca no teste (não existe teste honesto);
  2 a 5       cada áudio é teste em um fold, sem validação;
  6 ou mais   idem, com validação de max(1, round(FRACAO_VAL * restante)) áudios.

VAZAMENTO: uma variação (catalogo.csv) só entra no treino de um fold em que a
`origem` dela também esteja no treino. Validação e teste usam só originais.

Saída em rotulos_cv_206/: todos.csv, folds.csv (fold -1 = nunca no teste) e
fold_<k>/{treino,val,teste}.csv, com colunas caminho_arq, rotulo, rotulo_id, aumentado.

Roda via:  python src/cnn_ponto_ponto/gerar_folds_206.py   (raiz do repo)
           python src/cnn_ponto_ponto/gerar_folds_206.py --sem-aumento --saida rotulos_cv_206_sem
"""

from pathlib import Path
import argparse
import sys
import zlib

import numpy as np
import pandas as pd

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import DS_METADATA_PATH, PATH_ROTULOS_AUMENTADOS, RAIZ_REPO, csvs_fold
from cnn_ponto_ponto.gerar_folds import checar_pngs

# ============================ PARÂMETROS ============================

K_FOLDS = 5
SEED = 42

# Validação das classes novas: fração do restante, só com restante suficiente.
FRACAO_VAL = 0.10
MIN_RESTANTE_VAL = 5

CSV_TREINO_META = DS_METADATA_PATH / 'train.csv'
DIR_BASE = RAIZ_REPO / 'rotulos_cv'
DIR_SAIDA = RAIZ_REPO / 'rotulos_cv_206'
CSV_CATALOGO = PATH_ROTULOS_AUMENTADOS / 'catalogo.csv'

COLUNAS = ['caminho_arq', 'rotulo', 'rotulo_id', 'aumentado']


# ============================ AMOSTRAS ============================

def listar_originais(csv_meta: Path = CSV_TREINO_META) -> pd.DataFrame:
    """Todos os áudios de train.csv como (caminho_arq, rotulo)."""
    meta = pd.read_csv(csv_meta, usecols=['primary_label', 'filename'], dtype=str)
    return pd.DataFrame({
        'caminho_arq': meta['filename'].str.replace(r'\.ogg$', '.png', regex=True),
        'rotulo': meta['primary_label'],
    }).sort_values('caminho_arq').reset_index(drop=True)


def separar_classes(originais: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Amostras das classes novas; aborta se as classes do protocolo atual estiverem incompletas."""
    classes_base = set(base['rotulo'])
    fora = set(originais.loc[originais['rotulo'].isin(classes_base), 'caminho_arq']) - set(base['caminho_arq'])
    desconhecidas = set(base['caminho_arq']) - set(originais['caminho_arq'])
    if fora or desconhecidas:
        print(f"[ERRO] rotulos_cv/ não bate com train.csv: {len(fora)} amostras fora dos folds, "
              f"{len(desconhecidas)} desconhecidas. Exemplos: {sorted(fora | desconhecidas)[:5]}")
        sys.exit(1)
    return originais[~originais['rotulo'].isin(classes_base)].reset_index(drop=True)


def atribuir_folds_novas(novas: pd.DataFrame) -> pd.DataFrame:
    """Fold de teste das classes novas: em rodízio, com deslocamento sorteado por classe."""
    partes = []
    for rotulo, grupo in novas.groupby('rotulo'):
        rng = np.random.default_rng([SEED, zlib.crc32(rotulo.encode())])
        caminhos = rng.permutation(sorted(grupo['caminho_arq']))
        if len(caminhos) == 1:
            folds = [-1]
        else:
            deslocamento = int(rng.integers(K_FOLDS))
            folds = [(i + deslocamento) % K_FOLDS for i in range(len(caminhos))]
        partes.append(pd.DataFrame({'caminho_arq': caminhos, 'rotulo': rotulo, 'fold': folds}))
    return pd.concat(partes, ignore_index=True)


def dividir_restante(novas: pd.DataFrame, fold: int) -> tuple:
    """Treino e validação das classes novas no fold, fora o teste."""
    treino, val = [], []
    for rotulo, grupo in novas[novas['fold'] != fold].groupby('rotulo'):
        caminhos = sorted(grupo['caminho_arq'])
        n_val = 0
        if len(caminhos) >= MIN_RESTANTE_VAL:
            n_val = max(1, round(FRACAO_VAL * len(caminhos)))
        rng = np.random.default_rng([SEED, zlib.crc32(rotulo.encode()), fold])
        ordem = rng.permutation(caminhos)
        val.append(grupo[grupo['caminho_arq'].isin(ordem[:n_val])])
        treino.append(grupo[grupo['caminho_arq'].isin(ordem[n_val:])])
    return pd.concat(treino, ignore_index=True), pd.concat(val, ignore_index=True)


def ler_catalogo(caminho: Path, originais: pd.DataFrame) -> pd.DataFrame:
    """Variações geradas; aborta se o catálogo faltar ou não bater com os originais."""
    if not Path(caminho).exists():
        print(f"[ERRO] {caminho} não encontrado. Termine gerar_aumentados.py antes "
              "(ou use --sem-aumento).")
        sys.exit(1)

    catalogo = pd.read_csv(caminho, usecols=['caminho_arq', 'rotulo', 'origem'], dtype=str)
    rotulo_origem = originais.set_index('caminho_arq')['rotulo']
    errados = catalogo[catalogo['origem'].map(rotulo_origem) != catalogo['rotulo']]
    if not errados.empty:
        print(f"[ERRO] {len(errados)} variações com origem desconhecida ou de outra classe. "
              f"Exemplos: {errados['caminho_arq'].head(5).tolist()}")
        sys.exit(1)
    return catalogo


# ============================ FOLDS ============================

def _preparar(df: pd.DataFrame, mapa: dict, aumentado: int = 0) -> pd.DataFrame:
    """Colunas finais, com rotulo_id das 206 classes, em ordem de caminho."""
    return df.assign(rotulo_id=df['rotulo'].map(mapa).astype(int), aumentado=aumentado)[COLUNAS] \
             .sort_values('caminho_arq').reset_index(drop=True)


def gerar(originais: pd.DataFrame, novas: pd.DataFrame, catalogo: pd.DataFrame,
          dir_base: Path, saida: Path):
    """Grava todos.csv, folds.csv e fold_<k>/{treino,val,teste}.csv."""
    classes = sorted(originais['rotulo'].unique())
    mapa = {r: i for i, r in enumerate(classes)}
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)

    todos = originais.assign(rotulo_id=originais['rotulo'].map(mapa).astype(int))
    todos[['caminho_arq', 'rotulo', 'rotulo_id']].to_csv(saida / 'todos.csv', index=False)

    base_folds = pd.read_csv(Path(dir_base) / 'folds.csv', dtype={'rotulo': str})
    folds = pd.concat([base_folds[['caminho_arq', 'rotulo', 'fold']], novas], ignore_index=True)
    folds = folds.assign(rotulo_id=folds['rotulo'].map(mapa).astype(int))
    folds[['caminho_arq', 'rotulo', 'rotulo_id', 'fold']].sort_values('caminho_arq').to_csv(
        saida / 'folds.csv', index=False)

    print(f"\n{'fold':>4} {'originais':>10} {'variações':>10} {'val':>6} {'teste':>6} {'classes teste':>14}")
    for fold in range(K_FOLDS):
        base = csvs_fold(fold, raiz=dir_base)
        ler = lambda c: pd.read_csv(c, usecols=['caminho_arq', 'rotulo'], dtype={'rotulo': str})
        treino_novas, val_novas = dividir_restante(novas, fold)

        treino = pd.concat([ler(base['treino']), treino_novas[['caminho_arq', 'rotulo']]], ignore_index=True)
        val = pd.concat([ler(base['val']), val_novas[['caminho_arq', 'rotulo']]], ignore_index=True)
        teste = pd.concat([ler(base['teste']), novas.loc[novas['fold'] == fold, ['caminho_arq', 'rotulo']]],
                          ignore_index=True)

        # Variações só de originais que estão no treino deste fold.
        variacoes = catalogo[catalogo['origem'].isin(set(treino['caminho_arq']))]

        csvs = csvs_fold(fold, raiz=saida)
        csvs['teste'].parent.mkdir(parents=True, exist_ok=True)
        pd.concat([_preparar(treino, mapa), _preparar(variacoes, mapa, aumentado=1)], ignore_index=True) \
          .to_csv(csvs['treino'], index=False)
        _preparar(val, mapa).to_csv(csvs['val'], index=False)
        _preparar(teste, mapa).to_csv(csvs['teste'], index=False)

        print(f"{fold:>4} {len(treino):>10} {len(variacoes):>10} {len(val):>6} {len(teste):>6} "
              f"{teste['rotulo'].nunique():>14}")

    verificar(originais, novas, catalogo, dir_base, saida)


def verificar(originais: pd.DataFrame, novas: pd.DataFrame, catalogo: pd.DataFrame,
              dir_base: Path, saida: Path):
    """Sanidade: sem vazamento, testes das 170 idênticos e todas as classes no treino."""
    n_classes = originais['rotulo'].nunique()
    origem = catalogo.set_index('caminho_arq')['origem'].to_dict()
    so_uma = set(novas.loc[novas['fold'] == -1, 'caminho_arq'])
    novos_caminhos = set(novas['caminho_arq'])
    vistos = set()

    for fold in range(K_FOLDS):
        csvs = csvs_fold(fold, raiz=saida)
        treino = pd.read_csv(csvs['treino'], dtype={'rotulo': str})
        val = pd.read_csv(csvs['val'], dtype={'rotulo': str})
        teste = pd.read_csv(csvs['teste'], dtype={'rotulo': str})

        originais_treino = set(treino.loc[treino['aumentado'] == 0, 'caminho_arq'])
        set_val, set_teste = set(val['caminho_arq']), set(teste['caminho_arq'])
        assert not (originais_treino & set_val), f"fold {fold}: treino ∩ val"
        assert not (originais_treino & set_teste), f"fold {fold}: treino ∩ teste"
        assert not (set_val & set_teste), f"fold {fold}: val ∩ teste"
        assert val['aumentado'].sum() == 0 and teste['aumentado'].sum() == 0, f"fold {fold}: variação fora do treino"

        origens = {origem[c] for c in treino.loc[treino['aumentado'] == 1, 'caminho_arq']}
        assert origens <= originais_treino, f"fold {fold}: variação com origem fora do treino"
        assert treino['rotulo_id'].nunique() == n_classes, f"fold {fold}: classe ausente no treino"

        teste_base = set(pd.read_csv(csvs_fold(fold, raiz=dir_base)['teste'])['caminho_arq'])
        assert set_teste - novos_caminhos == teste_base, f"fold {fold}: teste das 170 mudou"

        assert not (set_teste & vistos), f"fold {fold}: original em dois testes"
        vistos |= set_teste

    assert vistos == set(originais['caminho_arq']) - so_uma, "testes não cobrem os originais esperados"

    print(f"\n[gerar_folds_206] OK: {n_classes} classes em todo treino | {len(vistos)} originais em teste "
          f"| {len(so_uma)} classes sempre no treino | {len(catalogo)} variações no catálogo.")
    print(f"[gerar_folds_206] Saída: {saida}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Gera os folds da CNN nas 206 classes.")
    parser.add_argument('--base', type=Path, default=DIR_BASE, help='Folds atuais (170 classes).')
    parser.add_argument('--saida', type=Path, default=DIR_SAIDA, help='Pasta de saída.')
    parser.add_argument('--catalogo', type=Path, default=CSV_CATALOGO, help='Catálogo das variações.')
    parser.add_argument('--sem-aumento', action='store_true', help='Não adiciona variações ao treino.')
    args = parser.parse_args()

    base_dir = args.base if args.base.is_absolute() else RAIZ_REPO / args.base
    saida_dir = args.saida if args.saida.is_absolute() else RAIZ_REPO / args.saida
    if base_dir.resolve() == saida_dir.resolve():
        print("[ERRO] --saida não pode ser a pasta dos folds atuais.")
        sys.exit(1)

    amostras = listar_originais()
    checar_pngs(amostras)
    base_df = pd.read_csv(base_dir / 'folds.csv', dtype={'rotulo': str})
    novas_df = atribuir_folds_novas(separar_classes(amostras, base_df))

    print(f"[gerar_folds_206] Classes: {amostras['rotulo'].nunique()} | originais: {len(amostras)} "
          f"| {base_df['rotulo'].nunique()} classes da base | "
          f"{novas_df['rotulo'].nunique()} novas ({len(novas_df)} áudios)")

    if args.sem_aumento:
        catalogo_df = pd.DataFrame(columns=['caminho_arq', 'rotulo', 'origem'], dtype=str)
    else:
        catalogo_df = ler_catalogo(args.catalogo, amostras)

    gerar(amostras, novas_df, catalogo_df, base_dir, saida_dir)
