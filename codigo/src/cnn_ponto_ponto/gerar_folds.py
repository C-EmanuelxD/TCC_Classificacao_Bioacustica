"""
Gera os folds ÚNICOS (5-fold estratificado) da análise comparativa do TCC.

Todos os cenários (clássico, híbrido, ponta-a-ponta) são avaliados nos MESMOS
folds, com as MESMAS classes e amostras — condição para comparar os números
e aplicar testes pareados (McNemar) no comparar.py.

Fluxo:
  1. Lista as amostras: rotulos_cnn/{treino,val,test}.csv (PNGs existentes).
     Se não existirem, monta a lista a partir dos .npz de DIRS_NPZ_CHECAR
     (útil para testar localmente sem os PNGs).
  2. Interseção de segurança: mantém só amostras cujo .npz existe em TODAS as
     pastas de DIRS_NPZ_CHECAR que existirem (vetores clássicos) e confere se
     o PNG existe em PATH_SAIDA_CNN_COMP (CNN/híbrido). PNG faltando = ERRO
     (geração incompleta do gerar_dataset_comp.py), salvo --ignorar-png-faltantes.
  3. Remove classes com < MIN_AMOSTRAS_POR_CLASSE amostras e re-mapeia
     rotulo_id contíguo 0..M-1 (ordem alfabética do rótulo).
  4. StratifiedKFold(K_FOLDS). Para cada fold k:
       teste.csv  = fold k;
       val.csv    = FRACAO_VAL estratificado do restante (só a CNN usa);
       treino.csv = o resto (TODOS os modelos treinam aqui).

Saída em rotulos_cv/ (ou TCC_ROTULOS_CV / --saida): todos.csv, folds.csv,
fold_<k>/{treino,val,teste}.csv — colunas caminho_arq, rotulo, rotulo_id
(mesmo formato do DatasetCNN).

Roda via:  python src/cnn_ponto_ponto/gerar_folds.py   (raiz do repo)
Teste rápido (10 classes, pasta separada):
           python src/cnn_ponto_ponto/gerar_folds.py --n-labels 10 --saida rotulos_cv_debug
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_ROTULOS_CV, PATH_SAIDA_CNN_COMP, csvs_fold
from classificador.dados import nome_npz

# ============================ PARÂMETROS ============================

# Nº de folds e semente (reprodutibilidade).
K_FOLDS = 5
SEED = 42

# Classes com menos amostras que isso são removidas (mesmo critério do
# cenário clássico: dados.MIN_AMOSTRAS_POR_CLASSE = 20 -> 170 classes).
MIN_AMOSTRAS_POR_CLASSE = 20

# Fração do treino do fold separada como validação (checkpoint da CNN).
FRACAO_VAL = 0.10

# CSVs da estratificação antiga da CNN (fonte da lista de PNGs).
CSVS_FONTE = [
    RAIZ_REPO / 'rotulos_cnn' / 'treino.csv',
    RAIZ_REPO / 'rotulos_cnn' / 'val.csv',
    RAIZ_REPO / 'rotulos_cnn' / 'test.csv',
]

# Pastas de vetores clássicos cuja existência do .npz é exigida (interseção).
# Pastas inexistentes são ignoradas com aviso.
DIRS_NPZ_CHECAR = [
    RAIZ_REPO / 'dataset_extracao_glcm',   # C1: GLCM+LBP+Gabor (1416)
    RAIZ_REPO / 'dataset_extracao_lpq',    # C2: LPQ+RLBP (3384)
]


# ============================ FONTE DAS AMOSTRAS ============================

def _amostras_dos_csvs(csvs) -> pd.DataFrame:
    """Concatena os CSVs da CNN (caminho_arq, rotulo)."""
    frames = [pd.read_csv(c, dtype={'rotulo': str})[['caminho_arq', 'rotulo']] for c in csvs]
    return pd.concat(frames, ignore_index=True)


def _amostras_dos_npz(diretorio: Path) -> pd.DataFrame:
    """
        Monta (caminho_arq, rotulo) a partir de '<rotulo>_<stem>.npz'
        -> caminho_arq '<rotulo>/<stem>.png' (rótulos não têm '_').
    """
    linhas = []
    for arquivo in sorted(Path(diretorio).glob('*.npz')):
        rotulo, stem = arquivo.stem.split('_', 1)
        linhas.append((f"{rotulo}/{stem}.png", rotulo))
    return pd.DataFrame(linhas, columns=['caminho_arq', 'rotulo'])


def listar_amostras() -> pd.DataFrame:
    """
        Lista de amostras candidatas. Prioridade: CSVs da CNN (há PNG);
        fallback: primeira pasta de .npz existente.
    """
    if all(c.exists() for c in CSVS_FONTE):
        df = _amostras_dos_csvs(CSVS_FONTE)
        print(f"[gerar_folds] Fonte: rotulos_cnn/*.csv ({len(df)} amostras com PNG)")
        return df

    for diretorio in DIRS_NPZ_CHECAR:
        if diretorio.exists():
            df = _amostras_dos_npz(diretorio)
            print(f"[gerar_folds] [Aviso] rotulos_cnn/*.csv ausentes. "
                  f"Fonte: {diretorio} ({len(df)} .npz) — a CNN exigirá os PNGs.")
            return df

    print("[ERRO] Nenhuma fonte de amostras: rode gerar_dataset_comp.py "
          "(PNGs + rotulos_cnn/) ou a extração clássica antes.")
    sys.exit(1)


def checar_pngs(df: pd.DataFrame, raiz_png: Path = PATH_SAIDA_CNN_COMP,
                ignorar_faltantes: bool = False) -> pd.DataFrame:
    """
        Confere se cada amostra tem PNG em raiz_png (entrada da CNN e do híbrido).

        - Pasta de PNGs inexistente (ex.: teste local) -> aviso, sem checagem.
        - PNG faltando -> ERRO listando as labels afetadas (geração incompleta do
          gerar_dataset_comp.py; descartar mudaria o dataset da comparação).
          Com ignorar_faltantes=True, descarta essas amostras e segue.
    """
    raiz_png = Path(raiz_png)
    if not raiz_png.exists():
        print(f"[gerar_folds] [Aviso] {raiz_png} não existe — checagem de PNG ignorada. "
              f"A CNN/híbrido exigirão os PNGs.")
        return df

    existe = df['caminho_arq'].map(lambda c: (raiz_png / c).exists())
    faltando = df[~existe]
    if faltando.empty:
        print(f"[gerar_folds] PNGs: todas as {len(df)} amostras têm imagem em {raiz_png}")
        return df

    por_label = faltando['rotulo'].value_counts()
    resumo = ', '.join(f"{r} ({n})" for r, n in por_label.head(10).items())
    print(f"[gerar_folds] {len(faltando)} amostras SEM PNG em {raiz_png} "
          f"({len(por_label)} labels): {resumo}{' ...' if len(por_label) > 10 else ''}")

    if not ignorar_faltantes:
        print("[ERRO] Geração de PNGs incompleta. Gere os faltantes antes, ex.:\n"
              "  python -c \"import sys; sys.path.insert(0,'src'); "
              "import pre_processamento.helpers as h; h.MODO_NAO_BLOQUEANTE=True; "
              "from cnn_ponto_ponto.gerar_dataset_comp import processar_labels; "
              f"processar_labels({list(por_label.index)})\"\n"
              "  python src/cnn_ponto_ponto/estratificacao.py\n"
              "  ou rode com --ignorar-png-faltantes para descartá-las.")
        sys.exit(1)

    print("[gerar_folds] --ignorar-png-faltantes: amostras sem PNG descartadas.")
    return df[existe].reset_index(drop=True)


def filtrar_intersecao(df: pd.DataFrame) -> pd.DataFrame:
    """Mantém só amostras com .npz em todas as pastas existentes de DIRS_NPZ_CHECAR."""
    for diretorio in DIRS_NPZ_CHECAR:
        if not diretorio.exists():
            print(f"[gerar_folds] [Aviso] {diretorio} não existe — interseção ignorada "
                  f"p/ essa pasta. Gere os folds DEPOIS das extrações clássicas.")
            continue

        existentes = {p.name for p in diretorio.glob('*.npz')}
        mascara = df['caminho_arq'].map(nome_npz).isin(existentes)
        descartadas = int((~mascara).sum())
        if descartadas:
            print(f"[gerar_folds] {descartadas} amostras sem .npz em {diretorio.name} -> descartadas")
        df = df[mascara]

    return df.reset_index(drop=True)


# ============================ FOLDS ============================

def filtrar_classes(df: pd.DataFrame, min_amostras: int, n_labels: int = None) -> pd.DataFrame:
    """
        Remove classes raras, opcionalmente sorteia n_labels classes (debug),
        e re-mapeia rotulo_id contíguo 0..M-1 (ordem alfabética).
    """
    contagem = df['rotulo'].value_counts()
    mantidas = sorted(contagem[contagem >= min_amostras].index)
    removidas = len(contagem) - len(mantidas)

    if n_labels is not None:
        rng = np.random.default_rng(SEED)
        mantidas = sorted(rng.choice(mantidas, size=min(n_labels, len(mantidas)), replace=False))
        print(f"[gerar_folds] Debug: {len(mantidas)} classes sorteadas (seed={SEED})")

    df = df[df['rotulo'].isin(mantidas)].copy()
    mapa = {r: i for i, r in enumerate(mantidas)}
    df['rotulo_id'] = df['rotulo'].map(mapa).astype(int)

    print(f"[gerar_folds] Classes: {len(contagem)} -> {len(mantidas)} "
          f"({removidas} com < {min_amostras} amostras removidas) | amostras={len(df)}")

    return df.sort_values('caminho_arq').reset_index(drop=True)


def gerar_folds(df: pd.DataFrame, saida: Path):
    """Grava todos.csv, folds.csv e fold_<k>/{treino,val,teste}.csv."""
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)

    colunas = ['caminho_arq', 'rotulo', 'rotulo_id']
    df[colunas].to_csv(saida / 'todos.csv', index=False)

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    df['fold'] = -1
    for fold, (_, idx_teste) in enumerate(skf.split(df, df['rotulo_id'])):
        df.loc[idx_teste, 'fold'] = fold

    df[colunas + ['fold']].to_csv(saida / 'folds.csv', index=False)

    print(f"\n{'fold':>4} {'treino':>8} {'val':>7} {'teste':>7}")
    for fold in range(K_FOLDS):
        teste = df[df['fold'] == fold]
        resto = df[df['fold'] != fold]

        treino, val = train_test_split(
            resto, test_size=FRACAO_VAL, stratify=resto['rotulo_id'], random_state=SEED,
        )

        csvs = csvs_fold(fold, raiz=saida)
        csvs['teste'].parent.mkdir(parents=True, exist_ok=True)
        treino.sort_values('caminho_arq')[colunas].to_csv(csvs['treino'], index=False)
        val.sort_values('caminho_arq')[colunas].to_csv(csvs['val'], index=False)
        teste[colunas].to_csv(csvs['teste'], index=False)

        n_cls_treino = treino['rotulo_id'].nunique()
        print(f"{fold:>4} {len(treino):>8} {len(val):>7} {len(teste):>7}"
              f"   (classes no treino: {n_cls_treino})")

    verificar(df, saida)


def verificar(df: pd.DataFrame, saida: Path):
    """Sanidade: testes disjuntos, união = todas as amostras, todas as classes no treino."""
    vistos = set()
    n_classes = df['rotulo_id'].nunique()

    for fold in range(K_FOLDS):
        csvs = csvs_fold(fold, raiz=saida)
        teste = set(pd.read_csv(csvs['teste'])['caminho_arq'])
        treino = pd.read_csv(csvs['treino'])
        val = set(pd.read_csv(csvs['val'])['caminho_arq'])

        assert not (teste & vistos), f"fold {fold}: teste sobrepõe outro fold"
        assert not (teste & set(treino['caminho_arq'])), f"fold {fold}: teste ∩ treino"
        assert not (val & set(treino['caminho_arq'])), f"fold {fold}: val ∩ treino"
        assert treino['rotulo_id'].nunique() == n_classes, f"fold {fold}: classe ausente no treino"
        vistos |= teste

    assert vistos == set(df['caminho_arq']), "união dos testes != todas as amostras"
    print(f"\n[gerar_folds] OK: {K_FOLDS} testes disjuntos cobrindo {len(vistos)} amostras; "
          f"{n_classes} classes em todo treino.")
    print(f"[gerar_folds] Saída: {saida}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Gera os folds únicos da análise comparativa.")
    parser.add_argument('--saida', type=Path, default=PATH_ROTULOS_CV,
                        help='Pasta de saída (padrão: rotulos_cv/ ou TCC_ROTULOS_CV).')
    parser.add_argument('--n-labels', type=int, default=None,
                        help='Debug: sorteia N classes (use com --saida separada).')
    parser.add_argument('--npz-dirs', type=Path, nargs='+', default=None,
                        help='Pastas de .npz p/ a interseção (padrão: DIRS_NPZ_CHECAR).')
    parser.add_argument('--ignorar-png-faltantes', action='store_true',
                        help='Descarta amostras sem PNG em vez de parar com erro.')
    args = parser.parse_args()

    if args.npz_dirs:
        DIRS_NPZ_CHECAR = [d if d.is_absolute() else RAIZ_REPO / d for d in args.npz_dirs]

    amostras = filtrar_intersecao(listar_amostras())
    amostras = checar_pngs(amostras, ignorar_faltantes=args.ignorar_png_faltantes)
    amostras = filtrar_classes(amostras, MIN_AMOSTRAS_POR_CLASSE, args.n_labels)
    gerar_folds(amostras, args.saida)
