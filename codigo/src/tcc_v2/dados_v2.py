"""
TCC v2, passo 1: dados do protocolo Site-22 e do 5-fold focal, no espaço de 234 classes.

Tudo lido dos artefatos da replicação (lider_comp/saidas) e do repositório do TCC:
  - caches de embeddings: saidas/cache/<extrator>/{focal,lss,uss}.npz
      (caminho absoluto, inicio EM AMOSTRAS a 32 kHz, emb float16, logits_comp no Perch);
  - divisão Site-22: saidas/divisoes/site22.csv (filename, inicio EM SEGUNDOS, valid);
  - pseudo-rótulos: saidas/pl/site22/ensemble/<it>/pseudo_rotulos.npz (gerados SEM a validação);
  - 5-fold focal: rotulos_cv/{todos,folds}.csv (caminho_arq = <rotulo>/<stem>.png).

Chaves usadas para casar conjuntos:
  - soundscape: (filename, inicio_s)   com inicio_s = inicio_amostras // 32000
  - focal     : '<rotulo>/<stem>'      (2 últimos níveis do caminho, sem extensão)

Regras do TCC v2: nada é escolhido nas 262 janelas valid=True; o LSS de treino é só valid=False.

Verificação:
    python src/tcc_v2/dados_v2.py --resumo
"""

from functools import lru_cache
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_ROTULOS_CV
from tcc_v2 import lider

# ============================ PARÂMETROS ============================

GRUPOS = ('Amphibia', 'Aves', 'Insecta', 'Mammalia', 'Reptilia')
DIVISAO = 'site22'


# ============================ CLASSES ============================

@lru_cache(maxsize=None)
def classes_234() -> tuple:
    """As 234 classes na ordem das colunas da competição (sample_submission)."""
    return tuple(lider.importar('dados').classes())


@lru_cache(maxsize=None)
def _taxonomia() -> pd.DataFrame:
    return lider.importar('dados').taxonomia()


def grupos_234() -> np.ndarray:
    """Classe taxonômica (Amphibia, Aves, ...) de cada uma das 234 colunas."""
    return _taxonomia()['class_name'].to_numpy()


def indice(classes: list) -> np.ndarray:
    """Posição de cada classe de `classes` no espaço de 234 (-1 se não existir)."""
    pos = {c: i for i, c in enumerate(classes_234())}
    return np.array([pos.get(str(c), -1) for c in classes])


@lru_cache(maxsize=None)
def cobertas_perch() -> np.ndarray:
    """(234,) bool: classes que o Perch v2 cobre (colunas não-NaN de logits_comp)."""
    lg = np.load(lider.saidas() / 'cache' / 'perch' / 'lss.npz')['logits_comp']
    return ~np.isnan(lg.astype(np.float32)).all(0)


# ============================ CHAVES ============================

def chave_focal(caminho) -> str:
    """'/.../train_audio/22956/XC900618.ogg' ou '22956/XC900618.png' -> '22956/XC900618'."""
    p = Path(str(caminho))
    return f'{p.parent.name}/{p.stem}'


def inicio_s(inicio_amostras) -> np.ndarray:
    return (np.asarray(inicio_amostras).astype(np.int64) // lider.cfg().SR).astype(np.int64)


def alinhar(chaves_origem, chaves_destino, exigir_todas=True) -> np.ndarray:
    """
        Índices em `chaves_origem` para cada chave de `chaves_destino` (-1 se faltar).
        Chaves são tuplas ou strings hasheáveis.
    """
    pos = {k: i for i, k in enumerate(chaves_origem)}
    idx = np.array([pos.get(k, -1) for k in chaves_destino])
    if exigir_todas and (idx < 0).any():
        raise ValueError(f"{int((idx < 0).sum())} de {len(idx)} chaves não encontradas "
                         f"(ex.: {[k for k, i in zip(chaves_destino, idx) if i < 0][:3]})")
    return idx


# ============================ CACHES ============================

def carregar_cache(nome: str, campo: str = 'emb', extrator: str = 'perch') -> dict:
    """
        nome: 'focal' | 'lss' | 'uss'. Devolve dict com:
          caminho (str), filename (basename), inicio_s (int), X (float32, N×d),
          chave (focal: '<rotulo>/<stem>'; soundscape: (filename, inicio_s)).
    """
    z = np.load(lider.saidas() / 'cache' / extrator / f'{nome}.npz')
    caminho = z['caminho'].astype(str)
    ini = inicio_s(z['inicio'])
    filename = np.array([Path(c).name for c in caminho])
    if nome == 'focal':
        chave = [chave_focal(c) for c in caminho]
    else:
        chave = list(zip(filename.tolist(), ini.tolist()))
    return {'caminho': caminho, 'filename': filename, 'inicio_s': ini,
            'X': z[campo].astype(np.float32), 'chave': chave}


# ============================ ALVOS ============================

@lru_cache(maxsize=None)
def _alvos_focais_por_chave() -> dict:
    df = lider.importar('dados').focais()
    return {chave_focal(f): a for f, a in zip(df['filename'], df['alvo'])}


def alvos_focais(caminhos) -> np.ndarray:
    """(N, 234) float32: 1 no primary_label, 0,5 nos secondary_labels (train.csv)."""
    tab = _alvos_focais_por_chave()
    return np.stack([tab[chave_focal(c)] for c in caminhos]).astype(np.float32)


@lru_cache(maxsize=None)
def lss_df() -> pd.DataFrame:
    """
        As 739 janelas LSS (dados.lss() do lider) + coluna 'valid' da Site-22,
        ordenadas por (filename, inicio). 'inicio' em segundos; 'alvo' = vetor 234.
    """
    df = lider.importar('dados').lss()
    div = pd.read_csv(lider.saidas() / 'divisoes' / f'{DIVISAO}.csv')
    df = df.merge(div, on=['filename', 'inicio'], how='left', validate='one_to_one')
    if df['valid'].isna().any():
        raise ValueError("Janelas LSS sem divisão Site-22.")
    df['valid'] = df['valid'].astype(bool)
    return df.sort_values(['filename', 'inicio']).reset_index(drop=True)


def chaves_lss() -> list:
    df = lss_df()
    return list(zip(df['filename'].tolist(), df['inicio'].astype(int).tolist()))


def alvos_lss() -> np.ndarray:
    return np.stack(lss_df()['alvo'].to_numpy()).astype(np.float32)


# ============================ PSEUDO-RÓTULOS ============================

def carregar_pl(iteracao: int = 3, top: int = None) -> dict:
    """
        PL do ensemble do lider (gerado com --divisao site22, sem a validação).
        top: mantém as `top` janelas de maior peso_janela (None = todas).
    """
    z = np.load(lider.saidas() / 'pl' / DIVISAO / 'ensemble' / str(iteracao) / 'pseudo_rotulos.npz')
    peso = z['peso_janela'].astype(np.float32)
    ordem = np.argsort(-peso)
    if top is not None:
        ordem = ordem[:int(top)]
    caminho = z['caminho'].astype(str)[ordem]
    ini = inicio_s(z['inicio'][ordem])
    filename = np.array([Path(c).name for c in caminho])
    return {'caminho': caminho, 'filename': filename, 'inicio_s': ini,
            'chave': list(zip(filename.tolist(), ini.tolist())),
            'probs': z['probs'][ordem].astype(np.float32), 'peso': peso[ordem]}


# ============================ 5-FOLD FOCAL ============================

@lru_cache(maxsize=None)
def rotulos_cv() -> pd.DataFrame:
    """rotulos_cv/folds.csv + coluna 'chave' ('<rotulo>/<stem>')."""
    df = pd.read_csv(Path(PATH_ROTULOS_CV) / 'folds.csv', dtype={'rotulo': str})
    df['chave'] = [chave_focal(c) for c in df['caminho_arq']]
    return df


def classes_cv() -> list:
    """As 170 classes do protocolo focal, na ordem do rotulo_id."""
    df = rotulos_cv().drop_duplicates('rotulo_id').sort_values('rotulo_id')
    return df['rotulo'].astype(str).tolist()


def fold_csv(fold: int, parte: str) -> pd.DataFrame:
    """rotulos_cv/fold_<k>/<parte>.csv ('treino' | 'val' | 'teste') + 'chave'."""
    df = pd.read_csv(Path(PATH_ROTULOS_CV) / f'fold_{int(fold)}' / f'{parte}.csv', dtype={'rotulo': str})
    df['chave'] = [chave_focal(c) for c in df['caminho_arq']]
    return df


# ============================ CLI ============================

def resumo():
    f, l, u = (carregar_cache(n) for n in ('focal', 'lss', 'uss'))
    df = lss_df()
    print(f"focal: {len(f['X']):,} janelas, {len(set(f['chave'])):,} arquivos, dim {f['X'].shape[1]}")
    print(f"lss  : {len(l['X']):,} janelas | uss: {len(u['X']):,} janelas")
    print(f"LSS (dados.lss): {len(df)} janelas, {df['valid'].sum()} valid=True "
          f"({df.loc[df.valid, 'filename'].nunique()} arquivos), "
          f"{(~df['valid']).sum()} treino ({df.loc[~df.valid, 'filename'].nunique()} arquivos)")
    alinhar(l['chave'], chaves_lss())
    print("cache lss <-> dados.lss: todas as 739 chaves casam")
    cv = rotulos_cv()
    casam = cv['chave'].isin(set(f['chave'])).sum()
    print(f"rotulos_cv: {len(cv):,} amostras, {cv['rotulo'].nunique()} classes, "
          f"{casam:,} casam com o cache focal")
    print(f"classes: {len(classes_234())} | cobertas pelo Perch: {cobertas_perch().sum()} | "
          f"170 do CV no espaço 234: {(indice(classes_cv()) >= 0).sum()}")
    Y = alvos_lss()[df['valid'].to_numpy()]
    g = grupos_234()
    pos = (Y > 0).any(0)
    print("classes com positivo na validação: " + ', '.join(
        f"{gr} {int((pos & (g == gr)).sum())}" for gr in GRUPOS) + f" | total {int(pos.sum())}")
    pl = carregar_pl(3, top=5)
    print(f"PL it.3: top-5 peso {np.round(pl['peso'], 3).tolist()}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--resumo', action='store_true')
    a = ap.parse_args()
    if a.resumo:
        resumo()
    else:
        ap.print_help()
