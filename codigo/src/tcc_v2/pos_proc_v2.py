"""
TCC v2, passo 6: pós-processamento do vencedor (T6) + fusão com o Perch nativo,
aplicáveis a QUALQUER modelo que entregue probs (739, 234) nas janelas LSS.

Cadeia (funções do lider, parâmetros FIXOS de config.POS_FT; nada é ajustado aqui):
  1. prior de site λ 0,5 — presença das espécies no LSS de TREINO (valid=False) do site;
  2. reforço pelo máximo da classe no arquivo, α 0,2;
  3. suavização temporal por classe ([⅓,⅓,⅓] Amphibia/Insecta, [0,2;0,6;0,2] demais);
  4. suavização por gênero (α 0,15) e por classe taxonômica (α 0,05).
Fusão: rank blend 0,8·modelo + 0,2·Perch nativo (com o pós próprio do Perch), só nas 203
classes cobertas; nas demais fica o modelo.

Detalhes:
  - o pós roda POR ARQUIVO, nas janelas LSS ordenadas por início (2–12 por arquivo);
  - exige probabilidades em [0, 1] (o prior soma λ no logit). Scores sem limite
    (hinge²) passam antes por uma sigmoide (monotônica: o AUC bruto não muda);
  - colunas desconhecidas pelo modelo (NaN) entram como 0 e voltam a NaN no fim.

Adaptadores dos modelos antigos (comitê = média dos 5 checkpoints):
  --importar-e1   avaliacoes/soundscapes/probs_fold_*.npy      (739×170, ordem rotulos_cv)
  --importar-e206 avaliacoes_206/soundscapes/probs_fold_*.npy  (739×206, ordem metricas.json)
  (linhas na ordem de rotulos_soundscapes/todos.csv)

Uso:
    python src/tcc_v2/pos_proc_v2.py --importar-e1 --importar-e206
    python src/tcc_v2/pos_proc_v2.py --entrada avaliacoes_v2/H3_log/probs_lss.npz --id H3_log
  -> avalia <ID> (bruto), <ID>_pp e <ID>_pp_perch.
"""

from functools import lru_cache
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2, PATH_ROTULOS_SOUNDSCAPES, RAIZ_REPO
from tcc_v2 import avaliar_site22, dados_v2, lider

# ============================ PARÂMETROS ============================

N_FOLDS = 5
DIR_E1 = RAIZ_REPO / 'avaliacoes' / 'soundscapes'
DIR_E206 = RAIZ_REPO / 'avaliacoes_206' / 'soundscapes'
CLASSES_E206 = RAIZ_REPO / 'avaliacoes_206' / 'cv' / 'E206' / 'fold_0' / 'metricas.json'


# ============================ PÓS-PROCESSAMENTO ============================

@lru_cache(maxsize=None)
def _pos():
    """PosProcessador do lider com priors SÓ do LSS de treino (valid=False)."""
    df = dados_v2.lss_df()
    return lider.importar('pos_processamento').PosProcessador(df[~df['valid']].reset_index(drop=True))


def _por_arquivo(probs_739: np.ndarray, func) -> np.ndarray:
    """Aplica func(p_arquivo, site) em cada arquivo LSS (janelas consecutivas de lss_df)."""
    df = dados_v2.lss_df()
    site = lider.importar('dados').site
    out = np.empty_like(probs_739, dtype=np.float32)
    for nome, idx in df.groupby('filename', sort=False).indices.items():
        idx = np.sort(idx)
        out[idx] = func(probs_739[idx], site(nome))
    return out


def para_unitario(probs: np.ndarray) -> np.ndarray:
    """Sigmoide se houver valores fora de [0, 1] (scores de hinge²); mantém NaN."""
    p = np.asarray(probs, dtype=np.float32)
    fin = p[np.isfinite(p)]
    if fin.size and (fin.min() < 0 or fin.max() > 1):
        p = 1 / (1 + np.exp(-np.clip(p, -50, 50)))
    return p


def _com_mascara(probs, func):
    nan = ~np.isfinite(probs).all(0)
    out = func(np.nan_to_num(probs, nan=0.0))
    out[:, nan] = np.nan
    return out


def pos_processar(probs_739: np.ndarray) -> np.ndarray:
    """Cadeia fine-tuned do lider, por arquivo."""
    p = para_unitario(probs_739)
    return _com_mascara(p, lambda q: _por_arquivo(q, lambda x, s: _pos().finetuned(x, s)))


def pos_perch(probs_739: np.ndarray) -> np.ndarray:
    """Cadeia própria do Perch nativo (máximo em janelas de 5/12 chunks + taxonomia), por arquivo."""
    return _com_mascara(np.asarray(probs_739, np.float32),
                        lambda q: _por_arquivo(q, lambda x, s: _pos().perch(x)))


@lru_cache(maxsize=None)
def _perch_pp() -> np.ndarray:
    return avaliar_site22.probs_perch_nativo(pos=True)


def fundir_perch(probs_739: np.ndarray, peso_modelo: float = None) -> np.ndarray:
    """Rank blend com o Perch nativo (pós próprio) nas 203 cobertas; colunas NaN continuam NaN."""
    pp = lider.importar('pos_processamento')
    cfg = lider.cfg()
    w = cfg.PESO_FINETUNED if peso_modelo is None else peso_modelo
    cob = dados_v2.cobertas_perch()
    nan = ~np.isfinite(probs_739).all(0)
    out = pp.rank_blend(np.nan_to_num(probs_739, nan=0.0), np.nan_to_num(_perch_pp(), nan=0.0),
                        cob, w_ft=w, w_perch=1 - w).astype(np.float32)
    out[:, nan] = np.nan
    return out


def avaliar_variantes(probs_739: np.ndarray, id_modelo: str, descricao: str = '') -> dict:
    """Avalia e grava <ID>, <ID>_pp e <ID>_pp_perch."""
    df = dados_v2.lss_df()
    pp = pos_processar(probs_739)
    fu = fundir_perch(pp)
    res = {}
    for sufixo, p, desc in (('', probs_739, descricao),
                            ('_pp', pp, f'{descricao} + pós-processamento (T6)'),
                            ('_pp_perch', fu, f'{descricao} + pós + fusão Perch 0,8/0,2')):
        idm = f'{id_modelo}{sufixo}'
        avaliar_site22.salvar_probs(Path(PATH_SAIDA_V2) / idm / 'probs_lss.npz',
                                    df['filename'], df['inicio'], p)
        res[idm] = avaliar_site22.avaliar(p)
        avaliar_site22.registrar(idm, res[idm], desc)
    return res


# ============================ ADAPTADORES E1 / E206 ============================

def _importar_antigo(diretorio: Path, classes: list, id_modelo: str, descricao: str) -> np.ndarray:
    trechos = pd.read_csv(PATH_ROTULOS_SOUNDSCAPES / 'todos.csv')
    folds = [np.load(diretorio / f'probs_fold_{k}.npy').astype(np.float32) for k in range(N_FOLDS)]
    if folds[0].shape != (len(trechos), len(classes)):
        raise ValueError(f"{diretorio}: shape {folds[0].shape} ≠ ({len(trechos)}, {len(classes)})")
    comite = np.mean(folds, axis=0)
    idx = dados_v2.indice(classes)
    probs = np.full((len(trechos), 234), np.nan, np.float32)
    probs[:, idx[idx >= 0]] = comite[:, idx >= 0]
    p739 = avaliar_site22.para_lss(trechos['filename'], trechos['inicio_s'], probs)
    print(f"[{id_modelo}] {len(classes)} classes ({(idx >= 0).sum()} no espaço 234), comitê de {N_FOLDS} folds")
    avaliar_variantes(p739, id_modelo, descricao)
    return p739


def importar_e1():
    return _importar_antigo(DIR_E1, dados_v2.classes_cv(), 'E1',
                            'E1: convnext_base fine-tuned (170 classes), comitê dos 5 folds')


def importar_e206():
    classes = json.loads(CLASSES_E206.read_text())['classes']
    return _importar_antigo(DIR_E206, [str(c) for c in classes], 'E206',
                            'E206: convnext_base fine-tuned (206 classes + aumento), comitê dos 5 folds')


# ============================ CLI ============================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Pós-processamento T6 + fusão Perch (TCC v2).')
    ap.add_argument('--entrada', type=Path, help='.npz (filename, inicio_s, probs N×234)')
    ap.add_argument('--id', type=str)
    ap.add_argument('--descricao', type=str, default='')
    ap.add_argument('--importar-e1', action='store_true')
    ap.add_argument('--importar-e206', action='store_true')
    a = ap.parse_args()
    if a.importar_e1:
        importar_e1()
    if a.importar_e206:
        importar_e206()
    if a.entrada:
        if not a.id:
            ap.error('--entrada exige --id')
        p = avaliar_site22.carregar_probs(a.entrada)
        avaliar_variantes(avaliar_site22.para_lss(p['filename'], p['inicio_s'], p['probs']), a.id, a.descricao)
    if not (a.importar_e1 or a.importar_e206 or a.entrada):
        ap.print_help()
