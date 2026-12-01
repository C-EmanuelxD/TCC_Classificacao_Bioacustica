"""
TCC v2, passos 4/5: cenário H com embedding de modelo de fundação (Perch v2) + classificador
linear em GPU (LinearSVC hinge² ou logística OvR, src/tcc_v2/linear_gpu.py).

  H3 : embedding por janela de 5 s (1536) + linear, treinado SÓ nos focais.
  H8 : H3 + janelas LSS do S22 (valid=False, peso W) + janelas USS com pseudo-rótulo
       do ensemble do lider (top-N por peso_janela). Só no protocolo Site-22.
  (--extrator protopnet troca o embedding pelo do AudioProtoPNet, 1024: cenário extra.)

Protocolos:
  focal  (a): 5-fold de rotulos_cv (170 classes). Treina nas janelas dos arquivos de
              fold_k/treino.csv; o score do arquivo de teste é a MÉDIA das janelas;
              grava avaliacoes/cv/<ID>/fold_k/ via protocolo_cv.avaliar_fold.
  site22 (b): treina com TODAS as janelas focais (espaço 234) [+ LSS S22 + PL],
              prediz as 739 janelas LSS e avalia as 262 valid=True (bruto, _pp, _pp_perch).

Escolha de W e N (H8) SÓ em dev (--dev): GroupKFold(5) por ARQUIVO nas 477 janelas
valid=False do S22; treina com focais + 4/5 do S22 (+PL) e prevê o 1/5; AUC OOF.
Limitação registrada: o PL do lider foi gerado por modelos que viram todo o LSS do S22,
então o OOF de dev é levemente otimista para N > 0 (não afeta a validação Site-22).

Limitação do F1 focal: o Perch foi treinado em Xeno-canto/iNaturalist, que podem conter
gravações dos focais -> F1 focal do H3 é otimista frente a H1/H2. No soundscape não vale.

Uso (raiz do repo):
    python src/tcc_v2/h_perch.py --protocolo site22 --perda logistica
    python src/tcc_v2/h_perch.py --protocolo focal --fold 0 --perda logistica
    python src/tcc_v2/h_perch.py --dev --perda logistica
    python src/tcc_v2/h_perch.py --protocolo site22 --perda logistica --lss-peso 3 --pl-top 20000 --id H8_log
"""

from pathlib import Path
import argparse
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2
from tcc_v2 import avaliar_site22, dados_v2, pos_proc_v2
from tcc_v2.linear_gpu import ClassificadorLinear

# ============================ PARÂMETROS ============================

C_REG = 1.0          # valor do H1/H2; substituído pelo C escolhido em dev (escolher_C), se existir
GRADE_C = (1e-5, 1e-4, 1e-3, 1e-2)
# Medido em 07/11 (logística, Perch, dev S22): 100 / 300 / 5000 iterações -> AUC 0,8488 / 0,8497 / 0,8497
# (7 s / 51 s / 29 min). O critério de parada do liblinear não é atingido pelo L-BFGS, então limitamos.
MAX_ITER = 300
PL_ITER_PADRAO = 3
GRADE_LSS_PESO = (1.0, 3.0, 10.0)
GRADE_PL_TOP = (0, 20000)
N_DEV_FOLDS = 5
SIGLA = {'hinge2': 'svm', 'logistica': 'log'}


C_ATIVO = C_REG      # C em uso; definido por definir_C() no início de cada execução


def _arquivo_C(perda: str, extrator: str = 'perch') -> Path:
    suf = '' if extrator == 'perch' else '_' + ''.join(ch if ch.isalnum() else '_' for ch in extrator)
    return Path(PATH_SAIDA_V2) / f'C_escolhido_{SIGLA[perda]}{suf}.json'


def definir_C(perda: str, extrator: str = 'perch', feats: dict = None) -> float:
    """Usa o C já escolhido em dev para (perda, extrator); se não houver, escolhe agora (só dev)."""
    global C_ATIVO
    C_ATIVO = C_de(perda, extrator) if _arquivo_C(perda, extrator).exists() else escolher_C(perda, extrator, feats)
    print(f"[C] {perda}/{extrator}: C = {C_ATIVO:g}")
    return C_ATIVO


def C_de(perda: str, extrator: str = 'perch') -> float:
    """C escolhido em dev para esta perda (fallback: C_REG)."""
    arq = _arquivo_C(perda, extrator)
    return float(json.loads(arq.read_text())['C']) if arq.exists() else C_REG


def escolher_C(perda: str, extrator: str = 'perch', feats: dict = None, grade=GRADE_C) -> float:
    """
        Escolhe C SÓ em dev: treina nos focais (como o H3) e mede o AUC nas 477 janelas
        valid=False do S22 (não usadas no treino do H3). Nunca olha as 262 valid=True.
    """
    feats = feats or carregar_features(extrator)
    treino, _ = indices_dev()
    X, Y, peso, _ = montar_treino(feats, perda)
    linhas = []
    for c in grade:
        t0 = time.time()
        clf = ClassificadorLinear(perda=perda, C=c, max_iter=MAX_ITER, verboso=False).ajustar(X, Y, peso)
        auc, n_cl = auc_oof(clf.pontuar(feats['lss_X'][treino]))
        linhas.append({'C': c, 'auc_dev': auc, 'n_classes': n_cl, 'iteracoes': clf.diagnostico['iteracoes'],
                       'convergidas': clf.diagnostico['classes_convergidas'], 'tempo_s': round(time.time() - t0, 1)})
        print(f"[dev C] {perda} C={c:g}: AUC dev {auc:.4f} | {clf.diagnostico['iteracoes']} iter, "
              f"{clf.diagnostico['classes_convergidas']}/{clf.diagnostico['classes_ativas']} convergidas, "
              f"{time.time() - t0:.0f} s", flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(_arquivo_C(perda, extrator).with_suffix('.csv'), index=False)
    melhor = float(tab.sort_values('auc_dev', ascending=False).iloc[0]['C'])
    _arquivo_C(perda, extrator).write_text(json.dumps({'C': melhor, 'perda': perda, 'extrator': extrator,
                                                       'grade': list(grade)}, indent=2))
    print(f"[dev C] escolhido C={melhor:g} -> {_arquivo_C(perda, extrator)}")
    return melhor


# ============================ FEATURES ============================

def carregar_features(extrator: str = 'perch') -> dict:
    """Embeddings focal / LSS (alinhado às 739 de lss_df) / USS do cache do lider."""
    f = dados_v2.carregar_cache('focal', extrator=extrator)
    l = dados_v2.carregar_cache('lss', extrator=extrator)
    u = dados_v2.carregar_cache('uss', extrator=extrator)
    X_lss = l['X'][dados_v2.alinhar(l['chave'], dados_v2.chaves_lss())]
    return {'focal_X': f['X'], 'focal_chave': np.array(f['chave']), 'focal_caminho': f['caminho'],
            'lss_X': X_lss, 'uss_X': u['X'], 'uss_chave': u['chave'], 'extrator': extrator}


# ============================ CONJUNTO DE TREINO (site22) ============================

def montar_treino(feats: dict, perda: str, lss_peso: float = 0.0, pl_top: int = 0,
                  pl_iter: int = PL_ITER_PADRAO, lss_idx=None):
    """
        (X, Y, peso) no espaço 234: focais (peso 1) + LSS de treino lss_idx (peso W)
        + USS top-N do PL (peso = peso_janela normalizado; hinge² usa Y≥0,5 e descarta
        janelas sem positivo; logística usa o alvo suave).
    """
    Xs = [feats['focal_X']]
    Ys = [dados_v2.alvos_focais(feats['focal_caminho'])]
    ps = [np.ones(len(Xs[0]), np.float32)]
    info = {'n_focal': len(Xs[0])}

    if lss_peso > 0:
        if lss_idx is None:
            lss_idx = np.flatnonzero(~dados_v2.lss_df()['valid'].to_numpy())
        Xs.append(feats['lss_X'][lss_idx])
        Ys.append(dados_v2.alvos_lss()[lss_idx])
        ps.append(np.full(len(lss_idx), lss_peso, np.float32))
        info['n_lss'] = int(len(lss_idx))

    if pl_top > 0:
        pl = dados_v2.carregar_pl(pl_iter, top=pl_top)
        idx = dados_v2.alinhar(feats['uss_chave'], pl['chave'])
        Y = pl['probs']
        peso = pl['peso'] / max(float(pl['peso'].max()), 1e-6)
        if perda == 'hinge2':
            Y = (Y >= 0.5).astype(np.float32)
            manter = Y.any(1)
            idx, Y, peso = idx[manter], Y[manter], peso[manter]
        Xs.append(feats['uss_X'][idx])
        Ys.append(Y.astype(np.float32))
        ps.append(peso.astype(np.float32))
        info['n_pl'] = int(len(idx))

    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(ps), info


def ajustar(X, Y, peso, perda):
    return ClassificadorLinear(perda=perda, C=C_ATIVO, max_iter=MAX_ITER).ajustar(X, Y, peso_amostra=peso)


# ============================ PROTOCOLO SITE-22 ============================

def rodar_site22(perda: str, lss_peso: float, pl_top: int, pl_iter: int, id_modelo: str,
                 extrator: str = 'perch', feats: dict = None):
    feats = feats or carregar_features(extrator)
    X, Y, peso, info = montar_treino(feats, perda, lss_peso, pl_top, pl_iter)
    t0 = time.time()
    clf = ajustar(X, Y, peso, perda)
    t_tr = time.time() - t0
    probs = clf.pontuar(feats['lss_X'])
    desc = (f"{extrator} {feats['lss_X'].shape[1]}d + {perda} (C={C_ATIVO:g}); treino: focais"
            + (f" + LSS S22 (peso {lss_peso:g})" if lss_peso > 0 else '')
            + (f" + PL it.{pl_iter} top-{pl_top}" if pl_top > 0 else ''))
    print(f"[{id_modelo}] treino {info} em {t_tr:.0f} s | {clf.diagnostico}")
    res = pos_proc_v2.avaliar_variantes(probs, id_modelo, desc)
    meta = Path(PATH_SAIDA_V2) / id_modelo / 'treino.json'
    meta.write_text(json.dumps({'perda': perda, 'C': C_ATIVO, 'lss_peso': lss_peso, 'pl_top': pl_top,
                                'pl_iter': pl_iter, 'extrator': extrator, 'tempo_treino_s': round(t_tr, 1),
                                **info, 'diagnostico': {k: str(v) for k, v in clf.diagnostico.items()}},
                               indent=2, ensure_ascii=False))
    return res


# ============================ DEV (escolha de W e N) ============================

def indices_dev():
    """(treino_idx nas 739, divisões GroupKFold por arquivo) — só janelas valid=False do S22."""
    df = dados_v2.lss_df()
    treino = np.flatnonzero(~df['valid'].to_numpy())
    grupos = df['filename'].to_numpy()[treino]
    return treino, list(GroupKFold(N_DEV_FOLDS).split(treino, groups=grupos))


def oof_s22(feats: dict, perda: str, lss_peso: float, pl_top: int, pl_iter: int = PL_ITER_PADRAO):
    """Scores OOF (477, 234) nas janelas de treino do S22 (cada arquivo previsto sem ser visto)."""
    treino, divs = indices_dev()
    oof = np.full((len(treino), 234), np.nan, np.float32)
    for tr, te in divs:
        X, Y, peso, _ = montar_treino(feats, perda, lss_peso, pl_top, pl_iter, lss_idx=treino[tr])
        clf = ClassificadorLinear(perda=perda, C=C_ATIVO, max_iter=MAX_ITER, verboso=False).ajustar(X, Y, peso)
        oof[te] = clf.pontuar(feats['lss_X'][treino[te]])
    return oof


def auc_oof(oof: np.ndarray) -> tuple:
    treino, _ = indices_dev()
    Yt = dados_v2.alvos_lss()[treino] > 0
    auc = avaliar_site22.auc_por_classe(Yt, oof)
    m = Yt.any(0) & np.isfinite(auc)
    return float(np.nanmean(auc[m])), int(m.sum())


def rodar_dev(perda: str, pl_iter: int, extrator: str = 'perch', grade_w=GRADE_LSS_PESO,
              grade_n=GRADE_PL_TOP, feats: dict = None, nome_csv: str = None) -> dict:
    """OOF por arquivo no LSS do S22 (valid=False). Nunca olha as 262 valid=True."""
    feats = feats or carregar_features(extrator)
    linhas = []
    for w, n in itertools.product(grade_w, grade_n):
        t0 = time.time()
        auc, n_cl = auc_oof(oof_s22(feats, perda, w, n, pl_iter))
        linha = {'perda': perda, 'lss_peso': w, 'pl_top': n, 'auc_oof': auc,
                 'n_classes': n_cl, 'tempo_s': round(time.time() - t0, 1)}
        linhas.append(linha)
        print(f"[dev] W={w:g} N={n:>6} -> AUC OOF {auc:.4f} ({n_cl} classes, {linha['tempo_s']:.0f} s)",
              flush=True)
    tab = pd.DataFrame(linhas)
    caminho = Path(PATH_SAIDA_V2) / (nome_csv or
                                     f'H8_dev_{SIGLA[perda]}{"" if extrator == "perch" else "_" + extrator}.csv')
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(caminho, index=False)
    melhor = tab.sort_values('auc_oof', ascending=False).iloc[0].to_dict()
    print(f"[dev] melhor: W={melhor['lss_peso']:g} N={int(melhor['pl_top'])} (AUC OOF {melhor['auc_oof']:.4f}) "
          f"-> {caminho}")
    return melhor


# ============================ PROTOCOLO FOCAL (5-fold) ============================

def rodar_focal(fold: int, perda: str, id_modelo: str, extrator: str = 'perch', feats: dict = None):
    from classificador import protocolo_cv
    feats = feats or carregar_features(extrator)
    classes = dados_v2.classes_cv()
    col = dados_v2.indice(classes)                       # 170 colunas no espaço 234
    chave = feats['focal_chave']
    tr = dados_v2.fold_csv(fold, 'treino')
    te = dados_v2.fold_csv(fold, 'teste')
    # .astype(str): com dtype object o np.isin compara par a par (minutos); com texto, ordena
    m_tr = np.isin(chave, tr['chave'].to_numpy().astype(str))
    m_te = np.isin(chave, te['chave'].to_numpy().astype(str))

    Y = dados_v2.alvos_focais(feats['focal_caminho'][m_tr])[:, col]
    t0 = time.time()
    clf = ajustar(feats['focal_X'][m_tr], Y, None, perda)
    t_tr = time.time() - t0

    t0 = time.time()
    s_jan = clf.pontuar(feats['focal_X'][m_te])
    jan = pd.DataFrame(s_jan).assign(chave=chave[m_te]).groupby('chave').mean()
    jan = jan.loc[te['chave'].to_numpy()]               # ordem do teste.csv
    scores = jan.to_numpy()
    t_inf = time.time() - t0

    y_true = te['rotulo_id'].to_numpy()
    y_pred = np.nanargmax(np.nan_to_num(scores, nan=-np.inf), axis=1)
    params = {'extrator': extrator, 'dim': int(feats['focal_X'].shape[1]), 'perda': perda, 'C': C_ATIVO,
              'agregacao': 'média dos scores das janelas de 5 s', 'n_janelas_treino': int(m_tr.sum()),
              'n_janelas_teste': int(m_te.sum())}
    protocolo_cv.avaliar_fold(id_modelo, fold, f'{extrator} + {perda} (TCC v2)', y_true, y_pred,
                              te['caminho_arq'].tolist(), t_tr, t_inf, params, scores,
                              np.arange(len(classes)), classes)


# ============================ CLI ============================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='H3/H8: embedding Perch + classificador linear (TCC v2).')
    ap.add_argument('--protocolo', choices=('site22', 'focal'), default='site22')
    ap.add_argument('--fold', type=int, nargs='*', default=None, help='focal: folds (padrão 0..4)')
    ap.add_argument('--perda', choices=tuple(SIGLA), default='logistica')
    ap.add_argument('--lss-peso', type=float, default=0.0)
    ap.add_argument('--pl-top', type=int, default=0)
    ap.add_argument('--pl-iter', type=int, default=PL_ITER_PADRAO)
    ap.add_argument('--extrator', choices=('perch', 'protopnet'), default='perch')
    ap.add_argument('--dev', action='store_true', help='escolhe W e N em OOF no S22 e roda o H8 final')
    ap.add_argument('--id', type=str, default=None)
    a = ap.parse_args()

    feats = carregar_features(a.extrator)
    suf = '' if a.extrator == 'perch' else f'_{a.extrator}'
    definir_C(a.perda, a.extrator, feats)
    if a.dev:
        best = rodar_dev(a.perda, a.pl_iter, a.extrator, feats=feats)
        rodar_site22(a.perda, best['lss_peso'], int(best['pl_top']), a.pl_iter,
                     a.id or f'H8_{SIGLA[a.perda]}{suf}', a.extrator, feats)
    elif a.protocolo == 'site22':
        base = 'H8' if (a.lss_peso > 0 or a.pl_top > 0) else 'H3'
        rodar_site22(a.perda, a.lss_peso, a.pl_top, a.pl_iter,
                     a.id or f'{base}_{SIGLA[a.perda]}{suf}', a.extrator, feats)
    else:
        for k in (a.fold if a.fold else range(5)):
            rodar_focal(k, a.perda, a.id or f'H3_{SIGLA[a.perda]}{suf}', a.extrator, feats)
