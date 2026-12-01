"""
TCC v2, passo 8: cenário C (textura handcraft) sozinho e fundido com o Perch.

  C5s        : textura LPQ+RLBP (5 s, banda cheia, 4 faixas; textura_5s.py) -> mapa χ²
               (AdditiveChi2Sampler, sample_steps=2) -> scaler -> linear (hinge² / logística).
               Pergunta: quanto a textura sozinha alcança em campo?
  CP_precoce : [PCA(textura χ²) -> n, embedding Perch 1536] -> scaler -> linear.
               Pergunta: a textura acrescenta algo ao modelo de fundação?
  CP_tardio  : rank blend w·C5s + (1−w)·H8 (sem retreino). Pergunta: complementaridade.

Treino no protocolo Site-22 = o mesmo do H8 (focais + LSS S22 com peso W + PL top-N),
com W e N lidos do dev do H8 (avaliacoes_v2/H8_dev_<perda>.csv). O PCA é ajustado só nos
focais (não supervisionado; sem rótulos e sem LSS). n do PCA e w do tardio: escolhidos SÓ em
dev (OOF por arquivo no S22, as mesmas divisões do h_perch.py). O PL só entra se houver
textura das janelas USS (textura_5s.py --conjunto uss --pl-top N).

Protocolo focal (5-fold, 170 classes): C5s e CP_precoce com --protocolo focal --fold k
(score do arquivo = média das ≤3 janelas). IDs: C5s_<perda>, CP_<perda> em avaliacoes/cv/.

Uso:
    python src/tcc_v2/c_perch.py --variante C5s --perda logistica
    python src/tcc_v2/c_perch.py --variante CP_precoce --perda logistica --dev
    python src/tcc_v2/c_perch.py --variante CP_tardio --perda logistica
    python src/tcc_v2/c_perch.py --variante C5s --protocolo focal --perda logistica
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import AdditiveChi2Sampler

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2
from tcc_v2 import avaliar_site22, dados_v2, h_perch, pos_proc_v2, textura_5s

# ============================ PARÂMETROS ============================

CHI2_PASSOS = 2
GRADE_PCA = (128, 256, 512)
PCA_PADRAO = 256
GRADE_W_TARDIO = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
SEED = 42


# ============================ FEATURES ============================

def _chi2(X):
    return AdditiveChi2Sampler(sample_steps=CHI2_PASSOS).fit_transform(np.clip(X, 0, None)).astype(np.float32)


def _carregar_textura(conjunto):
    caminho = textura_5s.DIR_SAIDA / f'{conjunto}.npz'
    if not caminho.exists():
        return None
    z = np.load(caminho, allow_pickle=False)
    return {k: z[k] for k in z.files}


def features_textura(pca: int = None, com_perch: bool = False) -> dict:
    """
        Dict no formato de h_perch.montar_treino (focal_X, focal_caminho, focal_chave, lss_X,
        uss_X, uss_chave) com textura χ² [→ PCA] [+ Perch, mesmas janelas].
    """
    f, l, u = (_carregar_textura(c) for c in ('focal', 'lss', 'uss'))
    if f is None or l is None:
        raise FileNotFoundError(f"Rode antes textura_5s.py --conjunto focal e --conjunto lss ({textura_5s.DIR_SAIDA})")
    Xf, Xl = _chi2(f['X']), _chi2(l['X'])
    Xu = _chi2(u['X']) if u is not None else None
    if com_perch:
        p = PCA(n_components=pca, random_state=SEED).fit(Xf)        # só focais, sem rótulos
        Xf, Xl = p.transform(Xf).astype(np.float32), p.transform(Xl).astype(np.float32)
        Xu = p.transform(Xu).astype(np.float32) if Xu is not None else None
        pf = dados_v2.carregar_cache('focal')
        pos = {(k, s): i for i, (k, s) in enumerate(zip(pf['chave'], pf['inicio_s'].tolist()))}
        idx = np.array([pos[(k, int(s))] for k, s in zip(f['chave'], f['inicio_s'])])
        Xf = np.hstack([Xf, pf['X'][idx]])
        pl = dados_v2.carregar_cache('lss')
        Xl = np.hstack([Xl, pl['X'][dados_v2.alinhar(pl['chave'], list(zip(map(str, l['filename']),
                                                                           map(int, l['inicio_s']))))]])
        if Xu is not None:
            pu = dados_v2.carregar_cache('uss')
            Xu = np.hstack([Xu, pu['X'][dados_v2.alinhar(pu['chave'], list(zip(map(str, u['filename']),
                                                                               map(int, u['inicio_s']))))]])
    # LSS na ordem de lss_df()
    Xl = Xl[dados_v2.alinhar(list(zip(map(str, l['filename']), map(int, l['inicio_s']))), dados_v2.chaves_lss())]
    feats = {'focal_X': Xf, 'focal_caminho': f['caminho'].astype(str), 'focal_chave': f['chave'].astype(str),
             'lss_X': Xl, 'extrator': 'textura' + ('+perch' if com_perch else '')}
    if Xu is not None:
        feats['uss_X'] = Xu
        feats['uss_chave'] = list(zip(map(str, u['filename']), map(int, u['inicio_s'])))
    return feats


def config_h8(perda: str) -> tuple:
    """(W, N) escolhidos no dev do H8 (sem olhar a validação)."""
    caminho = Path(PATH_SAIDA_V2) / f'H8_dev_{h_perch.SIGLA[perda]}.csv'
    if not caminho.exists():
        print(f"[c_perch] {caminho} não existe: usando W=3, N=0")
        return 3.0, 0
    b = pd.read_csv(caminho).sort_values('auc_oof', ascending=False).iloc[0]
    return float(b['lss_peso']), int(b['pl_top'])


def _ajustar_pl(feats, n):
    if n > 0 and 'uss_X' not in feats:
        print("[c_perch] sem textura USS: PL desligado (rode textura_5s.py --conjunto uss)")
        return 0
    if n > 0 and len(feats['uss_X']) < n:
        print(f"[c_perch] só {len(feats['uss_X'])} janelas USS com textura: N reduzido")
        return len(feats['uss_X'])
    return n


# ============================ VARIANTES ============================

def rodar_c5s(perda, protocolo, folds):
    feats = features_textura()
    sig = h_perch.SIGLA[perda]
    h_perch.definir_C(perda, 'textura', feats)
    if protocolo == 'focal':
        for k in folds:
            h_perch.rodar_focal(k, perda, f'C5s_{sig}', 'textura', feats)
        return
    w, n = config_h8(perda)
    n = _ajustar_pl(feats, n)
    h_perch.rodar_site22(perda, w, n, h_perch.PL_ITER_PADRAO, f'C5s_{sig}', 'textura', feats)


def rodar_precoce(perda, protocolo, folds, dev, pca):
    sig = h_perch.SIGLA[perda]
    w, n = config_h8(perda)
    h_perch.definir_C(perda, 'textura_perch', features_textura(PCA_PADRAO, com_perch=True))
    if dev:
        linhas = []
        for nc in GRADE_PCA:
            feats = features_textura(nc, com_perch=True)
            auc, ncl = h_perch.auc_oof(h_perch.oof_s22(feats, perda, w, _ajustar_pl(feats, n)))
            linhas.append({'pca': nc, 'auc_oof': auc, 'n_classes': ncl})
            print(f"[dev CP_precoce] PCA {nc}: AUC OOF {auc:.4f}", flush=True)
        tab = pd.DataFrame(linhas)
        tab.to_csv(Path(PATH_SAIDA_V2) / f'CP_precoce_dev_{sig}.csv', index=False)
        pca = int(tab.sort_values('auc_oof', ascending=False).iloc[0]['pca'])
        print(f"[dev CP_precoce] escolhido PCA {pca}")
    else:
        arq = Path(PATH_SAIDA_V2) / f'CP_precoce_dev_{sig}.csv'
        if arq.exists():                       # reaproveita o n escolhido em dev
            pca = int(pd.read_csv(arq).sort_values('auc_oof', ascending=False).iloc[0]['pca'])
            print(f"[CP_precoce] PCA {pca} (escolhido em dev: {arq.name})")
    feats = features_textura(pca, com_perch=True)
    if protocolo == 'focal':
        for k in folds:
            h_perch.rodar_focal(k, perda, f'CP_{sig}', f'textura PCA{pca} + perch', feats)
        return
    h_perch.rodar_site22(perda, w, _ajustar_pl(feats, n), h_perch.PL_ITER_PADRAO, f'CP_precoce_{sig}',
                         f'textura PCA{pca} + perch', feats)


def rodar_tardio(perda):
    """w escolhido em dev com os OOF do C5s e do H8; aplica nos probs brutos já salvos."""
    sig = h_perch.SIGLA[perda]
    w_lss, n = config_h8(perda)
    f_tex = features_textura()
    f_h = h_perch.carregar_features('perch')
    h_perch.definir_C(perda, 'textura', f_tex)
    oof_c = pos_proc_v2.para_unitario(h_perch.oof_s22(f_tex, perda, w_lss, _ajustar_pl(f_tex, n)))
    h_perch.definir_C(perda, 'perch', f_h)
    oof_h = pos_proc_v2.para_unitario(h_perch.oof_s22(f_h, perda, w_lss, n))
    rank = lambda p: pos_proc_v2.lider.importar('pos_processamento').rank_colunas(np.nan_to_num(p, nan=0.0))  # noqa: E731
    linhas = []
    for w in GRADE_W_TARDIO:
        mix = w * rank(oof_c) + (1 - w) * rank(oof_h)
        mix[:, ~np.isfinite(oof_h).all(0)] = np.nan
        auc, _ = h_perch.auc_oof(mix)
        linhas.append({'w_textura': w, 'auc_oof': auc})
        print(f"[dev CP_tardio] w={w:.1f}: AUC OOF {auc:.4f}", flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(Path(PATH_SAIDA_V2) / f'CP_tardio_dev_{sig}.csv', index=False)
    w = float(tab.sort_values('auc_oof', ascending=False).iloc[0]['w_textura'])

    pc = avaliar_site22.carregar_probs(Path(PATH_SAIDA_V2) / f'C5s_{sig}' / 'probs_lss.npz')
    ph = avaliar_site22.carregar_probs(Path(PATH_SAIDA_V2) / f'H8_{sig}' / 'probs_lss.npz')
    c = pos_proc_v2.para_unitario(avaliar_site22.para_lss(pc['filename'], pc['inicio_s'], pc['probs']))
    h = pos_proc_v2.para_unitario(avaliar_site22.para_lss(ph['filename'], ph['inicio_s'], ph['probs']))
    mix = (w * rank(c) + (1 - w) * rank(h)).astype(np.float32)
    mix[:, ~np.isfinite(h).all(0)] = np.nan
    print(f"[CP_tardio] w escolhido em dev = {w:.1f}")
    pos_proc_v2.avaliar_variantes(mix, f'CP_tardio_{sig}', f'rank blend {w:.1f}·C5s + {1 - w:.1f}·H8 ({perda})')


# ============================ CLI ============================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Cenário C com textura 5 s e Perch (TCC v2).')
    ap.add_argument('--variante', choices=('C5s', 'CP_precoce', 'CP_tardio'), required=True)
    ap.add_argument('--perda', choices=tuple(h_perch.SIGLA), default='logistica')
    ap.add_argument('--protocolo', choices=('site22', 'focal'), default='site22')
    ap.add_argument('--fold', type=int, nargs='*', default=None)
    ap.add_argument('--dev', action='store_true', help='CP_precoce: escolhe o n do PCA em OOF no S22')
    ap.add_argument('--pca', type=int, default=PCA_PADRAO)
    a = ap.parse_args()
    folds = a.fold if a.fold else range(5)
    if a.variante == 'C5s':
        rodar_c5s(a.perda, a.protocolo, folds)
    elif a.variante == 'CP_precoce':
        rodar_precoce(a.perda, a.protocolo, folds, a.dev, a.pca)
    else:
        rodar_tardio(a.perda)
