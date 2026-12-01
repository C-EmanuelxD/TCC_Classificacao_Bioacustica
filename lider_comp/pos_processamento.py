"""Pós-processamento por arquivo [writeup]: cadeias separadas para os modelos
fine-tuned e para o Perch nativo (calibrações diferentes), e rank blending.

Fine-tuned, em ordem:
  1. prior de site (LSS, só o site), λ 0,5, em espaço logit
  2. reforço pelo máximo da classe no arquivo, α 0,20
  3. suavização temporal com kernel por classe: [⅓,⅓,⅓] Amphibia/Insecta, [0,2,0,6,0,2] demais
  4. suavização taxonômica: gênero α 0,15 e classe α 0,05
  (o delta TTA fica em predicao.py)
Perch nativo:
  1. mistura com o máximo em janelas de 5 chunks (α 0,7) e 12 chunks (α 0,05)
  2. suavização taxonômica: gênero α 0,15 e classe α 0,05

[escolha] onde o writeup não dá a fórmula: o prior soma λ ao logit das espécies
presentes no LSS do site; as misturas são lineares, p' = (1-α)·p + α·alvo; a
suavização taxonômica usa a média do grupo.
"""
import numpy as np
from scipy.ndimage import convolve1d, maximum_filter1d
from scipy.stats import rankdata

from . import config as C
from . import dados


# ---------------------------------------------------------------------------
# Peças
# ---------------------------------------------------------------------------
def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def priors_site(df_lss):
    """{site: vetor 0/1 das espécies vistas no LSS daquele site}."""
    return {s: (np.stack(g['alvo'].values).max(0) > 0).astype(np.float32)
            for s, g in df_lss.groupby('site')}


def prior_site(p, presenca, lam):
    if presenca is None or lam <= 0:
        return p
    return 1 / (1 + np.exp(-(_logit(p) + lam * presenca)))


def reforco_max_arquivo(p, alfa):
    return (1 - alfa) * p + alfa * p.max(0, keepdims=True)


def suavizar_por_classe(p, kernels_por_coluna):
    out = np.empty_like(p)
    for kernel, cols in kernels_por_coluna:
        k = np.asarray(kernel, np.float32)
        out[:, cols] = convolve1d(p[:, cols], k / k.sum(), axis=0, mode='nearest')
    return out


def suavizar_grupo(p, grupos, alfa):
    if alfa <= 0:
        return p
    out = p.copy()
    g = np.asarray(grupos)
    for gr in np.unique(g):
        cols = np.where(g == gr)[0]
        if len(cols) > 1:
            out[:, cols] = (1 - alfa) * p[:, cols] + alfa * p[:, cols].mean(1, keepdims=True)
    return out


def janela_max(p, tamanho, alfa):
    return (1 - alfa) * p + alfa * maximum_filter1d(p, size=tamanho, axis=0, mode='nearest')


# ---------------------------------------------------------------------------
# Cadeias
# ---------------------------------------------------------------------------
class PosProcessador:
    def __init__(self, df_lss=None):
        self.tx = dados.taxonomia()
        amph = self.tx['class_name'].isin(['Amphibia', 'Insecta']).values
        P = C.POS_FT
        self.kernels = [(P['kernel_amph_ins'], np.where(amph)[0]),
                        (P['kernel_outros'], np.where(~amph)[0])]
        self.priors = priors_site(df_lss if df_lss is not None else dados.lss())

    def taxonomia(self, p, alfa_genero, alfa_classe):
        p = suavizar_grupo(p, self.tx['genero'].values, alfa_genero)
        return suavizar_grupo(p, self.tx['class_name'].values, alfa_classe)

    def finetuned(self, p, site=None):
        P = C.POS_FT
        p = prior_site(p, self.priors.get(site), P['lambda_site'])
        p = reforco_max_arquivo(p, P['alfa_max_arquivo'])
        p = suavizar_por_classe(p, self.kernels)
        return self.taxonomia(p, P['alfa_genero'], P['alfa_classe'])

    def perch(self, p):
        P = C.POS_PERCH
        a_c, a_l = P['alfa_curta'], P['alfa_longa']
        p = ((1 - a_c - a_l) * p
             + a_c * maximum_filter1d(p, P['janela_curta'], axis=0, mode='nearest')
             + a_l * maximum_filter1d(p, P['janela_longa'], axis=0, mode='nearest'))
        return self.taxonomia(p, P['alfa_genero'], P['alfa_classe'])


# ---------------------------------------------------------------------------
# Rank blending
# ---------------------------------------------------------------------------
def rank_colunas(p):
    """Rank normalizado [0, 1] por coluna (classe), sobre todas as janelas."""
    return (rankdata(p, axis=0) - 1) / max(1, len(p) - 1)


def rank_blend(p_ft, p_perch, cobertas=None, w_ft=C.PESO_FINETUNED, w_perch=C.PESO_PERCH_NATIVO):
    """0,8·rank(fine-tuned) + 0,2·rank(Perch); classes fora do Perch ficam só com o FT."""
    r = rank_colunas(p_ft)
    if p_perch is None:
        return r
    mix = w_ft * r + w_perch * rank_colunas(p_perch)
    if cobertas is not None:
        mix[:, ~cobertas] = r[:, ~cobertas]
    return mix
