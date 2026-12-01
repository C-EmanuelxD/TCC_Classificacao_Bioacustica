"""
TCC v2, passo 2: avaliador ÚNICO do protocolo Site-22 (protocolo b).

Entrada padrão de todos os cenários: um .npz com
    filename (str), inicio_s (int), probs (N, 234) float32
contendo pelo menos as 739 janelas LSS (as 262 valid=True são avaliadas; as outras
servem de contexto ao pós-processamento). Colunas de classes que o modelo NÃO
conhece = NaN (contam na cobertura, não no AUC).

Saídas (avaliacoes_v2/<ID>/): resumo.md, metricas.json; e uma linha (sobrescrita
pelo mesmo ID) em avaliacoes_v2/tabela_site22.csv.

Recortes reportados:
  - todas        : classes com ≥1 positivo na validação E score conhecido;
  - todas_acaso  : todas as classes com positivo; desconhecidas valem 0,5 (cobertura);
  - cobertas_203 : só as 203 classes do Perch (comparação justa com o Perch nativo);
  - por grupo    : Amphibia, Aves, Insecta, Mammalia, Reptilia;
  - IC95%        : bootstrap de ARQUIVOS (1000, seed 42), como o avaliar_soundscapes.py.

Regras do TCC v2: este script só MEDE. Nada é escolhido com estes números.

Uso:
    python src/tcc_v2/avaliar_site22.py --perch-nativo          # sanidade: ≈ 0,911 nas 203
    python src/tcc_v2/avaliar_site22.py --probs <npz> --id <ID>
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2
from tcc_v2 import dados_v2

# ============================ PARÂMETROS ============================

N_BOOTSTRAP = 1000
SEED = 42
AUC_ACASO = 0.5
REFERENCIA_PERCH_203 = 0.9112     # lider: validar.log (Perch nativo, pós próprio)
TOLERANCIA_SANIDADE = 0.005
TABELA = 'tabela_site22.csv'


# ============================ MÉTRICAS ============================

def auc_por_classe(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """AUC por coluna pela fórmula de postos (= roc_auc_score). NaN sem pos/neg ou score NaN."""
    Y = np.asarray(Y) > 0
    n_pos = Y.sum(0)
    n_neg = len(Y) - n_pos
    ok = (n_pos > 0) & (n_neg > 0) & np.isfinite(S).all(0)
    auc = np.full(Y.shape[1], np.nan)
    if ok.any():
        postos = rankdata(S[:, ok], axis=0)
        soma = (postos * Y[:, ok]).sum(0)
        auc[ok] = (soma - n_pos[ok] * (n_pos[ok] + 1) / 2) / (n_pos[ok] * n_neg[ok])
    return auc


def _media(v):
    return float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')


def _bootstrap(func, arquivos, n=N_BOOTSTRAP, seed=SEED):
    """Reamostra arquivos com reposição; func(idx) -> escalar."""
    rng = np.random.default_rng(seed)
    unicos = np.unique(arquivos)
    grupos = {a: np.flatnonzero(arquivos == a) for a in unicos}
    vals = []
    for _ in range(n):
        idx = np.concatenate([grupos[a] for a in rng.choice(unicos, len(unicos))])
        vals.append(func(idx))
    return np.asarray(vals, dtype=float)


def _ic(vals):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


# ============================ ALINHAMENTO ============================

def carregar_probs(caminho_npz) -> dict:
    z = np.load(caminho_npz, allow_pickle=False)
    return {'filename': z['filename'].astype(str), 'inicio_s': z['inicio_s'].astype(int),
            'probs': z['probs'].astype(np.float32)}


def salvar_probs(caminho_npz, filename, inicio_s, probs):
    Path(caminho_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho_npz, filename=np.asarray(filename).astype(str),
                        inicio_s=np.asarray(inicio_s).astype(np.int64),
                        probs=np.asarray(probs, dtype=np.float32))


def para_lss(filename, inicio_s, probs) -> np.ndarray:
    """Reordena para as 739 janelas de dados_v2.lss_df() (erro se faltar alguma)."""
    idx = dados_v2.alinhar(list(zip(map(str, filename), map(int, inicio_s))), dados_v2.chaves_lss())
    return np.asarray(probs, dtype=np.float32)[idx]


# ============================ AVALIAÇÃO ============================

def avaliar(probs_739: np.ndarray, ic: bool = True) -> dict:
    """probs_739 na ordem de dados_v2.lss_df(); avalia as valid=True."""
    df = dados_v2.lss_df()
    v = df['valid'].to_numpy()
    Y = dados_v2.alvos_lss()[v] > 0
    S = np.asarray(probs_739, dtype=np.float64)[v]
    arquivos = df.loc[v, 'filename'].to_numpy()
    grupos = dados_v2.grupos_234()
    cob = dados_v2.cobertas_perch()

    com_pos = Y.any(0)
    conhecida = np.isfinite(S).all(0)
    auc = auc_por_classe(Y, S)

    def macro(mask):
        return _media(auc[mask])

    r = {
        'n_janelas': int(v.sum()), 'n_arquivos': int(len(np.unique(arquivos))),
        'n_classes_com_positivo': int(com_pos.sum()),
        'n_classes_avaliadas': int((com_pos & conhecida).sum()),
        'cobertura': round(float((com_pos & conhecida).sum() / max(1, com_pos.sum())), 4),
        'auc_todas': macro(com_pos & conhecida),
        'auc_todas_acaso': float(np.mean(np.where(conhecida[com_pos], np.nan_to_num(auc[com_pos], nan=AUC_ACASO),
                                                  AUC_ACASO))),
        'auc_203': macro(com_pos & conhecida & cob),
        'n_classes_203': int((com_pos & conhecida & cob).sum()),
        'grupos': {g: {'n': int((com_pos & (grupos == g)).sum()),
                       'n_avaliadas': int((com_pos & conhecida & (grupos == g)).sum()),
                       'auc': macro(com_pos & conhecida & (grupos == g)),
                       'auc_203': macro(com_pos & conhecida & cob & (grupos == g))}
                   for g in dados_v2.GRUPOS},
    }
    if ic:
        def boot(mask):
            cols = np.flatnonzero(mask)
            return _ic(_bootstrap(lambda i: _media(auc_por_classe(Y[i][:, cols], S[i][:, cols])), arquivos))
        r['ic95_todas'] = boot(com_pos & conhecida)
        r['ic95_203'] = boot(com_pos & conhecida & cob)
    r['auc_por_classe'] = {dados_v2.classes_234()[j]: round(float(auc[j]), 4)
                           for j in np.flatnonzero(com_pos & conhecida)}
    return r


def diferenca_pareada(probs_a: np.ndarray, probs_b: np.ndarray, recorte: str = '203') -> dict:
    """
        ΔAUC = A − B nas MESMAS classes (com positivo e conhecidas pelos dois),
        com IC95% e p bilateral por bootstrap de arquivos.
    """
    df = dados_v2.lss_df()
    v = df['valid'].to_numpy()
    Y = dados_v2.alvos_lss()[v] > 0
    A, B = np.asarray(probs_a, float)[v], np.asarray(probs_b, float)[v]
    mask = Y.any(0) & np.isfinite(A).all(0) & np.isfinite(B).all(0)
    if recorte == '203':
        mask &= dados_v2.cobertas_perch()
    cols = np.flatnonzero(mask)
    arquivos = df.loc[v, 'filename'].to_numpy()

    def delta(i):
        return (_media(auc_por_classe(Y[i][:, cols], A[i][:, cols]))
                - _media(auc_por_classe(Y[i][:, cols], B[i][:, cols])))
    d = delta(np.arange(len(Y)))
    vals = _bootstrap(delta, arquivos)
    p = float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean())))
    return {'recorte': recorte, 'n_classes': int(len(cols)), 'delta': round(d, 4),
            'ic95': _ic(vals), 'p_bootstrap': round(p, 4)}


# ============================ SAÍDAS ============================

def _fmt(x):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.4f}'


def registrar(id_modelo: str, r: dict, descricao: str = '', extras: dict = None) -> Path:
    pasta = Path(PATH_SAIDA_V2) / id_modelo
    pasta.mkdir(parents=True, exist_ok=True)
    meta = {'id': id_modelo, 'descricao': descricao, **(extras or {}), **r}
    (pasta / 'metricas.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    linhas = [f'# {id_modelo}', '', descricao, '',
              f"Validação Site-22: {r['n_janelas']} janelas, {r['n_arquivos']} arquivos, "
              f"{r['n_classes_com_positivo']} classes com positivo; cobertura {r['cobertura']:.1%}.", '',
              '| Recorte | AUC | IC95% | classes |', '|---|---|---|---|',
              f"| todas (conhecidas) | {_fmt(r['auc_todas'])} | {r.get('ic95_todas', '—')} | {r['n_classes_avaliadas']} |",
              f"| todas (desconhecidas = 0,5) | {_fmt(r['auc_todas_acaso'])} | — | {r['n_classes_com_positivo']} |",
              f"| 203 cobertas pelo Perch | {_fmt(r['auc_203'])} | {r.get('ic95_203', '—')} | {r['n_classes_203']} |",
              '', '| Grupo | n | avaliadas | AUC | AUC (203) |', '|---|---|---|---|---|']
    linhas += [f"| {g} | {d['n']} | {d['n_avaliadas']} | {_fmt(d['auc'])} | {_fmt(d['auc_203'])} |"
               for g, d in r['grupos'].items()]
    (pasta / 'resumo.md').write_text('\n'.join(linhas) + '\n')

    linha = {'id': id_modelo, 'descricao': descricao,
             'auc_203': r['auc_203'], 'ic95_203': str(r.get('ic95_203', '')),
             'auc_todas': r['auc_todas'], 'ic95_todas': str(r.get('ic95_todas', '')),
             'auc_todas_acaso': r['auc_todas_acaso'], 'cobertura': r['cobertura'],
             **{f'auc_{g}': d['auc'] for g, d in r['grupos'].items()}}
    caminho = Path(PATH_SAIDA_V2) / TABELA
    tab = pd.read_csv(caminho) if caminho.exists() else pd.DataFrame()
    if len(tab):
        tab = tab[tab['id'] != id_modelo]
    pd.concat([tab, pd.DataFrame([linha])], ignore_index=True).to_csv(caminho, index=False)

    print(f"[{id_modelo}] AUC 203 = {_fmt(r['auc_203'])} {r.get('ic95_203', '')} | "
          f"todas = {_fmt(r['auc_todas'])} | cobertura {r['cobertura']:.0%} | "
          + ' '.join(f"{g[:4]} {_fmt(d['auc'])}" for g, d in r['grupos'].items() if d['n'] >= 5))
    return pasta


def avaliar_npz(caminho_npz, id_modelo, descricao='', extras=None) -> dict:
    p = carregar_probs(caminho_npz)
    r = avaliar(para_lss(p['filename'], p['inicio_s'], p['probs']))
    registrar(id_modelo, r, descricao, extras)
    return r


# ============================ PERCH NATIVO (sanidade) ============================

def probs_perch_nativo(pos: bool = True) -> np.ndarray:
    """Sigmoide dos logits nativos do Perch nas 739 janelas (NaN fora das 203), com o pós do lider."""
    from tcc_v2 import pos_proc_v2
    c = dados_v2.carregar_cache('lss', campo='logits_comp')
    p = para_lss(c['filename'], c['inicio_s'], 1 / (1 + np.exp(-c['X'])))
    return pos_proc_v2.pos_perch(p) if pos else p


def sanidade_perch():
    bruto = probs_perch_nativo(pos=False)
    pp = probs_perch_nativo(pos=True)
    df = dados_v2.lss_df()
    for id_m, p, desc in (('perch_nativo_bruto', bruto, 'Perch v2 nativo, sem pós'),
                          ('perch_nativo', pp, 'Perch v2 nativo + pós próprio do lider (POS_PERCH)')):
        salvar_probs(Path(PATH_SAIDA_V2) / id_m / 'probs_lss.npz', df['filename'], df['inicio'], p)
        r = avaliar(p)
        registrar(id_m, r, desc)
    delta = r['auc_203'] - REFERENCIA_PERCH_203
    ok = abs(delta) <= TOLERANCIA_SANIDADE
    print(f"[sanidade] Perch nativo 203 = {r['auc_203']:.4f} vs lider {REFERENCIA_PERCH_203} "
          f"(Δ {delta:+.4f}) -> {'OK' if ok else 'FALHOU: revisar alinhamento/pós'}")
    return ok


# ============================ CLI ============================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Avaliador único Site-22 (TCC v2).')
    ap.add_argument('--probs', type=Path, help='.npz com filename, inicio_s, probs (N×234)')
    ap.add_argument('--id', type=str)
    ap.add_argument('--descricao', type=str, default='')
    ap.add_argument('--perch-nativo', action='store_true', help='sanidade: deve dar ≈ 0,911 nas 203')
    a = ap.parse_args()
    if a.perch_nativo:
        sys.exit(0 if sanidade_perch() else 1)
    if not (a.probs and a.id):
        ap.error('use --perch-nativo ou --probs <npz> --id <ID>')
    avaliar_npz(a.probs, a.id, a.descricao)
