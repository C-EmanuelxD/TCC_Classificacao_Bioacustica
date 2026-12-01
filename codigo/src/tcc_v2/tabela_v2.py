"""
TCC v2, passo 9: tabela única da monografia (protocolo Site-22) + diferenças pareadas.

Lê avaliacoes_v2/tabela_site22.csv (preenchida pelo avaliar_site22.py) e os probs_lss.npz
de cada cenário, e grava avaliacoes_v2/tabela_monografia.md com:
  - uma linha por cenário: extrator, +LSS/PL, +pós, +fusão Perch; AUC 203 [IC95%],
    AUC todas, cobertura e AUC por grupo (Insecta, Amphibia, Aves);
  - E2_lider: números fixos da replicação (RESULTADOS_REPLICACAO.md; ensemble de 7);
  - diferenças pareadas (bootstrap de arquivos): H3×Perch nativo, H8×H3, CP×H8, _pp×bruto.

Uso:
    python src/tcc_v2/tabela_v2.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2
from tcc_v2 import avaliar_site22

# ============================ PARÂMETROS ============================

# Ordem e rótulos das linhas: (prefixo do ID, cenário, extrator, +LSS/PL)
FAMILIAS = [
    ('perch_nativo', 'Perch v2 nativo', 'Perch (cabeça própria)', '—'),
    ('E1', 'E1 (TCC original)', 'convnext_base FT, 170 cl.', 'não'),
    ('E206', 'E206 (TCC original)', 'convnext_base FT, 206 cl.', 'não'),
    ('C5s', 'C5s', 'LPQ+RLBP 5 s (4 faixas)', 'LSS+PL (dev)'),
    ('CP_precoce', 'C + Perch (precoce)', 'PCA(textura) + Perch', 'LSS+PL (dev)'),
    ('CP_tardio', 'C + Perch (tardio)', 'rank blend C5s/H8', 'LSS+PL (dev)'),
    ('H3', 'H3', 'Perch 1536', 'não'),
    ('H8', 'H8', 'Perch 1536', 'LSS+PL (dev)'),
]
E2_LIDER = [
    ('E2_lider', 'E2: replicação do vencedor (ensemble de 7)', 'CNNs destiladas + NS', 'LSS+PL', 'sim', 'não',
     0.946, 0.828),
    ('E2_lider_perch', 'E2 + fusão Perch', 'CNNs destiladas + NS', 'LSS+PL', 'sim', 'sim', 0.949, None),
]
PARES = [  # (A, B, descrição)
    ('H3_log', 'perch_nativo', 'H3 (logística) × Perch nativo'),
    ('H3_svm', 'perch_nativo', 'H3 (SVM) × Perch nativo'),
    ('H8_log', 'H3_log', 'H8 × H3 (logística)'),
    ('H8_svm', 'H3_svm', 'H8 × H3 (SVM)'),
    ('CP_precoce_log', 'H8_log', 'C+Perch precoce × H8 (logística)'),
    ('CP_tardio_log', 'H8_log', 'C+Perch tardio × H8 (logística)'),
    ('H8_log_pp', 'H8_log', 'pós × bruto (H8 log)'),
    ('E206_pp', 'E206', 'pós × bruto (E206)'),
    ('H8_log_pp_perch', 'E206_pp_perch', 'H8 log (pós+Perch) × E206 (pós+Perch)'),
    ('H8_svm', 'perch_nativo', 'H8 (SVM) × Perch nativo'),
    ('H8_svm_pp_perch', 'perch_nativo', 'H8 SVM (pós+Perch) × Perch nativo'),
    ('H8_svm_pp_perch', 'E206_pp_perch', 'H8 SVM (pós+Perch) × E206 (pós+Perch)'),
    ('H8_svm', 'H8_log', 'SVM × logística (H8)'),
    ('C5s_svm', 'H8_svm', 'C5s × H8 (SVM)'),
    ('CP_precoce_svm', 'H8_svm', 'C+Perch precoce × H8 (SVM)'),
    ('CP_tardio_svm', 'H8_svm', 'C+Perch tardio × H8 (SVM)'),
]


def _fmt(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return '—'
    return '—' if not np.isfinite(x) else f'{x:.3f}'


def _probs(id_modelo):
    c = Path(PATH_SAIDA_V2) / id_modelo / 'probs_lss.npz'
    if not c.exists():
        return None
    p = avaliar_site22.carregar_probs(c)
    return avaliar_site22.para_lss(p['filename'], p['inicio_s'], p['probs'])


def gerar():
    tab = pd.read_csv(Path(PATH_SAIDA_V2) / avaliar_site22.TABELA)
    linhas = ['# Tabela da monografia — protocolo Site-22 (TCC v2)', '',
              'Validação: 262 janelas de soundscape rotulado fora do site S22 (26 arquivos, 61 classes com '
              'positivo). AUC-ROC macro; IC95% por bootstrap de arquivos. "todas" = classes com positivo que o '
              'modelo conhece (ver cobertura). Nada foi escolhido nestas janelas.', '',
              '| ID | Cenário | Extrator | +LSS/PL | +pós | +Perch | AUC 203 [IC95%] | AUC todas | cobertura '
              '| Insecta | Amphibia | Aves |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for pref, nome, extr, lss in FAMILIAS:
        sel = tab[tab['id'].str.match(rf'^{pref}(_|$)')].sort_values('id')
        for _, r in sel.iterrows():
            idm = r['id']
            pos = 'sim' if '_pp' in idm or idm == 'perch_nativo' else 'não'
            fus = 'sim' if idm.endswith('_perch') and idm != 'perch_nativo' else 'não'
            perda = ' (SVM)' if '_svm' in idm else (' (logística)' if '_log' in idm else '')
            linhas.append(f"| `{idm}` | {nome}{perda} | {extr} | {lss} | {pos} | {fus} | "
                          f"{_fmt(r['auc_203'])} {r.get('ic95_203', '') if isinstance(r.get('ic95_203'), str) else ''} | "
                          f"{_fmt(r['auc_todas'])} | {_fmt(r['cobertura'])} | {_fmt(r.get('auc_Insecta'))} | "
                          f"{_fmt(r.get('auc_Amphibia'))} | {_fmt(r.get('auc_Aves'))} |")
    for idm, nome, extr, lss, pos, fus, a203, atodas in E2_LIDER:
        linhas.append(f"| `{idm}` | {nome} | {extr} | {lss} | {pos} | {fus} | {_fmt(a203)} (fixo) | "
                      f"{_fmt(atodas)} | 1.000 | 0.704 | 0.940 | 0.937 |")

    linhas += ['', '## Diferenças pareadas (mesmas classes, bootstrap de arquivos)', '',
               '| Comparação | classes | ΔAUC 203 | IC95% | p |', '|---|---|---|---|---|']
    for a, b, desc in PARES:
        pa, pb = _probs(a), _probs(b)
        if pa is None or pb is None:
            continue
        d = avaliar_site22.diferenca_pareada(pa, pb, '203')
        linhas.append(f"| {desc} | {d['n_classes']} | {d['delta']:+.3f} | {d['ic95']} | {d['p_bootstrap']} |")

    saida = Path(PATH_SAIDA_V2) / 'tabela_monografia.md'
    saida.write_text('\n'.join(linhas) + '\n')
    print('\n'.join(linhas))
    print(f'\n-> {saida}')


if __name__ == '__main__':
    gerar()
