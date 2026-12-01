"""
Comparações pareadas do controle do extrator (H3c) no protocolo Site-22 e Holm sobre TODAS as
comparações reportadas na monografia (as 19 de tabela_monografia_novo.md + as novas).

Uso (raiz do repo do TCC):  python src/tcc_v2/comparar_h3c.py
"""

from pathlib import Path
import json
import sys

import numpy as np

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_V2
from tcc_v2 import avaliar_site22

# As 19 comparações já reportadas (p bruto do bootstrap de arquivos; 0 -> 0,001).
ANTIGAS = [
    ('H3 logística × Perch nativo', 0.004), ('H3 SVM × Perch nativo', 0.112), ('C5s × H8 (SVM)', 0.001),
    ('H8 × H3 (logística)', 0.024), ('H8 × H3 (SVM)', 0.002), ('H8 SVM sem PL × H3 SVM', 0.088),
    ('H8 SVM com × sem PL', 0.078), ('H8 SVM com × sem PL (pós + Perch)', 0.114),
    ('SVM × logística (H8)', 0.001), ('Pós × bruto (H8 logística)', 0.056), ('Pós × bruto (E206)', 0.001),
    ('H8 SVM × Perch nativo (bruto)', 0.214), ('H8 SVM (pós + Perch) × Perch nativo', 0.004),
    ('H8 SVM sem PL (pós + Perch) × Perch nativo', 0.004), ('H8 SVM (pós + Perch) × E206 (pós + Perch)', 0.004),
    ('H8 log. (pós + Perch) × E206 (pós + Perch)', 0.018), ('CP precoce × H8 (SVM)', 0.674),
    ('CP tardio × H8 (SVM)', 0.188), ('CP precoce × H8 (logística)', 0.246),
]
NOVAS = [  # (A, B, descrição)
    ('H3c_svm', 'H3_svm', 'H3c × H3 (SVM)'),
    ('H3c_log', 'H3_log', 'H3c × H3 (logística)'),
    ('H3c_svm', 'E1', 'H3c SVM × E1'),
]
P_MIN = 0.001   # resolução do bootstrap com 1.000 reamostragens


def _probs(id_modelo):
    p = avaliar_site22.carregar_probs(Path(PATH_SAIDA_V2) / id_modelo / 'probs_lss.npz')
    return avaliar_site22.para_lss(p['filename'], p['inicio_s'], p['probs'])


def holm(ps):
    ps = np.asarray(ps, float)
    ordem = np.argsort(ps, kind='stable')
    aj, acum = np.empty_like(ps), 0.0
    for i, j in enumerate(ordem):
        acum = max(acum, min(1.0, (len(ps) - i) * ps[j]))
        aj[j] = acum
    return aj


if __name__ == '__main__':
    novas = []
    for a, b, desc in NOVAS:
        d = avaliar_site22.diferenca_pareada(_probs(a), _probs(b), '203')
        d['descricao'] = desc
        novas.append(d)
        print(f"{desc}: Δ {d['delta']:+.4f} IC {d['ic95']} p {d['p_bootstrap']} ({d['n_classes']} classes)")
    nomes = [n for n, _ in ANTIGAS] + [d['descricao'] for d in novas]
    ps = [p for _, p in ANTIGAS] + [max(P_MIN, d['p_bootstrap']) for d in novas]
    aj = holm(ps)
    print(f'\nHolm sobre {len(ps)} comparações:')
    for n, p, q in zip(nomes, ps, aj):
        print(f'  {n}: p {p:.3f} -> Holm {q:.3f}')
    saida = Path(PATH_SAIDA_V2) / 'comparacoes_h3c.json'
    saida.write_text(json.dumps({'novas': novas, 'holm': dict(zip(nomes, [round(float(q), 3) for q in aj]))},
                                indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'-> {saida}')
