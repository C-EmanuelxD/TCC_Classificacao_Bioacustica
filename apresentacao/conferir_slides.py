"""Confere os números de campo da apresentação contra os resultados salvos.

Uso: python conferir_slides.py [defesa_tcc.pptx]   (precisa de python-pptx)

Lê as caixas de texto dos slides de apoio "Todas as variantes na validação Site-22" e do slide
"Cobertura e grupos taxonômicos" e compara cada valor com Final/codigo/avaliacoes_v2/<id>/metricas.json:
auc_203 (recorte Perch), auc_todas_acaso (desconhecidas = 0,5), cobertura e AUC por grupo.
Confere também os valores da cascata e da escada do resultado central.
"""
import json
import math
import re
import sys
from pathlib import Path

from pptx import Presentation

sys.stdout.reconfigure(encoding='utf-8')
AQUI = Path(__file__).resolve().parent
V2 = AQUI.parent / 'Final' / 'codigo' / 'avaliacoes_v2'
PPTX = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI / 'defesa_tcc.pptx'


def metricas(id_):
    txt = (V2 / id_ / 'metricas.json').read_text(encoding='utf-8')
    return json.loads(re.sub(r'\bNaN\b', 'null', txt))


def f3(v):
    return '–' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.3f}'.replace('.', ',')


def linhas_texto(slide):
    """Agrupa as caixas de texto por linha (posição vertical) e ordena por x."""
    caixas = [(round(sh.top / 914400, 2), sh.left, sh.text_frame.text.strip())
              for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    linhas = {}
    for y, x, t in caixas:
        chave = next((k for k in linhas if abs(k - y) < 0.05), y)
        linhas.setdefault(chave, []).append((x, t))
    return [[t for _, t in sorted(v)] for _, v in sorted(linhas.items())]


def id_variante(nome):
    nome = nome.replace(' (a)', '').strip()
    return {'Perch nativo (bruto)': 'perch_nativo_bruto', 'Perch nativo (pós)': 'perch_nativo',
            'CP_tardio_log (= H8_log)': 'CP_tardio_log'}.get(nome, nome)


def main():
    pres = Presentation(str(PPTX))
    erros, ok = [], 0

    def confere(onde, obtido, esperado):
        nonlocal ok
        if obtido != esperado:
            erros.append(f'{onde}: slide {obtido!r}, metricas.json {esperado!r}')
        else:
            ok += 1

    for i, s in enumerate(pres.slides, 1):
        titulo = linhas_texto(s)[0][0] if linhas_texto(s) else ''
        if titulo.startswith('Todas as variantes'):
            for ln in linhas_texto(s):
                if len(ln) != 6 or ln[0] == 'Variante' or ln[0].startswith('E2'):
                    continue
                m = metricas(id_variante(ln[0]))
                g = m['grupos']
                esperado = [f3(m['auc_203']), f3(m['auc_todas_acaso']), f'{round(m["cobertura"] * 100)}%',
                            f3(g['Amphibia']['auc']), f3(g['Aves']['auc'])]
                for nome, a, b in zip(['rec. Perch', 'desc=0,5', 'cobertura', 'anfíbios', 'aves'], ln[1:], esperado):
                    confere(f'slide {i} {ln[0]} {nome}', a, b)
        if titulo.startswith('Cobertura e grupos'):
            mapa = {'Perch nativo (pós)': 'perch_nativo', 'H3 SVM (pós + Perch)': 'H3_svm_pp_perch',
                    'H8 SVM (pós + Perch)': 'H8_svm_pp_perch', 'H8 SVM sem PL (pós + Perch)': 'H8_svm_semPL_pp_perch',
                    'CP precoce SVM (pós + Perch)': 'CP_precoce_svm_pp_perch'}
            for ln in linhas_texto(s):
                if ln and ln[0] in mapa:
                    g = metricas(mapa[ln[0]])['grupos']
                    confere(f'slide {i} {ln[0]} anfíbios', ln[1], f3(g['Amphibia']['auc']))
                    confere(f'slide {i} {ln[0]} aves', ln[2], f3(g['Aves']['auc']))
        if titulo.startswith('Resultado central'):
            textos = {t for ln in linhas_texto(s) for t in ln}
            for id_ in ('perch_nativo', 'E1_pp_perch', 'C5s_svm_pp_perch', 'H3c_svm_pp_perch', 'H3_svm_pp_perch',
                        'H8_svm_pp_perch', 'H8_svm_semPL_pp_perch', 'CP_precoce_svm_pp_perch'):
                v = f3(metricas(id_)['auc_203'])
                confere(f'slide {i} valor final {id_}', v if v in textos else 'ausente', v)
        if titulo.startswith('Decomposição do ganho'):
            textos = {t for ln in linhas_texto(s) for t in ln}
            a = {k: metricas(k)['auc_203'] for k in ('E1', 'H3c_svm', 'H3_svm', 'H8_svm', 'H8_svm_pp', 'H8_svm_pp_perch')}
            seq = list(a.values())
            for k in range(1, len(seq)):
                d = seq[k] - seq[k - 1]
                rot = ('+' if d >= 0 else '−') + f'{abs(d):.3f}'.replace('.', ',')
                confere(f'slide {i} passo {k}', rot if rot in textos else 'ausente', rot)
    print(f'{ok} valores conferidos, {len(erros)} divergências')
    for e in erros:
        print('  ', e)
    return 1 if erros else 0


if __name__ == '__main__':
    sys.exit(main())
