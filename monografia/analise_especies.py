"""Análise por espécie do H8 final (pós-processamento + fusão) na validação Site-22.

Uso (da raiz do projeto, D:/TCC_inovado): python monografia/analise_especies.py

Não treina nem avalia nada de novo: lê a AUC por classe já salva pelo avaliador do TCC v2
(metricas.json, chave auc_por_classe) e acrescenta nome, grupo, número de trechos positivos na
validação e número de gravações focais de cada espécie.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
RAIZ = Path(__file__).resolve().parent.parent
V2 = RAIZ / 'Final' / 'codigo' / 'avaliacoes_v2'
CARAC = RAIZ / 'Final' / 'dataset_caracteristicas'
N_EXTREMOS = 5


def auc_por_classe(id_):
    return json.loads((V2 / id_ / 'metricas.json').read_text(encoding='utf-8'))['auc_por_classe']


def ler_csv(caminho):
    with open(caminho, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


tax = {r['primary_label']: r for r in ler_csv(CARAC / 'taxonomy.csv')}
focais = Counter(r['primary_label'] for r in ler_csv(CARAC / 'train.csv'))

valid = {(r['filename'], int(r['inicio'])) for r in ler_csv(
    RAIZ / 'Final' / 'lider_comp' / 'saidas' / 'divisoes' / 'site22.csv') if r['valid'] == 'True'}
trechos, arquivos = Counter(), defaultdict(set)
n_valid = 0
for r in ler_csv(RAIZ / 'Final' / 'codigo' / 'rotulos_soundscapes' / 'todos.csv'):
    if (r['filename'], int(r['inicio_s'])) not in valid:
        continue
    n_valid += 1
    for c in r['rotulo'].split(';'):
        trechos[c] += 1
        arquivos[c].add(r['filename'])
assert n_valid == 262, n_valid

h8 = auc_por_classe('H8_svm_pp_perch')
perch = auc_por_classe('perch_nativo')
ordem = sorted(h8, key=lambda c: h8[c], reverse=True)
print(f'classes pontuadas pelo H8 final: {len(ordem)}; trechos de validação: {n_valid}\n')
def linha(i, c):
    t = tax.get(c, {})
    p = perch.get(c)
    return (f'{i + 1} | {c} | {t.get("scientific_name", "?")} | {t.get("class_name", "?")} | '
            f'{trechos[c]} | {len(arquivos[c])} | {focais.get(c, 0)} | {h8[c]:.3f} | '
            f'{"---" if p is None else f"{p:.3f}"}')


cab = 'posição | classe | nome científico | grupo | trechos | arquivos | focais | AUC H8 | AUC Perch'
print(f'== {N_EXTREMOS} menores AUC ==\n' + cab)
for i, c in enumerate(ordem):
    if i >= len(ordem) - N_EXTREMOS:
        print(linha(i, c))
print('\n== espécies sem gravação focal (aprendidas só com os trechos do S22) ==\n' + cab)
for i, c in enumerate(ordem):
    if focais.get(c, 0) == 0:
        print(linha(i, c))

perfeitas = [c for c in ordem if h8[c] >= 0.9995]
print(f'\nAUC = 1,000 no H8: {len(perfeitas)} classes, '
      f'{sum(1 for c in perfeitas if len(arquivos[c]) == 1)} delas com positivos em um único arquivo')
print('AUC < 0,8 no H8:', sum(1 for v in h8.values() if v < 0.8))
pos = sorted(trechos[c] for c in ordem)
print('trechos positivos por classe: mediana', pos[len(pos) // 2], '| classes com 1 trecho:',
      sum(1 for v in pos if v == 1))
