"""Métricas focais (5 folds) dos modelos novos do TCC v2, a partir dos predicoes.csv.

Uso (da raiz do projeto, D:/TCC_inovado): python monografia/metricas_focais_v2.py Final/codigo/avaliacoes/cv

Mesma lógica do comparar.py antigo: média ± desvio por fold, IC95% bootstrap do OOF,
bootstrap pareado do ΔF1-macro (p pela aproximação normal) e McNemar exato, ambos com Holm.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
RAIZ = Path(sys.argv[1])
MODELOS = ['C5s_svm', 'C5s_log', 'CP_svm', 'CP_log', 'H3_svm', 'H3_log', 'H3c_svm', 'H3c_log']
PARES = [('H3_svm', 'H3_log'), ('CP_log', 'H3_log'), ('CP_svm', 'H3_svm'),
         ('C5s_svm', 'C5s_log'), ('C5s_log', 'H3_log'), ('CP_svm', 'CP_log'),
         ('H3c_svm', 'H3_svm'), ('H3c_log', 'H3_log')]


def ler(modelo):
    linhas = []
    for k in range(5):
        with open(RAIZ / modelo / f'fold_{k}' / 'predicoes.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                top5 = [int(x) for x in r['top5'].split(';')]
                linhas.append((r['caminho_arq'], k, int(r['y_true']), int(r['y_pred']),
                               int(r['y_true']) in top5))
    linhas.sort()
    return linhas


def f1_macro(y, p, K=170):
    tp = np.bincount(y[y == p], minlength=K).astype(float)
    n_true = np.bincount(y, minlength=K).astype(float)
    n_pred = np.bincount(p, minlength=K).astype(float)
    labels = (n_true + n_pred) > 0
    prec = np.divide(tp, n_pred, out=np.zeros(K), where=n_pred > 0)
    rec = np.divide(tp, n_true, out=np.zeros(K), where=n_true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return f1[labels].mean(), rec[n_true > 0].mean()


def holm(ps):
    ordem = np.argsort(ps)
    m = len(ps)
    aj = np.empty(m)
    acum = 0.0
    for i, idx in enumerate(ordem):
        acum = max(acum, min(1.0, (m - i) * ps[idx]))
        aj[idx] = acum
    return aj


dados = {m: ler(m) for m in MODELOS}
chaves = [l[0] for l in dados[MODELOS[0]]]
for m in MODELOS:
    assert [l[0] for l in dados[m]] == chaves, m
y = np.array([l[2] for l in dados[MODELOS[0]]])
fold = np.array([l[1] for l in dados[MODELOS[0]]])
print('amostras OOF:', len(y), 'classes:', len(np.unique(y)))

rng = np.random.default_rng(42)
B = 1000
idx_boot = [rng.integers(0, len(y), len(y)) for _ in range(B)]

pred = {m: np.array([l[3] for l in dados[m]]) for m in MODELOS}
top5 = {m: np.array([l[4] for l in dados[m]]) for m in MODELOS}
f1_boot = {}
print('\nModelo | Acurácia | F1-macro | IC95% F1 (OOF) | Revocação | Top-5 | F1 por fold')
for m in MODELOS:
    accs, f1s, recs, t5s = [], [], [], []
    for k in range(5):
        s = fold == k
        f1k, reck = f1_macro(y[s], pred[m][s])
        accs.append((y[s] == pred[m][s]).mean()); f1s.append(f1k); recs.append(reck)
        t5s.append(top5[m][s].mean())
    fb = np.array([f1_macro(y[i], pred[m][i])[0] for i in idx_boot])
    f1_boot[m] = fb
    lo, hi = np.percentile(fb, [2.5, 97.5])
    print(f'{m} | {np.mean(accs):.3f} ± {np.std(accs, ddof=1):.3f} | {np.mean(f1s):.3f} ± {np.std(f1s, ddof=1):.3f}'
          f' | [{lo:.3f}; {hi:.3f}] | {np.mean(recs):.3f} | {np.mean(t5s):.3f} | '
          + ' '.join(f'{v:.4f}' for v in f1s))

print('\nPares (A × B) | ΔF1 OOF | IC95% | p F1 | p McNemar | (Holm depois)')
res = []
for a, b in PARES:
    d_obs = f1_macro(y, pred[a])[0] - f1_macro(y, pred[b])[0]
    d = f1_boot[a] - f1_boot[b]
    lo, hi = np.percentile(d, [2.5, 97.5])
    z = d_obs / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0
    p_f1 = math.erfc(abs(z) / math.sqrt(2))
    ca, cb = y == pred[a], y == pred[b]
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = n10 + n01
    kmin = min(n10, n01)
    p_mc = min(1.0, 2 * sum(math.comb(n, i) for i in range(kmin + 1)) / 2 ** n) if n else 1.0
    res.append((a, b, d_obs, lo, hi, p_f1, p_mc, n10, n01))
pf = holm(np.array([r[5] for r in res]))
pm = holm(np.array([r[6] for r in res]))
for r, h1, h2 in zip(res, pf, pm):
    a, b, d_obs, lo, hi, p_f1, p_mc, n10, n01 = r
    print(f'{a} × {b} | {d_obs:+.4f} | [{lo:+.4f}; {hi:+.4f}] | {h1:.4g} | {h2:.4g} | só A={n10} só B={n01}')
