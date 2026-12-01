"""Gera as figuras novas da monografia final (TCC v2) em monografia/figuras_final/.

Uso (da raiz D:\\TCC_inovado):  python monografia/gerar_figuras_final.py

Lê os AUCs da validação Site-22 dos metricas.json em Final/codigo/avaliacoes_v2/<ID>/.
Os números que só existem em relatórios .md entram como constantes, com a fonte ao lado.
Requer apenas numpy e matplotlib.
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

RAIZ = Path(__file__).resolve().parent.parent
V2 = RAIZ / 'Final' / 'codigo' / 'avaliacoes_v2'
SAIDA = Path(__file__).resolve().parent / 'figuras_final'
ANTIGAS = Path(__file__).resolve().parent / 'figuras'

# Paleta de referência (modo claro): três primeiros slots categóricos + tintas neutras.
AZUL, LARANJA, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
TINTA, TINTA_2, MUDA = '#0b0b0b', '#52514e', '#898781'
GRADE, EIXO, FUNDO = '#e1e0d9', '#c3c2b7', '#ffffff'

# E2 (replicação do vencedor, ensemble de 7, pós; 203 classes).
# Fonte: Final/RESULTADOS_REPLICACAO.md §5 (as probabilidades do ensemble não foram salvas).
E2_POS, E2_POS_PERCH = 0.946, 0.949

# F1-macro focal (5 folds, 170 classes). Fontes: monografia antiga (E1 0,787; E206 0,778 nas
# 170 classes comuns, comparar_206.py) e predicoes.csv dos folds (H3, C5s, CP).
F1_FOCAL = {
    'E1': 0.787, 'E206': 0.778,
    'H3_log': 0.820, 'H3_svm': 0.814,
    'CP_precoce_log': 0.819, 'CP_precoce_svm': 0.809,
    'C5s_log': 0.305, 'C5s_svm': 0.295,
}
CV = RAIZ / 'Final' / 'codigo' / 'avaliacoes' / 'cv'


def f1_focal(id_):
    """F1-macro médio dos 5 folds lido dos resultados (modelos novos) ou da tabela acima."""
    if id_ in F1_FOCAL:
        return F1_FOCAL[id_]
    vals = [json.loads((CV / id_ / f'fold_{k}' / 'metricas.json').read_text(encoding='utf-8'))['f1_macro']
            for k in range(5)]
    return sum(vals) / len(vals)


def auc(id_):
    with open(V2 / id_ / 'metricas.json', encoding='utf-8') as f:
        m = json.load(f)
    return m['auc_203'], m.get('ic95_203')


def virgula(x, _pos=None, casas=2):
    return f'{x:.{casas}f}'.replace('.', ',')


def estilo():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.edgecolor': EIXO, 'axes.labelcolor': TINTA_2, 'axes.linewidth': 0.8,
        'xtick.color': MUDA, 'ytick.color': TINTA_2, 'xtick.labelcolor': TINTA_2,
        'axes.facecolor': FUNDO, 'figure.facecolor': FUNDO, 'savefig.facecolor': FUNDO,
        'legend.frameon': False,
    })


def limpar(ax, grade='x'):
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    ax.grid(axis=grade, color=GRADE, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)


def fig_escada():
    """AUC (recorte Perch) do caminho principal: bruto, + pós e + pós + Perch, numa escada de pontos."""
    linhas = [  # (rótulo, id base, tem fusão?)
        ('Perch v2 nativo', 'perch_nativo_bruto', False),
        ('E1 (1ª fase)', 'E1', True),
        ('C5s — textura', 'C5s_svm', True),
        ('H3c — ConvNeXt-ImageNet', 'H3c_svm', True),
        ('H3 — Perch', 'H3_svm', True),
        ('H8 — Perch + campo', 'H8_svm', True),
        ('H8 sem PL — Perch + LSS', 'H8_svm_semPL', True),
        ('CP precoce — textura + Perch', 'CP_precoce_svm', True),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    limpar(ax)
    for i, (rotulo, base, fusao) in enumerate(linhas):
        y = len(linhas) - 1 - i
        if base == 'perch_nativo_bruto':
            vals = [auc('perch_nativo_bruto')[0], auc('perch_nativo')[0], None]
        else:
            vals = [auc(base)[0], auc(base + '_pp')[0], auc(base + '_pp_perch')[0] if fusao else None]
        presentes = [v for v in vals if v is not None]
        # deslocamento vertical pequeno: pontos quase iguais (ex.: H8 bruto 0,926 e pós 0,929)
        # continuam visíveis em vez de um esconder o outro
        ys = (y + 0.17, y, y - 0.17)
        pares = [(v, yy) for v, yy in zip(vals, ys) if v is not None]
        ax.plot([v for v, _ in pares], [yy for _, yy in pares], color=EIXO, linewidth=1.5,
                zorder=1, solid_capstyle='round')
        for v, cor, yy in zip(vals, (AZUL, LARANJA, AQUA), ys):
            if v is not None:
                ax.scatter(v, yy, s=40, color=cor, edgecolors=FUNDO, linewidths=1.5, zorder=3)
        ax.text(1.012, y, virgula(presentes[-1], casas=3), va='center', fontsize=8,
                color=TINTA, transform=ax.get_yaxis_transform())
    ax.text(1.012, len(linhas) - 0.35, 'final', va='center', fontsize=7.5, color=MUDA,
            transform=ax.get_yaxis_transform())
    # E2 no mesmo nível de processamento: 0,946 só com pós; 0,949 com pós + fusão
    ax.axvspan(E2_POS, E2_POS_PERCH, color=GRADE, zorder=0, linewidth=0)
    ax.axvline(E2_POS, color=TINTA_2, linewidth=0.8, zorder=0)
    ax.axvline(E2_POS_PERCH, color=TINTA_2, linewidth=0.8, zorder=0)
    ax.text(E2_POS - 0.004, -0.5, 'E2 (vencedor): 0,946 com pós; 0,949 com fusão', ha='right',
            va='center', fontsize=7.5, color=TINTA_2)
    ax.set_yticks(range(len(linhas)))
    ax.set_yticklabels([r for r, _, _ in linhas][::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.70, 1.0)
    ax.set_ylim(-0.8, len(linhas) - 0.2)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(virgula))
    ax.set_xlabel('AUC macro nas classes cobertas pelo Perch (validação Site-22)')
    legenda = [Line2D([], [], marker='o', linestyle='', markersize=7, markerfacecolor=c,
                      markeredgecolor=FUNDO, label=t)
               for c, t in ((AZUL, 'bruto'), (LARANJA, '+ pós-processamento'),
                            (AQUA, '+ pós + fusão com o Perch'))]
    ax.legend(handles=legenda, loc='upper center', bbox_to_anchor=(0.40, -0.14), ncol=3,
              fontsize=8, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(SAIDA / 'site22_escada.png', dpi=300)
    plt.close(fig)


def fig_decomposicao():
    """Do E1 bruto ao H8 (SVM) com pós e fusão: cada passo acrescenta um componente."""
    e1 = auc('E1')[0]
    h3c = auc('H3c_svm')[0]
    h3 = auc('H3_svm')[0]
    h8 = auc('H8_svm')[0]
    h8p = auc('H8_svm_pp')[0]
    h8pp = auc('H8_svm_pp_perch')[0]
    passos = [
        ('E1\n(1ª fase)', None, e1),
        ('CNN genérica,\n5 s + linear\n(H3c)', e1, h3c),
        ('extrator\nPerch (H3)', h3c, h3),
        ('dados de\ncampo (H8)', h3, h8),
        ('pós-\nprocessamento', h8, h8p),
        ('fusão com\no Perch', h8p, h8pp),
        ('H8 final', None, h8pp),
    ]
    base = 0.5
    ref = E2_POS_PERCH                      # H8 final tem pós + fusão: comparar com o E2 com fusão
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    limpar(ax, grade='y')
    larg = 0.56
    for i, (rot, ini, fim) in enumerate(passos):
        if ini is None:
            ax.bar(i, fim - base, bottom=base, width=larg, color=AZUL, zorder=2)
            ax.text(i, fim - 0.012, virgula(fim, casas=3), ha='center', va='top', fontsize=8, fontweight='bold',
                    color='#ffffff')
        else:
            d = fim - ini
            ax.bar(i, d, bottom=ini, width=larg, color=AQUA if d >= 0 else LARANJA, zorder=2)
            topo = max(fim, ini)
            sinal = '+' if d >= 0 else '−'
            ax.text(i, topo + 0.006 if topo + 0.03 < ref else ref + 0.006, sinal + virgula(abs(d), casas=3),
                    ha='center', va='bottom', fontsize=8, color=TINTA)
        if i < len(passos) - 1:
            ax.plot([i + larg / 2, i + 1 - larg / 2], [fim, fim], color=MUDA, linewidth=0.8,
                    zorder=1)
    ax.axhline(ref, color=TINTA_2, linewidth=1, zorder=0)
    ax.text(-0.3, ref + 0.006, 'E2 com fusão 0,949', ha='left', va='bottom',
            fontsize=7.5, color=TINTA_2)
    ax.set_xticks(range(len(passos)))
    ax.set_xticklabels([p[0] for p in passos], fontsize=8)
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(base, 1.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: virgula(x, casas=1)))
    ax.set_ylabel('AUC no recorte Perch; 0,5 = acaso')
    fig.tight_layout()
    fig.savefig(SAIDA / 'decomposicao_ganho.png', dpi=300)
    plt.close(fig)


def fig_focal_campo():
    """F1-macro focal × AUC bruto em campo: o ranking focal não prevê o ranking em campo."""
    pontos = [  # (rótulo, id, fase, deslocamento do rótulo)
        ('E1', 'E1', 1, (6, -9)),
        ('E206', 'E206', 1, (-30, -9)),
        ('H3 log.', 'H3_log', 2, (-44, -3)),
        ('H3 SVM', 'H3_svm', 2, (6, -2)),
        ('CP log.', 'CP_precoce_log', 2, (6, -6)),
        ('CP SVM', 'CP_precoce_svm', 2, (-42, 2)),
        ('C5s log.', 'C5s_log', 2, (7, 0)),
        ('C5s SVM', 'C5s_svm', 2, (-48, -3)),
        ('H3c SVM', 'H3c_svm', 2, (7, -3)),
        ('H3c log.', 'H3c_log', 2, (7, -9)),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    limpar(ax, grade='both')
    for rot, id_, fase, desl in pontos:
        x, y = f1_focal(id_), auc(id_)[0]
        cor = LARANJA if fase == 1 else AZUL
        ax.scatter(x, y, s=48, color=cor, edgecolors=FUNDO, linewidths=1.5, zorder=3)
        ax.annotate(rot, (x, y), xytext=desl, textcoords='offset points', fontsize=8,
                    color=TINTA_2)
    ax.set_xlim(0.2, 0.9)
    ax.set_ylim(0.65, 1.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: virgula(x, casas=1)))
    ax.yaxis.set_major_formatter(FuncFormatter(virgula))
    ax.set_xlabel('F1-macro nos áudios focais (5 folds, 170 classes)')
    ax.set_ylabel('AUC bruta em campo (recorte Perch)')
    legenda = [Line2D([], [], marker='o', linestyle='', markersize=7, markerfacecolor=c,
                      markeredgecolor=FUNDO, label=t)
               for c, t in ((LARANJA, '1ª fase (espectrograma de 40 s, CNN ajustada)'),
                            (AZUL, '2ª fase (janelas de 5 s, classificador linear)'))]
    ax.legend(handles=legenda, loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(SAIDA / 'focal_vs_campo.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    SAIDA.mkdir(exist_ok=True)
    estilo()
    fig_escada()
    fig_decomposicao()
    fig_focal_campo()
    for nome in ('distribuicao_classes.png',):
        shutil.copy2(ANTIGAS / nome, SAIDA / nome)
    print('figuras em', SAIDA)
    for p in sorted(SAIDA.iterdir()):
        print(' ', p.name)
