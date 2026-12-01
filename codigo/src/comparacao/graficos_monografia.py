"""
Figuras e tabelas de apoio à redação da monografia (protocolo 5-fold).

Lê apenas saídas já existentes — não retreina nada:
  avaliacoes/cv/<ID>/fold_<k>/predicoes.csv      (OOF de cada modelo)
  avaliacoes/checkpoints_cnn/fold_<k>/historico.csv (curvas do E1)
  avaliacoes/comparacao/tabela_final.csv / f1_pareado.csv (do comparar.py;
      o f1_pareado é recalculado aqui se não existir)
  dataset_caracteristicas/train.csv              (nome científico, táxon, autor)

e grava em avaliacoes/comparacao/monografia/:
  resumo_dataset.md, distribuicao_classes.{png,csv}  dataset e desbalanceamento
  curvas_treino_e1.png                               convergência do E1
  f1_por_fold.png                                    estabilidade entre folds
  f1_por_classe.csv                                  F1/precisão/recall por espécie
  f1_vs_amostras.png                                 efeito das classes raras
  melhores_piores_e1.md                              15 melhores / piores espécies
  confusao_e1.png, pares_confundidos_e1.md           erros do melhor modelo
  custo_vs_f1.png                                    custo × desempenho
  delta_f1_pareado.png                               ΔF1 pareado entre modelos
  vazamento_autor.{md,csv}                           limitação: autor visto no treino
  complementaridade.md                               acertos exclusivos / oráculo

Não depende de rotulos_cv/: o id da classe sai da pasta do caminho_arq.

Roda via:  python src/comparacao/graficos_monografia.py   (raiz do repo, após comparar.py)
"""

from pathlib import Path
import itertools
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES, DS_METADATA_PATH, DS_PATH
from comparacao import comparar
from comparacao.comparar import (
    COR_SERIE, COR_BASELINE, COR_SUPERFICIE, COR_TINTA, COR_TINTA_SEC, COR_GRADE,
)

# ============================ PARÂMETROS ============================

DIR_CV = comparar.DIR_CV
DIR_SAIDA = comparar.DIR_SAIDA / 'monografia'
DIR_CHECKPOINTS = PATH_SAIDA_AVALIACOES / 'checkpoints_cnn'

# Modelos da comparação principal (sem ablações e baselines).
MODELOS_PRINCIPAIS = ['C1', 'C2', 'H1', 'H2', 'E1']

# Modelo analisado em detalhe (confusão, melhores/piores, curvas).
MODELO_DETALHE = 'E1'

# Modelos no gráfico F1 × nº de amostras (≤ 3 para continuar legível).
MODELOS_F1_AMOSTRAS = ['C2', 'H1', 'E1']

# Pares da análise de complementaridade.
PARES_COMPLEMENTARIDADE = [('E1', 'H2'), ('H1', 'C2'), ('C2', 'C1'), ('E1', 'C2')]

N_MELHORES_PIORES = 15
N_PARES_CONFUNDIDOS = 20
N_FAIXAS_AMOSTRAS = 5   # faixas (quantis) de nº de amostras na tendência

TAXON_ALVO = comparar.TAXON_ALVO

# Paleta de referência (categórica fixa; sequencial azul; divergente azul↔vermelho).
CORES_CATEGORICAS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
RAMPA_SEQUENCIAL = ['#fcfcfb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
RAMPA_DIVERGENTE = ['#e34948', '#f0efec', '#2a78d6']
COR_EIXO = '#c3c2b7'
DPI = 200


# ============================ LEITURA ============================

def folds_existentes() -> list:
    """Folds detectados pelas pastas fold_<k> do modelo de detalhe (ou de qualquer modelo)."""
    pastas = list((DIR_CV / MODELO_DETALHE).glob('fold_*')) or list(DIR_CV.glob('*/fold_*'))
    return sorted({int(p.name.split('_')[1]) for p in pastas})


def mapa_classes(modelos: dict) -> list:
    """Lista primary_label na posição do rotulo_id (pasta do caminho_arq)."""
    todos = pd.concat([df[['caminho_arq', 'y_true']] for df in modelos.values()])
    todos['rotulo'] = todos['caminho_arq'].map(lambda c: re.split(r'[\\/]', str(c))[0])
    mapa = todos.drop_duplicates('y_true').set_index('y_true')['rotulo'].to_dict()
    n = max(mapa) + 1
    return [str(mapa.get(i, f'classe_{i}')) for i in range(n)]


def ler_metadados() -> pd.DataFrame:
    """train.csv do Kaggle (repo ou raiz do dataset); DataFrame vazio se ausente."""
    candidatos = [DS_METADATA_PATH / 'train.csv', DS_PATH / 'train.csv']
    caminho = next((c for c in candidatos if c.exists()), None)
    if caminho is None:
        print("[Aviso] train.csv não encontrado: nomes, táxon e autor ficam em branco.")
        return pd.DataFrame(columns=['primary_label', 'scientific_name', 'class_name',
                                     'author', 'filename'])
    return pd.read_csv(caminho, dtype={'primary_label': str},
                       usecols=['primary_label', 'scientific_name', 'class_name',
                                'author', 'filename'])


def info_classes(classes: list, meta: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por rotulo_id: primary_label, nome científico e táxon."""
    por_label = meta.drop_duplicates('primary_label').set_index('primary_label')
    info = pd.DataFrame({'rotulo_id': range(len(classes)), 'primary_label': classes})
    info['nome'] = [por_label['scientific_name'].get(c, c) for c in classes]
    info['taxon'] = [por_label['class_name'].get(c, '—') for c in classes]
    return info


def mapa_autores(meta: pd.DataFrame) -> pd.Series:
    """caminho_arq (.png) -> autor da gravação."""
    chave = meta['filename'].astype(str).str.replace(r'\.ogg$', '.png', regex=True)
    return pd.Series(meta['author'].to_numpy(), index=chave)


# ============================ MÉTRICAS ============================

def metricas_por_classe(y_t: np.ndarray, y_p: np.ndarray, n: int) -> dict:
    """Suporte, precisão, recall e F1 por classe (vetorizado)."""
    tp = np.bincount(y_t[y_t == y_p], minlength=n)
    n_pred = np.bincount(y_p, minlength=n)
    n_true = np.bincount(y_t, minlength=n)
    dividir = lambda a, b: np.divide(a, b, out=np.zeros(n), where=b > 0)
    return {
        'n_amostras': n_true,
        'precisao': dividir(tp, n_pred),
        'recall': dividir(tp, n_true),
        'f1': dividir(2 * tp, n_pred + n_true),
    }


# ============================ UTILITÁRIOS ============================

def _estilizar(ax, grade: str = 'y'):
    """Grade leve, eixos recessivos (mesmo estilo do comparar.plotar_f1)."""
    ax.set_facecolor(COR_SUPERFICIE)
    if grade:
        ax.grid(axis=grade, color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    for lado in ('left', 'bottom'):
        ax.spines[lado].set_color(COR_EIXO)
    ax.tick_params(colors=COR_TINTA_SEC, labelsize=8, length=0)


def _eixo_x_log(ax):
    """Escala log no x com rótulos inteiros (sem notação 2×10¹)."""
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _titulo(ax, texto: str):
    ax.set_title(texto, fontsize=10, color=COR_TINTA, loc='left')


def _rotulos_eixos(ax, x: str = None, y: str = None):
    if x:
        ax.set_xlabel(x, fontsize=9, color=COR_TINTA_SEC)
    if y:
        ax.set_ylabel(y, fontsize=9, color=COR_TINTA_SEC)


def _salvar(fig, nome: str):
    fig.tight_layout()
    caminho = DIR_SAIDA / nome
    fig.savefig(str(caminho), dpi=DPI, facecolor=COR_SUPERFICIE)
    plt.close(fig)
    print(f"  -> {caminho.name}")


def _markdown(df: pd.DataFrame, decimais: int = 3) -> str:
    """Tabela markdown simples (sem depender do tabulate)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return '—' if np.isnan(v) else f"{v:.{decimais}f}"
        return str(v)
    linhas = ["| " + " | ".join(map(str, df.columns)) + " |",
              "|" + "---|" * len(df.columns)]
    linhas += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(linhas) + "\n"


def _escrever(nome: str, texto: str):
    (DIR_SAIDA / nome).write_text(texto, encoding='utf-8')
    print(f"  -> {nome}")


def _ordem_taxon(info: pd.DataFrame) -> np.ndarray:
    """rotulo_ids ordenados: táxon alvo primeiro, depois demais táxons, e nome."""
    chave = info.assign(_alvo=info['taxon'] != TAXON_ALVO)
    return chave.sort_values(['_alvo', 'taxon', 'nome'])['rotulo_id'].to_numpy()


# ============================ 1. DATASET ============================

def distribuicao_classes(modelos: dict, info: pd.DataFrame):
    """Amostras por espécie (barras ordenadas, cor por táxon) + resumo do dataset."""
    df = modelos[MODELO_DETALHE]
    contagem = np.bincount(df['y_true'].to_numpy(), minlength=len(info))
    tabela = info.assign(n_amostras=contagem).sort_values('n_amostras', ascending=False)
    tabela.to_csv(DIR_SAIDA / 'distribuicao_classes.csv', index=False)
    print("  -> distribuicao_classes.csv")

    eh_alvo = (tabela['taxon'] == TAXON_ALVO).to_numpy()
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=COR_SUPERFICIE)
    x = np.arange(len(tabela))
    ax.bar(x[eh_alvo], tabela['n_amostras'].to_numpy()[eh_alvo], width=0.85,
           color=CORES_CATEGORICAS[0], label=f'{TAXON_ALVO} ({eh_alvo.sum()} espécies)')
    ax.bar(x[~eh_alvo], tabela['n_amostras'].to_numpy()[~eh_alvo], width=0.85,
           color=CORES_CATEGORICAS[1], label=f'Outros táxons ({(~eh_alvo).sum()} espécies)')
    ax.set_xticks([])
    ax.set_xlim(-1, len(tabela))
    _estilizar(ax)
    _rotulos_eixos(ax, 'Espécies (ordenadas pelo nº de amostras)', 'Nº de amostras')
    _titulo(ax, 'Distribuição de amostras por espécie — dataset do protocolo 5-fold')
    ax.legend(frameon=False, fontsize=8, labelcolor=COR_TINTA_SEC)
    _salvar(fig, 'distribuicao_classes.png')

    n = tabela['n_amostras']
    por_taxon = (tabela.groupby('taxon')
                 .agg(especies=('n_amostras', 'size'), amostras=('n_amostras', 'sum'))
                 .sort_values('amostras', ascending=False).reset_index())
    texto = (
        "# Resumo do dataset (protocolo 5-fold)\n\n"
        f"- Espécies: **{len(tabela)}** | amostras (espectrogramas): **{int(n.sum())}**\n"
        f"- Amostras por espécie: mín **{n.min()}**, mediana **{n.median():.0f}**, "
        f"média **{n.mean():.1f}**, máx **{n.max()}**\n"
        f"- Razão de desbalanceamento (máx/mín): **{n.max() / n.min():.1f}×**\n\n"
        "## Por táxon\n\n" + _markdown(por_taxon)
    )
    _escrever('resumo_dataset.md', texto)


# ============================ 2. CURVAS DO E1 ============================

def curvas_treino(folds: list):
    """Média ± desvio nos folds: perdas (treino/val) e F1/acurácia de validação."""
    historicos = []
    for fold in folds:
        caminho = DIR_CHECKPOINTS / f'fold_{fold}' / 'historico.csv'
        if caminho.exists():
            historicos.append(pd.read_csv(caminho).assign(fold=fold))
    if not historicos:
        print("  [Aviso] Nenhum historico.csv em checkpoints_cnn/: curvas puladas.")
        return
    hist = pd.concat(historicos, ignore_index=True)
    agregado = hist.groupby('epoca').agg(['mean', 'std'])
    epocas = agregado.index.to_numpy()

    fig, eixos = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=COR_SUPERFICIE)
    paineis = [
        (eixos[0], [('train_loss', 'Treino'), ('val_loss', 'Validação')], 'Perda (entropia cruzada)'),
        (eixos[1], [('val_f1', 'F1-macro (val)'), ('val_acc', 'Acurácia (val)')], 'Métrica de validação'),
    ]
    for ax, series, rotulo_y in paineis:
        for cor, (coluna, rotulo) in zip(CORES_CATEGORICAS, series):
            media = agregado[(coluna, 'mean')].to_numpy()
            desvio = np.nan_to_num(agregado[(coluna, 'std')].to_numpy())
            ax.plot(epocas, media, color=cor, linewidth=2, label=rotulo)
            ax.fill_between(epocas, media - desvio, media + desvio, color=cor, alpha=0.15, linewidth=0)
        _estilizar(ax)
        _rotulos_eixos(ax, 'Época', rotulo_y)
        ax.legend(frameon=False, fontsize=8, labelcolor=COR_TINTA_SEC)

    melhor = hist.groupby('fold')['val_f1'].idxmax()
    epocas_melhor = hist.loc[melhor, 'epoca']
    _titulo(eixos[0], f'Treino do {MODELO_DETALHE} — média ± desvio em {hist["fold"].nunique()} folds')
    _titulo(eixos[1], 'Validação (recorte central; o teste usa multi-crop)')
    _salvar(fig, 'curvas_treino_e1.png')
    print(f"     épocas do melhor val_f1 por fold: {epocas_melhor.tolist()}")


# ============================ 3. F1 POR FOLD ============================

def f1_por_fold(modelos: dict, n_classes: int):
    """Pontos = F1 de cada fold; traço = média. Mostra a estabilidade do protocolo."""
    ids = [m for m in comparar._ordenar(modelos) if not m.startswith('B0')][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(ids) + 1.3), facecolor=COR_SUPERFICIE)

    for y, id_modelo in enumerate(ids):
        valores = [comparar.f1_macro(p['y_true'].to_numpy(), p['y_pred'].to_numpy(), n_classes)
                   for _, p in modelos[id_modelo].groupby('fold')]
        cor = COR_BASELINE if 'ablação' in comparar.DESCRICAO_MODELOS.get(id_modelo, ('',))[0] else COR_SERIE
        ax.scatter(valores, [y] * len(valores), s=28, color=cor, edgecolor=COR_SUPERFICIE,
                   linewidth=1, zorder=3)
        ax.plot([np.mean(valores)] * 2, [y - 0.3, y + 0.3], color=COR_TINTA, linewidth=2, zorder=4)
        ax.text(max(valores) + 0.012, y, f"{np.mean(valores):.3f}", va='center', fontsize=8,
                color=COR_TINTA_SEC)

    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(ids, fontsize=8, color=COR_TINTA)
    ax.set_xlim(0, 1)
    _estilizar(ax, grade='x')
    _rotulos_eixos(ax, 'F1-macro (pontos = folds; traço = média)')
    _titulo(ax, 'F1-macro em cada fold — variação entre divisões dos dados (cinza = ablação)')
    _salvar(fig, 'f1_por_fold.png')


# ============================ 4–6. POR CLASSE ============================

def f1_por_classe(modelos: dict, info: pd.DataFrame) -> pd.DataFrame:
    """Tabela longa: uma linha por (modelo, espécie)."""
    partes = []
    for id_modelo in comparar._ordenar(modelos):
        df = modelos[id_modelo]
        m = metricas_por_classe(df['y_true'].to_numpy(), df['y_pred'].to_numpy(), len(info))
        partes.append(info.assign(modelo=id_modelo, **m))
    tabela = pd.concat(partes, ignore_index=True)
    tabela = tabela[['modelo', 'rotulo_id', 'primary_label', 'nome', 'taxon',
                     'n_amostras', 'precisao', 'recall', 'f1']]
    tabela.to_csv(DIR_SAIDA / 'f1_por_classe.csv', index=False)
    print("  -> f1_por_classe.csv")
    return tabela


def f1_vs_amostras(por_classe: pd.DataFrame):
    """F1 por espécie × nº de amostras (log) + média por faixa de amostras."""
    modelos = [m for m in MODELOS_F1_AMOSTRAS if m in set(por_classe['modelo'])]
    if not modelos:
        return
    n = por_classe.drop_duplicates('rotulo_id').set_index('rotulo_id')['n_amostras']
    faixas = pd.qcut(n, N_FAIXAS_AMOSTRAS, duplicates='drop')
    centro = n.groupby(faixas, observed=True).median()

    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=COR_SUPERFICIE)
    for cor, id_modelo in zip(CORES_CATEGORICAS, modelos):
        dados = por_classe[por_classe['modelo'] == id_modelo].set_index('rotulo_id')
        ax.scatter(dados['n_amostras'], dados['f1'], s=12, color=cor, alpha=0.35, linewidth=0)
        media_faixa = dados['f1'].groupby(faixas, observed=True).mean()
        ax.plot(centro.to_numpy(), media_faixa.to_numpy(), color=cor, linewidth=2,
                marker='o', markersize=6, markeredgecolor=COR_SUPERFICIE, markeredgewidth=1.5,
                label=f"{id_modelo} — {comparar.DESCRICAO_MODELOS.get(id_modelo, ('', id_modelo))[1]}")

    _eixo_x_log(ax)
    ax.set_ylim(-0.02, 1.02)
    _estilizar(ax, grade='both')
    _rotulos_eixos(ax, 'Nº de amostras da espécie (escala log)', 'F1 da espécie (OOF)')
    _titulo(ax, f'F1 por espécie × nº de amostras (pontos = espécies; linha = média em '
                f'{len(centro)} faixas)')
    ax.legend(fontsize=8, labelcolor=COR_TINTA_SEC, loc='lower right', facecolor=COR_SUPERFICIE,
              edgecolor='none', framealpha=0.9)
    _salvar(fig, 'f1_vs_amostras.png')

    # Correlação de Spearman (texto do TCC).
    linhas = []
    for id_modelo in modelos:
        dados = por_classe[por_classe['modelo'] == id_modelo]
        rho = dados['n_amostras'].rank().corr(dados['f1'].rank())
        linhas.append(f"{id_modelo}: ρ={rho:.3f}")
    print(f"     Spearman (n_amostras × F1): {' | '.join(linhas)}")


def melhores_piores(por_classe: pd.DataFrame):
    """15 melhores e 15 piores espécies do modelo de detalhe (com outros modelos ao lado)."""
    largura = por_classe.pivot(index='rotulo_id', columns='modelo', values='f1')
    base = por_classe[por_classe['modelo'] == MODELO_DETALHE].set_index('rotulo_id')
    outros = [m for m in MODELOS_PRINCIPAIS if m in largura.columns and m != MODELO_DETALHE]

    tabela = base[['nome', 'taxon', 'n_amostras', 'precisao', 'recall', 'f1']].copy()
    for m in outros:
        tabela[f'F1 {m}'] = largura[m]
    tabela = tabela.rename(columns={'nome': 'Espécie', 'taxon': 'Táxon', 'n_amostras': 'N',
                                    'precisao': 'Precisão', 'recall': 'Recall',
                                    'f1': f'F1 {MODELO_DETALHE}'})
    ordenada = tabela.sort_values(f'F1 {MODELO_DETALHE}', ascending=False)

    texto = (
        f"# Espécies com melhor e pior F1 — {MODELO_DETALHE}\n\n"
        f"F1 por espécie nas predições out-of-fold (5 folds). N = amostras da espécie.\n\n"
        f"## {N_MELHORES_PIORES} melhores\n\n" + _markdown(ordenada.head(N_MELHORES_PIORES))
        + f"\n## {N_MELHORES_PIORES} piores\n\n"
        + _markdown(ordenada.tail(N_MELHORES_PIORES).iloc[::-1])
        + f"\n- Espécies com F1 = 0 no {MODELO_DETALHE}: "
          f"**{int((tabela[f'F1 {MODELO_DETALHE}'] == 0).sum())}**\n"
    )
    _escrever('melhores_piores_e1.md', texto)


# ============================ 7–8. CONFUSÃO ============================

def confusao(modelos: dict, info: pd.DataFrame):
    """Matriz de confusão normalizada por linha (recall), ordenada por táxon e nome."""
    df = modelos[MODELO_DETALHE]
    n = len(info)
    y_t, y_p = df['y_true'].to_numpy(), df['y_pred'].to_numpy()
    matriz = np.zeros((n, n))
    np.add.at(matriz, (y_t, y_p), 1)

    # --- pares mais confundidos (contagens absolutas, fora da diagonal) ---
    fora = matriz.copy()
    np.fill_diagonal(fora, 0)
    planos = np.argsort(fora, axis=None)[::-1][:N_PARES_CONFUNDIDOS]
    nomes = info.set_index('rotulo_id')['nome']
    taxons = info.set_index('rotulo_id')['taxon']
    suporte = matriz.sum(axis=1)
    linhas = []
    for indice in planos:
        real, pred = np.unravel_index(indice, matriz.shape)
        if fora[real, pred] == 0:
            break
        genero = lambda r: str(nomes[r]).split(' ')[0]
        linhas.append({
            'Espécie real': nomes[real], 'Predita como': nomes[pred],
            'Erros': int(fora[real, pred]),
            '% da espécie real': 100 * fora[real, pred] / suporte[real],
            'Mesmo gênero': 'sim' if genero(real) == genero(pred) else 'não',
            'Mesmo táxon': 'sim' if taxons[real] == taxons[pred] else 'não',
        })
    pares = pd.DataFrame(linhas)
    texto = (
        f"# Pares de espécies mais confundidos — {MODELO_DETALHE}\n\n"
        f"Contagem de erros real → predito nas predições out-of-fold.\n\n"
        + _markdown(pares, decimais=1)
        + f"\n- Erros entre espécies do mesmo gênero (todos os erros): "
          f"**{_pct_mesmo_genero(fora, nomes):.1f}%**\n"
    )
    _escrever('pares_confundidos_e1.md', texto)

    # --- figura ---
    ordem = _ordem_taxon(info)
    normalizada = np.divide(matriz, suporte[:, None], out=np.zeros_like(matriz),
                            where=suporte[:, None] > 0)[np.ix_(ordem, ordem)]
    cmap = LinearSegmentedColormap.from_list('sequencial', RAMPA_SEQUENCIAL)

    fig, ax = plt.subplots(figsize=(8.5, 7.6), facecolor=COR_SUPERFICIE)
    imagem = ax.imshow(normalizada, cmap=cmap, norm=PowerNorm(gamma=0.5, vmin=0, vmax=1),
                       interpolation='nearest')

    # Limites e rótulos dos blocos de táxon.
    taxon_ordenado = taxons[ordem].to_numpy()
    inicio = 0
    for i in range(1, n + 1):
        if i == n or taxon_ordenado[i] != taxon_ordenado[inicio]:
            if i < n:
                ax.axhline(i - 0.5, color=COR_TINTA_SEC, linewidth=0.6)
                ax.axvline(i - 0.5, color=COR_TINTA_SEC, linewidth=0.6)
            if i - inicio >= 4:
                ax.text(-2, (inicio + i - 1) / 2, f"{taxon_ordenado[inicio]} ({i - inicio})",
                        ha='right', va='center', fontsize=7, color=COR_TINTA_SEC)
            inicio = i

    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_color(COR_EIXO)
    _rotulos_eixos(ax, 'Espécie predita', None)
    ax.set_ylabel('Espécie real', fontsize=9, color=COR_TINTA_SEC, labelpad=70)
    _titulo(ax, f'Matriz de confusão do {MODELO_DETALHE} (normalizada por linha; '
                f'escala √ para realçar erros)')
    barra = fig.colorbar(imagem, ax=ax, fraction=0.04, pad=0.02)
    barra.ax.tick_params(labelsize=7, colors=COR_TINTA_SEC, length=0)
    barra.outline.set_visible(False)
    barra.set_label('Fração das amostras da espécie real', fontsize=8, color=COR_TINTA_SEC)
    _salvar(fig, 'confusao_e1.png')


def _pct_mesmo_genero(fora: np.ndarray, nomes: pd.Series) -> float:
    """% dos erros em que real e predito compartilham o gênero (1ª palavra do nome)."""
    generos = np.array([str(nomes.get(i, i)).split(' ')[0] for i in range(len(fora))])
    mesmo = generos[:, None] == generos[None, :]
    total = fora.sum()
    return 100 * fora[mesmo].sum() / total if total else np.nan


# ============================ 9. CUSTO × F1 ============================

def custo_vs_f1():
    """Custo total por fold (log) × F1-macro, a partir da tabela_final.csv."""
    caminho = comparar.DIR_SAIDA / 'tabela_final.csv'
    if not caminho.exists():
        print("  [Aviso] tabela_final.csv ausente (rode comparar.py): custo × F1 pulado.")
        return
    tabela = pd.read_csv(caminho)
    if 'custo_total_fold_s' not in tabela:
        tabela['custo_total_fold_s'] = comparar.custo_total(tabela)
    # Ablações saem: são a mesma rodada do C2 (mesmo custo, rótulos sobrepostos).
    tabela = tabela[(tabela['custo_total_fold_s'] > 0) & ~tabela['modelo'].str.startswith('B0')
                    & ~tabela['cenario'].astype(str).str.contains('ablação')]

    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=COR_SUPERFICIE)
    for _, r in tabela.iterrows():
        ax.errorbar(r['custo_total_fold_s'], r['f1_macro_media'], yerr=r['f1_macro_desvio'],
                    fmt='o', markersize=8, color=COR_SERIE, ecolor=COR_TINTA_SEC, elinewidth=1,
                    capsize=3, markeredgecolor=COR_SUPERFICIE, markeredgewidth=1.5, zorder=3)
        ax.annotate(r['modelo'], (r['custo_total_fold_s'], r['f1_macro_media']),
                    xytext=(7, 4), textcoords='offset points', fontsize=8, color=COR_TINTA)

    _eixo_x_log(ax)
    ax.set_ylim(0, 1)
    _estilizar(ax, grade='both')
    _rotulos_eixos(ax, 'Custo total de treino por fold (s, escala log)', 'F1-macro (média ± desvio)')
    _titulo(ax, 'Custo × desempenho (H2 inclui o fine-tuning do E1; ablações do C2 têm o custo do C2)')
    _salvar(fig, 'custo_vs_f1.png')


# ============================ 10. ΔF1 PAREADO ============================

def delta_f1_pareado(modelos: dict, n_classes: int, folds: list):
    """Heatmap ΔF1 (linha − coluna) dos modelos principais; * = significativo (Holm)."""
    caminho = comparar.DIR_SAIDA / 'f1_pareado.csv'
    if caminho.exists():
        pareado = pd.read_csv(caminho)
    else:
        print("     f1_pareado.csv ausente: recalculando (bootstrap pareado)...")
        pareado = comparar.bootstrap_pareado_f1(modelos, len(folds), n_classes,
                                                np.random.default_rng(comparar.SEED))
    if pareado.empty:
        print("  [Aviso] Sem pares completos: ΔF1 pulado.")
        return

    ids = [m for m in MODELOS_PRINCIPAIS if m in set(pareado['modelo_a']) | set(pareado['modelo_b'])]
    k = len(ids)
    delta = np.full((k, k), np.nan)
    signif = np.zeros((k, k), dtype=bool)
    for _, r in pareado.iterrows():
        if r['modelo_a'] in ids and r['modelo_b'] in ids:
            i, j = ids.index(r['modelo_a']), ids.index(r['modelo_b'])
            delta[i, j], delta[j, i] = r['delta_f1'], -r['delta_f1']
            signif[i, j] = signif[j, i] = bool(r['significativo'])

    limite = float(np.nanmax(np.abs(delta)))
    cmap = LinearSegmentedColormap.from_list('divergente', RAMPA_DIVERGENTE)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor=COR_SUPERFICIE)
    imagem = ax.imshow(delta, cmap=cmap, vmin=-limite, vmax=limite)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            forte = abs(delta[i, j]) > 0.6 * limite
            ax.text(j, i, f"{delta[i, j]:+.3f}{'*' if signif[i, j] else ''}", ha='center',
                    va='center', fontsize=8, color='#ffffff' if forte else COR_TINTA)

    ax.set_xticks(range(k))
    ax.set_xticklabels(ids, fontsize=8, color=COR_TINTA)
    ax.set_yticks(range(k))
    ax.set_yticklabels(ids, fontsize=8, color=COR_TINTA)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    _rotulos_eixos(ax, 'Modelo B', 'Modelo A')
    _titulo(ax, 'ΔF1-macro = A − B (bootstrap pareado; * = significativo após Holm)')
    barra = fig.colorbar(imagem, ax=ax, fraction=0.045, pad=0.03)
    barra.ax.tick_params(labelsize=7, colors=COR_TINTA_SEC, length=0)
    barra.outline.set_visible(False)
    _salvar(fig, 'delta_f1_pareado.png')


# ============================ 11. VAZAMENTO POR AUTOR ============================

def vazamento_autor(modelos: dict, autores: pd.Series, n_classes: int):
    """
        Quanto do teste tem o mesmo autor (e mesma espécie) presente nos outros
        folds — e como cada modelo se sai em amostras com/sem esse "atalho".
    """
    if autores.empty:
        print("  [Aviso] Sem autores (train.csv): vazamento por autor pulado.")
        return

    base = modelos[MODELO_DETALHE][['caminho_arq', 'y_true', 'fold']].copy()
    base['autor'] = base['caminho_arq'].map(autores)
    base['autor_especie'] = base['autor'].astype(str) + '|' + base['y_true'].astype(str)

    visto_autor = np.zeros(len(base), dtype=bool)
    visto_par = np.zeros(len(base), dtype=bool)
    for fold in base['fold'].unique():
        teste = (base['fold'] == fold).to_numpy()
        conhecidos = base.loc[~teste & base['autor'].notna()]
        visto_autor[teste] = base.loc[teste, 'autor'].isin(set(conhecidos['autor'])).to_numpy()
        visto_par[teste] = base.loc[teste, 'autor_especie'].isin(set(conhecidos['autor_especie'])).to_numpy()
    visto_autor &= base['autor'].notna().to_numpy()
    visto_par &= base['autor'].notna().to_numpy()
    flag = pd.Series(visto_par, index=base['caminho_arq'])

    linhas = []
    for id_modelo in [m for m in MODELOS_PRINCIPAIS if m in modelos]:
        df = modelos[id_modelo]
        visto = df['caminho_arq'].map(flag).fillna(False).to_numpy(dtype=bool)
        y_t, y_p = df['y_true'].to_numpy(), df['y_pred'].to_numpy()
        linha = {'modelo': id_modelo}
        for nome, mascara in (('visto', visto), ('inedito', ~visto)):
            linha[f'acuracia_{nome}'] = float(np.mean(y_t[mascara] == y_p[mascara])) if mascara.any() else np.nan
            linha[f'f1_macro_{nome}'] = (comparar.f1_macro(y_t[mascara], y_p[mascara], n_classes)
                                         if mascara.any() else np.nan)
        linha['queda_acuracia'] = linha['acuracia_visto'] - linha['acuracia_inedito']
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(DIR_SAIDA / 'vazamento_autor.csv', index=False)
    print("  -> vazamento_autor.csv")

    sem_autor = base['autor'].isna().mean()
    texto = (
        "# Possível vazamento por autor da gravação\n\n"
        "Os folds são estratificados por espécie, não agrupados por autor. Uma amostra de teste\n"
        "pode ter gravações do **mesmo autor e da mesma espécie** nos folds de treino (mesmo\n"
        "equipamento/local/indivíduo), o que tende a facilitar o acerto.\n\n"
        f"- Amostras de teste cujo autor aparece em outros folds: **{100 * visto_autor.mean():.1f}%**\n"
        f"- … com o mesmo autor **e a mesma espécie** em outros folds: **{100 * visto_par.mean():.1f}%**\n"
        f"- Amostras sem autor no train.csv (tratadas como inéditas): {100 * sem_autor:.1f}%\n\n"
        "## Desempenho por subconjunto (visto = autor+espécie presentes no treino)\n\n"
        + _markdown(tabela.rename(columns={
            'acuracia_visto': 'Acc visto', 'f1_macro_visto': 'F1 visto',
            'acuracia_inedito': 'Acc inédito', 'f1_macro_inedito': 'F1 inédito',
            'queda_acuracia': 'Acc visto − inédito'}))
        + "\nO F1 de cada subconjunto usa só as espécies presentes nele (não é diretamente\n"
          "comparável ao F1 global). Diferença grande entre 'visto' e 'inédito' indica que\n"
          "parte do desempenho vem de reconhecer o autor/local; a comparação ENTRE modelos\n"
          "continua justa, pois todos usam os mesmos folds.\n"
    )
    _escrever('vazamento_autor.md', texto)


# ============================ 12. COMPLEMENTARIDADE ============================

def complementaridade(modelos: dict):
    """Acertos exclusivos e acurácia do 'oráculo' (algum dos dois acerta) por par."""
    linhas = []
    for a, b in PARES_COMPLEMENTARIDADE:
        if a not in modelos or b not in modelos:
            continue
        acerto = lambda m: (modelos[m].set_index('caminho_arq')
                            .pipe(lambda d: (d['y_true'] == d['y_pred']).rename(m)))
        juntos = pd.concat([acerto(a), acerto(b)], axis=1, join='inner')
        so_a = (juntos[a] & ~juntos[b]).mean()
        so_b = (~juntos[a] & juntos[b]).mean()
        linhas.append({
            'Par': f'{a} × {b}', f'Acc A': juntos[a].mean(), 'Acc B': juntos[b].mean(),
            'Ambos acertam': (juntos[a] & juntos[b]).mean(),
            'Só A': so_a, 'Só B': so_b, 'Nenhum': (~juntos[a] & ~juntos[b]).mean(),
            'Oráculo (A ou B)': (juntos[a] | juntos[b]).mean(),
            'Ganho do oráculo': (juntos[a] | juntos[b]).mean() - max(juntos[a].mean(), juntos[b].mean()),
        })
    if not linhas:
        return
    texto = (
        "# Complementaridade entre modelos (acurácia, OOF)\n\n"
        "Frações das amostras. 'Oráculo' = acerta se ao menos um dos dois acerta: limite\n"
        "superior de um ensemble ideal dos dois. Ganho alto sugere combinar os modelos\n"
        "(trabalho futuro); ganho baixo indica que erram nas mesmas amostras.\n\n"
        + _markdown(pd.DataFrame(linhas))
    )
    _escrever('complementaridade.md', texto)


# ============================ MAIN ============================

def rodar():
    folds = folds_existentes()
    if not folds:
        print(f"[ERRO] Nenhum fold em {DIR_CV}. Rode os modelos e o comparar.py antes.")
        sys.exit(1)

    modelos = comparar.ler_predicoes(folds)
    if MODELO_DETALHE not in modelos:
        print(f"[ERRO] {MODELO_DETALHE} sem predições em {DIR_CV}.")
        sys.exit(1)

    classes = mapa_classes(modelos)
    meta = ler_metadados()
    info = info_classes(classes, meta)
    autores = mapa_autores(meta)
    n_classes = len(classes)
    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    print(f"[monografia] folds={folds} | classes={n_classes} | modelos={comparar._ordenar(modelos)}")

    por_classe = None
    etapas = [
        ('distribuição das classes', lambda: distribuicao_classes(modelos, info)),
        ('curvas de treino', lambda: curvas_treino(folds)),
        ('F1 por fold', lambda: f1_por_fold(modelos, n_classes)),
        ('F1 por classe', lambda: f1_por_classe(modelos, info)),
        ('custo × F1', custo_vs_f1),
        ('ΔF1 pareado', lambda: delta_f1_pareado(modelos, n_classes, folds)),
        ('confusão', lambda: confusao(modelos, info)),
        ('vazamento por autor', lambda: vazamento_autor(modelos, autores, n_classes)),
        ('complementaridade', lambda: complementaridade(modelos)),
    ]
    for nome, etapa in etapas:
        print(f"[monografia] {nome}")
        try:
            resultado = etapa()
            if nome == 'F1 por classe':
                por_classe = resultado
        except Exception as e:
            print(f"  [Aviso] Falha em '{nome}': {type(e).__name__}: {e}")

    if por_classe is not None:
        for nome, etapa in (('F1 × nº de amostras', lambda: f1_vs_amostras(por_classe)),
                            ('melhores/piores', lambda: melhores_piores(por_classe))):
            print(f"[monografia] {nome}")
            try:
                etapa()
            except Exception as e:
                print(f"  [Aviso] Falha em '{nome}': {type(e).__name__}: {e}")

    print(f"\n[monografia] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
