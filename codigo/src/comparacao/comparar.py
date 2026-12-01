"""
Consolidação da análise comparativa do TCC (protocolo unificado, 5-fold).

Lê avaliacoes/cv/<ID>/fold_<k>/predicoes.csv de todos os modelos (gerados
pelos scripts com --fold k) e produz, em avaliacoes/comparacao/:

  tabela_final.csv / .md  métricas por modelo: média ± desvio nos folds
                          (acurácia, F1-macro, recall-macro, top-5), IC95%
                          por bootstrap (OOF) e custo (tempo treino/inferência
                          e custo total, somando dependências como H2 → E1);
  mcnemar.csv             teste de McNemar exato pareado entre todos os pares
                          de modelos completos, com correção de Holm (acurácia);
  f1_pareado.csv          bootstrap pareado do ΔF1-macro entre os mesmos pares
                          (IC95% de Δ, p bilateral + Holm) — teste da métrica
                          principal;
  f1_por_taxon.csv        F1-macro das classes de Aves vs não-Aves;
  f1_por_modelo.png       barras do F1-macro (média ± desvio nos folds).

Também gera os baselines triviais (B0_maioria, B0_estratificado) a partir dos
próprios folds, se ainda não existirem.

Roda via:  python src/comparacao/comparar.py   (raiz do repo)
"""

from pathlib import Path
import itertools
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest, norm
from sklearn.dummy import DummyClassifier

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES, DS_METADATA_PATH, DS_PATH, csvs_fold
from classificador import avaliacao as avaliacao_mod
from classificador import protocolo_cv

# ============================ PARÂMETROS ============================

DIR_CV = PATH_SAIDA_AVALIACOES / avaliacao_mod.NOME_DIR_CV
DIR_SAIDA = PATH_SAIDA_AVALIACOES / 'comparacao'

# Bootstrap do IC95% (sobre as predições out-of-fold).
N_BOOTSTRAP = 1000
SEED = 42

# Nível de significância do McNemar (após Holm).
ALFA = 0.05

# Baselines triviais (gerados aqui).
BASELINES = {'B0_maioria': 'most_frequent', 'B0_estratificado': 'stratified'}

# Ordem e descrição dos modelos na tabela (IDs desconhecidos vão ao fim).
DESCRICAO_MODELOS = {
    'B0_maioria': ('Baseline', 'Classe majoritária'),
    'B0_estratificado': ('Baseline', 'Sorteio estratificado'),
    'C1': ('Clássico', 'GLCM+LBP+Gabor + XGB+RF'),
    'C2_mel': ('Clássico (ablação)', 'LPQ+RLBP só mel + SVM χ²'),
    'C2_harmonic': ('Clássico (ablação)', 'LPQ+RLBP só harmônica + SVM χ²'),
    'C2_percussive': ('Clássico (ablação)', 'LPQ+RLBP só percussiva + SVM χ²'),
    'C2_roi': ('Clássico (ablação)', 'LPQ+RLBP só ROI + SVM χ²'),
    'C2': ('Clássico', 'LPQ+RLBP 4 visões + SVM χ² (soft voting)'),
    'M1': ('Multimodal', 'C2 + XGBoost de áudio'),
    'H1': ('Híbrido', 'CNN ImageNet congelada + SVM linear'),
    'H2': ('Híbrido', 'CNN fine-tuned + SVM linear'),
    'E206': ('Ponta-a-ponta', 'CNN fine-tuned, 206 classes + aumento'),
    'E1': ('Ponta-a-ponta', 'CNN fine-tuned (multi-crop)'),
}

# Custo total por fold: modelos que reaproveitam o treino de outro somam o
# tempo dele (H2 usa a CNN fine-tuned do E1). Extração de features não é
# registrada nos metricas.json e fica fora (nota de rodapé na tabela).
DEPENDENCIAS_CUSTO = {'H2': ['E1']}

# Pares destacados no resumo impresso do teste pareado de F1.
PARES_DESTAQUE = [('E1', 'H2'), ('H1', 'H2'), ('C2', 'H1'), ('C1', 'C2'), ('C2', 'C2_roi')]

# Classe taxonômica considerada "alvo" na quebra por táxon.
TAXON_ALVO = 'Aves'

# Cores do gráfico (paleta de referência; série única + baseline neutro).
COR_SERIE = '#2a78d6'
COR_BASELINE = '#898781'
COR_SUPERFICIE = '#fcfcfb'
COR_TINTA = '#0b0b0b'
COR_TINTA_SEC = '#52514e'
COR_GRADE = '#e4e3df'


# ============================ BASELINES ============================

def gerar_baselines(folds: list):
    """
        DummyClassifier (maioria / estratificado) treinado em treino.csv e
        avaliado em teste.csv de cada fold — mesmo formato dos demais modelos.
    """
    classes = protocolo_cv.ler_classes()

    for id_modelo, estrategia in BASELINES.items():
        for fold in folds:
            if (DIR_CV / id_modelo / f'fold_{fold}' / avaliacao_mod.NOME_PREDICOES).exists():
                continue

            csvs = csvs_fold(fold)
            treino = pd.read_csv(csvs['treino'])
            teste = pd.read_csv(csvs['teste'])

            modelo = DummyClassifier(strategy=estrategia, random_state=SEED)
            modelo.fit(np.zeros((len(treino), 1)), treino['rotulo_id'])
            y_pred = modelo.predict(np.zeros((len(teste), 1)))

            protocolo_cv.avaliar_fold(
                id_modelo, fold, f"DummyClassifier({estrategia})",
                teste['rotulo_id'].to_numpy(), y_pred, teste['caminho_arq'].tolist(),
                0.0, 0.0, {'estrategia': estrategia}, classes=classes,
            )


# ============================ LEITURA ============================

def ler_predicoes(folds: list) -> dict:
    """
        {id_modelo: DataFrame OOF (com coluna fold)} de avaliacoes/cv/.
        Modelos sem todos os folds entram com aviso (fora do McNemar).
    """
    modelos = {}

    for pasta_modelo in sorted(p for p in DIR_CV.iterdir() if p.is_dir()):
        partes = []
        for fold in folds:
            caminho = pasta_modelo / f'fold_{fold}' / avaliacao_mod.NOME_PREDICOES
            if caminho.exists():
                df = pd.read_csv(caminho)
                df['fold'] = fold
                partes.append(df)

        if not partes:
            continue
        if len(partes) < len(folds):
            print(f"[comparar] [Aviso] {pasta_modelo.name}: {len(partes)}/{len(folds)} folds "
                  f"(métricas parciais; fora do McNemar).")

        modelos[pasta_modelo.name] = pd.concat(partes, ignore_index=True)

    return modelos


def ler_custos(id_modelo: str, folds: list) -> dict:
    """Média por fold de tempo_treino_s / tempo_inferencia_s e dim_vetor (metricas.json)."""
    treino, inferencia, dim = [], [], None

    for fold in folds:
        caminho = DIR_CV / id_modelo / f'fold_{fold}' / avaliacao_mod.NOME_METRICAS
        if not caminho.exists():
            continue
        with open(caminho, encoding='utf-8') as f:
            parametros = json.load(f).get('parametros', {})
        treino.append(parametros.get('tempo_treino_s', np.nan))
        inferencia.append(parametros.get('tempo_inferencia_s', np.nan))
        dim = parametros.get('dim_vetor', dim)

    return {
        'tempo_treino_fold_s': float(np.nanmean(treino)) if treino else np.nan,
        'tempo_inferencia_fold_s': float(np.nanmean(inferencia)) if inferencia else np.nan,
        'dim_vetor': dim,
    }


# ============================ MÉTRICAS ============================

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """
        F1-macro vetorizado (bincount) — idêntico ao sklearn average='macro'
        (média sobre as classes presentes em y_true ∪ y_pred). Rápido o
        bastante para o bootstrap.
    """
    acertos = y_true == y_pred
    tp = np.bincount(y_true[acertos], minlength=n_classes)
    n_pred = np.bincount(y_pred, minlength=n_classes)
    n_true = np.bincount(y_true, minlength=n_classes)

    denominador = n_pred + n_true
    presentes = denominador > 0
    return float(np.mean(2 * tp[presentes] / denominador[presentes]))


def recall_macro(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Recall-macro (= acurácia balanceada) sobre as classes presentes em y_true."""
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    n_true = np.bincount(y_true, minlength=n_classes)
    presentes = n_true > 0
    return float(np.mean(tp[presentes] / n_true[presentes]))


def acertos_top5(df: pd.DataFrame) -> np.ndarray:
    """Vetor bool: classe real entre as 5 mais prováveis (NaN se não há top5)."""
    if 'top5' not in df:
        return None
    return np.array([
        str(t) in str(top).split(';') for t, top in zip(df['y_true'], df['top5'])
    ])


def metricas_modelo(df: pd.DataFrame, n_classes: int, rng: np.random.Generator) -> dict:
    """Métricas por fold (média ± desvio) + IC95% bootstrap sobre o OOF."""
    por_fold = []
    for _, parte in df.groupby('fold'):
        y_t, y_p = parte['y_true'].to_numpy(), parte['y_pred'].to_numpy()
        top5 = acertos_top5(parte)
        por_fold.append({
            'acuracia': float(np.mean(y_t == y_p)),
            'f1_macro': f1_macro(y_t, y_p, n_classes),
            'recall_macro': recall_macro(y_t, y_p, n_classes),
            'top5': float(np.mean(top5)) if top5 is not None else np.nan,
        })
    por_fold = pd.DataFrame(por_fold)

    y_t, y_p = df['y_true'].to_numpy(), df['y_pred'].to_numpy()
    n = len(y_t)
    amostras_f1, amostras_acc = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        amostras_f1.append(f1_macro(y_t[idx], y_p[idx], n_classes))
        amostras_acc.append(float(np.mean(y_t[idx] == y_p[idx])))

    resultado = {'n_folds': len(por_fold), 'n_amostras': n}
    for metrica in por_fold.columns:
        resultado[f'{metrica}_media'] = float(por_fold[metrica].mean())
        resultado[f'{metrica}_desvio'] = float(por_fold[metrica].std(ddof=0))
    resultado['f1_macro_ic95_inf'], resultado['f1_macro_ic95_sup'] = np.percentile(amostras_f1, [2.5, 97.5])
    resultado['acuracia_ic95_inf'], resultado['acuracia_ic95_sup'] = np.percentile(amostras_acc, [2.5, 97.5])

    return resultado


# ============================ McNEMAR ============================

def holm(p_valores: np.ndarray) -> np.ndarray:
    """Correção de Holm-Bonferroni (p ajustado, monotônico, limitado a 1)."""
    m = len(p_valores)
    ordem = np.argsort(p_valores)
    ajustado = np.empty(m)
    acumulado = 0.0
    for posicao, i in enumerate(ordem):
        acumulado = max(acumulado, (m - posicao) * p_valores[i])
        ajustado[i] = min(1.0, acumulado)
    return ajustado


def mcnemar_pares(modelos: dict, n_folds: int) -> pd.DataFrame:
    """
        McNemar exato (binomial nos discordantes) entre todos os pares de
        modelos com os n_folds completos, juntando por caminho_arq.
    """
    completos = {k: v for k, v in modelos.items() if v['fold'].nunique() == n_folds}
    fora = sorted(set(modelos) - set(completos))
    if fora:
        print(f"[comparar] [Aviso] McNemar sem {fora}: OOF incompleto "
              f"(rode os {n_folds} folds desses modelos).")
    if len(completos) < 2:
        return pd.DataFrame()

    acertos = None
    for id_modelo, df in completos.items():
        coluna = df.set_index('caminho_arq')
        coluna = (coluna['y_true'] == coluna['y_pred']).rename(id_modelo)
        acertos = coluna.to_frame() if acertos is None else acertos.join(coluna, how='inner')

    linhas = []
    for a, b in itertools.combinations(acertos.columns, 2):
        b_so_a = int((acertos[a] & ~acertos[b]).sum())
        c_so_b = int((~acertos[a] & acertos[b]).sum())
        discordantes = b_so_a + c_so_b
        p = binomtest(min(b_so_a, c_so_b), discordantes, 0.5).pvalue if discordantes else 1.0
        linhas.append({
            'modelo_a': a, 'modelo_b': b,
            'acuracia_a': float(acertos[a].mean()), 'acuracia_b': float(acertos[b].mean()),
            'so_a_acerta': b_so_a, 'so_b_acerta': c_so_b, 'p_valor': p,
        })

    tabela = pd.DataFrame(linhas)
    tabela['p_holm'] = holm(tabela['p_valor'].to_numpy())
    tabela['significativo'] = tabela['p_holm'] < ALFA
    tabela['n_amostras_pareadas'] = len(acertos)
    return tabela


# ============================ BOOTSTRAP PAREADO (F1) ============================

def bootstrap_pareado_f1(modelos: dict, n_folds: int, n_classes: int,
                         rng: np.random.Generator) -> pd.DataFrame:
    """
        Teste pareado sobre o F1-macro (o McNemar só olha acerto/erro = acurácia).
        Junta o OOF dos modelos completos por caminho_arq e, em cada uma das
        N_BOOTSTRAP reamostragens, usa os MESMOS índices em todos os modelos:
        Δ = F1(a) − F1(b). IC95% por percentis de Δ; p bilateral pela
        aproximação normal (Δ / desvio bootstrap), que não fica limitado a
        1/N_BOOTSTRAP e assim sobrevive à correção de Holm.
    """
    completos = {k: v for k, v in modelos.items() if v['fold'].nunique() == n_folds}
    if len(completos) < 2:
        return pd.DataFrame()

    alinhado = None
    for id_modelo, df in completos.items():
        coluna = df.set_index('caminho_arq')
        coluna = coluna[['y_true', 'y_pred']].rename(columns={'y_pred': id_modelo})
        alinhado = coluna if alinhado is None else alinhado.join(coluna[[id_modelo]], how='inner')

    ids = _ordenar(completos)
    y_t = alinhado['y_true'].to_numpy()
    preds = {i: alinhado[i].to_numpy() for i in ids}
    n = len(y_t)

    observado = {i: f1_macro(y_t, preds[i], n_classes) for i in ids}
    amostras = {i: np.empty(N_BOOTSTRAP) for i in ids}
    for b in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        y_b = y_t[idx]
        for i in ids:
            amostras[i][b] = f1_macro(y_b, preds[i][idx], n_classes)

    linhas = []
    for a, b in itertools.combinations(ids, 2):
        deltas = amostras[a] - amostras[b]
        delta = observado[a] - observado[b]
        erro_padrao = float(np.std(deltas, ddof=1))
        p = float(2 * norm.sf(abs(delta) / erro_padrao)) if erro_padrao > 0 else 1.0
        inf, sup = np.percentile(deltas, [2.5, 97.5])
        linhas.append({
            'modelo_a': a, 'modelo_b': b,
            'f1_a': observado[a], 'f1_b': observado[b], 'delta_f1': delta,
            'ic95_inf': float(inf), 'ic95_sup': float(sup), 'p_valor': p,
        })

    tabela = pd.DataFrame(linhas)
    tabela['p_holm'] = holm(tabela['p_valor'].to_numpy())
    tabela['significativo'] = tabela['p_holm'] < ALFA
    tabela['n_amostras_pareadas'] = n
    return tabela


# ============================ TÁXON ============================

def f1_por_taxon(modelos: dict, classes: list) -> pd.DataFrame:
    """
        F1 por classe no OOF e média separada para Aves vs não-Aves
        (class_name de dataset_caracteristicas/train.csv).
    """
    # train.csv do Kaggle: no repo (dataset_caracteristicas/) ou na raiz do dataset.
    candidatos = [DS_METADATA_PATH / 'train.csv', DS_PATH / 'train.csv']
    caminho_meta = next((c for c in candidatos if c.exists()), None)
    if caminho_meta is None:
        print("[Aviso] train.csv não encontrado em: "
              + " | ".join(str(c) for c in candidatos)
              + "\n        F1 Aves vs não-Aves pulado. Copie o train.csv para um desses locais "
                "e rode comparar.py de novo.")
        return pd.DataFrame()

    meta = pd.read_csv(caminho_meta, dtype={'primary_label': str},
                       usecols=['primary_label', 'class_name'])
    taxon = meta.drop_duplicates('primary_label').set_index('primary_label')['class_name']
    eh_alvo = np.array([taxon.get(c, '') == TAXON_ALVO for c in classes])

    linhas = []
    for id_modelo, df in modelos.items():
        y_t, y_p = df['y_true'].to_numpy(), df['y_pred'].to_numpy()
        n = len(classes)
        tp = np.bincount(y_t[y_t == y_p], minlength=n)
        denominador = np.bincount(y_p, minlength=n) + np.bincount(y_t, minlength=n)
        f1_classe = np.divide(2 * tp, denominador, out=np.zeros(n), where=denominador > 0)

        linhas.append({
            'modelo': id_modelo,
            f'f1_macro_{TAXON_ALVO.lower()}': float(f1_classe[eh_alvo].mean()) if eh_alvo.any() else np.nan,
            f'f1_macro_nao_{TAXON_ALVO.lower()}': float(f1_classe[~eh_alvo].mean()) if (~eh_alvo).any() else np.nan,
            f'n_classes_{TAXON_ALVO.lower()}': int(eh_alvo.sum()),
            f'n_classes_nao_{TAXON_ALVO.lower()}': int((~eh_alvo).sum()),
        })

    return pd.DataFrame(linhas)


# ============================ SAÍDAS ============================

def _ordenar(ids) -> list:
    ordem = list(DESCRICAO_MODELOS)
    return sorted(ids, key=lambda i: (ordem.index(i) if i in ordem else len(ordem), i))


def tabela_markdown(tabela: pd.DataFrame) -> str:
    """
        Tabela pronta para o texto do TCC (média ± desvio nos folds).
        Com 1 fold só, o desvio não existe: mostra '± —' em vez de '± 0.000'.
    """
    linhas = [
        "| ID | Cenário | Modelo | Folds | Acurácia | F1-macro | IC95% F1 | Recall-macro | Top-5 "
        "| Treino/fold (s) | Custo total/fold (s)¹ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in tabela.iterrows():
        def fmt(metrica: str) -> str:
            desvio = f"{r[f'{metrica}_desvio']:.3f}" if r['n_folds'] > 1 else '—'
            return f"{r[f'{metrica}_media']:.3f} ± {desvio}"

        top5 = fmt('top5') if not np.isnan(r['top5_media']) else '—'
        treino = f"{r['tempo_treino_fold_s']:.0f}" if not np.isnan(r['tempo_treino_fold_s']) else '—'
        total = f"{r['custo_total_fold_s']:.0f}" if not np.isnan(r['custo_total_fold_s']) else '—'
        linhas.append(
            f"| {r['modelo']} | {r['cenario']} | {r['descricao']} | {r['n_folds']} "
            f"| {fmt('acuracia')} "
            f"| **{fmt('f1_macro')}** "
            f"| [{r['f1_macro_ic95_inf']:.3f}, {r['f1_macro_ic95_sup']:.3f}] "
            f"| {fmt('recall_macro')} "
            f"| {top5} | {treino} | {total} |"
        )

    dependencias = "; ".join(f"{m} inclui o treino de {' + '.join(d)}"
                             for m, d in DEPENDENCIAS_CUSTO.items())
    linhas.append(
        f"\n¹ Treino do próprio modelo + treino dos modelos de que ele depende ({dependencias}). "
        "Não inclui a extração de features/espectrogramas, feita uma vez fora dos folds "
        "(ex.: deep features ImageNet do H1)."
    )
    return "\n".join(linhas) + "\n"


def custo_total(tabela: pd.DataFrame) -> pd.Series:
    """Tempo de treino/fold somado ao dos modelos de DEPENDENCIAS_CUSTO."""
    tempos = tabela.set_index('modelo')['tempo_treino_fold_s']
    return tabela['modelo'].map(
        lambda m: tempos[m] + sum(tempos.get(d, np.nan) for d in DEPENDENCIAS_CUSTO.get(m, []))
    ).astype(float)


def plotar_f1(tabela: pd.DataFrame, caminho: Path):
    """Barras horizontais do F1-macro (média ± desvio nos folds), série única."""
    tabela = tabela.iloc[::-1]   # primeiro modelo no topo
    rotulos = [f"{r['modelo']} · {r['descricao']}" for _, r in tabela.iterrows()]
    medias = tabela['f1_macro_media'].to_numpy()
    desvios = tabela['f1_macro_desvio'].to_numpy()
    cores = [COR_BASELINE if m.startswith('B0') else COR_SERIE for m in tabela['modelo']]

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(tabela) + 1.4), facecolor=COR_SUPERFICIE)
    ax.set_facecolor(COR_SUPERFICIE)

    y = np.arange(len(tabela))
    ax.barh(y, medias, height=0.6, color=cores, edgecolor=COR_SUPERFICIE, linewidth=2,
            xerr=desvios, error_kw={'ecolor': COR_TINTA_SEC, 'elinewidth': 1, 'capsize': 3})

    for yi, m, d in zip(y, medias, desvios):
        ax.text(m + d + 0.008, yi, f"{m:.3f}", va='center', fontsize=8, color=COR_TINTA_SEC)

    ax.set_yticks(y)
    ax.set_yticklabels(rotulos, fontsize=8, color=COR_TINTA)
    ax.set_xlim(0, min(1.0, float(np.max(medias + desvios)) + 0.1))
    ax.set_xlabel('F1-macro (média ± desvio nos 5 folds)', fontsize=9, color=COR_TINTA_SEC)
    ax.set_title('F1-macro por modelo — protocolo 5-fold unificado', fontsize=10,
                 color=COR_TINTA, loc='left')

    ax.grid(axis='x', color=COR_GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ('top', 'right', 'left'):
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(COR_GRADE)
    ax.tick_params(colors=COR_TINTA_SEC, length=0)

    plt.tight_layout()
    try:
        plt.savefig(str(caminho), dpi=200, facecolor=COR_SUPERFICIE)
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {caminho}: {e}")
    finally:
        plt.close(fig)


# ============================ MAIN ============================

def rodar():
    folds = protocolo_cv.folds_disponiveis()
    if not folds:
        print("[ERRO] Nenhum fold em rotulos_cv/. Rode gerar_folds.py antes.")
        sys.exit(1)

    classes = protocolo_cv.ler_classes()
    print(f"[comparar] folds={folds} | classes={len(classes)}")

    gerar_baselines(folds)
    modelos = ler_predicoes(folds)
    print(f"[comparar] modelos encontrados: {_ordenar(modelos)}")

    rng = np.random.default_rng(SEED)
    linhas = []
    for id_modelo in _ordenar(modelos):
        cenario, descricao = DESCRICAO_MODELOS.get(id_modelo, ('—', id_modelo))
        linha = {'modelo': id_modelo, 'cenario': cenario, 'descricao': descricao}
        linha.update(metricas_modelo(modelos[id_modelo], len(classes), rng))
        linha.update(ler_custos(id_modelo, folds))
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela['custo_total_fold_s'] = custo_total(tabela)

    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(DIR_SAIDA / 'tabela_final.csv', index=False)
    (DIR_SAIDA / 'tabela_final.md').write_text(tabela_markdown(tabela), encoding='utf-8')

    mcnemar = mcnemar_pares(modelos, len(folds))
    mcnemar.to_csv(DIR_SAIDA / 'mcnemar.csv', index=False)

    print("[comparar] Bootstrap pareado do F1-macro...")
    f1_pareado = bootstrap_pareado_f1(modelos, len(folds), len(classes), rng)
    f1_pareado.to_csv(DIR_SAIDA / 'f1_pareado.csv', index=False)

    taxon = f1_por_taxon(modelos, classes)
    if not taxon.empty:
        taxon.to_csv(DIR_SAIDA / 'f1_por_taxon.csv', index=False)

    plotar_f1(tabela, DIR_SAIDA / 'f1_por_modelo.png')

    print("\n" + tabela_markdown(tabela))
    if not mcnemar.empty:
        print("McNemar (Holm):")
        print(mcnemar[['modelo_a', 'modelo_b', 'so_a_acerta', 'so_b_acerta', 'p_holm',
                       'significativo']].to_string(index=False))
    if not f1_pareado.empty:
        pares = {frozenset(p) for p in PARES_DESTAQUE}
        destaque = f1_pareado[[frozenset((a, b)) in pares
                               for a, b in zip(f1_pareado['modelo_a'], f1_pareado['modelo_b'])]]
        print("\nBootstrap pareado F1-macro (Holm) — pares em destaque; todos em f1_pareado.csv:")
        print(destaque[['modelo_a', 'modelo_b', 'delta_f1', 'ic95_inf', 'ic95_sup', 'p_holm',
                        'significativo']].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\n[comparar] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
