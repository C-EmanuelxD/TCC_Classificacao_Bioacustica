"""
AUC-ROC do E1 (treinado em train_audio) nos soundscapes rotulados: cenário real.

Não treina nada. Roda os 5 checkpoints do E1 nos trechos gerados por
gerar_soundscapes.py (mesmo multi-crop do teste) e grava em avaliacoes/soundscapes/:

  probs_fold_<k>.npy     probabilidades N×classes (reaproveitadas se já existirem);
  resumo.md              AUC macro (checkpoints e ensemble), IC95%, táxon, local,
                         cobertura e limitações;
  auc_por_especie.csv    AUC por espécie em comum com o modelo;
  auc_por_especie.png    AUC por espécie, com referência em 0,5.

Roda via:  python src/soundscapes/avaliar_soundscapes.py   (raiz do repo, após gerar_soundscapes.py)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import torch
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import (
    PATH_SAIDA_AVALIACOES, PATH_SAIDA_SOUNDSCAPES, PATH_ROTULOS_SOUNDSCAPES, DS_METADATA_PATH,
)
from classificador import protocolo_cv
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_cnn as treino_cnn_mod
from cnn_ponto_ponto import inferencia as inferencia_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN
from comparacao import comparar
from comparacao import graficos_monografia as graficos

# ============================ PARÂMETROS ============================

CSV_TRECHOS = PATH_ROTULOS_SOUNDSCAPES / 'todos.csv'
DIR_SAIDA = PATH_SAIDA_AVALIACOES / 'soundscapes'

# Bootstrap do IC95%, sorteando ARQUIVOS (trechos do mesmo áudio são correlacionados).
N_BOOTSTRAP = 1000
SEED = 42

# Recorte "espécies com positivos suficientes" do resumo.
MIN_POSITIVOS = 5

# Local dominante nos rótulos (477 de 739 trechos).
SITE_DOMINANTE = 'S22'

# AUC atribuído às espécies fora do vocabulário do modelo (acaso).
AUC_ACASO = 0.5

DPI = 200

# Nome do modelo nas saídas, pelo nº de classes (outro valor aparece como "modelo de N classes").
NOMES_MODELO = {170: 'E1', 206: 'E206'}


def nome_modelo(n_classes: int) -> str:
    """Nome do modelo avaliado, conforme os folds em uso (TCC_ROTULOS_CV)."""
    return NOMES_MODELO.get(n_classes, f'modelo de {n_classes} classes')


# ============================ MÉTRICAS ============================

def matriz_rotulos(df: pd.DataFrame, classes: list) -> np.ndarray:
    """Multi-hot (N, K) a partir da coluna rotulo; espécies fora de classes são ignoradas."""
    posicao = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(df), len(classes)), dtype=bool)
    for linha, rotulo in enumerate(df['rotulo']):
        for especie in str(rotulo).split(';'):
            if especie in posicao:
                Y[linha, posicao[especie]] = True
    return Y


def auc_por_classe(Y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """
        AUC-ROC por coluna pela fórmula de postos (igual ao roc_auc_score e rápida
        para o bootstrap). NaN se a classe não tiver positivos e negativos.
    """
    postos = rankdata(scores, axis=0)
    n_pos = Y.sum(axis=0)
    n_neg = len(Y) - n_pos
    avaliavel = (n_pos > 0) & (n_neg > 0)

    auc = np.full(Y.shape[1], np.nan)
    soma_postos = (postos * Y).sum(axis=0)
    auc[avaliavel] = ((soma_postos[avaliavel] - n_pos[avaliavel] * (n_pos[avaliavel] + 1) / 2)
                      / (n_pos[avaliavel] * n_neg[avaliavel]))
    return auc


def auc_macro(Y: np.ndarray, scores: np.ndarray) -> float:
    """Média do AUC das classes avaliáveis (NaN se nenhuma for)."""
    auc = auc_por_classe(Y, scores)
    return float(np.nanmean(auc)) if np.isfinite(auc).any() else np.nan


def ic95_por_arquivo(Y: np.ndarray, scores: np.ndarray, arquivos: np.ndarray,
                     n: int = N_BOOTSTRAP, seed: int = SEED) -> tuple:
    """IC95% do AUC macro sorteando arquivos com reposição."""
    rng = np.random.default_rng(seed)
    unicos = np.unique(arquivos)
    indices = {a: np.flatnonzero(arquivos == a) for a in unicos}

    amostras = []
    for _ in range(n):
        idx = np.concatenate([indices[a] for a in rng.choice(unicos, len(unicos))])
        amostras.append(auc_macro(Y[idx], scores[idx]))
    return tuple(np.nanpercentile(amostras, [2.5, 97.5]))


# ============================ INFERÊNCIA ============================

def inferir_checkpoints(folds: list, n_classes: int) -> list:
    """Probabilidades (N, n_classes) de cada checkpoint; reaproveita .npy já gravados."""
    n_trechos = len(pd.read_csv(CSV_TRECHOS))
    device = modelo_mod.DEVICE
    model = None
    resultado = []

    for fold in folds:
        caminho = DIR_SAIDA / f'probs_fold_{fold}.npy'
        if caminho.exists():
            probs = np.load(caminho)
            # float16 = gravado antes da correção do softmax: refaz (empates no AUC).
            if probs.shape == (n_trechos, n_classes) and probs.dtype != np.float16:
                print(f"[soundscapes] fold {fold}: reaproveitando {caminho.name}")
                resultado.append(probs)
                continue

        if model is None:
            model = modelo_mod.criar_modelo(num_classes=n_classes)
        checkpoint = torch.load(treino_cnn_mod.checkpoint_fold(fold), map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        dataset = DatasetCNN(CSV_TRECHOS, modo='teste', raiz_dataset=PATH_SAIDA_SOUNDSCAPES)
        loader = DataLoader(dataset, batch_size=inferencia_mod.BATCH_SIZE_INF, shuffle=False,
                            num_workers=inferencia_mod.NUM_WORKERS, pin_memory=True)

        print(f"[soundscapes] fold {fold}: inferência em {n_trechos} trechos...")
        _, _, probs = inferencia_mod.inferir_multicrop(model, loader, device)
        np.save(caminho, probs)
        resultado.append(probs)

    return resultado


# ============================ SAÍDAS ============================

def plotar_auc(tabela: pd.DataFrame, caminho: Path, nome: str):
    """AUC por espécie (ensemble), em ordem, com a referência do acaso."""
    dados = tabela.dropna(subset=['auc_ensemble']).sort_values('auc_ensemble')
    y = np.arange(len(dados))

    fig, ax = plt.subplots(figsize=(8, 0.23 * len(dados) + 1.4), facecolor=comparar.COR_SUPERFICIE)
    ax.axvline(AUC_ACASO, color=comparar.COR_BASELINE, linewidth=1)
    ax.text(AUC_ACASO, len(dados) - 0.3, ' acaso (0,5)', fontsize=8, color=comparar.COR_TINTA_SEC)
    ax.scatter(dados['auc_ensemble'], y, s=36, color=comparar.COR_SERIE,
               edgecolor=comparar.COR_SUPERFICIE, linewidth=1, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} ({p})" for n, p in zip(dados['nome'], dados['n_positivos'])],
                       fontsize=7, color=comparar.COR_TINTA)
    ax.set_xlim(0, 1)
    graficos._estilizar(ax, grade='x')
    ax.set_xlabel(f'AUC-ROC (ensemble dos checkpoints do {nome})', fontsize=9, color=comparar.COR_TINTA_SEC)
    ax.set_title('AUC-ROC por espécie nos soundscapes (entre parênteses: trechos positivos)',
                 fontsize=10, color=comparar.COR_TINTA, loc='left')

    fig.tight_layout()
    fig.savefig(str(caminho), dpi=DPI, facecolor=comparar.COR_SUPERFICIE)
    plt.close(fig)


def f1_train_audio() -> dict:
    """F1 do E1 por espécie em train_audio (saída de graficos_monografia.py), se existir."""
    caminho = comparar.DIR_SAIDA / 'monografia' / 'f1_por_classe.csv'
    if not caminho.exists():
        print(f"[soundscapes] [Aviso] {caminho} ausente: coluna f1_E1_train_audio fica vazia.")
        return {}
    df = pd.read_csv(caminho, dtype={'primary_label': str})
    df = df[df['modelo'] == 'E1']
    return dict(zip(df['primary_label'], df['f1']))


def rodar():
    if not CSV_TRECHOS.exists():
        print(f"[ERRO] {CSV_TRECHOS} não encontrado. Rode gerar_soundscapes.py antes.")
        sys.exit(1)

    folds = protocolo_cv.folds_disponiveis()
    faltando = [str(treino_cnn_mod.checkpoint_fold(f)) for f in folds
                if not treino_cnn_mod.checkpoint_fold(f).exists()]
    if not folds or faltando:
        print(f"[ERRO] Sem folds em rotulos_cv/ ou checkpoints ausentes: {faltando}")
        sys.exit(1)

    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    trechos = pd.read_csv(CSV_TRECHOS, dtype={'rotulo': str})
    classes_modelo = protocolo_cv.ler_classes()
    probs_folds = inferir_checkpoints(folds, len(classes_modelo))

    # Espécies do soundscape e as que o modelo conhece.
    especies = sorted({e for r in trechos['rotulo'] for e in r.split(';')})
    comuns = [e for e in especies if e in set(classes_modelo)]
    colunas = [classes_modelo.index(e) for e in comuns]

    Y_todas = matriz_rotulos(trechos, especies)
    Y = matriz_rotulos(trechos, comuns)
    arquivos = trechos['filename'].to_numpy()
    scores_folds = [p[:, colunas] for p in probs_folds]
    ensemble = np.mean(scores_folds, axis=0)

    # --- geral ---
    macro_folds = [auc_macro(Y, s) for s in scores_folds]
    macro_ens = auc_macro(Y, ensemble)
    ic_ens = ic95_por_arquivo(Y, ensemble, arquivos)

    # --- recorte por nº de positivos ---
    suficientes = Y.sum(axis=0) >= MIN_POSITIVOS
    macro_folds_min = [auc_macro(Y[:, suficientes], s[:, suficientes]) for s in scores_folds]
    macro_ens_min = auc_macro(Y[:, suficientes], ensemble[:, suficientes])
    ic_ens_min = ic95_por_arquivo(Y[:, suficientes], ensemble[:, suficientes], arquivos)

    # --- cenário completo: espécies fora do vocabulário contam como acaso ---
    auc_ens = auc_por_classe(Y, ensemble)
    auc_todas = float((np.nan_to_num(auc_ens, nan=AUC_ACASO).sum()
                       + AUC_ACASO * (len(especies) - len(comuns))) / len(especies))
    positivos_comuns, positivos_total = int(Y.sum()), int(Y_todas.sum())

    # --- por espécie ---
    taxonomia = pd.read_csv(DS_METADATA_PATH / 'taxonomy.csv', dtype=str).set_index('primary_label')
    f1_audio = f1_train_audio()
    n_arquivos = [trechos.loc[Y[:, i], 'filename'].nunique() for i in range(len(comuns))]
    tabela = pd.DataFrame({
        'primary_label': comuns,
        'nome': [taxonomia['scientific_name'].get(e, e) for e in comuns],
        'taxon': [taxonomia['class_name'].get(e, '—') for e in comuns],
        'n_positivos': Y.sum(axis=0),
        'n_arquivos': n_arquivos,
        'auc_ensemble': auc_ens,
        'auc_media_checkpoints': np.nanmean([auc_por_classe(Y, s) for s in scores_folds], axis=0),
        'f1_E1_train_audio': [f1_audio.get(e, np.nan) for e in comuns],
    }).sort_values('auc_ensemble', ascending=False)
    tabela.to_csv(DIR_SAIDA / 'auc_por_especie.csv', index=False)

    # --- por táxon e por local (ensemble) ---
    por_taxon = (tabela.groupby('taxon')
                 .agg(especies=('nome', 'size'), AUC_macro=('auc_ensemble', 'mean'))
                 .reset_index())
    eh_dominante = (trechos['site'] == SITE_DOMINANTE).to_numpy()
    linhas_local = []
    for nome, mascara in ((SITE_DOMINANTE, eh_dominante), ('Demais locais', ~eh_dominante)):
        auc_local = auc_por_classe(Y[mascara], ensemble[mascara])
        linhas_local.append({
            'Local': nome, 'Trechos': int(mascara.sum()),
            'Espécies avaliáveis': int(np.isfinite(auc_local).sum()),
            'AUC macro': float(np.nanmean(auc_local)) if np.isfinite(auc_local).any() else np.nan,
        })

    nome = nome_modelo(len(classes_modelo))
    plotar_auc(tabela, DIR_SAIDA / 'auc_por_especie.png', nome)

    texto = (
        f"# AUC-ROC do {nome} nos soundscapes (cenário real)\n\n"
        "Modelo treinado só em `train_audio`, avaliado nos trechos rotulados de "
        "`train_soundscapes`, sem nenhum treino novo.\n\n"
        f"- Trechos: **{len(trechos)}** de 5 s | arquivos: **{trechos['filename'].nunique()}** "
        f"| checkpoints: **{len(folds)}**\n"
        f"- Cobertura: **{len(comuns)}/{len(especies)}** espécies do soundscape estão no modelo, "
        f"somando **{100 * positivos_comuns / positivos_total:.1f}%** dos rótulos positivos\n\n"
        "## AUC-ROC macro\n\n"
        + graficos._markdown(pd.DataFrame([
            {'Recorte': f'Espécies em comum ({int(np.isfinite(auc_ens).sum())})',
             'Média ± desvio (checkpoints)': f"{np.mean(macro_folds):.3f} ± {np.std(macro_folds):.3f}",
             'Ensemble': f"{macro_ens:.3f}", 'IC95% (ensemble)': f"[{ic_ens[0]:.3f}, {ic_ens[1]:.3f}]"},
            {'Recorte': f'Com ≥ {MIN_POSITIVOS} positivos ({int(suficientes.sum())})',
             'Média ± desvio (checkpoints)': f"{np.mean(macro_folds_min):.3f} ± {np.std(macro_folds_min):.3f}",
             'Ensemble': f"{macro_ens_min:.3f}",
             'IC95% (ensemble)': f"[{ic_ens_min[0]:.3f}, {ic_ens_min[1]:.3f}]"},
            {'Recorte': f'Todas as {len(especies)}, desconhecidas = 0,5',
             'Média ± desvio (checkpoints)': '—', 'Ensemble': f"{auc_todas:.3f}", 'IC95% (ensemble)': '—'},
        ]))
        + "\n## Por táxon (espécies em comum, ensemble)\n\n" + graficos._markdown(por_taxon)
        + "\n## Por local (ensemble)\n\n" + graficos._markdown(pd.DataFrame(linhas_local))
        + "\n## Limitações\n\n"
        f"- {SITE_DOMINANTE} concentra {int(eh_dominante.sum())} dos {len(trechos)} trechos: o resultado "
        "representa pouco a diversidade de locais.\n"
        f"- {int((~suficientes).sum())} espécies em comum têm menos de {MIN_POSITIVOS} trechos positivos, "
        "e o AUC delas é instável.\n"
        "- O rótulo vale para o trecho inteiro: a espécie pode soar em só parte dos 5 s.\n"
        f"- O {nome} usa softmax de classe única, mas os trechos são multirrótulo: espécies simultâneas "
        "competem pela mesma probabilidade.\n"
        "- AUC-ROC e F1-macro medem coisas diferentes: não compare esses valores diretamente com o "
        "F1 do protocolo 5-fold.\n"
    )
    (DIR_SAIDA / 'resumo.md').write_text(texto, encoding='utf-8')

    print("\n" + texto)
    print(f"[soundscapes] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
