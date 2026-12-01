"""
Comparação pareada E206 × E1 nos soundscapes, com os 5 checkpoints de cada modelo.

Não usa GPU nem checkpoints: lê os probs_fold_<k>.npy já gravados por
avaliar_soundscapes.py. A ordem dos trechos vem de gerar_soundscapes.carregar_trechos
e a das classes, do metricas.json de cada modelo. Antes de comparar, o script confere
se essa ordem reproduz o auc_por_especie.csv de cada modelo; se não reproduzir, para.

O bootstrap sorteia ARQUIVOS, porque trechos do mesmo áudio são correlacionados, e usa
os mesmos sorteios nos dois modelos. O p usa a aproximação normal, como em comparar.py,
com correção de Holm entre os recortes.

Grava em <dir-saida>: resumo.md e auc_por_especie.csv.

Roda via:  python src/comparacao/comparar_soundscapes_206.py   (raiz do repo)
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, DS_METADATA_PATH
from comparacao import comparar
from comparacao import graficos_monografia as graficos
from soundscapes import avaliar_soundscapes as sound
from soundscapes import gerar_soundscapes

# ============================ PARÂMETROS ============================

DIR_COMPLETOS = RAIZ_REPO / 'avaliacoes_206' / 'folds_completos'
DIR_E206 = DIR_COMPLETOS / 'soundscapes'
DIR_E1 = DIR_COMPLETOS / 'soundscapes_e1' / 'soundscapes'
METRICAS_E206 = DIR_COMPLETOS / 'cv' / 'E206' / 'fold_0' / 'metricas.json'
METRICAS_E1 = RAIZ_REPO / 'avaliacoes_5folds' / 'avaliacoes' / 'cv' / 'E1' / 'fold_0' / 'metricas.json'
DIR_SAIDA = DIR_COMPLETOS / 'comparacao_soundscapes'

K_FOLDS = 5
N_BOOTSTRAP = sound.N_BOOTSTRAP
SEED = sound.SEED
MIN_POSITIVOS = sound.MIN_POSITIVOS
AUC_ACASO = sound.AUC_ACASO

# Diferença máxima aceita ao reproduzir o auc_por_especie.csv de cada modelo.
TOLERANCIA_CSV = 1e-9


# ============================ LEITURA ============================

def ler_classes(caminho: Path) -> list:
    """Classes do modelo, na posição da saída da rede."""
    with open(caminho, encoding='utf-8') as arquivo:
        return [str(c) for c in json.load(arquivo)['classes']]


def ler_probs(pasta: Path, n_trechos: int, n_classes: int) -> np.ndarray:
    """Probabilidades (folds, trechos, classes); para se alguma matriz não tiver o formato esperado."""
    probs = np.stack([np.load(pasta / f'probs_fold_{k}.npy') for k in range(K_FOLDS)])
    if probs.shape != (K_FOLDS, n_trechos, n_classes):
        print(f"[ERRO] {pasta}: formato {probs.shape}, esperado {(K_FOLDS, n_trechos, n_classes)}.")
        sys.exit(1)
    return probs


def conferir_csv(pasta: Path, nome: str, probs: np.ndarray, classes: list, trechos: pd.DataFrame):
    """Para se o AUC por espécie recalculado divergir do CSV gravado na VPS."""
    tabela = pd.read_csv(pasta / 'auc_por_especie.csv', dtype={'primary_label': str})
    especies = tabela['primary_label'].tolist()
    colunas = [classes.index(e) for e in especies]
    auc = sound.auc_por_classe(sound.matriz_rotulos(trechos, especies), probs.mean(axis=0)[:, colunas])
    diferenca = float(np.nanmax(np.abs(auc - tabela['auc_ensemble'].to_numpy())))
    if diferenca > TOLERANCIA_CSV:
        print(f"[ERRO] {nome}: AUC difere do CSV em {diferenca:.2e}. A ordem de trechos ou classes está errada.")
        sys.exit(1)
    print(f"[comparar_soundscapes_206] {nome}: reproduz o CSV (diferença máxima {diferenca:.1e}).")


# ============================ BOOTSTRAP ============================

def bootstrap(metrica_a, metrica_b, arquivos: np.ndarray) -> dict:
    """Δ (a − b), IC95% e p, sorteando arquivos com os mesmos sorteios nos dois modelos."""
    rng = np.random.default_rng(SEED)
    unicos = np.unique(arquivos)
    indices = {a: np.flatnonzero(arquivos == a) for a in unicos}

    deltas = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = np.concatenate([indices[a] for a in rng.choice(unicos, len(unicos))])
        deltas[b] = metrica_a(idx) - metrica_b(idx)

    tudo = np.arange(len(arquivos))
    valor_a, valor_b = metrica_a(tudo), metrica_b(tudo)
    erro_padrao = float(np.nanstd(deltas, ddof=1))
    return {
        'E206': valor_a, 'E1': valor_b, 'delta': valor_a - valor_b,
        'inf': float(np.nanpercentile(deltas, 2.5)), 'sup': float(np.nanpercentile(deltas, 97.5)),
        'p': float(2 * norm.sf(abs(valor_a - valor_b) / erro_padrao)) if erro_padrao > 0 else 1.0,
    }


def macro(Y: np.ndarray, scores: np.ndarray):
    """AUC macro nos trechos sorteados."""
    return lambda idx: sound.auc_macro(Y[idx], scores[idx])


def macro_checkpoints(Y: np.ndarray, scores_folds: list):
    """Média do AUC macro de cada checkpoint nos trechos sorteados."""
    return lambda idx: float(np.mean([sound.auc_macro(Y[idx], s[idx]) for s in scores_folds]))


def macro_todas(Y: np.ndarray, scores: np.ndarray, n_especies: int):
    """AUC macro nas espécies do soundscape; as desconhecidas e as sem avaliação valem o acaso."""
    def metrica(idx):
        auc = np.nan_to_num(sound.auc_por_classe(Y[idx], scores[idx]), nan=AUC_ACASO)
        return float((auc.sum() + AUC_ACASO * (n_especies - Y.shape[1])) / n_especies)
    return metrica


# ============================ MAIN ============================

def rodar(args):
    trechos = gerar_soundscapes.carregar_trechos()
    classes_e206, classes_e1 = ler_classes(args.metricas_e206), ler_classes(args.metricas_e1)
    probs_e206 = ler_probs(args.dir_e206, len(trechos), len(classes_e206))
    probs_e1 = ler_probs(args.dir_e1, len(trechos), len(classes_e1))

    conferir_csv(args.dir_e206, 'E206', probs_e206, classes_e206, trechos)
    conferir_csv(args.dir_e1, 'E1', probs_e1, classes_e1, trechos)

    especies = sorted({e for r in trechos['rotulo'] for e in r.split(';')})
    conhecidas_e206 = [e for e in especies if e in classes_e206]
    conhecidas_e1 = [e for e in especies if e in classes_e1]
    comuns = [e for e in conhecidas_e206 if e in conhecidas_e1]
    novas = [e for e in conhecidas_e206 if e not in conhecidas_e1]

    def colunas(probs: np.ndarray, classes: list, lista: list) -> np.ndarray:
        return probs[..., [classes.index(e) for e in lista]]

    Y = sound.matriz_rotulos(trechos, comuns)
    arquivos = trechos['filename'].to_numpy()
    folds_e206 = colunas(probs_e206, classes_e206, comuns)
    folds_e1 = colunas(probs_e1, classes_e1, comuns)
    ens_e206, ens_e1 = folds_e206.mean(axis=0), folds_e1.mean(axis=0)

    taxonomia = pd.read_csv(DS_METADATA_PATH / 'taxonomy.csv', dtype=str).set_index('primary_label')
    taxons = np.array([taxonomia['class_name'].get(e, '—') for e in comuns])
    suficientes = Y.sum(axis=0) >= MIN_POSITIVOS

    print(f"[comparar_soundscapes_206] {len(trechos)} trechos | {len(comuns)} espécies em comum | "
          f"bootstrap de {N_BOOTSTRAP}, por arquivo...")

    recortes = {
        f'Todas as {len(especies)}, desconhecidas = 0,5 (ensemble)': (
            macro_todas(sound.matriz_rotulos(trechos, conhecidas_e206),
                        colunas(probs_e206.mean(axis=0), classes_e206, conhecidas_e206), len(especies)),
            macro_todas(sound.matriz_rotulos(trechos, conhecidas_e1),
                        colunas(probs_e1.mean(axis=0), classes_e1, conhecidas_e1), len(especies))),
        f'Em comum, {len(comuns)} (ensemble)': (macro(Y, ens_e206), macro(Y, ens_e1)),
        f'Em comum, {len(comuns)} (média dos checkpoints)': (
            macro_checkpoints(Y, list(folds_e206)), macro_checkpoints(Y, list(folds_e1))),
        f'Com ≥ {MIN_POSITIVOS} positivos, {int(suficientes.sum())} (ensemble)': (
            macro(Y[:, suficientes], ens_e206[:, suficientes]), macro(Y[:, suficientes], ens_e1[:, suficientes])),
    }
    for taxon, nome in (('Aves', 'Aves'), ('Amphibia', 'Anfíbios')):
        mascara = taxons == taxon
        recortes[f'{nome} em comum, {int(mascara.sum())} (ensemble)'] = (
            macro(Y[:, mascara], ens_e206[:, mascara]), macro(Y[:, mascara], ens_e1[:, mascara]))

    linhas = [{'Recorte': nome, **bootstrap(a, b, arquivos)} for nome, (a, b) in recortes.items()]
    p_holm = comparar.holm(np.array([linha['p'] for linha in linhas]))

    tabela = pd.DataFrame([{
        'Recorte': linha['Recorte'], 'E206': f"{linha['E206']:.3f}", 'E1': f"{linha['E1']:.3f}",
        'Δ (E206 − E1)': f"{linha['delta']:+.3f}", 'IC95% do Δ': f"[{linha['inf']:+.3f}, {linha['sup']:+.3f}]",
        'p': f"{linha['p']:.3g}", 'p (Holm)': f"{p:.3g}",
    } for linha, p in zip(linhas, p_holm)])

    # --- por espécie e espécies novas ---
    auc_e206, auc_e1 = sound.auc_por_classe(Y, ens_e206), sound.auc_por_classe(Y, ens_e1)
    por_especie = pd.DataFrame({
        'primary_label': comuns,
        'nome': [taxonomia['scientific_name'].get(e, e) for e in comuns],
        'taxon': taxons,
        'n_positivos': Y.sum(axis=0),
        'auc_E206': auc_e206,
        'auc_E1': auc_e1,
        'delta': auc_e206 - auc_e1,
    }).sort_values('delta')

    DIR_SAIDA_ARGS = args.dir_saida
    DIR_SAIDA_ARGS.mkdir(parents=True, exist_ok=True)
    por_especie.to_csv(DIR_SAIDA_ARGS / 'auc_por_especie.csv', index=False)

    Y_novas = sound.matriz_rotulos(trechos, novas)
    auc_novas = sound.auc_por_classe(Y_novas, colunas(probs_e206.mean(axis=0), classes_e206, novas))

    # --- por local (ensemble, espécies em comum) ---
    eh_dominante = (trechos['site'] == sound.SITE_DOMINANTE).to_numpy()
    locais = pd.DataFrame([{
        'Local': nome, 'Trechos': int(mascara.sum()),
        'E206': f"{np.nanmean(sound.auc_por_classe(Y[mascara], ens_e206[mascara])):.3f}",
        'E1': f"{np.nanmean(sound.auc_por_classe(Y[mascara], ens_e1[mascara])):.3f}",
    } for nome, mascara in ((sound.SITE_DOMINANTE, eh_dominante), ('Demais locais', ~eh_dominante))])

    def cobertura(conhecidas: list) -> float:
        return 100 * sound.matriz_rotulos(trechos, conhecidas).sum() / sound.matriz_rotulos(trechos, especies).sum()

    texto = (
        "# E206 × E1 nos soundscapes (comparação pareada, 5 checkpoints)\n\n"
        f"- Trechos: **{len(trechos)}** | arquivos: **{trechos['filename'].nunique()}** | "
        f"bootstrap: **{N_BOOTSTRAP}** sorteios por arquivo\n"
        f"- Cobertura do E206: **{len(conhecidas_e206)}/{len(especies)}** espécies, "
        f"**{cobertura(conhecidas_e206):.1f}%** dos positivos\n"
        f"- Cobertura do E1: **{len(conhecidas_e1)}/{len(especies)}** espécies, "
        f"**{cobertura(conhecidas_e1):.1f}%** dos positivos\n\n"
        "## AUC-ROC macro\n\n" + graficos._markdown(tabela)
        + "\n## Por local (espécies em comum, ensemble)\n\n" + graficos._markdown(locais)
        + "\n## Por espécie em comum (ensemble)\n\n"
        f"E206 maior em {int((por_especie['delta'] > 0).sum())}, menor em {int((por_especie['delta'] < 0).sum())} "
        f"e igual em {int((por_especie['delta'] == 0).sum())}; detalhes em `auc_por_especie.csv`.\n\n"
        "## Espécies novas\n\n"
        f"As {len(novas)} espécies que só o E206 conhece têm AUC médio de {np.nanmean(auc_novas):.3f} (ensemble).\n\n"
        "## Ressalvas\n\n"
        "- O p usa a aproximação normal e o IC usa percentis; os dois podem discordar perto do limite.\n"
        f"- No recorte das {len(especies)} espécies, uma espécie sem avaliação em um sorteio vale 0,5, então "
        "o IC não fica centrado no Δ.\n"
        "- Os táxons têm poucas espécies, e várias têm poucos positivos.\n"
        "- O E206 muda classes e aumento ao mesmo tempo: a comparação não separa os dois efeitos.\n"
    )
    (DIR_SAIDA_ARGS / 'resumo.md').write_text(texto, encoding='utf-8')
    print("\n" + texto)
    print(f"[comparar_soundscapes_206] Saídas em: {DIR_SAIDA_ARGS}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Compara E206 e E1 nos soundscapes.")
    parser.add_argument('--dir-e206', type=Path, default=DIR_E206, help='Pasta soundscapes/ do E206.')
    parser.add_argument('--dir-e1', type=Path, default=DIR_E1, help='Pasta soundscapes/ do E1.')
    parser.add_argument('--metricas-e206', type=Path, default=METRICAS_E206, help='metricas.json de um fold do E206.')
    parser.add_argument('--metricas-e1', type=Path, default=METRICAS_E1, help='metricas.json de um fold do E1.')
    parser.add_argument('--dir-saida', type=Path, default=DIR_SAIDA, help='Pasta de saída.')
    rodar(parser.parse_args())
