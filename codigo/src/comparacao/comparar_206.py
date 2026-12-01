"""
Compara o E206 (206 classes + aumento) com o E1 (170 classes).

O F1 do metricas.json do E206 NÃO deve ser usado: ele conta como 0 as classes sem
teste naquele fold. Aqui o F1 usa só as classes com amostras de teste, e os ids são
convertidos para o rótulo, porque E1 e E206 numeram as classes de formas diferentes.

Rode com as mesmas variáveis do treino do E206; o E1 vem de --base-avaliacoes.
Grava em <TCC_SAIDA_AVALIACOES>/comparacao_206/: resumo.md e f1_por_classe.csv.

Roda via:  TCC_ROTULOS_CV=rotulos_cv_206 TCC_SAIDA_AVALIACOES=avaliacoes_206 \
           python src/comparacao/comparar_206.py   (raiz do repo)
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES, PATH_ROTULOS_CV, RAIZ_REPO, DS_METADATA_PATH
from classificador import avaliacao as avaliacao_mod
from classificador import protocolo_cv
from comparacao import comparar
from comparacao import graficos_monografia as graficos

# ============================ PARÂMETROS ============================

ID_MODELO = 'E206'
ID_BASE = 'E1'
DIR_BASE_AVALIACOES = RAIZ_REPO / 'avaliacoes'
DIR_BASE_ROTULOS = RAIZ_REPO / 'rotulos_cv'
DIR_SAIDA = PATH_SAIDA_AVALIACOES / 'comparacao_206'

N_BOOTSTRAP = 1000
SEED = 42

# Faixas de nº de áudios originais por classe (início, fim inclusive, nome).
FAIXAS = [(1, 1, '1 (sem teste)'), (2, 4, '2–4'), (5, 19, '5–19'), (20, 49, '20–49'), (50, 10 ** 9, '≥ 50')]


# ============================ LEITURA ============================

def ler_oof(dir_cv: Path, id_modelo: str, folds: list = range(5)) -> pd.DataFrame:
    """Predições out-of-fold de um modelo, com a coluna fold."""
    partes = []
    for fold in folds:
        caminho = Path(dir_cv) / id_modelo / f'fold_{fold}' / avaliacao_mod.NOME_PREDICOES
        if caminho.exists():
            partes.append(pd.read_csv(caminho).assign(fold=fold))
    if not partes:
        print(f"[ERRO] Sem predições de {id_modelo} em {dir_cv}.")
        sys.exit(1)
    if len(partes) < len(list(folds)):
        print(f"[comparar_206] [Aviso] {id_modelo}: só {len(partes)} folds; resultados parciais.")
    return pd.concat(partes, ignore_index=True)


# ============================ MÉTRICAS ============================

def f1_nas_classes(y_t: np.ndarray, y_p: np.ndarray, n: int, mascara: np.ndarray = None) -> float:
    """
        F1-macro só nas classes com amostras de teste (e em `mascara`, se dada).
        Prever uma classe de fora conta como erro: reduz o recall da classe real.
    """
    metricas = graficos.metricas_por_classe(y_t, y_p, n)
    validas = metricas['n_amostras'] > 0
    if mascara is not None:
        validas = validas & mascara
    return float(metricas['f1'][validas].mean()) if validas.any() else np.nan


def bootstrap_pareado(y_t: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n: int, mascara: np.ndarray) -> dict:
    """ΔF1 (a − b) com os mesmos sorteios nos dois modelos: IC95% e p (aproximação normal)."""
    rng = np.random.default_rng(SEED)
    deltas = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y_t), len(y_t))
        deltas[b] = f1_nas_classes(y_t[idx], p_a[idx], n, mascara) - f1_nas_classes(y_t[idx], p_b[idx], n, mascara)

    delta = f1_nas_classes(y_t, p_a, n, mascara) - f1_nas_classes(y_t, p_b, n, mascara)
    erro_padrao = float(np.std(deltas, ddof=1))
    return {
        'delta': delta,
        'inf': float(np.percentile(deltas, 2.5)),
        'sup': float(np.percentile(deltas, 97.5)),
        'p': float(2 * norm.sf(abs(delta) / erro_padrao)) if erro_padrao > 0 else 1.0,
    }


# ============================ MAIN ============================

def rodar(args):
    classes = protocolo_cv.ler_classes()
    classes_base = protocolo_cv.ler_classes(args.base_rotulos)
    n = len(classes)
    posicao = {c: i for i, c in enumerate(classes)}

    e206 = ler_oof(avaliacao_mod.PATH_SAIDA_AVALIACOES / avaliacao_mod.NOME_DIR_CV, ID_MODELO)
    e1 = ler_oof(Path(args.base_avaliacoes) / avaliacao_mod.NOME_DIR_CV, ID_BASE)

    # Previsões do E1 na numeração das 206 classes.
    de_base = np.array([posicao[c] for c in classes_base])
    e1 = e1.assign(y_true=de_base[e1['y_true'].to_numpy()], y_pred=de_base[e1['y_pred'].to_numpy()])

    n_originais = pd.read_csv(PATH_ROTULOS_CV / 'todos.csv')['rotulo_id'].value_counts() \
        .reindex(range(n), fill_value=0).to_numpy()

    # --- 202 classes (as com teste) ---
    y_t, y_p = e206['y_true'].to_numpy(), e206['y_pred'].to_numpy()
    f1_oof = f1_nas_classes(y_t, y_p, n)
    por_fold = [(f1_nas_classes(p['y_true'].to_numpy(), p['y_pred'].to_numpy(), n),
                 float(np.mean(p['y_true'] == p['y_pred']))) for _, p in e206.groupby('fold')]
    f1s, accs = zip(*por_fold)
    top5 = comparar.acertos_top5(e206)
    n_classes_teste = int((np.bincount(y_t, minlength=n) > 0).sum())

    # --- 170 classes em comum, nas mesmas amostras ---
    juntos = e206.merge(e1[['caminho_arq', 'y_pred']], on='caminho_arq', suffixes=('', '_base'))
    comum = np.isin(np.arange(n), de_base)
    print(f"[comparar_206] Amostras pareadas: {len(juntos)} | bootstrap de {N_BOOTSTRAP}...")
    y_c, p_novo, p_base = (juntos['y_true'].to_numpy(), juntos['y_pred'].to_numpy(),
                           juntos['y_pred_base'].to_numpy())
    f1_novo, f1_base = f1_nas_classes(y_c, p_novo, n, comum), f1_nas_classes(y_c, p_base, n, comum)
    pareado = bootstrap_pareado(y_c, p_novo, p_base, n, comum)

    # --- por classe e por faixa ---
    m_novo = graficos.metricas_por_classe(y_t, y_p, n)
    m_base = graficos.metricas_por_classe(e1['y_true'].to_numpy(), e1['y_pred'].to_numpy(), n)
    taxonomia = pd.read_csv(DS_METADATA_PATH / 'taxonomy.csv', dtype=str).set_index('primary_label')
    tabela = pd.DataFrame({
        'primary_label': classes,
        'nome': [taxonomia['scientific_name'].get(c, c) for c in classes],
        'taxon': [taxonomia['class_name'].get(c, '—') for c in classes],
        'n_originais': n_originais,
        'n_teste': m_novo['n_amostras'],
        'f1_E206': np.where(m_novo['n_amostras'] > 0, m_novo['f1'], np.nan),
        'f1_E1': np.where(comum & (m_base['n_amostras'] > 0), m_base['f1'], np.nan),
    }).sort_values('n_originais')

    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(DIR_SAIDA / 'f1_por_classe.csv', index=False)

    faixas = []
    for inicio, fim, nome in FAIXAS:
        parte = tabela[tabela['n_originais'].between(inicio, fim)]
        faixas.append({'Áudios originais': nome, 'Classes': len(parte),
                       'Com teste': int(parte['f1_E206'].notna().sum()),
                       'F1 E206': parte['f1_E206'].mean(), 'F1 E1': parte['f1_E1'].mean()})

    texto = (
        "# E206 (206 classes + aumento) × E1 (170 classes)\n\n"
        f"## E206 nas {n_classes_teste} classes com teste\n\n"
        + graficos._markdown(pd.DataFrame([{
            'F1-macro OOF': f"{f1_oof:.3f}",
            'F1-macro por fold': f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}",
            'Acurácia': f"{np.mean(accs):.3f} ± {np.std(accs):.3f}",
            'Top-5': f"{np.mean(top5):.3f}" if top5 is not None else '—',
        }]))
        + f"\n## Mesmas {int(comum.sum())} classes e mesmas {len(juntos)} amostras\n\n"
        + graficos._markdown(pd.DataFrame([{
            'F1 E206': f"{f1_novo:.3f}", 'F1 E1': f"{f1_base:.3f}", 'ΔF1 (E206 − E1)': f"{pareado['delta']:+.4f}",
            'IC95% do Δ': f"[{pareado['inf']:+.4f}, {pareado['sup']:+.4f}]", 'p': f"{pareado['p']:.3g}",
        }]))
        + "\nO E206 tem mais classes para confundir, e prever uma classe nova conta como erro aqui.\n"
        "\n## Por nº de áudios originais da classe\n\n" + graficos._markdown(pd.DataFrame(faixas))
        + "\n## Ressalvas\n\n"
        "- O E206 muda classes e aumento ao mesmo tempo: sem uma rodada `--sem-aumento`, a diferença "
        "não separa os dois efeitos.\n"
        "- Classes com poucos áudios têm F1 instável (1 a 4 amostras de teste no total).\n"
        "- As 4 classes com 1 áudio não têm teste focal; só dá para avaliá-las em campo, se aparecerem "
        "nos soundscapes.\n"
    )
    (DIR_SAIDA / 'resumo.md').write_text(texto, encoding='utf-8')
    print("\n" + texto)
    print(f"[comparar_206] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Compara o E206 com o E1.")
    parser.add_argument('--base-avaliacoes', type=Path, default=DIR_BASE_AVALIACOES,
                        help='Pasta avaliacoes/ do E1.')
    parser.add_argument('--base-rotulos', type=Path, default=DIR_BASE_ROTULOS,
                        help='Pasta rotulos_cv/ do E1.')
    rodar(parser.parse_args())
