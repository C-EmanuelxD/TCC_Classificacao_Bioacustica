"""
Diagnóstico do cenário híbrido (deep features + SVM): alinhamento X/y e
sanidade das features.

Verifica, sem treinar nenhum modelo:
  1. Alinhamento — compara o `rotulo` gravado em cada .npz com a coluna
     `rotulo` do CSV correspondente; conta divergências, duplicatas e
     arquivos ausentes (o bug clássico de resultado ruim sem erro).
  2. Sanidade — NaN/inf (por amostra e por dimensão), dimensões com variância
     ~0 no treino, e a distribuição de escala entre dimensões.
  3. StandardScaler — se o fit no treino geraria NaN (dimensões com scale_==0).

Roda via:  python src/classificador/cnn_hibrido/diagnostico_deep.py  (raiz do repo)
"""

from pathlib import Path
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[2]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_SAIDA_EXTRACAO_DEEP

# ============================ PARÂMETROS ============================

CSV_TREINO = RAIZ_REPO / 'rotulos_cnn' / 'treino.csv'
CSV_TESTE = RAIZ_REPO / 'rotulos_cnn' / 'test.csv'
DIR_DEEP = PATH_SAIDA_EXTRACAO_DEEP

# Limiar (absoluto) abaixo do qual uma dimensão é considerada constante/variância ~0.
LIMIAR_VARIANCIA = 1e-12

MAX_WORKERS_CARGA = min(os.cpu_count() or 1, 14)


def _carregar_um(caminho_relativo, dir_deep):
    rotulo = Path(caminho_relativo).parent
    stem = Path(caminho_relativo).stem
    with np.load(dir_deep / f"{rotulo}_{stem}.npz", allow_pickle=True) as dados:
        return (
            dados['vetor'].astype(np.float32),
            str(dados['rotulo']),
        )


def _carregar_csv(csv_path):
    df = pd.read_csv(csv_path)
    return df


def _carregar_split_com_csv(df, dir_deep, max_workers):
    caminhos = df['caminho_arq'].tolist()
    rotulos_csv = df['rotulo'].astype(str).tolist()
    total = len(caminhos)

    X = [None] * total
    rotulos_npz = [None] * total
    erros = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(_carregar_um, caminho, dir_deep): i
            for i, caminho in enumerate(caminhos)
        }
        for futuro in as_completed(futuros):
            i = futuros[futuro]
            try:
                vetor, rotulo_npz = futuro.result()
                X[i] = vetor
                rotulos_npz[i] = rotulo_npz
            except Exception as e:
                erros.append((caminhos[i], str(e)))

    ausentes = [caminhos[i] for i in range(total) if X[i] is None]

    vetores_validos = [v for v in X if v is not None]
    rotulos_csv_validos = [r for r, v in zip(rotulos_csv, X) if v is not None]
    rotulos_npz_validos = [r for r, v in zip(rotulos_npz, X) if v is not None]

    return (
        np.array(vetores_validos),
        rotulos_csv_validos,
        rotulos_npz_validos,
        ausentes,
        erros,
    )


def _checar_alinhamento(rotulos_csv, rotulos_npz):
    divergencias = []
    for i, (rc, rn) in enumerate(zip(rotulos_csv, rotulos_npz)):
        if rc != rn:
            divergencias.append((i, rc, rn))
    return divergencias


def _checar_sanidade(X, nome_split):
    print(f"\n=== Sanidade — {nome_split} ({X.shape[0]} amostras x {X.shape[1]} dims) ===")

    amostras_nan = np.isnan(X).any(axis=1).sum()
    amostras_inf = np.isinf(X).any(axis=1).sum()
    total_nan = int(np.isnan(X).sum())
    total_inf = int(np.isinf(X).sum())

    print(f"  NaN  : {total_nan} valores em {amostras_nan} amostra(s)")
    print(f"  inf  : {total_inf} valores em {amostras_inf} amostra(s)")

    dims_com_nan = int((np.isnan(X).any(axis=0)).sum())
    dims_com_inf = int((np.isinf(X).any(axis=0)).sum())
    print(f"  Dimensões com NaN: {dims_com_nan} | com inf: {dims_com_inf}")

    variancia = X.var(axis=0)
    dims_constantes = int((variancia < LIMIAR_VARIANCIA).sum())
    print(f"  Dimensões com variância ~0 (<{LIMIAR_VARIANCIA}): {dims_constantes} "
          f"de {X.shape[1]}")

    # Estatística de escala entre dimensões (avalia disparidade entre features).
    media_dim = X.mean(axis=0)
    desvio_dim = X.std(axis=0)
    print(f"  Média por dimensão  : min={media_dim.min():.4g} "
          f"máx={media_dim.max():.4g} | média das médias={media_dim.mean():.4g}")
    print(f"  Desvio por dimensão : min={desvio_dim.min():.4g} "
          f"máx={desvio_dim.max():.4g} | média dos desvios={desvio_dim.mean():.4g}")

    # Percentis da variância (há poucas dims dominando a variância?)
    pcts = np.percentile(variancia, [0, 25, 50, 75, 90, 99, 100])
    print(f"  Percentis da variância [min,p25,p50,p75,p90,p99,max]: "
          f"{np.round(pcts, 4).tolist()}")

    return dims_constantes, variancia


def _checar_scaler(X_train):
    print("\n=== StandardScaler (fit no treino) ===")
    scaler = StandardScaler()
    scaler.fit(X_train)
    constantes = int((scaler.scale_ == 0).sum())
    print(f"  Dimensões com scale_ == 0 (gerariam NaN no transform): {constantes}")
    if constantes:
        idx = np.where(scaler.scale_ == 0)[0]
        print(f"  Índices: {idx[:20].tolist()}{'...' if len(idx) > 20 else ''}")
    return constantes


def rodar():
    print("Diagnóstico deep features + SVM\n")

    if not DIR_DEEP or not Path(DIR_DEEP).exists():
        print(f"[ERRO] {DIR_DEEP} não encontrado. Rode extrair_deep_features.py antes.")
        sys.exit(1)

    for csv in (CSV_TREINO, CSV_TESTE):
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py antes.")
            sys.exit(1)

    dir_deep = Path(DIR_DEEP)

    for csv in (CSV_TREINO, CSV_TESTE):
        df = _carregar_csv(csv)
        print(f"\n### Split {csv.name} — {len(df)} amostras ###")

        X, rotulos_csv, rotulos_npz, ausentes, erros = _carregar_split_com_csv(
            df, dir_deep, MAX_WORKERS_CARGA
        )

        if ausentes:
            print(f"  [ALINHAMENTO] {len(ausentes)} arquivo(s) .npz ausente(s):")
            for a in ausentes[:10]:
                print(f"    - {a}")
            if len(ausentes) > 10:
                print(f"    ... e mais {len(ausentes) - 10}")
        if erros:
            print(f"  [ERRO] {len(erros)} falha(s) ao carregar .npz:")
            for caminho, msg in erros[:10]:
                print(f"    - {caminho}: {msg}")

        divergencias = _checar_alinhamento(rotulos_csv, rotulos_npz)
        print(f"  [ALINHAMENTO] rotulo(npz) != rotulo(CSV): {len(divergencias)}")
        for i, rc, rn in divergencias[:10]:
            print(f"    - amostra {i}: CSV={rc} npz={rn}")

        if X.size == 0:
            print("  [AVISO] Nenhuma amostra válida; pulando sanidade.")
            continue

        _checar_sanidade(X, csv.name)

        if csv == CSV_TREINO:
            _checar_scaler(X)

    print("\nDiagnóstico concluído.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
