"""
Baseline k-NN por similaridade de cosseno sobre as deep features (2304).

Objetivo: medir se o espaço de embedding é separável antes de culpar o SVM.
Se o k-NN cosseno der perto de 1/n_classes (~chance), o limite é o embedding;
se der bem acima, o problema estava no classificador (SVM mal otimizado).

As features são normalizadas em L2 e a predição é o voto majoritário dos k
vizinhos mais próximos (por cosseno). Roda em GPU quando disponível, senão CPU.

Roda via:  python src/classificador/cnn_hibrido/knn_cosseno.py  (raiz do repo)
"""

from pathlib import Path
import os
import sys
import time

import numpy as np

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[2]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador.cnn_hibrido import cnn_svm

# ============================ PARÂMETROS ============================

# Valores de k avaliados (voto majoritário entre vizinhos).
VALORES_K = [1, 5]

# Tamanho do bloco do produto X_test @ X_train.T (limita VRAM/RAM).
TAMANHO_BLOCO = 4096

# Nome exibido na avaliação.
NOME_MODELO_AVAL = 'k-NN cosseno (deep features)'


def _normalizar_l2(X: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(X, axis=1, keepdims=True)
    normas[normas == 0] = 1.0
    return X / normas


def _predizer_knn_gpu(X_train_n, y_train, X_test_n, k):
    """Similaridade cosseno via matmul na GPU (torch), em blocos."""
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    X_tr = torch.from_numpy(X_train_n).to(device)
    y_tr = torch.from_numpy(y_train).to(device)

    preds = []
    for inicio in range(0, X_test_n.shape[0], TAMANHO_BLOCO):
        X_te = torch.from_numpy(X_test_n[inicio:inicio + TAMANHO_BLOCO]).to(device)
        sim = X_te @ X_tr.T                      # (bloco, n_train)
        _, idx = sim.topk(k, dim=1)              # (bloco, k)
        vizinhos = y_tr[idx]                     # (bloco, k)
        voto = torch.mode(vizinhos, dim=1).values
        preds.append(voto.cpu().numpy())
        del sim, X_te
    del X_tr, y_tr
    return np.concatenate(preds)


def _predizer_knn_cpu(X_train_n, y_train, X_test_n, k):
    """Similaridade cosseno via matmul na CPU (numpy), em blocos."""
    preds = []
    for inicio in range(0, X_test_n.shape[0], TAMANHO_BLOCO):
        sim = X_test_n[inicio:inicio + TAMANHO_BLOCO] @ X_train_n.T
        idx = np.argpartition(sim, -k, axis=1)[:, -k:]
        # desempate estável: ordena os k vizinhos pela similaridade
        idx = np.take_along_axis(
            idx, np.argsort(np.take_along_axis(sim, idx, axis=1), axis=1)[:, ::-1], axis=1
        )
        vizinhos = y_train[idx]
        voto = np.array([np.bincount(v).argmax() for v in vizinhos])
        preds.append(voto)
    return np.concatenate(preds)


def _dispositivo_disponivel():
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def rodar():
    print("k-NN cosseno sobre deep features\n")

    for csv in (cnn_svm.CSV_TREINO, cnn_svm.CSV_TESTE):
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py antes.")
            sys.exit(1)
    if not Path(cnn_svm.DIR_DEEP).exists():
        print(f"[ERRO] {cnn_svm.DIR_DEEP} não encontrado. Rode extrair_deep_features.py antes.")
        sys.exit(1)

    X_train, y_train, X_test, y_test, encoder = cnn_svm.carregar_splits()
    classes = [str(c) for c in encoder.classes_]

    print(f"[Dados] deep features | dim={X_train.shape[1]} | "
          f"treino={len(X_train)} | teste={len(X_test)} | classes={len(classes)}")
    print(f"[Amostras por classe (referência para chance)] 1/{len(classes)} = "
          f"{1.0 / len(classes):.4f}")

    X_train_n = _normalizar_l2(X_train)
    X_test_n = _normalizar_l2(X_test)

    dispositivo = _dispositivo_disponivel()
    print(f"[Device] {dispositivo}")

    preditor = _predizer_knn_gpu if dispositivo == 'cuda' else _predizer_knn_cpu

    for k in VALORES_K:
        inicio = time.perf_counter()
        y_pred = preditor(X_train_n, y_train, X_test_n, k)
        tempo = time.perf_counter() - inicio

        metricas = metricas_mod.calcular_metricas(y_test, y_pred, classes)

        print(f"\nk={k} | tempo={tempo:.1f}s")
        print(f"  Acurácia (teste): {metricas['accuracy']:.4f}")
        print(f"  F1-Score (macro): {metricas['f1_macro']:.4f}")

        parametros = {
            'tipo': 'k-NN cosseno',
            'k': k,
            'normalizacao': 'L2 por amostra',
            'metrica_similaridade': 'cosseno',
            'device': dispositivo,
            'dim': int(X_train.shape[1]),
            'n_amostras_treino': len(X_train),
            'n_amostras_teste': len(X_test),
        }

        pasta = avaliacao_mod.criar_pasta_avaliacao()
        avaliacao_mod.salvar_avaliacao(
            pasta, f"{NOME_MODELO_AVAL} (k={k})", metricas,
            acuracias_fold=[metricas['accuracy']],
            tempo=tempo, parametros=parametros, eh_cv=False,
        )
        avaliacao_mod.plotar_matriz_confusao(
            metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png'
        )

    print("\nConcluído.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
