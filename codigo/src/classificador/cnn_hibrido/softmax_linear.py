"""
Probe linear (softmax) sobre as deep features (2304) — GPU.

Objetivo: dar um limite superior "justo" para um classificador linear no mesmo
espaço de features. Se este probe passar bem do resultado do LinearSVC, o SVM
estava mal otimizado; se ficar igualmente ruim, o limite é o embedding.

Fluxo: StandardScaler (fit SÓ no treino) -> nn.Linear -> CrossEntropyLoss
balanceada por classe -> AdamW, ~50 épocas em minibatch. Avalia no split de
teste da CNN.

Roda via:  python src/classificador/cnn_hibrido/softmax_linear.py  (raiz do repo)
"""

from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[2]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador.cnn_hibrido import cnn_svm
from cnn_ponto_ponto import treino_utils

# ============================ PARÂMETROS ============================

N_EPOCHS = 50
BATCH_SIZE = 512
LR = 1e-3
WEIGHT_DECAY = 0.0
RANDOM_STATE = 42

# Nome exibido na avaliação.
NOME_MODELO_AVAL = 'Softmax linear (deep features, GPU)'

# Sobrescreve os parâmetros do modelo (n_features/n_classes derivados do dataset).
N_FEATURES = 2304


def _balancear_pesos(y_train, n_classes, device):
    pesos = treino_utils.pesos_por_classe(y_train, n_classes).to(device)
    return nn.CrossEntropyLoss(weight=pesos)


def _aplicar_scaler(X_train, X_test):
    scaler = StandardScaler()
    scaler.fit(X_train)
    constantes = int(np.sum(scaler.scale_ == 0))
    if constantes:
        scaler.scale_[scaler.scale_ == 0] = 1.0
        print(f"[Scaler] {constantes} dimensão(ões) constante(s) -> scale_=1 (evita NaN)")
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test


def _acuraria(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def _avaliar(modelo, X, y, device, batch_size=BATCH_SIZE):
    modelo.eval()
    preds = []
    with torch.no_grad():
        for inicio in range(0, X.shape[0], batch_size):
            xb = X[inicio:inicio + batch_size].to(device)
            logits = modelo(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def rodar():
    print("Softmax linear (probe) sobre deep features\n")

    if not torch.cuda.is_available():
        print("[AVISO] CUDA indisponível; rodando na CPU (mais lento).")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(RANDOM_STATE)

    for csv in (cnn_svm.CSV_TREINO, cnn_svm.CSV_TESTE):
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py antes.")
            sys.exit(1)
    if not Path(cnn_svm.DIR_DEEP).exists():
        print(f"[ERRO] {cnn_svm.DIR_DEEP} não encontrado. Rode extrair_deep_features.py antes.")
        sys.exit(1)

    X_train, y_train, X_test, y_test, encoder = cnn_svm.carregar_splits()
    classes = [str(c) for c in encoder.classes_]
    n_classes = len(classes)
    n_features = X_train.shape[1]

    print(f"[Dados] deep features | dim={n_features} | "
          f"treino={len(X_train)} | teste={len(X_test)} | classes={n_classes}")

    X_train, X_test = _aplicar_scaler(X_train, X_test)

    X_train_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    X_test_t = torch.from_numpy(X_test.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(y_train.astype(np.int64)).to(device)

    modelo = nn.Linear(n_features, n_classes).to(device)
    loss_fn = _balancear_pesos(y_train, n_classes, device)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    n_amostras = X_train_t.shape[0]
    inicio_geral = time.perf_counter()

    for epoca in range(1, N_EPOCHS + 1):
        modelo.train()
        perm = torch.randperm(n_amostras, device=device)
        perda_acum = 0.0
        n_batches = 0
        for inicio in range(0, n_amostras, BATCH_SIZE):
            idx = perm[inicio:inicio + BATCH_SIZE]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            otimizador.zero_grad()
            logits = modelo(xb)
            perda = loss_fn(logits, yb)
            perda.backward()
            otimizador.step()
            perda_acum += perda.item()
            n_batches += 1

        if epoca == 1 or epoca % 10 == 0 or epoca == N_EPOCHS:
            y_pred_tr = _avaliar(modelo, X_train_t, y_train, device)
            y_pred_te = _avaliar(modelo, X_test_t, y_test, device)
            acc_tr = _acuraria(y_train, y_pred_tr)
            acc_te = _acuraria(y_test, y_pred_te)
            print(f"  época {epoca:2d}/{N_EPOCHS} | loss={perda_acum / n_batches:.4f} | "
                  f"acc treino={acc_tr:.4f} | acc teste={acc_te:.4f}")

    tempo = time.perf_counter() - inicio_geral

    y_pred = _avaliar(modelo, X_test_t, y_test, device)
    metricas = metricas_mod.calcular_metricas(y_test, y_pred, classes)

    print(f"\nAcurácia (teste): {metricas['accuracy']:.4f}")
    print(f"Precisão (macro): {metricas['precision_macro']:.4f}")
    print(f"Recall (macro):   {metricas['recall_macro']:.4f}")
    print(f"F1-Score (macro): {metricas['f1_macro']:.4f}")

    parametros = {
        'tipo': 'softmax linear (probe)',
        'classificador': 'nn.Linear + CrossEntropyLoss balanceada',
        'otimizador': f'AdamW (lr={LR}, weight_decay={WEIGHT_DECAY})',
        'n_epochs': N_EPOCHS,
        'batch_size': BATCH_SIZE,
        'normalizacao': 'StandardScaler (fit apenas no treino)',
        'device': device,
        'dim': int(n_features),
        'n_amostras_treino': len(X_train),
        'n_amostras_teste': len(X_test),
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    avaliacao_mod.salvar_avaliacao(
        pasta, NOME_MODELO_AVAL, metricas,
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
