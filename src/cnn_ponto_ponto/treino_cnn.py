"""
Loop de treino da CNN ponto-a-ponto com Mixed Precision (AMP).

A cada época:
  - treina no conjunto de treino (forward -> loss -> backward -> step com
    GradScaler);
  - avalia no conjunto de validação (F1-macro + acurácia + loss);
  - salva checkpoint SOMENTE quando o F1-macro de validação melhora.

Mixed precision via torch.amp (autocast + GradScaler), o que acelera o
treino e permite aumentar o batch (BATCH_SIZE=128 cabe folgado em ~20 GB VRAM).

Parâmetros todos como constantes no topo (facilmente alteráveis).

Roda via:  python src/cnn_ponto_ponto/treino_cnn.py   (raiz do repo, VPS)
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_SAIDA_AVALIACOES
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_utils as treino_utils_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN

# ============================ PARÂMETROS ============================

# Número de épocas do treino.
N_EPOCHS = 30

# Épocas de warmup do LR (0 -> LR) antes do decaimento por cosseno.
# Elimina o "burn-in" das primeiras épocas em fine-tuning.
WARMUP_EPOCHS = 3

# Tamanho do lote (treino e validação). Otimizado para ~20 GB VRAM;
# reduza se der OOM (ex.: 64, 32).
BATCH_SIZE = 128

# Workers do DataLoader (carregamento paralelo das imagens).
NUM_WORKERS = 12

# Splits (CSVs gerados por estratificacao.py).
CSV_TREINO = RAIZ_REPO / 'rotulos_cnn' / 'treino.csv'
CSV_VAL = RAIZ_REPO / 'rotulos_cnn' / 'val.csv'

# Pasta e nome do checkpoint do melhor modelo (por F1-macro de validação).
CHECKPOINT_DIR = PATH_SAIDA_AVALIACOES / 'checkpoints_cnn'
NOME_CHECKPOINT = 'melhor_modelo_f1.pt'


def _autocast(device: str):
    """
        Contexto de autocast para mixed precision. Ativo apenas em CUDA;
        em CPU vira no-op (enabled=False).
    """
    return torch.autocast(
        device_type='cuda',
        dtype=torch.float16,
        enabled=(device == 'cuda'),
    )


def treinar_uma_epoca(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                      otimizador: torch.optim.Optimizer, scaler, device: str):
    """
        Executa uma época completa de treino.

        Retorna (loss_medio, acuracia):
        - loss_medio: média da loss por batch;
        - acuracia  : acertos/total (apenas informativa — a métrica de seleção
                      do checkpoint é o F1-macro da validação).
    """
    model.train()

    perdas = []
    acertos = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)

        otimizador.zero_grad()

        with _autocast(device):
            logits = model(x)
            perda = loss_fn(logits, y)

        scaler.scale(perda).backward()
        scaler.step(otimizador)
        scaler.update()

        perdas.append(perda.item())
        pred = logits.argmax(dim=1)
        acertos += (pred == y).sum().item()
        total += y.size(0)

    return float(np.mean(perdas)), (acertos / total if total else 0.0)


@torch.no_grad()
def avaliar_val(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                device: str):
    """
        Avalia o modelo no conjunto de validação (sem backward).

        Retorna (loss_medio, f1_macro, acuracia).
    """
    model.eval()

    perdas = []
    y_true = []
    y_pred = []

    for x, y in loader:
        x = x.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)

        with _autocast(device):
            logits = model(x)
            perda = loss_fn(logits, y)

        perdas.append(perda.item())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(y.cpu().tolist())

    loss_medio = float(np.mean(perdas))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    acuracia = float(np.mean(y_true == y_pred))

    return loss_medio, f1, acuracia


def treinar(model: nn.Module, ds_treino: DatasetCNN, ds_val: DatasetCNN,
            device: str = None, num_classes: int = None):
    """
        Loop de treino completo:
          por época -> treina + avalia val + scheduler.step();
          salva checkpoint só quando o F1-macro de validação melhora.

        num_classes: número REAL de classes (após filtro da estratificação).
        Se None, é derivado de ds_treino (max rotulo_id + 1, ids contíguos 0..M-1).

        Retorna histórico (lista de dicts por época).
    """
    device = device or modelo_mod.DEVICE
    if num_classes is None:
        num_classes = max(ds_treino.rotulos_id) + 1

    loss_fn = treino_utils_mod.criar_loss(
        ds_treino.rotulos_id, num_classes=num_classes, device=device
    )
    otimizador = treino_utils_mod.criar_otimizador(model)
    scheduler = treino_utils_mod.criar_scheduler(
        otimizador, N_EPOCHS, warmup_epochs=WARMUP_EPOCHS
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

    loader_treino = DataLoader(
        ds_treino,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    caminho_checkpoint = CHECKPOINT_DIR / NOME_CHECKPOINT

    melhor_f1 = 0.0
    historico = []

    print(f"[treino_cnn] device={device} | N_EPOCHS={N_EPOCHS} | "
          f"WARMUP_EPOCHS={WARMUP_EPOCHS} | BATCH_SIZE={BATCH_SIZE} | "
          f"NUM_WORKERS={NUM_WORKERS}")
    print(f"[treino_cnn] treino={len(ds_treino)} | val={len(ds_val)} | "
          f"checkpoint={caminho_checkpoint}\n")

    for epoca in range(1, N_EPOCHS + 1):
        inicio = time.time()

        loss_treino, acc_treino = treinar_uma_epoca(
            model, loader_treino, loss_fn, otimizador, scaler, device
        )
        loss_val, f1_val, acc_val = avaliar_val(model, loader_val, loss_fn, device)

        scheduler.step()

        salvou = ''
        if f1_val > melhor_f1:
            melhor_f1 = f1_val
            torch.save(
                {
                    'epoch': epoca,
                    'model_state_dict': model.state_dict(),
                    'otimizador_state_dict': otimizador.state_dict(),
                    'f1_macro': melhor_f1,
                    'loss_val': loss_val,
                },
                caminho_checkpoint,
            )
            salvou = '  *'

        decorrido = time.time() - inicio

        print(f"[época {epoca:2d}/{N_EPOCHS}] train_loss={loss_treino:.4f} "
              f"train_acc={acc_treino:.4f} | val_loss={loss_val:.4f} "
              f"val_f1={f1_val:.4f} val_acc={acc_val:.4f} "
              f"({decorrido:.1f}s){salvou}")

        historico.append({
            'epoca': epoca,
            'train_loss': loss_treino,
            'train_acc': acc_treino,
            'val_loss': loss_val,
            'val_f1': f1_val,
            'val_acc': acc_val,
            'melhor_f1': melhor_f1,
        })

    print(f"\nMelhor F1-macro de validação: {melhor_f1:.4f}")
    print(f"Checkpoint salvo em: {caminho_checkpoint}")

    return historico


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    for nome, csv in [('treino', CSV_TREINO), ('val', CSV_VAL)]:
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py antes.")
            sys.exit(1)

    ds_treino = DatasetCNN(CSV_TREINO, modo='treino')
    ds_val = DatasetCNN(CSV_VAL, modo='val')

    # Número REAL de classes após a estratificação (ids contíguos 0..M-1).
    num_classes = max(ds_treino.rotulos_id) + 1

    print(f"[treino_cnn] Treino: {len(ds_treino)} amostras | "
          f"Val: {len(ds_val)} amostras | Classes: {num_classes}")

    model = modelo_mod.criar_modelo(num_classes=num_classes)
    print(f"[treino_cnn] {modelo_mod.resumo_modelo(model)}")

    treinar(model, ds_treino, ds_val, num_classes=num_classes)