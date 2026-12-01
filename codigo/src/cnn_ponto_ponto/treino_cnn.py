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

Roda via:  python src/cnn_ponto_ponto/treino_cnn.py            (split antigo rotulos_cnn/)
           python src/cnn_ponto_ponto/treino_cnn.py --fold 0   (protocolo unificado rotulos_cv/)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_SAIDA_AVALIACOES, csvs_fold
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_utils as treino_utils_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN, LARGURA_MIN, LARGURA_MAX
from cnn_ponto_ponto.dataset_campo import DatasetCNNCampo
from classificador import protocolo_cv

# ============================ PARÂMETROS ============================

# Pastas com modelos prontos: as opções de campo não podem gravar nelas.
PASTAS_PROTEGIDAS = {'avaliacoes', 'avaliacoes_206'}

# Número de épocas do treino.
N_EPOCHS = 30

# Épocas de warmup do LR (0 -> LR) antes do decaimento por cosseno.
# Elimina o "burn-in" das primeiras épocas em fine-tuning.
WARMUP_EPOCHS = 3

# Tamanho do lote (treino e validação). 64 com convnext_base (87,7M parâmetros)
# + grad checkpointing — cabe em ~16 GB VRAM.
# Se ainda der OOM, reduza mais (ex.: 32, 16).
BATCH_SIZE = 64

# Workers do DataLoader (carregamento paralelo das imagens).
NUM_WORKERS = 12

# Splits (CSVs gerados por estratificacao.py).
CSV_TREINO = RAIZ_REPO / 'rotulos_cnn' / 'treino.csv'
CSV_VAL = RAIZ_REPO / 'rotulos_cnn' / 'val.csv'

# Pasta e nome do checkpoint do melhor modelo (por F1-macro de validação).
CHECKPOINT_DIR = PATH_SAIDA_AVALIACOES / 'checkpoints_cnn'
NOME_CHECKPOINT = 'melhor_modelo_f1.pt'

# Histórico por época (gravado ao lado do checkpoint).
NOME_HISTORICO = 'historico.csv'


def checkpoint_fold(fold: int) -> Path:
    """Checkpoint do protocolo unificado: checkpoints_cnn/fold_<k>/melhor_modelo_f1.pt."""
    return CHECKPOINT_DIR / f'fold_{int(fold)}' / NOME_CHECKPOINT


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
        # Alvo multi-hot (float, 2 dimensões) no treino multirrótulo; senão, rotulo_id.
        y = torch.as_tensor(y, device=device)
        y = y.long() if y.ndim == 1 else y.float()

        otimizador.zero_grad()

        with _autocast(device):
            logits = model(x)
            perda = loss_fn(logits, y)

        scaler.scale(perda).backward()
        scaler.step(otimizador)
        scaler.update()

        perdas.append(perda.item())
        pred = logits.argmax(dim=1)
        classe_real = y if y.ndim == 1 else y.argmax(dim=1)
        acertos += (pred == classe_real).sum().item()
        total += y.size(0)

    return float(np.mean(perdas)), (acertos / total if total else 0.0)


@torch.no_grad()
def avaliar_val(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
                device: str, multirrotulo: bool = False):
    """
        Avalia o modelo no conjunto de validação (sem backward).
        Com multirrotulo, a perda usa o alvo one-hot; o F1 continua pelo argmax.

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
            alvo = (nn.functional.one_hot(y, logits.shape[1]).float() if multirrotulo else y)
            perda = loss_fn(logits, alvo)

        perdas.append(perda.item())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(y.cpu().tolist())

    loss_medio = float(np.mean(perdas))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Só classes presentes na validação: nas 206 classes, as raras não têm validação.
    f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0,
                        labels=np.unique(y_true)))
    acuracia = float(np.mean(y_true == y_pred))

    return loss_medio, f1, acuracia


def treinar(model: nn.Module, ds_treino: DatasetCNN, ds_val: DatasetCNN,
            device: str = None, num_classes: int = None,
            caminho_checkpoint: Path = None, multirrotulo: bool = False,
            config_treino: dict = None):
    """
        Loop de treino completo:
          por época -> treina + avalia val + scheduler.step();
          salva checkpoint só quando o F1-macro de validação melhora.

        num_classes: número REAL de classes (após filtro da estratificação).
        Se None, é derivado de ds_treino (max rotulo_id + 1, ids contíguos 0..M-1).

        caminho_checkpoint: onde salvar o melhor modelo (default:
        CHECKPOINT_DIR/NOME_CHECKPOINT). O histórico vai para a mesma pasta.

        multirrotulo: usa a BCE ponderada, com alvos multi-hot no treino.
        config_treino: opções gravadas no checkpoint, para rastrear o experimento.

        Retorna histórico (lista de dicts por época).
    """
    device = device or modelo_mod.DEVICE
    if num_classes is None:
        num_classes = max(ds_treino.rotulos_id) + 1

    criar_loss = treino_utils_mod.criar_loss_multirrotulo if multirrotulo else treino_utils_mod.criar_loss
    loss_fn = criar_loss(ds_treino.rotulos_id, num_classes=num_classes, device=device)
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

    caminho_checkpoint = Path(caminho_checkpoint or CHECKPOINT_DIR / NOME_CHECKPOINT)
    caminho_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    caminho_historico = caminho_checkpoint.parent / NOME_HISTORICO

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
        loss_val, f1_val, acc_val = avaliar_val(model, loader_val, loss_fn, device, multirrotulo)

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
                    'config_treino': config_treino,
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
            'tempo_s': round(decorrido, 2),
        })

        # Regrava a cada época (sobrevive a interrupções).
        pd.DataFrame(historico).to_csv(caminho_historico, index=False)

    print(f"\nMelhor F1-macro de validação: {melhor_f1:.4f}")
    print(f"Checkpoint salvo em: {caminho_checkpoint}")
    print(f"Histórico salvo em: {caminho_historico}")

    return historico


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    import argparse
    parser = argparse.ArgumentParser(description="Treino da CNN ponta-a-ponta (AMP).")
    parser.add_argument('--fold', type=int, default=None,
                        help='Fold do protocolo unificado (rotulos_cv/fold_<k>). '
                             'Omitido = split antigo (rotulos_cnn/).')
    parser.add_argument('--multirrotulo', action='store_true',
                        help='BCE com alvos multi-hot, incluindo secondary_labels.')
    parser.add_argument('--mistura', action='store_true',
                        help='Mistura dois áudios focais (exige --multirrotulo).')
    parser.add_argument('--fundo-campo', action='store_true',
                        help='Soma fundos de gerar_fundos_campo.py em todas as classes.')
    parser.add_argument('--largura-min', type=float, default=LARGURA_MIN,
                        help='Fração mínima da largura do recorte de treino.')
    parser.add_argument('--largura-max', type=float, default=LARGURA_MAX,
                        help='Fração máxima da largura do recorte de treino.')
    args = parser.parse_args()

    opcoes_campo = (args.multirrotulo or args.mistura or args.fundo_campo
                    or args.largura_min != LARGURA_MIN or args.largura_max != LARGURA_MAX)

    if opcoes_campo:
        if args.fold is None:
            print("[ERRO] As opções de campo exigem --fold.")
            sys.exit(1)
        if PATH_SAIDA_AVALIACOES.name in PASTAS_PROTEGIDAS:
            print(f"[ERRO] As opções de campo sobrescreveriam os checkpoints de {PATH_SAIDA_AVALIACOES}. "
                  "Use TCC_SAIDA_AVALIACOES=avaliacoes_206_campo.")
            sys.exit(1)
        if args.mistura and not args.multirrotulo:
            print("[ERRO] --mistura exige --multirrotulo.")
            sys.exit(1)

    if args.fold is None:
        csv_treino, csv_val, caminho_ckpt = CSV_TREINO, CSV_VAL, None
    else:
        csvs = csvs_fold(args.fold)
        csv_treino, csv_val, caminho_ckpt = csvs['treino'], csvs['val'], checkpoint_fold(args.fold)

    for nome, csv in [('treino', csv_treino), ('val', csv_val)]:
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py "
                  f"(split antigo) ou gerar_folds.py (--fold) antes.")
            sys.exit(1)

    if opcoes_campo:
        ds_treino = DatasetCNNCampo(
            csv_treino, classes=protocolo_cv.ler_classes(), multirrotulo=args.multirrotulo,
            mistura=args.mistura, fundo=args.fundo_campo,
            largura_min=args.largura_min, largura_max=args.largura_max,
        )
    else:
        ds_treino = DatasetCNN(csv_treino, modo='treino')
    ds_val = DatasetCNN(csv_val, modo='val')

    config_treino = {
        'multirrotulo': args.multirrotulo, 'mistura': args.mistura, 'fundo_campo': args.fundo_campo,
        'largura_min': args.largura_min, 'largura_max': args.largura_max,
    }

    # Número REAL de classes após a estratificação (ids contíguos 0..M-1).
    num_classes = max(ds_treino.rotulos_id) + 1

    print(f"[treino_cnn] Treino: {len(ds_treino)} amostras | "
          f"Val: {len(ds_val)} amostras | Classes: {num_classes}"
          + (f" | fold={args.fold}" if args.fold is not None else ""))

    model = modelo_mod.criar_modelo(num_classes=num_classes)
    print(f"[treino_cnn] {modelo_mod.NOME_MODELO} | {modelo_mod.resumo_modelo(model)}")

    print(f"[treino_cnn] Opções: {config_treino}")

    treinar(model, ds_treino, ds_val, num_classes=num_classes,
            caminho_checkpoint=caminho_ckpt, multirrotulo=args.multirrotulo,
            config_treino=config_treino)
