"""
Utilitários de treino para o cenário 3 (CNN ponto-a-ponto).

Configura:
  - pesos de classe balanced (inverso da frequência, fórmula sklearn —
    similar ao class_weight='balanced' do SVM) para CrossEntropyLoss;
  - otimizador AdamW;
  - scheduler CosineAnnealingLR.

Todos os parâmetros são constantes no topo, facilmente alteráveis.

Roda via:  python src/cnn_ponto_ponto/treino_utils.py   (teste rápido, raiz do repo)
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from cnn_ponto_ponto import modelo as modelo_mod

# ============================ PARÂMETROS ============================

# Learning rate do AdamW.
LR = 1e-4

# Weight decay (regularização L2) do AdamW.
WEIGHT_DECAY = 1e-2

# LR mínimo do CosineAnnealingLR (ao final do cosseno).
ETA_MIN = 0.0


def pesos_por_classe(rotulos, num_classes: int) -> torch.Tensor:
    """
        Calcula os pesos balanced por classe: peso[c] = N_total / (num_classes * freq[c]).

        - rotulos    : lista/array de ints 0..N-1 (rotulo_id de cada amostra).
        - num_classes: número total de classes.
        - Classes ausentes (freq=0) recebem peso 0 (não contribuem no loss).

        Retorna torch.Tensor (num_classes,) float32.
    """
    freq = np.bincount(rotulos, minlength=num_classes).astype(np.float32)
    total = freq.sum()

    pesos = np.zeros(num_classes, dtype=np.float32)
    mascara = freq > 0
    pesos[mascara] = total / (num_classes * freq[mascara])

    return torch.tensor(pesos, dtype=torch.float32)


def criar_loss(rotulos_treino,
               num_classes: int = modelo_mod.NUM_CLASSES,
               device: str = modelo_mod.DEVICE) -> nn.CrossEntropyLoss:
    """
        Cria o CrossEntropyLoss com pesos balanced (inverso da frequência),
        calculados a partir dos rótulos do TREINO (sem vazamento de val/teste).

        Retorna nn.CrossEntropyLoss(weight=pesos).to(device).
    """
    pesos = pesos_por_classe(rotulos_treino, num_classes).to(device)
    return nn.CrossEntropyLoss(weight=pesos)


class BCEPonderada(nn.Module):
    """
        BCE com logits para alvos multi-hot, com os pesos balanced de cada classe.
        Soma nas classes e faz a média no lote: com a média em todas as células, a
        perda ficaria dividida pelo nº de classes, o que reduziria o gradiente.
    """

    def __init__(self, pesos: torch.Tensor):
        super().__init__()
        self.register_buffer('pesos', pesos)

    def forward(self, logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
        perda = nn.functional.binary_cross_entropy_with_logits(logits, alvo, reduction='none')
        return (perda * self.pesos).sum(dim=1).mean()


def criar_loss_multirrotulo(rotulos_treino,
                            num_classes: int = modelo_mod.NUM_CLASSES,
                            device: str = modelo_mod.DEVICE) -> BCEPonderada:
    """Cria a BCE ponderada, com os mesmos pesos do treino com softmax."""
    return BCEPonderada(pesos_por_classe(rotulos_treino, num_classes)).to(device)


def criar_otimizador(model: nn.Module,
                     lr: float = LR,
                     weight_decay: float = WEIGHT_DECAY) -> torch.optim.AdamW:
    """
        Cria o otimizador AdamW sobre os parâmetros do modelo.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )


def criar_scheduler(otimizador: torch.optim.Optimizer,
                    t_max: int,
                    eta_min: float = ETA_MIN,
                    warmup_epochs: int = 0):
    """
        Cria o scheduler com warmup + CosineAnnealingLR.

        - t_max         : número de epochs (período do cosseno). Passado pelo
                          script de treino (nº de epochs configurado lá).
        - warmup_epochs : épocas de aquecimento linear do LR (0 -> LR) antes do
                          cosseno. 0 desativa o warmup (apenas cosseno).

        Com warmup (SequentialLR):
          nas primeiras warmup_epochs usa LinearLR (LR sobe de LR*1e-4 até LR);
          depois segue o CosineAnnealingLR (T_max=t_max). O checkpoint do
          melhor F1-macro de validação continua sendo salvo por treino_cnn.py.
    """
    cosseno = torch.optim.lr_scheduler.CosineAnnealingLR(
        otimizador,
        T_max=t_max,
        eta_min=eta_min,
    )

    if warmup_epochs <= 0:
        return cosseno

    warmup = torch.optim.lr_scheduler.LinearLR(
        otimizador,
        start_factor=1e-4,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    return torch.optim.lr_scheduler.SequentialLR(
        otimizador,
        schedulers=[warmup, cosseno],
        milestones=[warmup_epochs],
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    print("=== Teste rápido treino_utils.py ===\n")

    # Modelo dummy (sem pesos pré-treinados, só p/ validar o fluxo)
    model = modelo_mod.criar_modelo(pretrained=False)
    print(f"Modelo: {modelo_mod.resumo_modelo(model)}")

    # Rótulos dummy desbalanceados: classe 0 muito frequente, classe 2 rara
    rotulos_dummy = [0] * 40 + [1] * 30 + [2] * 5

    pesos = pesos_por_classe(rotulos_dummy, num_classes=modelo_mod.NUM_CLASSES)
    print(f"\nPesos (classes 0,1,2): {pesos[0]:.4f}, {pesos[1]:.4f}, {pesos[2]:.4f}")
    print(f"  (esperado: classe 2 com peso maior que classe 0)")

    loss = criar_loss(rotulos_dummy)
    otimizador = criar_otimizador(model)
    scheduler = criar_scheduler(otimizador, t_max=10)

    print(f"\nLoss: {loss}")
    print(f"Otimizador: AdamW (lr={otimizador.param_groups[0]['lr']}, "
          f"weight_decay={otimizador.param_groups[0]['weight_decay']})")
    print(f"Scheduler: CosineAnnealingLR (T_max={10}, eta_min={ETA_MIN})")

    # Um passo dummy: forward + loss + backward + step + scheduler.step()
    device = next(model.parameters()).device
    x = torch.randn(4, 3, 128, 512, device=device)
    y = torch.tensor([0, 1, 2, 0], device=device)

    logits = model(x)
    perda = loss(logits, y)
    perda.backward()
    otimizador.step()
    scheduler.step()
    otimizador.zero_grad()

    print(f"\nPasso dummy: loss={perda.item():.4f} | lr após 1 epoch={scheduler.get_last_lr()[0]:.2e}")
    print("\nOK.")