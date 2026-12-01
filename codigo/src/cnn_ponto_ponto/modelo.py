"""
Carregamento do modelo pré-treinado (timm) para o cenário 3 (CNN ponto-a-ponto).

Cria um modelo via timm.create_model (default: convnext_base), com os pesos
pré-treinados no ImageNet (pretrained=True), a cabeça substituída para
NUM_CLASSES classes e entrada com IN_CHANS canais (mel→R, harmônica→G,
percussiva→B). Move para GPU quando disponível (senão CPU).

Roda via:  python src/cnn_ponto_ponto/modelo.py   (teste rápido, raiz do repo)
"""

import sys
from pathlib import Path

import torch

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import timm

# ============================ PARÂMETROS ============================

# Nome do modelo no timm (troque para testar outros, ex.: resnet50,
# efficientnet_b0, convnext_tiny...).
NOME_MODELO = 'convnext_base'

# Número de classes de saída (espécies). Este é o DEFAULT/fallback; no treino e
# na inferência é sobrescrito pelo número REAL de classes do dataset (após
# estratificacao.py remover classes com < MIN_AMOSTRAS_POR_CLASSE amostras).
NUM_CLASSES = 206

# Baixar os pesos já treinados no ImageNet (True) ou iniciar do zero (False).
PRETRAINED = True

# Gradient checkpointing: recalcula ativações no backward em vez de guardá-las.
# Reduz bastante o uso de VRAM de ativação (custo ~30% de tempo). Essencial
# para backbones grandes (ex.: convnext_base) em GPUs de ~16 GB.
GRAD_CHECKPOINTING = True

# Número de canais de entrada (3: mel→R, harmônica→G, percussiva→B).
IN_CHANS = 3

# Device automático: GPU se disponível, senão CPU.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def criar_modelo(nome: str = NOME_MODELO,
                 num_classes: int = NUM_CLASSES,
                 pretrained: bool = PRETRAINED,
                 in_chans: int = IN_CHANS,
                 grad_checkpointing: bool = GRAD_CHECKPOINTING,
                 device: str = None) -> torch.nn.Module:
    """
        Cria um modelo pré-treinado via timm e move para o device.

        Parâmetros:
          nome               : nome do modelo no timm (ex.: 'convnext_base').
          num_classes        : número de classes de saída (cabeça substituída).
          pretrained         : True baixa pesos do ImageNet; False inicia do zero.
          in_chans           : canais de entrada (3 para RGB).
          grad_checkpointing : True recalcula ativações no backward (menos VRAM).
          device             : 'cuda'/'cpu'; None → usa DEVICE (auto).

        Retorna:
          torch.nn.Module já em .to(device).
    """
    device = device or DEVICE

    model = timm.create_model(
        nome,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=in_chans,
    )

    if grad_checkpointing and hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(True)

    return model.to(device)


def resumo_modelo(model: torch.nn.Module) -> str:
    """
        Texto informativo: nome, device e número de parâmetros treináveis.
    """
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    device = next(model.parameters()).device
    return f"{type(model).__name__} | device={device} | parâmetros treináveis={n_params:,}"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    print(f"[modelo] Criando '{NOME_MODELO}' "
          f"(pretrained={PRETRAINED}, num_classes={NUM_CLASSES}, in_chans={IN_CHANS})...")

    model = criar_modelo()
    print(f"[modelo] {resumo_modelo(model)}")

    # Forward dummy: batch de 2 imagens (3, 128, 512) → logits (2, NUM_CLASSES)
    entrada = torch.randn(2, IN_CHANS, 128, 512, device=next(model.parameters()).device)
    saida = model(entrada)
    print(f"[modelo] forward dummy: entrada{tuple(entrada.shape)} → saída{tuple(saida.shape)}")
    print("[modelo] OK.")