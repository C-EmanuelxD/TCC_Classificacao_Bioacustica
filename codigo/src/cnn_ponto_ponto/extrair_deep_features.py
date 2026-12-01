"""
Extração de deep features para o cenário 2 (híbrido) do TCC.

Usa uma CNN SEM a cabeça de classificação (num_classes=0) como extrator de
características: para cada composição RGB (PNG), reusa a MESMA lógica de
janelas do DatasetCNN (modo 'teste' — 5 janelas fixas) e extrai o vetor pool
de cada janela (1024 para convnext_base). As 5 janelas são agregadas por
max/media/desvio -> vetor final de 3072 dimensões (1024 x 3).

O backbone é o MESMO da CNN ponta-a-ponta (modelo.NOME_MODELO), em duas versões:
  - H1 (padrão): pesos ImageNet congelados  -> deep_extracao_base/;
  - H2 (--checkpoint): pesos fine-tuned de um fold (treino_cnn.py --fold k),
    cabeça removida -> deep_extracao_ft/fold_<k>/. Usar no fold k SOMENTE o
    checkpoint do fold k (ele nunca viu o teste do fold k: sem vazamento).

Fluxo por amostra:
    PNG -> DatasetCNN (modo 'teste') -> (5, 3, H, 512)
        -> reshape (B*5, 3, H, 512) -> forward -> (B*5, 1024)
        -> reshape (B, 5, 1024) -> [max, media, desvio] -> (B, 3072)
        -> np.savez_compressed(<saida>/<rotulo>_<stem>.npz)

Saída no MESMO formato dos outros extratores (vetor, nomes, rotulo, audio),
pronta para os classificadores em src/classificador/ (o scaler é aplicado por
fold no cross-validation).

Roda via:  python src/cnn_ponto_ponto/extrair_deep_features.py   (H1, raiz do repo)
           python src/cnn_ponto_ponto/extrair_deep_features.py --checkpoint avaliacoes/checkpoints_cnn/fold_0/melhor_modelo_f1.pt --saida deep_extracao_ft/fold_0
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import timm

from dataset_path import (
    DS_TRAIN_PATH,
    PATH_SAIDA_CNN_COMP,
    PATH_SAIDA_EXTRACAO_DEEP,
    PATH_ROTULOS_CV,
    RAIZ_REPO,
)
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN
from extracao.extracao_lote import _barra_progresso

# ============================ PARÂMETROS ============================

# Backbone no timm: o MESMO da CNN ponta-a-ponta (fonte única em modelo.py),
# para que híbrido x ponta-a-ponta difiram só no classificador/treino.
NOME_MODELO = modelo_mod.NOME_MODELO

# Baixar os pesos já treinados no ImageNet (True) ou iniciar do zero (False).
PRETRAINED = True

# 0 = sem cabeça de classificação (o forward devolve o vetor pool de features).
NUM_CLASSES = 0

# Tamanho do lote de imagens (cada amostra vira 5 janelas -> B*5 imagens/forward).
BATCH_SIZE = 32

# Workers do DataLoader (carregamento paralelo das imagens).
NUM_WORKERS = 12

# Splits (CSVs gerados por estratificacao.py) — a união dos três cobre todas
# as amostras do dataset (classes com >= MIN_AMOSTRAS_POR_CLASSE).
CSV_TREINO = RAIZ_REPO / 'rotulos_cnn' / 'treino.csv'
CSV_VAL = RAIZ_REPO / 'rotulos_cnn' / 'val.csv'
CSV_TESTE = RAIZ_REPO / 'rotulos_cnn' / 'test.csv'

# CSV combinado (união de treino+val+teste) escrito temporariamente para o
# DatasetCNN (que lê um único CSV).
CSV_TODOS = RAIZ_REPO / 'rotulos_cnn' / 'todos.csv'

# Protocolo unificado: todas as amostras dos folds (preferido quando existe).
CSV_TODOS_CV = PATH_ROTULOS_CV / 'todos.csv'

# Ordem das estatísticas de agregação (casa com agregacao.ESTATISTICAS).
ESTATISTICAS = ['maximo', 'media', 'desvio']


# ============================ MODELO ============================

def criar_extrator(nome: str = NOME_MODELO,
                   pretrained: bool = PRETRAINED,
                   num_classes: int = NUM_CLASSES,
                   device: str = None,
                   checkpoint: Path = None) -> torch.nn.Module:
    """
        Cria o backbone sem cabeça (num_classes=0) e move para o device.
        Retorna o modelo em modo eval.

        Com num_classes=0, o timm mantém o global_pool='avg' e o forward
        devolve o vetor pool de features (1024 para convnext_base).

        checkpoint: .pt do treino_cnn.py (H2). Cria o modelo com a cabeça do
        tamanho salvo, carrega os pesos fine-tuned e remove a cabeça
        (reset_classifier(0)).
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if checkpoint is None:
        model = timm.create_model(nome, pretrained=pretrained, num_classes=num_classes)
        return model.to(device).eval()

    estado = torch.load(checkpoint, map_location='cpu')['model_state_dict']

    # A cabeça é o último peso 2D (Linear) do state_dict -> nº de classes.
    pesos_2d = [v for k, v in estado.items() if k.endswith('weight') and v.ndim == 2]
    num_classes_ckpt = int(pesos_2d[-1].shape[0])

    model = timm.create_model(nome, pretrained=False, num_classes=num_classes_ckpt,
                              in_chans=modelo_mod.IN_CHANS)
    model.load_state_dict(estado)
    model.reset_classifier(0)

    print(f"[extrair_deep_features] pesos fine-tuned: {checkpoint} "
          f"(cabeça de {num_classes_ckpt} classes removida)")

    return model.to(device).eval()


# ============================ NOMES ============================

def nomes_colunas_deep(n_features: int = 1024,
                       estatisticas: tuple = tuple(ESTATISTICAS)) -> list:
    """
        Nomes das colunas na ordem do vetor final:
        [deep_0..N_maximo, deep_0..N_media, deep_0..N_desvio].
    """
    nomes = []
    for estatistica in estatisticas:
        for i in range(n_features):
            nomes.append(f'deep_{i}_{estatistica}')
    return nomes


# ============================ DATASET ============================

def montar_csv_todos(caminhos: list = (CSV_TREINO, CSV_VAL, CSV_TESTE),
                     destino: Path = CSV_TODOS) -> Path:
    """
        Concatena os splits (disjuntos) num único CSV com todas as amostras.
        Retorna o caminho do CSV combinado.
    """
    frames = []
    for caminho in caminhos:
        if not Path(caminho).exists():
            raise FileNotFoundError(
                f"{caminho} não encontrado. Rode gerar_dataset_comp.py antes."
            )
        frames.append(pd.read_csv(caminho))

    df = pd.concat(frames, ignore_index=True)

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False)

    return destino


# ============================ EXTRAÇÃO ============================

@torch.no_grad()
def extrair_features_batch(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
        Forward de um batch de janelas empilhadas (B, 5, 3, H, 512):
          reshape (B*5, 3, H, 512) -> forward -> (B*5, F)
          reshape (B, 5, F) -> [max, media, desvio] sobre dim=1 -> (B, 3F).
    """
    B, J, C, H, W = x.shape
    device = next(model.parameters()).device

    x_flat = x.reshape(B * J, C, H, W).to(device)

    feats = model(x_flat)                       # (B*J, n_features)
    n_features = feats.shape[-1]

    feats = feats.reshape(B, J, n_features)     # (B, J, n_features)

    maximo = feats.max(dim=1).values            # (B, n_features)
    media = feats.mean(dim=1)                   # (B, n_features)
    desvio = feats.std(dim=1, unbiased=False)   # (B, n_features) — casa com np.std

    return torch.cat([maximo, media, desvio], dim=1)   # (B, 3*n_features)


def extrair_deep_features(csv_todos: Path = CSV_TODOS,
                          raiz_dataset: Path = PATH_SAIDA_CNN_COMP,
                          diretorio_saida: Path = PATH_SAIDA_EXTRACAO_DEEP,
                          checkpoint: Path = None):
    """
        Orquestra a extração completa:
          monta o DatasetCNN (modo 'teste') -> DataLoader -> forward batcheado
          -> salva um .npz por amostra (<rotulo>_<stem>.npz).

        Retorna (processados, falhas).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = criar_extrator(device=device, checkpoint=checkpoint)
    n_features = _obter_n_features(model)

    ds = DatasetCNN(csv_todos, raiz_dataset=raiz_dataset, modo='teste')
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    nomes = np.array(nomes_colunas_deep(n_features=n_features))

    diretorio_saida = Path(diretorio_saida)
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    pesos = f"fine-tuned ({Path(checkpoint).parent.name})" if checkpoint else f"pretrained={PRETRAINED}"
    print(f"[extrair_deep_features] device={device} | modelo={NOME_MODELO} "
          f"({pesos}, num_classes={NUM_CLASSES}) | "
          f"features/janela={n_features} | vetor final={len(nomes)}")
    print(f"[extrair_deep_features] amostras={len(ds)} | "
          f"BATCH_SIZE={BATCH_SIZE} | NUM_WORKERS={NUM_WORKERS}")
    print(f"[extrair_deep_features] saída={diretorio_saida}\n")

    inicio_geral = time.time()
    processados = 0
    falhas = 0
    total = len(ds)

    # O DataLoader (shuffle=False) preserva a ordem do dataset, então cada
    # amostra do batch i corresponde a ds.caminhos[inicio + i].
    inicio = 0
    for x, _ in loader:
        vetores = extrair_features_batch(model, x)      # (B, 3 * n_features)
        vetores = vetores.cpu().numpy().astype(np.float32)

        for i, vetor in enumerate(vetores):
            idx = inicio + i
            caminho_relativo = ds.caminhos[idx]         # <rotulo>/<stem>.png
            rotulo = Path(caminho_relativo).parent
            stem = Path(caminho_relativo).stem
            audio = DS_TRAIN_PATH / rotulo / f"{stem}.ogg"

            try:
                np.savez_compressed(
                    diretorio_saida / f"{rotulo}_{stem}.npz",
                    vetor=vetor,
                    nomes=nomes,
                    rotulo=str(rotulo),
                    audio=str(audio),
                )
                processados += 1
            except Exception:
                falhas += 1

        inicio += x.shape[0]

        sys.stdout.write(_barra_progresso(inicio, total))
        sys.stdout.flush()

    decorrido = time.time() - inicio_geral
    media = decorrido / processados if processados else 0.0

    print(f"\n\nFinalizado em {decorrido:.1f}s | {processados} processados | "
          f"{falhas} falhas | média {media * 1000:.1f} ms/áudio "
          f"(BATCH_SIZE={BATCH_SIZE})")

    return processados, falhas


def _obter_n_features(model: torch.nn.Module) -> int:
    """
        Dimensão do vetor pool do backbone (1024 para convnext_base), medida com
        um forward dummy em CPU/GPU (canal 3, altura 128 como o mel).
    """
    device = next(model.parameters()).device
    dummy = torch.randn(2, 3, 128, 512, device=device)
    with torch.no_grad():
        saida = model(dummy)
    return int(saida.shape[-1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Extração de deep features (cenário híbrido).")
    parser.add_argument('--checkpoint', type=Path, default=None,
                        help='.pt do treino_cnn.py (H2, fine-tuned). Omitido = ImageNet (H1).')
    parser.add_argument('--saida', type=Path, default=PATH_SAIDA_EXTRACAO_DEEP,
                        help='Pasta de saída dos .npz (padrão: PATH_SAIDA_EXTRACAO_DEEP).')
    parser.add_argument('--csv', type=Path, default=None,
                        help='CSV de amostras (padrão: rotulos_cv/todos.csv; senão união de rotulos_cnn/).')
    args = parser.parse_args()

    saida = args.saida if args.saida.is_absolute() else RAIZ_REPO / args.saida
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint if args.checkpoint.is_absolute() else RAIZ_REPO / args.checkpoint
        if not checkpoint.exists():
            print(f"[ERRO] {checkpoint} não encontrado. Rode treino_cnn.py --fold k antes.")
            sys.exit(1)

    # Verifica a pasta de saída (gravável) antes de processar.
    try:
        saida.mkdir(parents=True, exist_ok=True)
        teste = saida / '.teste_escrita'
        teste.write_text('ok')
        teste.unlink(missing_ok=True)
    except Exception as e:
        print(f"[ERRO] Não foi possível escrever em {saida}: {e}")
        sys.exit(1)

    if args.csv is not None:
        csv_todos = args.csv
    elif CSV_TODOS_CV.exists():
        csv_todos = CSV_TODOS_CV
    else:
        csv_todos = montar_csv_todos()
    print(f"[extrair_deep_features] CSV de amostras: {csv_todos} "
          f"({len(pd.read_csv(csv_todos))} amostras)")

    extrair_deep_features(csv_todos=csv_todos, diretorio_saida=saida, checkpoint=checkpoint)
