"""
Inferência multi-crop no conjunto de TESTE (CNN ponto-a-ponto).

Para cada amostra do teste, o DatasetCNN (modo 'teste') já devolve as
N_JANELAS_TESTE janelas fixas empilhadas (J, 3, H, 512). Aqui fazemos:
  reshape (B, J, C, H, W) -> (B*J, C, H, W) -> forward -> softmax
  -> reshape (B, J, C) -> média NA DIMENSÃO DAS JANELAS (dim=1)
  -> argmax -> classe final.

Avalia com metricas.calcular_metricas e salva em avaliacoes/ usando o
MESMO formato dos classificadores clássicos (avaliacao.salvar_avaliacao),
com o máximo de detalhamento (modelo, parâmetros, técnicas e CNN usada).

Roda via:  python src/cnn_ponto_ponto/inferencia.py   (raiz do repo, VPS)
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_SAIDA_AVALIACOES, PATH_SAIDA_CNN_COMP
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_cnn as treino_cnn_mod
from cnn_ponto_ponto import treino_utils as treino_utils_mod
from cnn_ponto_ponto import dataset_cnn as dataset_cnn_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN
import pre_processamento.helpers as helpers_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod

# ============================ PARÂMETROS ============================

# Split de teste (gerado por estratificacao.py).
CSV_TESTE = RAIZ_REPO / 'rotulos_cnn' / 'test.csv'

# Checkpoint do melhor modelo (treinado por treino_cnn.py).
CHECKPOINT = PATH_SAIDA_AVALIACOES / 'checkpoints_cnn' / 'melhor_modelo_f1.pt'

# Tamanho do lote da inferência (sem backward — pode ser maior que o treino).
BATCH_SIZE_INF = 64

# Workers do DataLoader (carregamento paralelo das imagens).
NUM_WORKERS = 12

# Nome exibido/modelo na avaliação.
NOME_MODELO_AVAL = 'ResNet-50D (multi-crop, média de softmax)'


def inferir_multicrop(model: nn.Module, loader: DataLoader, device: str):
    """
        Roda a inferência multi-crop no loader (modo 'teste'):
        cada amostra vem com as J janelas empilhadas (J, 3, H, 512).

        Agregação: média das probabilidades softmax NA DIMENSÃO DAS JANELAS.

        Retorna (y_true, y_pred, probs_media):
        - y_true: lista de rótulos reais (rotulo_id, int 0..N-1);
        - y_pred: lista de rótulos preditos (índice da classe, int 0..N-1);
        - probs_media: np.ndarray (N, num_classes) com as probabilidades médias.
    """
    model.eval()

    y_true = []
    y_pred = []
    probs_todas = []

    for x, rotulo_id in loader:
        # x: (B, J, C, H, W) — as J janelas já empilhadas pelo DatasetCNN
        B, J, C, H, W = x.shape

        x_flat = x.reshape(B * J, C, H, W).to(device)

        with torch.no_grad(), torch.autocast(
            device_type='cuda',
            dtype=torch.float16,
            enabled=(device == 'cuda'),
        ):
            logits = model(x_flat)                      # (B*J, num_classes)

        probs = torch.softmax(logits, dim=-1)           # (B*J, C)
        probs = probs.reshape(B, J, -1)                 # (B, J, C)
        probs_media = probs.mean(dim=1)                 # (B, C) ← média DAS JANELAS
        preds = probs_media.argmax(dim=-1)              # (B,)

        y_true.extend(rotulo_id.tolist())
        y_pred.extend(preds.cpu().tolist())
        probs_todas.append(probs_media.cpu().numpy())

    return y_true, y_pred, np.concatenate(probs_todas, axis=0)


def _num_classes_modelo(model: nn.Module) -> int:
    """
        Obtém o número de classes de saída do modelo a partir da última camada
        (a cabeça de classificação). Usado para registrar o valor REAL usado.
    """
    # timm/ResNet termina com um Linear; fallback: inferir da última camada
    # com out_features.
    for modulo in reversed(list(model.modules())):
        if hasattr(modulo, 'out_features'):
            return int(modulo.out_features)
    raise RuntimeError("Não foi possível obter o número de classes do modelo.")


def montar_parametros(model: nn.Module, n_amostras: int) -> dict:
    """
        Monta o dict de parâmetros com o MÁXIMO de detalhamento:
        modelo, técnica de inferência/pre-processamento e configuração de treino.
        Todos os valores são lidos das constantes dos módulos (sem hardcode).
    """
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_janelas = dataset_cnn_mod.N_JANELAS_TESTE

    return {
        # ---- Modelo / CNN usada ----
        'nome_modelo': modelo_mod.NOME_MODELO,
        'arquitetura': type(model).__name__,
        'num_classes': _num_classes_modelo(model),
        'pretrained': modelo_mod.PRETRAINED,
        'in_chans': modelo_mod.IN_CHANS,
        'device': str(modelo_mod.DEVICE),
        'n_parametros_treinaveis': n_params,
        # ---- Técnica de inferência ----
        'tecnica_inferencia': 'multicrop + média de softmax (dimensão das janelas)',
        'n_janelas': n_janelas,
        'largura_alvo_colunas': dataset_cnn_mod.TAMANHO_ALVO_COLUNAS,
        'normalizacao': 'ImageNet (mean/std) após /255',
        'media_imagenet': dataset_cnn_mod.MEDIA_IMAGENET,
        'desvio_imagenet': dataset_cnn_mod.DESVIO_IMAGENET,
        'composicao_rgb': 'mel→R, harmônica→G, percussiva→B',
        'audio_sr': helpers_mod.SR_PADRAO,
        'audio_padronizado_seg': helpers_mod.TEMPO_PADRAO_AUDIO,
        # ---- Configuração de treino ----
        'checkpoint': str(CHECKPOINT),
        'n_epocas_treino': treino_cnn_mod.N_EPOCHS,
        'batch_size_treino': treino_cnn_mod.BATCH_SIZE,
        'num_workers_treino': treino_cnn_mod.NUM_WORKERS,
        'otimizador': 'AdamW',
        'lr': treino_utils_mod.LR,
        'weight_decay': treino_utils_mod.WEIGHT_DECAY,
        'scheduler': f"CosineAnnealingLR(T_max={treino_cnn_mod.N_EPOCHS}, "
                     f"eta_min={treino_utils_mod.ETA_MIN})",
        'loss': 'CrossEntropyLoss (pesos balanced por classe)',
        # ---- Configuração da inferência ----
        'batch_size_inferencia': BATCH_SIZE_INF,
        'n_amostras_teste': n_amostras,
        'n_janelas_avaliadas': n_amostras * n_janelas,
    }


def avaliar_teste(model: nn.Module, device: str = None,
                  raiz_dataset: Path = PATH_SAIDA_CNN_COMP):
    """
        Orquestra a avaliação no conjunto de teste:
        carrega checkpoint, roda inferência multi-crop, calcula métricas
        e salva em avaliacoes/ com o formato dos classificadores clássicos.

        raiz_dataset: pasta onde ficam os PNGs (default: /dataset_cnn_comp).
    """
    device = device or modelo_mod.DEVICE

    if not CSV_TESTE.exists():
        print(f"[ERRO] {CSV_TESTE} não encontrado. Rode gerar_dataset_comp.py antes.")
        sys.exit(1)
    if not CHECKPOINT.exists():
        print(f"[ERRO] {CHECKPOINT} não encontrado. Rode treino_cnn.py antes.")
        sys.exit(1)

    # Carrega o modelo treinado
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    ds_teste = DatasetCNN(CSV_TESTE, modo='teste', raiz_dataset=raiz_dataset)
    loader = DataLoader(
        ds_teste,
        batch_size=BATCH_SIZE_INF,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print(f"[inferencia] device={device} | teste={len(ds_teste)} amostras | "
          f"checkpoint={CHECKPOINT}")

    # Número REAL de classes (após filtro da estratificação): rotulo_id são
    # contíguos 0..M-1. Deriva do dataset de teste (deve casar com o modelo).
    num_classes = max(ds_teste.rotulos_id) + 1

    # Classes: taxon_id real (coluna 'rotulo') na posição do rotulo_id global.
    # rotulo_id (0..M-1) foi re-mapeado contíguo em estratificacao.py, então
    # o índice do modelo = posição da classe.
    mapa_id_taxon = dict(zip(ds_teste.rotulos_id, ds_teste.rotulos_reais))
    classes = [str(mapa_id_taxon.get(i, f'classe_{i}'))
               for i in range(num_classes)]

    inicio = time.time()
    y_true, y_pred, probs_media = inferir_multicrop(model, loader, device)
    tempo = time.time() - inicio

    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)

    parametros = montar_parametros(model, len(ds_teste))

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(
        pasta, NOME_MODELO_AVAL, metricas,
        acuracias_fold=[metricas['accuracy']],
        tempo=tempo, parametros=parametros, eh_cv=False,
    )
    avaliacao_mod.plotar_matriz_confusao(
        metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png'
    )
    avaliacao_mod.plotar_metricas_classes(
        metricas['por_classe'], pasta / 'metricas_classes.png'
    )

    # Resumo no terminal
    print(f"\n{NOME_MODELO_AVAL}")
    print(f"Acurácia (teste): {metricas['accuracy']:.4f}")
    print(f"Precisão (macro): {metricas['precision_macro']:.4f}")
    print(f"Recall (macro): {metricas['recall_macro']:.4f}")
    print(f"F1-Score (macro): {metricas['f1_macro']:.4f}")

    return pasta


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    if not CSV_TESTE.exists():
        print(f"[ERRO] {CSV_TESTE} não encontrado. Rode gerar_dataset_comp.py antes.")
        sys.exit(1)

    # Deriva o nº REAL de classes do dataset de teste (rotulo_id contíguo 0..M-1)
    # para criar o modelo com a cabeça correta (casando com o checkpoint).
    ds_teste_probe = DatasetCNN(CSV_TESTE, modo='teste')
    num_classes = max(ds_teste_probe.rotulos_id) + 1
    del ds_teste_probe

    print(f"[inferencia] Carregando modelo '{modelo_mod.NOME_MODELO}' "
          f"(num_classes={num_classes})...")
    model = modelo_mod.criar_modelo(num_classes=num_classes)

    pasta = avaliar_teste(model)
    print(f"\nAvaliação concluída em: {pasta}")