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

Roda via:  python src/cnn_ponto_ponto/inferencia.py            (split antigo rotulos_cnn/)
           python src/cnn_ponto_ponto/inferencia.py --fold 0   (protocolo unificado -> avaliacoes/cv/E1/)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO, PATH_SAIDA_AVALIACOES, PATH_SAIDA_CNN_COMP, csvs_fold
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_cnn as treino_cnn_mod
from cnn_ponto_ponto import treino_utils as treino_utils_mod
from cnn_ponto_ponto import dataset_cnn as dataset_cnn_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN
import pre_processamento.helpers as helpers_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador import protocolo_cv

# ============================ PARÂMETROS ============================

# Split de teste (gerado por estratificacao.py).
CSV_TESTE = RAIZ_REPO / 'rotulos_cnn' / 'test.csv'

# Checkpoint do melhor modelo (treinado por treino_cnn.py).
CHECKPOINT = PATH_SAIDA_AVALIACOES / 'checkpoints_cnn' / 'melhor_modelo_f1.pt'

# Tamanho do lote da inferência (sem backward — pode ser maior que o treino).
BATCH_SIZE_INF = 64

# Workers do DataLoader (carregamento paralelo das imagens).
NUM_WORKERS = 12

# Nome exibido/modelo na avaliação (derivado do backbone configurado em modelo.py).
NOME_MODELO_AVAL = f"{modelo_mod.NOME_MODELO} fine-tuned (multi-crop, média de softmax)"

# ID do modelo no protocolo unificado (avaliacoes/cv/<ID>/) — modo --fold.
ID_MODELO = 'E1'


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

        # float32: em float16 (autocast) probabilidades baixas viram 0 e empatam no AUC.
        probs = torch.softmax(logits.float(), dim=-1)   # (B*J, C)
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


def montar_parametros(model: nn.Module, n_amostras: int, checkpoint: Path = CHECKPOINT) -> dict:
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
        'checkpoint': str(checkpoint),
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


def _tempo_treino(checkpoint: Path) -> float:
    """Soma do tempo por época do historico.csv ao lado do checkpoint (0 se ausente)."""
    caminho = Path(checkpoint).parent / treino_cnn_mod.NOME_HISTORICO
    if not caminho.exists():
        return 0.0
    historico = pd.read_csv(caminho)
    return float(historico['tempo_s'].sum()) if 'tempo_s' in historico else 0.0


def avaliar_teste(model: nn.Module, device: str = None,
                  raiz_dataset: Path = PATH_SAIDA_CNN_COMP,
                  csv_teste: Path = CSV_TESTE, checkpoint_path: Path = CHECKPOINT,
                  fold: int = None, id_modelo: str = ID_MODELO):
    """
        Orquestra a avaliação no conjunto de teste:
        carrega checkpoint, roda inferência multi-crop, calcula métricas
        e salva em avaliacoes/ com o formato dos classificadores clássicos.

        raiz_dataset: pasta onde ficam os PNGs (default: dataset_cnn_comp).
        fold: se informado (protocolo unificado), grava em
              avaliacoes/cv/<id_modelo>/fold_<k>/ com predicoes.csv.
    """
    device = device or modelo_mod.DEVICE

    if not Path(csv_teste).exists():
        print(f"[ERRO] {csv_teste} não encontrado. Rode gerar_dataset_comp.py / gerar_folds.py antes.")
        sys.exit(1)
    if not Path(checkpoint_path).exists():
        print(f"[ERRO] {checkpoint_path} não encontrado. Rode treino_cnn.py antes.")
        sys.exit(1)

    # Carrega o modelo treinado
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    ds_teste = DatasetCNN(csv_teste, modo='teste', raiz_dataset=raiz_dataset)
    loader = DataLoader(
        ds_teste,
        batch_size=BATCH_SIZE_INF,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print(f"[inferencia] device={device} | teste={len(ds_teste)} amostras | "
          f"checkpoint={checkpoint_path}")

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

    parametros = montar_parametros(model, len(ds_teste), checkpoint_path)

    if fold is not None:
        parametros.update({
            'epoca_checkpoint': checkpoint.get('epoch'),
            'f1_val_checkpoint': checkpoint.get('f1_macro'),
            'config_treino': checkpoint.get('config_treino'),
        })
        if (checkpoint.get('config_treino') or {}).get('multirrotulo'):
            parametros['loss'] = 'BCEWithLogits (pesos balanced por classe, alvos multi-hot)'
        return protocolo_cv.avaliar_fold(
            id_modelo, fold, NOME_MODELO_AVAL, y_true, y_pred, ds_teste.caminhos,
            _tempo_treino(checkpoint_path), tempo, parametros,
            scores=probs_media, ids_classes=np.arange(probs_media.shape[1]),
            classes=protocolo_cv.ler_classes(),
        )

    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)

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

    args = protocolo_cv.argumentos("Inferência multi-crop da CNN ponta-a-ponta.", id_padrao=ID_MODELO)

    if args.fold is None:
        csv_teste, ckpt = CSV_TESTE, CHECKPOINT
    else:
        csv_teste, ckpt = csvs_fold(args.fold)['teste'], treino_cnn_mod.checkpoint_fold(args.fold)

    if not csv_teste.exists():
        print(f"[ERRO] {csv_teste} não encontrado. Rode gerar_dataset_comp.py / gerar_folds.py antes.")
        sys.exit(1)

    # Nº REAL de classes: no protocolo unificado vem de rotulos_cv/todos.csv;
    # no split antigo, do dataset de teste (rotulo_id contíguo 0..M-1).
    if args.fold is None:
        ds_teste_probe = DatasetCNN(csv_teste, modo='teste')
        num_classes = max(ds_teste_probe.rotulos_id) + 1
        del ds_teste_probe
    else:
        num_classes = len(protocolo_cv.ler_classes())

    print(f"[inferencia] Carregando modelo '{modelo_mod.NOME_MODELO}' "
          f"(num_classes={num_classes})...")
    model = modelo_mod.criar_modelo(num_classes=num_classes)

    pasta = avaliar_teste(model, csv_teste=csv_teste, checkpoint_path=ckpt,
                          fold=args.fold, id_modelo=args.id)
    print(f"\nAvaliação concluída em: {pasta}")
