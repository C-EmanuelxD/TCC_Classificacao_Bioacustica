"""
AUC-ROC do E1 nos áudios focais (train_audio): referência para os soundscapes.

Não treina nada. Em cada fold, roda no teste o checkpoint que NÃO viu aquele
fold (mesmo multi-crop do E1) e calcula o AUC por espécie (um contra todos).
Grava em avaliacoes/auc_focal/:

  probs_fold_<k>.npy, y_true_fold_<k>.npy   probabilidades e rótulos (reaproveitados);
  auc_por_especie.csv                       AUC por espécie (média e desvio nos folds);
  resumo.md                                 AUC macro por recorte e, se os soundscapes
                                            já foram avaliados, focal × soundscape.

Roda via:  python src/soundscapes/avaliar_focais.py   (raiz do repo)
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES, DS_METADATA_PATH, csvs_fold
from classificador import avaliacao as avaliacao_mod
from classificador import metricas as metricas_mod
from classificador import protocolo_cv
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_cnn as treino_cnn_mod
from cnn_ponto_ponto import inferencia as inferencia_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN
from comparacao import graficos_monografia as graficos
from soundscapes import avaliar_soundscapes as soundscapes

# ============================ PARÂMETROS ============================

DIR_SAIDA = PATH_SAIDA_AVALIACOES / 'auc_focal'

# ID do modelo avaliado e diferença tolerada contra o F1 já registrado dele.
ID_MODELO = 'E1'
TOLERANCIA_F1 = 0.001


def inferir_fold(fold: int, n_classes: int, model=None) -> tuple:
    """(probs, y_true, model) do teste do fold; reaproveita .npy já gravados."""
    csv_teste = csvs_fold(fold)['teste']
    n_amostras = len(pd.read_csv(csv_teste))
    caminho_probs = DIR_SAIDA / f'probs_fold_{fold}.npy'
    caminho_y = DIR_SAIDA / f'y_true_fold_{fold}.npy'

    if caminho_probs.exists() and caminho_y.exists():
        probs, y_true = np.load(caminho_probs), np.load(caminho_y)
        if probs.shape == (n_amostras, n_classes) and probs.dtype != np.float16:
            print(f"[focais] fold {fold}: reaproveitando {caminho_probs.name}")
            return probs, y_true, model

    device = modelo_mod.DEVICE
    if model is None:
        model = modelo_mod.criar_modelo(num_classes=n_classes)
    checkpoint = torch.load(treino_cnn_mod.checkpoint_fold(fold), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    loader = DataLoader(DatasetCNN(csv_teste, modo='teste'),
                        batch_size=inferencia_mod.BATCH_SIZE_INF, shuffle=False,
                        num_workers=inferencia_mod.NUM_WORKERS, pin_memory=True)

    print(f"[focais] fold {fold}: inferência em {n_amostras} amostras...")
    y_true, _, probs = inferencia_mod.inferir_multicrop(model, loader, device)
    y_true = np.asarray(y_true)
    np.save(caminho_probs, probs)
    np.save(caminho_y, y_true)
    return probs, y_true, model


def conferir_f1(fold: int, probs: np.ndarray, y_true: np.ndarray, classes: list):
    """Avisa se o F1 recalculado não bate com o registrado em cv/E1 (scores diferentes)."""
    caminho = avaliacao_mod.pasta_cv(ID_MODELO, fold) / avaliacao_mod.NOME_METRICAS
    if not caminho.exists():
        print(f"[focais] [Aviso] fold {fold}: {caminho} ausente; F1 não conferido.")
        return

    with open(caminho, encoding='utf-8') as f:
        registrado = json.load(f)['f1_macro']
    recalculado = metricas_mod.calcular_metricas(y_true, probs.argmax(axis=1), classes)['f1_macro']

    if abs(recalculado - registrado) > TOLERANCIA_F1:
        print(f"[focais] [Aviso] fold {fold}: F1 recalculado {recalculado:.4f} ≠ "
              f"registrado {registrado:.4f}. Confira checkpoint e imagens.")
    else:
        print(f"[focais] fold {fold}: F1 confere ({recalculado:.4f}).")


def especies_soundscapes() -> list:
    """Espécies dos soundscapes (vazio se gerar_soundscapes.py ainda não rodou)."""
    if not soundscapes.CSV_TRECHOS.exists():
        return []
    trechos = pd.read_csv(soundscapes.CSV_TRECHOS, dtype={'rotulo': str})
    return sorted({e for r in trechos['rotulo'] for e in r.split(';')})


def comparacao_soundscapes(tabela: pd.DataFrame) -> str:
    """Seção focal × soundscape nas mesmas espécies; vazia se ainda não há soundscapes."""
    caminho = soundscapes.DIR_SAIDA / 'auc_por_especie.csv'
    if not caminho.exists():
        print(f"[focais] [Aviso] {caminho} ausente: rode avaliar_soundscapes.py e "
              "este script de novo para a comparação.")
        return ""

    campo = pd.read_csv(caminho, dtype={'primary_label': str})
    juntos = tabela.merge(campo[['primary_label', 'n_positivos', 'auc_media_checkpoints']],
                          on='primary_label').dropna(subset=['auc_media_checkpoints'])
    focal, campo_auc = juntos['auc_media_folds'], juntos['auc_media_checkpoints']

    resumo = pd.DataFrame([{
        'Espécies': len(juntos), 'AUC focal': focal.mean(), 'AUC soundscape': campo_auc.mean(),
        'Queda': focal.mean() - campo_auc.mean(),
        'Espécies com queda': int((focal > campo_auc).sum()),
    }])
    return (
        "\n## Focal × soundscape (mesmas espécies)\n\n"
        "Um modelo por vez nos dois lados: média dos folds nos focais e média dos checkpoints "
        "nos soundscapes (sem ensemble).\n\n" + graficos._markdown(resumo)
        + "\nOs negativos são diferentes: nos focais, gravações de outras espécies; nos soundscapes, "
          "trechos de campo. Por isso a queda mede a mudança de cenário como um todo, e não só a "
          "dificuldade de cada espécie.\n"
    )


def rodar():
    folds = protocolo_cv.folds_disponiveis()
    faltando = [str(treino_cnn_mod.checkpoint_fold(f)) for f in folds
                if not treino_cnn_mod.checkpoint_fold(f).exists()]
    if not folds or faltando:
        print(f"[ERRO] Sem folds em rotulos_cv/ ou checkpoints ausentes: {faltando}")
        sys.exit(1)

    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    classes = protocolo_cv.ler_classes()
    n_classes = len(classes)

    auc_folds, n_amostras, model = [], np.zeros(n_classes, dtype=int), None
    for fold in folds:
        probs, y_true, model = inferir_fold(fold, n_classes, model)
        conferir_f1(fold, probs, y_true, classes)
        auc_folds.append(soundscapes.auc_por_classe(np.eye(n_classes, dtype=bool)[y_true], probs))
        n_amostras += np.bincount(y_true, minlength=n_classes)
    auc_folds = np.array(auc_folds)   # (folds, classes)

    # --- por espécie ---
    taxonomia = pd.read_csv(DS_METADATA_PATH / 'taxonomy.csv', dtype=str).set_index('primary_label')
    tabela = pd.DataFrame({
        'primary_label': classes,
        'nome': [taxonomia['scientific_name'].get(c, c) for c in classes],
        'taxon': [taxonomia['class_name'].get(c, '—') for c in classes],
        'n_amostras': n_amostras,
        'auc_media_folds': np.nanmean(auc_folds, axis=0),
        'auc_desvio_folds': np.nanstd(auc_folds, axis=0),
    })
    tabela.sort_values('auc_media_folds', ascending=False).to_csv(
        DIR_SAIDA / 'auc_por_especie.csv', index=False)

    # --- recortes: macro por fold, depois média ± desvio ---
    recortes = [(f'Todas as {n_classes} espécies', np.ones(n_classes, dtype=bool))]
    campo = set(especies_soundscapes())
    if campo:
        comuns = np.array([c in campo for c in classes])
        recortes.append((f'Em comum com os soundscapes ({int(comuns.sum())})', comuns))

    linhas = []
    for nome, mascara in recortes:
        macros = np.nanmean(auc_folds[:, mascara], axis=1)
        linhas.append({'Recorte': nome, 'AUC macro': f"{macros.mean():.4f} ± {macros.std():.4f}"})

    texto = (
        "# AUC-ROC do E1 nos áudios focais (train_audio)\n\n"
        f"Cada fold é avaliado no checkpoint que não o viu no treino ({len(folds)} folds, "
        "média ± desvio do AUC macro, um contra todos).\n\n"
        + graficos._markdown(pd.DataFrame(linhas))
        + comparacao_soundscapes(tabela)
        + "\nAUC-ROC e F1-macro medem coisas diferentes: não compare esses valores diretamente.\n"
    )
    (DIR_SAIDA / 'resumo.md').write_text(texto, encoding='utf-8')

    print("\n" + texto)
    print(f"[focais] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
