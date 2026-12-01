"""
Grava os logits dos checkpoints nos soundscapes, para várias configurações de janelas.

Não treina nada. O treino comprime recortes de 12 a 40 s em 512 colunas, e a inferência
atual usa janelas de cerca de 8 s. Esta grade mede o efeito dessa diferença. Os logits
também evitam a aproximação do CLR calculado sobre probabilidades já médias.

Grava em <TCC_SAIDA_AVALIACOES>/soundscapes_logits/:
  logits_fold_<k>_n<janelas>_f<fração>.npy   (trechos, janelas, classes), float32.

Compare depois com:  python src/soundscapes/pos_processar_soundscapes.py --logits <pasta>

Roda via:  TCC_ROTULOS_CV=rotulos_cv_206 TCC_SAIDA_AVALIACOES=avaliacoes_206 \
           python src/soundscapes/inferir_logits_soundscapes.py   (raiz do repo)
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES, PATH_SAIDA_SOUNDSCAPES, PATH_ROTULOS_SOUNDSCAPES
from classificador import protocolo_cv
from cnn_ponto_ponto import modelo as modelo_mod
from cnn_ponto_ponto import treino_cnn as treino_cnn_mod
from cnn_ponto_ponto import inferencia as inferencia_mod
from cnn_ponto_ponto.dataset_cnn import DatasetCNN, N_JANELAS_TESTE

# ============================ PARÂMETROS ============================

# (nº de janelas, fração da largura). None = janelas contíguas, a configuração atual.
GRADE_JANELAS = [(5, None), (5, 0.3), (5, 0.5), (3, 0.5), (1, 1.0)]

CSV_TRECHOS = PATH_ROTULOS_SOUNDSCAPES / 'todos.csv'
DIR_SAIDA = PATH_SAIDA_AVALIACOES / 'soundscapes_logits'
DIR_PROBS = PATH_SAIDA_AVALIACOES / 'soundscapes'

# Diferença máxima aceita ao reproduzir os probs_fold_*.npy (precisão numérica).
TOLERANCIA_PROBS = 1e-4


def nome_arquivo(fold: int, n_janelas: int, fracao: float = None) -> str:
    """Nome do .npy de um fold e uma configuração."""
    return f"logits_fold_{fold}_n{n_janelas}_f{'nenhuma' if fracao is None else fracao}.npy"


@torch.no_grad()
def inferir_logits(model: torch.nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    """Logits por janela: (trechos, janelas, classes), float32."""
    model.eval()
    partes = []
    for x, _ in loader:
        B, J, C, H, W = x.shape
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda')):
            logits = model(x.reshape(B * J, C, H, W).to(device))
        partes.append(logits.float().reshape(B, J, -1).cpu().numpy())
    return np.concatenate(partes, axis=0)


def conferir_probs(logits: np.ndarray, fold: int):
    """Na configuração atual, o softmax dos logits deve reproduzir o probs_fold_<k>.npy salvo."""
    caminho = DIR_PROBS / f'probs_fold_{fold}.npy'
    if not caminho.exists():
        print(f"[logits] fold {fold}: {caminho} ausente; conferência pulada.")
        return
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).mean(dim=1).numpy()
    diferenca = float(np.abs(probs - np.load(caminho)).max())
    if diferenca > TOLERANCIA_PROBS:
        print(f"[ERRO] fold {fold}: logits diferem de {caminho.name} em {diferenca:.2e}. "
              "Confira os checkpoints e os folds em uso.")
        sys.exit(1)
    print(f"[logits] fold {fold}: reproduz {caminho.name} (diferença máxima {diferenca:.1e}).")


def rodar(folds: list = None, grade: list = GRADE_JANELAS):
    if not CSV_TRECHOS.exists():
        print(f"[ERRO] {CSV_TRECHOS} não encontrado. Rode gerar_soundscapes.py antes.")
        sys.exit(1)

    folds = protocolo_cv.folds_disponiveis() if folds is None else folds
    faltando = [str(treino_cnn_mod.checkpoint_fold(f)) for f in folds
                if not treino_cnn_mod.checkpoint_fold(f).exists()]
    if not folds or faltando:
        print(f"[ERRO] Sem folds ou com checkpoints ausentes: {faltando}")
        sys.exit(1)

    DIR_SAIDA.mkdir(parents=True, exist_ok=True)
    n_trechos = len(pd.read_csv(CSV_TRECHOS))
    device = modelo_mod.DEVICE
    # Os pesos vêm do checkpoint: não precisa baixar os da ImageNet.
    model = modelo_mod.criar_modelo(num_classes=len(protocolo_cv.ler_classes()), pretrained=False)

    for fold in folds:
        pendentes = [(n, f) for n, f in grade if not (DIR_SAIDA / nome_arquivo(fold, n, f)).exists()]
        if not pendentes:
            print(f"[logits] fold {fold}: tudo pronto, nada a fazer.")
            continue

        checkpoint = torch.load(treino_cnn_mod.checkpoint_fold(fold), map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        for n_janelas, fracao in pendentes:
            dataset = DatasetCNN(CSV_TRECHOS, modo='teste', raiz_dataset=PATH_SAIDA_SOUNDSCAPES,
                                 n_janelas=n_janelas, fracao_janela=fracao)
            # Mantém o nº de janelas por lote da inferência atual.
            lote = max(1, inferencia_mod.BATCH_SIZE_INF * N_JANELAS_TESTE // n_janelas)
            loader = DataLoader(dataset, batch_size=lote, shuffle=False,
                                num_workers=inferencia_mod.NUM_WORKERS, pin_memory=True)

            print(f"[logits] fold {fold}: {n_trechos} trechos, janelas={n_janelas}, fração={fracao}...")
            logits = inferir_logits(model, loader, device)
            if n_janelas == N_JANELAS_TESTE and fracao is None:
                conferir_probs(logits, fold)
            np.save(DIR_SAIDA / nome_arquivo(fold, n_janelas, fracao), logits)

    print(f"[logits] Saídas em: {DIR_SAIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Logits dos checkpoints nos soundscapes.")
    parser.add_argument('--folds', type=int, nargs='+', default=None, help='Padrão: todos os folds disponíveis.')
    argumentos = parser.parse_args()
    rodar(argumentos.folds)
