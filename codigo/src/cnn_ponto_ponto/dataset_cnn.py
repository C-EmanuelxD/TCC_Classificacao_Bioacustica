"""
Dataset PyTorch para o cenário 3 (CNN ponto-a-ponto) do TCC.

Lê os CSVs gerados por estratificacao.py (rotulos_cnn/{treino,val,test}.csv)
e retorna tensores normalizados prontos para a CNN.

Três modos de operação:
  - 'treino' : recorte aleatório (largura sorteada entre LARGURA_MIN e LARGURA_MAX),
               redimensionado para TAMANHO_ALVO_COLUNAS. Augmentation estocástica.
  - 'val'    : recorte central fixo de TAMANHO_ALVO_COLUNAS colunas (determinístico).
  - 'teste'  : N_JANELAS_TESTE janelas fixas empilhadas (5, C, H, 512),
               para inferência multi-crop.

Saída por amostra:
  - tensor (3, H, 512) para treino/val, ou (N_JANELAS, 3, H, 512) para teste;
  - rotulo_id (int).
  - Normalização ImageNet aplicada: /255 → (x - mean) / std.

Roda via:  python src/cnn_ponto_ponto/dataset_cnn.py   (teste rápido, raiz do repo)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AUMENTADOS, PATH_SAIDA_CNN_COMP, RAIZ_REPO

# ============================ PARÂMETROS ============================

# Largura alvo (colunas) que TODAS as imagens devem ter após resize.
TAMANHO_ALVO_COLUNAS = 512

# Faixa de largura do recorte aleatório (treino):
#   L_sorteada = round(W * uniform(LARGURA_MIN, LARGURA_MAX))
LARGURA_MIN = 0.30    # fração mínima da largura original
LARGURA_MAX = 1.00    # fração máxima (se 1.0, pode pegar tudo)

# Número de janelas fixas no modo teste (inferência multi-crop).
N_JANELAS_TESTE = 5

# Normalização ImageNet (aplicada SEMPRE, após /255).
MEDIA_IMAGENET = (0.485, 0.456, 0.406)   # média por canal R, G, B
DESVIO_IMAGENET = (0.229, 0.224, 0.225)  # desvio padrão por canal

# Nomes das colunas no CSV (casam com estratificacao.py).
NOME_COLUNA_CAMINHO = 'caminho_arq'
NOME_COLUNA_ROTULO = 'rotulo'
NOME_COLUNA_ROTULO_ID = 'rotulo_id'
NOME_COLUNA_AUMENTADO = 'aumentado'   # opcional: 1 = PNG em raiz_aumentados


# ============================ DATASET ============================

class DatasetCNN(Dataset):
    """
        Dataset para composições RGB (PNGs 3 canais, mel→R/harm→G/perc→B).

        Parâmetros:
          csv_path   : caminho para o CSV (treino.csv, val.csv ou test.csv).
          raiz_dataset: pasta raiz onde ficam os PNGs (default: dataset_cnn_comp).
          modo       : 'treino', 'val' ou 'teste'.
          transform  : torchvision.transforms opcional, aplicado APÓS a
                       normalização ImageNet (sobre o tensor float).
          raiz_aumentados: pasta dos PNGs das linhas com aumentado=1 no CSV
                       (sem essa coluna, tudo vem de raiz_dataset).
          n_janelas  : nº de janelas no modo teste.
          fracao_janela: fração da largura de cada janela no modo teste.
                       None = janelas contíguas de largura W // n_janelas.
          largura_min, largura_max: faixa da largura do recorte de treino.

        Retorno por __getitem__:
          treino/val : (tensor (3, H, 512), rotulo_id)
          teste      : (tensor (N_JANELAS, 3, H, 512), rotulo_id)
    """

    MODOS_VALIDOS = {'treino', 'val', 'teste'}

    def __init__(self, csv_path: str | Path, raiz_dataset: Path = PATH_SAIDA_CNN_COMP,
                 modo: str = 'treino', transform=None,
                 raiz_aumentados: Path = PATH_SAIDA_AUMENTADOS / 'png',
                 n_janelas: int = N_JANELAS_TESTE, fracao_janela: float = None,
                 largura_min: float = LARGURA_MIN, largura_max: float = LARGURA_MAX):

        if modo not in self.MODOS_VALIDOS:
            raise ValueError(f"modo deve ser um de {self.MODOS_VALIDOS}, recebeu '{modo}'")

        self.modo = modo
        self.raiz_dataset = Path(raiz_dataset)
        self.raiz_aumentados = Path(raiz_aumentados)
        self.transform = transform
        self.n_janelas = n_janelas
        self.fracao_janela = fracao_janela
        self.largura_min = largura_min
        self.largura_max = largura_max

        df = pd.read_csv(csv_path)
        self.caminhos = df[NOME_COLUNA_CAMINHO].tolist()
        self.rotulos_reais = df[NOME_COLUNA_ROTULO].tolist()
        self.rotulos_id = df[NOME_COLUNA_ROTULO_ID].tolist()
        self.aumentados = (df[NOME_COLUNA_AUMENTADO].tolist() if NOME_COLUNA_AUMENTADO in df
                           else [0] * len(df))

    def __len__(self) -> int:
        return len(self.caminhos)

    def __getitem__(self, idx: int):
        rotulo_id = int(self.rotulos_id[idx])
        img = self._carregar_linha(idx)

        if self.modo == 'treino':
            tensor = self._modo_treino(img)
        elif self.modo == 'val':
            tensor = self._modo_val(img)
        else:  # teste
            tensor = self._modo_teste(img)

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, rotulo_id

    # ------------------------------------------------------------------
    # Carregamento
    # ------------------------------------------------------------------

    def _carregar_linha(self, idx: int) -> np.ndarray:
        """Carrega a imagem de uma linha do CSV, na pasta de originais ou de aumentados."""
        raiz = self.raiz_aumentados if self.aumentados[idx] else self.raiz_dataset
        return self._carregar_imagem(raiz / self.caminhos[idx])

    def _carregar_imagem(self, caminho: Path) -> np.ndarray:
        """Carrega PNG como RGB uint8 (H, W, 3). Lança FileNotFoundError se ausente."""
        arr = cv2.imread(str(caminho), cv2.IMREAD_COLOR)
        if arr is None:
            raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------
    # Modos de recorte
    # ------------------------------------------------------------------

    def _modo_treino(self, img: np.ndarray) -> torch.Tensor:
        """Sorteia largura + offset, recorta e padroniza 512 colunas."""
        h, w = img.shape[:2]

        largura_sorteada = np.random.randint(
            int(max(1, round(w * self.largura_min))),
            int(min(w, round(w * self.largura_max))) + 1
        )
        inicio = np.random.randint(0, w - largura_sorteada + 1)

        recorte = img[:, inicio:inicio + largura_sorteada, :]
        return self._para_tensor(recorte)

    def _modo_val(self, img: np.ndarray) -> torch.Tensor:
        """Recorte central fixo de TAMANHO_ALVO_COLUNAS colunas."""
        h, w = img.shape[:2]

        inicio = max(0, (w - TAMANHO_ALVO_COLUNAS) // 2)
        recorte = img[:, inicio:inicio + TAMANHO_ALVO_COLUNAS, :]

        return self._para_tensor(recorte)

    def _modo_teste(self, img: np.ndarray) -> torch.Tensor:
        """Divide em n_janelas janelas fixas e empilha."""
        h, w = img.shape[:2]

        janelas = []

        if self.fracao_janela is not None:
            largura = max(1, round(w * self.fracao_janela))
            for inicio in np.linspace(0, w - largura, self.n_janelas).round().astype(int):
                janelas.append(self._para_tensor(img[:, inicio:inicio + largura, :]))
            return torch.stack(janelas, dim=0)

        passo = w // self.n_janelas

        for i in range(self.n_janelas):
            inicio = i * passo
            fim = inicio + passo if i < self.n_janelas - 1 else w
            janelas.append(self._para_tensor(img[:, inicio:fim, :]))

        return torch.stack(janelas, dim=0)  # (N_JANELAS, 3, H, W_janela)

    # ------------------------------------------------------------------
    # Conversão e normalização
    # ------------------------------------------------------------------

    def _para_tensor(self, recorte: np.ndarray) -> torch.Tensor:
        """
            Converte recorte uint8 (H, W, 3) para tensor float32 (3, H, 512),
            com normalização ImageNet aplicada:
              /255 → (x - mean) / std
        """
        # Garante que o resize é feito aqui (largura → 512, altura intocada)
        h, w = recorte.shape[:2]
        if w != TAMANHO_ALVO_COLUNAS:
            recorte = cv2.resize(
                recorte, (TAMANHO_ALVO_COLUNAS, h),
                interpolation=cv2.INTER_LINEAR
            )

        tensor = torch.from_numpy(
            np.ascontiguousarray(recorte)
        ).permute(2, 0, 1).float()          # (3, H, 512)

        tensor = tensor / 255.0              # [0, 1]

        # Normalização ImageNet por canal (R, G, B)
        media = torch.tensor(MEDIA_IMAGENET, dtype=tensor.dtype).view(3, 1, 1)
        desvio = torch.tensor(DESVIO_IMAGENET, dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - media) / desvio

        return tensor


# ============================ TESTE RÁPIDO ============================

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    csv_dir = RAIZ_REPO / 'rotulos_cnn'

    splits = {
        'treino': csv_dir / 'treino.csv',
        'val':    csv_dir / 'val.csv',
        'teste':  csv_dir / 'test.csv',
    }

    print("=== Teste rápido DatasetCNN ===\n")

    for nome, csv_path in splits.items():
        if not csv_path.exists():
            print(f"[SKIP] {csv_path} não encontrado — rode gerar_dataset_comp.py primeiro.")
            continue

        ds = DatasetCNN(csv_path, modo=nome)
        print(f"Split '{nome}': {len(ds)} amostras")

        if len(ds) == 0:
            print(f"  (vazio, sem amostras)\n")
            continue

        tensor, rotulo_id = ds[0]
        print(f"  shape={tensor.shape} | dtype={tensor.dtype} | rotulo_id={rotulo_id}")
        print(f"  min={tensor.min():.3f} | max={tensor.max():.3f} | media={tensor.mean():.3f}")
        print()

    print("Teste concluído.")
