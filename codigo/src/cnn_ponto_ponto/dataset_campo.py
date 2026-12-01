"""
Dataset de treino voltado ao campo (E206_campo), sobre os PNGs já gerados.

Três opções, ativadas por treino_cnn.py:
  multirrotulo: alvo multi-hot, com o rótulo principal e os secondary_labels;
  mistura     : soma outro áudio focal à imagem e une os rótulos;
  fundo       : soma um trecho de soundscape sem rótulo (gerar_fundos_campo.py).

A mistura é feita na imagem. Em dB, a soma de potências é próxima do máximo das duas,
então o resultado é o máximo por pixel, com a segunda imagem atenuada. É uma aproximação:
as imagens já vêm normalizadas pelo próprio pico e os canais HPSS foram separados antes.

Só serve para o modo treino: validação e teste continuam com DatasetCNN.

Roda via:  usado por treino_cnn.py (não há execução direta).
"""

from pathlib import Path
import ast
import re
import sys

import cv2
import numpy as np
import pandas as pd
import torch

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import DS_METADATA_PATH, PATH_SAIDA_FUNDOS
from cnn_ponto_ponto.dataset_cnn import DatasetCNN

# ============================ PARÂMETROS ============================

# Faixa em dB representada por 0–255 no PNG. Deve casar com LIMITE_DB de espectrograma_gen.py.
FAIXA_DB_PNG = 120.0

# Valor do alvo para secondary_labels: a espécie está na gravação, mas talvez não no recorte.
ALVO_SECUNDARIO = 0.5

# Mistura de dois áudios focais.
P_MISTURA = 0.5
ATENUACAO_MISTURA_DB = (0.0, 12.0)

# Fundo de campo.
P_FUNDO = 0.8
ATENUACAO_FUNDO_DB = (5.0, 20.0)

CSV_METADADOS = DS_METADATA_PATH / 'train.csv'


# ============================ FUNÇÕES ============================

def misturar_imagens(imagem: np.ndarray, outra: np.ndarray, atenuacao_db: float) -> np.ndarray:
    """Máximo por pixel entre `imagem` e `outra` atenuada. Ajusta o tamanho de `outra`, se preciso."""
    if outra.shape != imagem.shape:
        outra = cv2.resize(outra, (imagem.shape[1], imagem.shape[0]), interpolation=cv2.INTER_LINEAR)
    niveis = atenuacao_db * 255.0 / FAIXA_DB_PNG
    atenuada = np.clip(outra.astype(np.float32) - niveis, 0, 255).astype(np.uint8)
    return np.maximum(imagem, atenuada)


def caminho_original(caminho_arq: str) -> str:
    """Tira o sufixo __augNN: a variação herda os rótulos do áudio de origem."""
    return re.sub(r'__aug\d+(?=\.png$)', '', caminho_arq)


def ler_secundarios(csv_metadados: Path = CSV_METADADOS) -> dict:
    """{caminho do PNG: lista de secondary_labels}, só dos áudios que têm algum."""
    meta = pd.read_csv(csv_metadados, usecols=['filename', 'secondary_labels'], dtype=str)
    secundarios = {}
    for arquivo, texto in zip(meta['filename'], meta['secondary_labels'].fillna('[]')):
        rotulos = [str(r) for r in ast.literal_eval(texto) if str(r).strip()]
        if rotulos:
            secundarios[re.sub(r'\.ogg$', '.png', arquivo)] = rotulos
    return secundarios


def montar_alvo(rotulo_id: int, secundarios: list, posicao: dict, num_classes: int) -> np.ndarray:
    """Vetor multi-hot; secundários fora das classes do modelo são ignorados."""
    alvo = np.zeros(num_classes, dtype=np.float32)
    for rotulo in secundarios:
        if rotulo in posicao:
            alvo[posicao[rotulo]] = ALVO_SECUNDARIO
    alvo[rotulo_id] = 1.0
    return alvo


# ============================ DATASET ============================

class DatasetCNNCampo(DatasetCNN):
    """
        Treino com as opções de campo. Retorna (tensor (3, H, 512), alvo):
        alvo multi-hot (float32) com multirrotulo; senão, rotulo_id (int).

        classes: taxon id na posição do rotulo_id (protocolo_cv.ler_classes()).
    """

    def __init__(self, csv_path, classes: list, multirrotulo: bool = False, mistura: bool = False,
                 fundo: bool = False, dir_fundos: Path = PATH_SAIDA_FUNDOS,
                 csv_metadados: Path = CSV_METADADOS, **kwargs):
        super().__init__(csv_path, modo='treino', **kwargs)

        if mistura and not multirrotulo:
            raise ValueError("A mistura une os rótulos de dois áudios: exige multirrotulo.")

        self.classes = [str(c) for c in classes]
        self.multirrotulo = multirrotulo
        self.mistura = mistura
        self.fundo = fundo
        self.posicao = {c: i for i, c in enumerate(self.classes)}
        self.secundarios = ler_secundarios(csv_metadados) if multirrotulo else {}
        self.fundos = sorted(Path(dir_fundos).glob('*.png')) if fundo else []

        if fundo and not self.fundos:
            raise FileNotFoundError(f"Sem fundos em {dir_fundos}. Rode gerar_fundos_campo.py antes.")

    def _alvo(self, idx: int) -> np.ndarray:
        secundarios = self.secundarios.get(caminho_original(self.caminhos[idx]), [])
        return montar_alvo(int(self.rotulos_id[idx]), secundarios, self.posicao, len(self.classes))

    def __getitem__(self, idx: int):
        img = self._carregar_linha(idx)
        alvo = self._alvo(idx) if self.multirrotulo else int(self.rotulos_id[idx])

        if self.mistura and np.random.random() < P_MISTURA:
            outro = int(np.random.randint(len(self)))
            atenuacao = float(np.random.uniform(*ATENUACAO_MISTURA_DB))
            img = misturar_imagens(img, self._carregar_linha(outro), atenuacao)
            alvo = np.maximum(alvo, self._alvo(outro))

        if self.fundo and np.random.random() < P_FUNDO:
            fundo = self._carregar_imagem(self.fundos[int(np.random.randint(len(self.fundos)))])
            img = misturar_imagens(img, fundo, float(np.random.uniform(*ATENUACAO_FUNDO_DB)))

        tensor = self._modo_treino(img)
        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, (torch.from_numpy(alvo) if self.multirrotulo else alvo)
