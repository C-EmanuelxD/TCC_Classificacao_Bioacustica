import os
import random
from pathlib import Path

# Raiz do repositório (pasta 'codigo', que contém 'src')
RAIZ_REPO = Path(__file__).resolve().parents[1]

# ============================================================================
# Dataset de áudio (FORA do repositório)
# Prioridade: variável de ambiente TCC_DATASET_PATH; senão o padrão
# ~/Documents/UEM/TCC/dataset. Nada de caminho hardcoded por SO.
# ============================================================================
_RAIZ_DATASET_ENV = os.environ.get('TCC_DATASET_PATH')

if _RAIZ_DATASET_ENV:
    DS_PATH = Path(_RAIZ_DATASET_ENV).expanduser()
else:
    DS_PATH = Path.home() / 'Documents' / 'UEM' / 'TCC' / 'dataset'

"""Contém pastas enumeradas e dentro contém os áudios em .ogg"""
DS_TRAIN_PATH = DS_PATH / 'train_audio'

"""Contém diretamente os áudios apenas com sons naturais (sem animal)"""
DS_TRAIN_SOUNDSCAPE_PATH = DS_PATH / 'train_soundscapes'

DS_METADATA_PATH = RAIZ_REPO / 'dataset_caracteristicas'

DS_AUDIOS_TESTE = {
    '23158': {
        'iNat1303872': DS_TRAIN_PATH / '23158' / 'iNat1303872.ogg',
        'iNat1261183': DS_TRAIN_PATH / '23158' / 'iNat1261183.ogg',
        'iNat847906': DS_TRAIN_PATH / '23158' / 'iNat847906.ogg'
        }
                   }


PATH_SAIDA = RAIZ_REPO / 'dataset_images' / 'teste'

PATH_SAIDA_RUIDO = RAIZ_REPO / 'dataset_images' / 'ruido' / 'teste_ruido'

PATH_SAIDA_RUIDO_SOUNDSCAPE = RAIZ_REPO / 'dataset_images' / 'ruido' / 'soundscape'

PATH_SAIDA_EXTRACAO = RAIZ_REPO / 'dataset_extracao'

PATH_SAIDA_AVALIACOES = RAIZ_REPO / 'avaliacoes'


def selecionar_audio_aleatorio() -> tuple:
    """
        Sorteia um áudio .ogg do dataset de treino (train_audio):
        escolhe uma pasta aleatória (rótulo = nome da pasta) e um .ogg aleatório
        dentro dela.

        Retorna (caminho_completo, rotulo).
    """
    raiz = Path(DS_TRAIN_PATH)

    pastas = [p for p in raiz.iterdir() if p.is_dir()]

    if not pastas:
        raise FileNotFoundError(f"Nenhuma pasta de áudio encontrada em {raiz}")

    pasta = random.choice(pastas)

    oggs = sorted(pasta.glob('*.ogg'))

    if not oggs:
        raise FileNotFoundError(f"Nenhum arquivo .ogg encontrado em {pasta}")

    audio = random.choice(oggs)

    return str(audio), pasta.name


def selecionar_soundscape_aleatorio() -> tuple:
    """
        Sorteia um .ogg da pasta de soundscapes (train_soundscapes):
        a pasta é plana, contendo os arquivos diretamente.

        Retorna (caminho_completo, nome_arquivo).
    """
    raiz = Path(DS_TRAIN_SOUNDSCAPE_PATH)

    oggs = sorted(raiz.glob('*.ogg'))

    if not oggs:
        raise FileNotFoundError(f"Nenhum arquivo .ogg encontrado em {raiz}")

    audio = random.choice(oggs)

    return str(audio), audio.name