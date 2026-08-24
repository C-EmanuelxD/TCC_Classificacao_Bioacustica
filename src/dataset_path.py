import random
from pathlib import Path

DS_PATH = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset'

"""Contém pastas enumeradas e dentro contém os áudios em .ogg"""
DS_TRAIN_PATH = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset\train_audio'

"""Contém diretamente os áudios apenas com sons naturais (sem animal)"""
DS_TRAIN_SOUNDSCAPE_PATH = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset\train_soundscapes'

DS_METADATA_PATH = r'dataset_caracteristicas'

DS_AUDIOS_TESTE = {
    '23158': {
        'iNat1303872': r"C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset\train_audio\23158\iNat1303872.ogg",
        'iNat1261183': r"C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset\train_audio\23158\iNat1261183.ogg",
        'iNat847906': r"C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset\train_audio\23158\iNat847906.ogg"
        }
                   }


PATH_SAIDA = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\codigo\dataset_images\teste'

PATH_SAIDA_RUIDO = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\codigo\dataset_images\ruido\teste_ruido'

PATH_SAIDA_RUIDO_SOUNDSCAPE = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\codigo\dataset_images\ruido\soundscape'

PATH_SAIDA_EXTRACAO = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\codigo\dataset_extracao'

PATH_SAIDA_AVALIACOES = r'C:\Users\Emanuel Barbosa\Documents\UEM\TCC\codigo\avaliacoes'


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