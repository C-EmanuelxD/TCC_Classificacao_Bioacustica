import os
import random
from pathlib import Path

# Raiz do repositório (pasta 'codigo', que contém 'src')
RAIZ_REPO = Path(__file__).resolve().parents[1]

# ============================================================================
# Dataset de áudio (FORA do repositório)
# Prioridade: variável de ambiente TCC_DATASET_PATH; senão /workspace/dataset
# (VPS) se existir; senão ~/Documents/UEM/TCC/dataset (dev). 
# ============================================================================
_RAIZ_DATASET_ENV = os.environ.get('TCC_DATASET_PATH')

if _RAIZ_DATASET_ENV:
    DS_PATH = Path(_RAIZ_DATASET_ENV).expanduser()
else:
    _VPS_DATASET = Path('/workspace/dataset')
    DS_PATH = _VPS_DATASET if _VPS_DATASET.exists() else Path.home() / 'Documents' / 'UEM' / 'TCC' / 'dataset'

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

# ============================================================================
# Saída da extração (vetores .npz) — FORA do repositório, no disco da VPS.
# Prioridade: variável de ambiente TCC_SAIDA_EXTRACAO; senão /extracao.
# ============================================================================
_SAIDA_EXTRACAO_ENV = os.environ.get('TCC_SAIDA_EXTRACAO')

if _SAIDA_EXTRACAO_ENV:
    PATH_SAIDA_EXTRACAO = Path(_SAIDA_EXTRACAO_ENV).expanduser()
else:
    PATH_SAIDA_EXTRACAO = Path('/extracao')

# ============================================================================
# Saída das avaliações — FORA do repositório, no disco da VPS.
# Prioridade: variável de ambiente TCC_SAIDA_AVALIACOES; senão /avaliacoes.
# (Fica fora de /extracao para não ser apagada pela limpeza da extração.)
# ============================================================================
_SAIDA_AVALIACOES_ENV = os.environ.get('TCC_SAIDA_AVALIACOES')

if _SAIDA_AVALIACOES_ENV:
    PATH_SAIDA_AVALIACOES = Path(_SAIDA_AVALIACOES_ENV).expanduser()
else:
    PATH_SAIDA_AVALIACOES = Path('/avaliacoes')


def verificar_dirs_saida() -> dict:
    """
        Verifica se os diretórios de saída (extração e avaliações) existem e
        são graváveis. Tenta criar cada um e escrever/apagar um arquivo
        temporário de teste.

        Retorna dict:
            {'extracao':   (bool_ok, caminho, erro_ou_None),
             'avaliacoes': (bool_ok, caminho, erro_ou_None)}
    """
    resultado = {}

    for chave, caminho in (('extracao', PATH_SAIDA_EXTRACAO),
                           ('avaliacoes', PATH_SAIDA_AVALIACOES)):
        try:
            caminho = Path(caminho)
            caminho.mkdir(parents=True, exist_ok=True)

            teste = caminho / '.teste_escrita'
            teste.write_text('ok')
            teste.unlink(missing_ok=True)

            resultado[chave] = (True, str(caminho), None)
        except Exception as e:
            resultado[chave] = (False, str(caminho), str(e))

    return resultado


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