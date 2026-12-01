import os
import random
from pathlib import Path

# Raiz do repositório (pasta 'codigo', que contém 'src')
RAIZ_REPO = Path(__file__).resolve().parents[1]

# ============================================================================
# Dataset de áudio (FORA do repositório)
# Prioridade: variável de ambiente TCC_DATASET_PATH; senão ~/dataset;
# senão /workspace/dataset (VPS).
# ============================================================================
_RAIZ_DATASET_ENV = os.environ.get('TCC_DATASET_PATH')

if _RAIZ_DATASET_ENV:
    DS_PATH = Path(_RAIZ_DATASET_ENV).expanduser()
else:
    _HOME_DATASET = Path.home() / 'dataset'
    _VPS_DATASET = Path('/workspace/dataset')
    DS_PATH = _HOME_DATASET if _HOME_DATASET.exists() else _VPS_DATASET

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
# Saída da extração (vetores .npz) — dentro do repositório.
# Prioridade: variável de ambiente TCC_SAIDA_EXTRACAO; senão dataset_extracao/.
# ============================================================================
_SAIDA_EXTRACAO_ENV = os.environ.get('TCC_SAIDA_EXTRACAO')

if _SAIDA_EXTRACAO_ENV:
    PATH_SAIDA_EXTRACAO = Path(_SAIDA_EXTRACAO_ENV).expanduser()
else:
    PATH_SAIDA_EXTRACAO = RAIZ_REPO / 'dataset_extracao'

# ============================================================================
# Saída da extração de deep features (vetores .npz do cenário híbrido) —
# dentro do repositório. Prioridade: variável de ambiente TCC_SAIDA_EXTRACAO_DEEP;
# senão deep_extracao/.
# ============================================================================
_SAIDA_EXTRACAO_DEEP_ENV = os.environ.get('TCC_SAIDA_EXTRACAO_DEEP')

if _SAIDA_EXTRACAO_DEEP_ENV:
    PATH_SAIDA_EXTRACAO_DEEP = Path(_SAIDA_EXTRACAO_DEEP_ENV).expanduser()
else:
    PATH_SAIDA_EXTRACAO_DEEP = RAIZ_REPO / 'deep_extracao_base'

# ============================================================================
# Folds unificados da análise comparativa (5-fold, MESMOS folds p/ todos os
# cenários) — gerados por cnn_ponto_ponto/gerar_folds.py. Dentro do repo.
# Prioridade: variável de ambiente TCC_ROTULOS_CV; senão rotulos_cv/.
# ============================================================================
_ROTULOS_CV_ENV = os.environ.get('TCC_ROTULOS_CV')

if _ROTULOS_CV_ENV:
    PATH_ROTULOS_CV = Path(_ROTULOS_CV_ENV).expanduser()
else:
    PATH_ROTULOS_CV = RAIZ_REPO / 'rotulos_cv'


def csvs_fold(fold: int, raiz: Path = None) -> dict:
    """
        Caminhos dos CSVs de um fold do protocolo unificado:
        {'treino': ..., 'val': ..., 'teste': ...} em <rotulos_cv>/fold_<k>/.
    """
    pasta = Path(raiz or PATH_ROTULOS_CV) / f'fold_{int(fold)}'
    return {
        'treino': pasta / 'treino.csv',
        'val': pasta / 'val.csv',
        'teste': pasta / 'teste.csv',
    }

# ============================================================================
# Saída das avaliações — dentro do repositório.
# Prioridade: variável de ambiente TCC_SAIDA_AVALIACOES; senão avaliacoes/.
# ============================================================================
_SAIDA_AVALIACOES_ENV = os.environ.get('TCC_SAIDA_AVALIACOES')

if _SAIDA_AVALIACOES_ENV:
    PATH_SAIDA_AVALIACOES = Path(_SAIDA_AVALIACOES_ENV).expanduser()
else:
    PATH_SAIDA_AVALIACOES = RAIZ_REPO / 'avaliacoes'

# ============================================================================
# Saída da extração de características de áudio (Visão 5) — dentro do repo.
# Prioridade: variável de ambiente TCC_SAIDA_EXTRACAO_AUDIO; senão extracao_carac_audio/.
# ============================================================================
_SAIDA_EXTRACAO_AUDIO_ENV = os.environ.get('TCC_SAIDA_EXTRACAO_AUDIO')

if _SAIDA_EXTRACAO_AUDIO_ENV:
    PATH_SAIDA_EXTRACAO_AUDIO = Path(_SAIDA_EXTRACAO_AUDIO_ENV).expanduser()
else:
    PATH_SAIDA_EXTRACAO_AUDIO = RAIZ_REPO / 'extracao_carac_audio'

# ============================================================================
# Saída das composições RGB (matriz 3 canais como PNG) para CNN ponto-a-ponto.
# Fica FORA do repositório, dentro do dataset (junto de train_audio), pois os
# PNGs ocupam muito disco. Prioridade: variável de ambiente
# TCC_SAIDA_CNN_COMP; senão /workspace/dataset/dataset_cnn_comp.
# ============================================================================
_SAIDA_CNN_COMP_ENV = os.environ.get('TCC_SAIDA_CNN_COMP')

if _SAIDA_CNN_COMP_ENV:
    PATH_SAIDA_CNN_COMP = Path(_SAIDA_CNN_COMP_ENV).expanduser()
else:
    PATH_SAIDA_CNN_COMP = Path('/workspace/dataset/dataset_cnn_comp')

# ============================================================================
# Trechos rotulados de train_soundscapes (avaliação do E1 no cenário real).
# PNGs fora do repositório, junto do dataset (TCC_SAIDA_SOUNDSCAPES); CSV dos
# trechos dentro do repositório (TCC_ROTULOS_SOUNDSCAPES).
# ============================================================================
_SAIDA_SOUNDSCAPES_ENV = os.environ.get('TCC_SAIDA_SOUNDSCAPES')

if _SAIDA_SOUNDSCAPES_ENV:
    PATH_SAIDA_SOUNDSCAPES = Path(_SAIDA_SOUNDSCAPES_ENV).expanduser()
else:
    PATH_SAIDA_SOUNDSCAPES = Path('/workspace/dataset/dataset_soundscapes_comp')

_ROTULOS_SOUNDSCAPES_ENV = os.environ.get('TCC_ROTULOS_SOUNDSCAPES')

if _ROTULOS_SOUNDSCAPES_ENV:
    PATH_ROTULOS_SOUNDSCAPES = Path(_ROTULOS_SOUNDSCAPES_ENV).expanduser()
else:
    PATH_ROTULOS_SOUNDSCAPES = RAIZ_REPO / 'rotulos_soundscapes'

# ============================================================================
# Áudios aumentados das classes raras. FLACs e PNGs fora do repositório, junto
# do dataset (TCC_SAIDA_AUMENTADOS); catálogo dentro do repositório
# (TCC_ROTULOS_AUMENTADOS).
# ============================================================================
_SAIDA_AUMENTADOS_ENV = os.environ.get('TCC_SAIDA_AUMENTADOS')

if _SAIDA_AUMENTADOS_ENV:
    PATH_SAIDA_AUMENTADOS = Path(_SAIDA_AUMENTADOS_ENV).expanduser()
else:
    PATH_SAIDA_AUMENTADOS = Path('/workspace/dataset/dataset_aumentado')

_ROTULOS_AUMENTADOS_ENV = os.environ.get('TCC_ROTULOS_AUMENTADOS')

if _ROTULOS_AUMENTADOS_ENV:
    PATH_ROTULOS_AUMENTADOS = Path(_ROTULOS_AUMENTADOS_ENV).expanduser()
else:
    PATH_ROTULOS_AUMENTADOS = RAIZ_REPO / 'rotulos_aumentados'

# ============================================================================
# Fundos de campo para o treino (trechos de soundscapes sem rótulo). PNGs fora
# do repositório, junto do dataset (TCC_SAIDA_FUNDOS).
# ============================================================================
_SAIDA_FUNDOS_ENV = os.environ.get('TCC_SAIDA_FUNDOS')

if _SAIDA_FUNDOS_ENV:
    PATH_SAIDA_FUNDOS = Path(_SAIDA_FUNDOS_ENV).expanduser()
else:
    PATH_SAIDA_FUNDOS = Path('/workspace/dataset/dataset_fundos_campo')

# ============================================================================
# TCC v2 (src/tcc_v2/): código da replicação do vencedor e suas saídas.
# - TCC_LIDER_PATH  : pacote da replicação (somente leitura). Padrão: codigo_lider/.
# - TCC_LIDER_SAIDAS: caches do Perch, PLs e divisões. Na VPS:
#                     /workspace/pasta_mae/lider_comp/saidas
# - TCC_SAIDA_V2    : resultados do protocolo Site-22. Padrão: avaliacoes_v2/.
# ============================================================================
_LIDER_PADRAO = RAIZ_REPO / 'codigo_lider'
_LIDER_VPS = RAIZ_REPO.parent / 'lider_comp'     # VPS: pasta irmã do repositório
if not _LIDER_PADRAO.exists() and _LIDER_VPS.exists():
    _LIDER_PADRAO = _LIDER_VPS
PATH_LIDER = Path(os.environ.get('TCC_LIDER_PATH', _LIDER_PADRAO)).expanduser()
PATH_LIDER_SAIDAS = Path(os.environ.get('TCC_LIDER_SAIDAS', PATH_LIDER / 'saidas')).expanduser()
PATH_SAIDA_V2 = Path(os.environ.get('TCC_SAIDA_V2', RAIZ_REPO / 'avaliacoes_v2')).expanduser()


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