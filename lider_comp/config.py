"""Caminhos e hiperparâmetros centrais.

[writeup] = valor declarado no writeup do 1º lugar (Nikita Babych, BirdCLEF+ 2026);
[repro]   = valor do plano público de reprodução (GrayBloom), não confirmado no writeup;
[escolha] = o writeup não especifica; decisão desta implementação.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent

def _achar_dataset():
    """TCC_DATASET_PATH -> ~/dataset -> /workspace/dataset (VPS) -> pasta local do Windows."""
    if os.environ.get('TCC_DATASET_PATH'):
        return Path(os.environ['TCC_DATASET_PATH']).expanduser()
    for cand in [Path.home() / 'dataset', Path('/workspace/dataset'),
                 Path(r'C:/Users/Emanuel Barbosa/Documents/UEM/TCC/dataset')]:
        if (cand / 'train_audio').exists():
            return cand
    return Path('/workspace/dataset')


DATASET = _achar_dataset()
TRAIN_AUDIO = DATASET / 'train_audio'
TRAIN_SOUNDSCAPES = DATASET / 'train_soundscapes'
TEST_SOUNDSCAPES = DATASET / 'test_soundscapes'


def _locais_metadados():
    locais = [Path(os.environ['TCC_METADADOS_PATH']).expanduser()] if os.environ.get('TCC_METADADOS_PATH') else []
    return locais + [DATASET, RAIZ.parent / 'dataset_caracteristicas', RAIZ.parent.parent / 'dataset_caracteristicas']


def achar_metadado(nome):
    """CSV de metadados: TCC_METADADOS_PATH -> raiz do dataset -> dataset_caracteristicas/ do repositório."""
    locais = _locais_metadados()
    for d in locais:
        if (d / nome).exists():
            return d / nome
    # devolve o caminho na raiz do dataset; o erro de leitura dirá onde foi procurado
    return DATASET / nome


TRAIN_CSV = achar_metadado('train.csv')
TAXONOMY_CSV = achar_metadado('taxonomy.csv')
LSS_CSV = achar_metadado('train_soundscapes_labels.csv')
SAMPLE_SUB = achar_metadado('sample_submission.csv')

# Workers do DataLoader: a VPS reporta 128 CPUs; acima de 16 não escala (decodificação .ogg)
N_WORKERS = min(os.cpu_count() or 1, 16)

SAIDAS = Path(os.environ.get('LIDER_SAIDAS', RAIZ / 'saidas')).expanduser()
CACHE = SAIDAS / 'cache'
DIVISOES = SAIDAS / 'divisoes'

# ---------------------------------------------------------------------------
# Áudio / espectrograma [writeup]: 32 kHz, 5 s, abs-max, n_fft 2048, 0–16 kHz, power 1
# ---------------------------------------------------------------------------
SR = 32000
DURACAO = 5.0
AMOSTRAS = int(SR * DURACAO)  # 160000
N_FFT = 2048
FMIN, FMAX = 0, 16000
POWER = 1.0                   # magnitude (não potência)
TOP_DB = 80.0                 # [escolha]

# Perfis de entrada [writeup]: 128×384 (eca/regnety/b3) e 160×512 (efficientnetv2_s)
PERFIS_MEL = {
    '128x384': dict(n_mels=128, hop=417),
    '160x512': dict(n_mels=160, hop=313),
}
PERFIL_PADRAO = '128x384'

# ---------------------------------------------------------------------------
# Rótulos
# ---------------------------------------------------------------------------
PESO_SECUNDARIO = 0.5         # [escolha] alvo dos secondary_labels (antes da normalização)
SITE_22 = 'S22'

# ---------------------------------------------------------------------------
# Fase 1 — destilação [writeup]
# ---------------------------------------------------------------------------
DESTILACAO = dict(
    epocas=11,
    lr=5e-4,                  # scheduler one-cycle cosseno
    batch=64,
    weight_decay=1e-2,        # [escolha]
    p_mixup=0.5,
    janelas_por_focal=6,      # [escolha] janelas de 5 s cacheadas por áudio focal
)

# ---------------------------------------------------------------------------
# Fase 2 — ajuste fino / self-training [writeup]
# ---------------------------------------------------------------------------
SUPERVISIONADO = dict(
    epocas=12,                # 8–15 (40 no especialista Amphibia/Insecta)
    lr=2e-4,                  # one-cycle cosseno
    batch=64,
    weight_decay=1e-2,        # [escolha]
    p_mixup=0.5,              # MixUp entre focais
    drop_path=0.15,           # [repro] usado no Noisy Student
    lambda_mistura=0.5,       # [escolha] peso do áudio injetado na mistura de waveform
    # injetor LSS
    razao_lss=0.25,           # supervisionado: 0.25–0.75; self-training: 0.1875
    soma_lss=0.5,             # rótulo LSS NORMALIZADO para somar 0.5
    lss_limpos_por_batch=2,   # LSS sem mistura concatenados ao batch
    # injetor PL (focais disjuntos dos do LSS)
    razao_pl=0.75,
    teto_pl=0.75,             # soma do PL limitada abaixo da soma do focal (1.0)
    potencia_pl=2.0,          # [repro] power transform (receita de 2025)
    top_k_pl=None,            # [repro] opcional; None = todas as classes
)
RAZAO_LSS_SELF_TRAINING = 0.1875

# ---------------------------------------------------------------------------
# Pós-processamento [writeup] (ajustado nas divisões de validação)
# ---------------------------------------------------------------------------
POS_FT = dict(
    lambda_site=0.5,                       # prior de site (LSS), em espaço logit
    alfa_max_arquivo=0.20,                 # janela -> máximo da classe no arquivo
    kernel_amph_ins=(1 / 3, 1 / 3, 1 / 3),  # suavização temporal Amphibia/Insecta
    kernel_outros=(0.2, 0.6, 0.2),         # demais classes
    alfa_genero=0.15,
    alfa_classe=0.05,
    delta_tta_quadros=2,                   # só modelos SED
)
POS_PERCH = dict(
    janela_curta=5, alfa_curta=0.70,       # máximo em janela de 5 chunks
    janela_longa=12, alfa_longa=0.05,      # máximo em janela de 12 chunks
    alfa_genero=0.15,
    alfa_classe=0.05,
)
PESO_FINETUNED = 0.8          # rank blending
PESO_PERCH_NATIVO = 0.2

SEED = 42
