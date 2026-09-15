from pathlib import Path
import scipy
import librosa
import numpy as np
import matplotlib.pyplot as plt
import random as rand
import soundfile as sf
import pre_processamento.helpers as helpers

from dataset_path import PATH_SAIDA

SAIDA_TESTE = Path(PATH_SAIDA)

#Em Hertz
SR_PADRAO = 32000

LIMITE_MIN_FREQ = 300
LIMITE_MAX_FREQ = 6000

LIMITE_DB = 120

#Em segunodos
TEMPO_PADRAO_AUDIO = 40

# Faixa de dB usada na normalização da composição (3 canais) para uint8 RGB.
# Deve manter-se consistente com extrator.DB_MIN/DB_MAX (-120..0), que usa
# a mesma faixa para converter as janelas individualmente em tons de cinza.
DB_MIN_COMP = -120.0
DB_MAX_COMP = 0.0



def _high_pass_filter(audio, cutoff, sr, order=5):
    nyquist = sr / 2
    b, a = scipy.signal.butter(order, cutoff / nyquist, btype='high')
    return scipy.signal.filtfilt(b, a, audio)

def _low_pass_filter(audio, cutoff, sr, order=5):
    nyquist = sr / 2
    b, a = scipy.signal.butter(order, cutoff / nyquist, btype='low')
    return scipy.signal.filtfilt(b, a, audio)


def gerar_espectrogramas(audio: np.array):
    """
        Recebe o vetor de áudio e retorna os espectrogramas em memória:
        - Mel-Log Espectrograma;
        - Espectrograma de Harmonica;
        - Espectrograma de Percussão;
        - Matriz com os três espectrogramas juntos;
    """

    # Aplicar high-pass primeiro (remover ruído de baixa frequência), depois low-pass
    audio_filtrado = _high_pass_filter(audio, LIMITE_MIN_FREQ, SR_PADRAO, order=5)
    audio_filtrado = _low_pass_filter(audio, LIMITE_MAX_FREQ, SR_PADRAO, order=5)
    audio_filtrado = audio_filtrado.astype(np.float32)


    mel_spec = librosa.feature.melspectrogram(
        y=audio_filtrado,
        sr=SR_PADRAO,
        n_fft = 2048,
        fmin=0,
        fmax = 16000
    )

    stft = librosa.stft(audio_filtrado, n_fft=2048)

    harmonic_stft, percussive_stft = librosa.decompose.hpss(np.abs(stft))

    harmonic_mel_spec = librosa.feature.melspectrogram(
        S=np.abs(harmonic_stft)**2,
        sr=SR_PADRAO,
        n_fft = 2048,
        fmin=0,
        fmax = 16000
    )

    percussive_mel_spec = librosa.feature.melspectrogram(
        S=np.abs(percussive_stft)**2,
        sr=SR_PADRAO,
        n_fft = 2048,
        fmin=0,
        fmax = 16000
    )

    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max,
        top_db=LIMITE_DB
    )

    harmonic_mel_spec_db = librosa.power_to_db(
        harmonic_mel_spec,
        ref=np.max,
        top_db=LIMITE_DB
    )

    percussive_mel_spec_db = librosa.power_to_db(
        percussive_mel_spec,
        ref=np.max,
        top_db=LIMITE_DB
    )

    matriz_espectrogramas = np.stack([mel_spec_db, harmonic_mel_spec_db, percussive_mel_spec_db], axis=-1)

    return mel_spec_db, harmonic_mel_spec_db, percussive_mel_spec_db, matriz_espectrogramas


def matriz_para_rgb(matriz_espectrogramas: np.ndarray) -> np.ndarray:
    """
        Converte a matriz de composição (H, W, 3) float (dB) para RGB uint8
        (H, W, 3): cada canal é normalizado pela faixa fixa [DB_MIN_COMP,
        DB_MAX_COMP] → [0, 255], com clip. Ordem dos canais:
        mel → R, harmonic → G, percussive → B.
    """
    normalizada = (
        (matriz_espectrogramas - DB_MIN_COMP) / (DB_MAX_COMP - DB_MIN_COMP) * 255.0
    )
    return np.clip(normalizada, 0, 255).astype(np.uint8)


def criar_espectrogramas(audio: np.array, caminho_saida=SAIDA_TESTE):
    """
        Recebe o vetor de áudio, gera os espectrogramas, os exibe e salva:
        - Mel-Log Espectrograma;
        - Espectrograma de Percussão;
        - Espectrograma de Harmonica;
        - Imagem com os três espcetrogramas juntos;
    """
    mel_spec_db, harmonic_mel_spec_db, percussive_mel_spec_db, matriz_espectrogramas = gerar_espectrogramas(audio)

    helpers._exibir_e_salvar(mel_spec_db, "mel_spectrograma", path=caminho_saida)
    helpers._exibir_e_salvar(harmonic_mel_spec_db, "harmonic_mel_spec", path=caminho_saida)
    helpers._exibir_e_salvar(percussive_mel_spec_db, "percussive_mel_spec", path=caminho_saida)
    
    return mel_spec_db, harmonic_mel_spec_db, percussive_mel_spec_db, matriz_espectrogramas