"""Leitura de áudio, recortes de 5 s e frontend log-mel (em torch)."""
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from . import config as C


def normalizar_absmax(x, eps=1e-8):
    """[writeup] cada recorte é normalizado pelo maior valor absoluto."""
    return x / (np.abs(x).max() + eps)


def _reamostrar(x, sr):
    if sr == C.SR:
        return x
    return librosa.resample(x, orig_sr=sr, target_sr=C.SR)


def info_duracao(caminho):
    """Duração em amostras a 32 kHz (sem decodificar o arquivo inteiro)."""
    inf = sf.info(str(caminho))
    return int(inf.frames * C.SR / inf.samplerate)


def ler(caminho, inicio=0, n=None):
    """Lê `n` amostras a partir de `inicio` (amostras a 32 kHz), mono float32; completa com zeros."""
    inf = sf.info(str(caminho))
    fator = inf.samplerate / C.SR
    ini = int(inicio * fator)
    fim = None if n is None else ini + int(np.ceil(n * fator))
    x, sr = sf.read(str(caminho), start=ini, stop=fim, dtype='float32', always_2d=True)
    x = _reamostrar(x.mean(axis=1), sr)
    if n is not None:
        if len(x) < n:
            x = np.pad(x, (0, n - len(x)))
        x = x[:n]
    return x.astype(np.float32)


def n_janelas(caminho):
    return max(1, int(np.ceil(info_duracao(caminho) / C.AMOSTRAS)))


def recorte_focal(caminho, rng, k=None, n=C.AMOSTRAS):
    """Um dos recortes de 5 s do áudio focal [writeup: áudio fatiado em chunks de 5 s].

    `k` = índice do chunk (alinhado ao cache de embeddings); None sorteia um.
    Devolve (waveform normalizada, k). Áudios curtos são repetidos (tile).
    """
    total = info_duracao(caminho)
    if total <= n:
        x = ler(caminho)
        x = np.zeros(n, np.float32) if len(x) == 0 else np.tile(x, int(np.ceil(n / len(x))))[:n]
        return normalizar_absmax(x), 0
    nk = int(np.ceil(total / n))
    k = int(rng.integers(nk)) if k is None else int(k)
    return normalizar_absmax(ler(caminho, k * n, n)), k


def janelas_arquivo(caminho, n=C.AMOSTRAS):
    """Lê o arquivo inteiro e devolve (janelas consecutivas [N, n], inícios em s)."""
    x = ler(caminho)
    nj = max(1, int(np.ceil(len(x) / n)))
    x = np.pad(x, (0, nj * n - len(x)))
    return x.reshape(nj, n), np.arange(nj) * n / C.SR


class FrontendMel(nn.Module):
    """Waveform [B, T] -> log-mel padronizado [B, 1, n_mels, quadros]."""

    def __init__(self, perfil=C.PERFIL_PADRAO):
        super().__init__()
        p = C.PERFIS_MEL[perfil]
        self.perfil, self.hop = perfil, p['hop']
        fb = librosa.filters.mel(sr=C.SR, n_fft=C.N_FFT, n_mels=p['n_mels'], fmin=C.FMIN, fmax=C.FMAX)
        self.register_buffer('fb', torch.from_numpy(fb).float(), persistent=False)
        self.register_buffer('janela', torch.hann_window(C.N_FFT), persistent=False)

    @torch.autocast('cuda', enabled=False)
    def forward(self, x):
        spec = torch.stft(x.float(), C.N_FFT, self.hop, window=self.janela,
                          center=True, return_complex=True).abs() ** C.POWER
        mel = torch.clamp(self.fb @ spec, min=1e-10)
        s = (20 if C.POWER == 1 else 10) * torch.log10(mel)
        s = torch.maximum(s, s.amax(dim=(1, 2), keepdim=True) - C.TOP_DB)
        m = s.mean(dim=(1, 2), keepdim=True)
        d = s.std(dim=(1, 2), keepdim=True)
        return ((s - m) / (d + 1e-6)).unsqueeze(1)
