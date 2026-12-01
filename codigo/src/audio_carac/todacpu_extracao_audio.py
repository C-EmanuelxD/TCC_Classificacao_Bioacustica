"""
Extração de características de áudio (Visão 5 do arquitetura.md) — versão "toda CPU".

Diferenças em relação a extracao_audio.py:
  - ProcessPoolExecutor (processos) em vez de ThreadPoolExecutor: o pyin segura
    o GIL e não paraleliza com threads (medido ~1,1x); processos dão ~14-16x.
  - hop_length próprio (PYIN_HOP_LENGTH=1024) SOMENTE para o pyin; as demais
    características (mfcc/centroide/zcr/rms/contraste) seguem HOP_LENGTH=512.
  - n_fft (e frame_length do pyin) dinâmico: maior potência de 2 <= len(audio),
    limitada a N_FFT (2048). Evita o aviso "n_fft is too large" em áudios
    curtíssimos; áudios >= 64ms mantêm 2048 (fidelidade preservada).
   - MAX_WORKERS = 16 (fixo; os.cpu_count() reportava 128 na VPS), 1 thread BLAS por processo.

Saída: um .npz por áudio em extracao_carac_audio/ com vetor (150,), nomes (150,),
rotulo e audio — MESMO formato de extracao_audio.py (compatível com
carregar_dados(diretorio=PATH_SAIDA_EXTRACAO_AUDIO)).

Roda via:  python src/audio_carac/todacpu_extracao_audio.py   (raiz do repo)
"""

from pathlib import Path
import sys
import os
import time

# 1 thread BLAS por processo -> os 16 processos mapeiam 1:1 aos 16 núcleos.
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import librosa
from concurrent.futures import ProcessPoolExecutor, as_completed

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from extracao.extracao_lote import listar_labels, listar_audios_label, _barra_progresso
import pre_processamento.helpers as helpers
from dataset_path import PATH_SAIDA_EXTRACAO_AUDIO

# ============================ PARÂMETROS ============================
N_MFCC = 13                # coeficientes MFCC (e dos deltas)
N_BANDAS_CONTRASTE = 6     # bandas do contraste espectral -> n_bands + 1 linhas
F0_FMIN = 250              # fmin do pyin (Hz)
F0_FMAX = 10000            # fmax do pyin (Hz)
N_FFT = 2048
HOP_LENGTH = 512           # hop das demais características (inalterado)

# pyin (F0): hop próprio, maior, para acelerar (~2x menos frames). O pyin é
# ~98% do tempo total. frame_length é dinâmico (= n_fft_ajustado).
PYIN_HOP_LENGTH = 1024

N_LABELS = 206             # todas as labels (alfabéticas)
MAX_WORKERS = 16               # processos fixos (os.cpu_count() retornava 128 na VPS)

# Ordem das estatísticas de agregação (max/media/desvio) — igual a agregacao.py
ESTATISTICAS = ['maximo', 'media', 'desvio']


def _estatisticas(vetor_1d: np.ndarray) -> np.ndarray:
    """Retorna [max, media, desvio] de um vetor 1D (NaN -> 0)."""
    v = np.nan_to_num(np.asarray(vetor_1d, dtype=np.float32), nan=0.0)
    return np.array([v.max(), v.mean(), v.std()], dtype=np.float32)


def extrair_vetor_de_audio(caminho_audio) -> np.ndarray:
    """Extrai o vetor de características de áudio (150,) de um .ogg."""
    sr = helpers.SR_PADRAO

    audio, _ = librosa.load(caminho_audio, sr=sr)
    if len(audio) == 0:
        raise ValueError("Áudio vazio.")

    # n_fft dinâmico: maior potência de 2 <= len(audio), limitada a N_FFT (2048).
    # Evita o aviso "n_fft is too large" em áudios curtíssimos; >= 64ms mantém 2048.
    n_fft_ajustado = min(N_FFT, 2 ** int(np.floor(np.log2(len(audio)))))

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC,
                                n_fft=n_fft_ajustado, hop_length=HOP_LENGTH)
    delta = librosa.feature.delta(mfcc, order=1)
    deltadelta = librosa.feature.delta(mfcc, order=2)

    centroide = librosa.feature.spectral_centroid(y=audio, sr=sr,
                                                  n_fft=n_fft_ajustado, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)

    # pyin com hop próprio (maior) para acelerar e frame_length dinâmico (= n_fft_ajustado).
    f0, _, _ = librosa.pyin(audio, fmin=F0_FMIN, fmax=F0_FMAX, sr=sr,
                            frame_length=n_fft_ajustado,
                            hop_length=min(PYIN_HOP_LENGTH, n_fft_ajustado),
                            fill_na=0.0)

    contraste = librosa.feature.spectral_contrast(y=audio, sr=sr,
                                                  n_fft=n_fft_ajustado, hop_length=HOP_LENGTH,
                                                  n_bands=N_BANDAS_CONTRASTE)

    if mfcc.shape[1] == 0:
        raise ValueError("Áudio curto demais para extração.")

    partes = []
    for matriz in (mfcc, delta, deltadelta):
        for i in range(matriz.shape[0]):
            partes.append(_estatisticas(matriz[i]))
    for vetor in (centroide[0], zcr[0], rms[0], f0):
        partes.append(_estatisticas(vetor))
    for i in range(contraste.shape[0]):
        partes.append(_estatisticas(contraste[i]))

    return np.concatenate(partes).astype(np.float32)


def nomes_colunas() -> list:
    """Nomes das 150 colunas, na MESMA ordem do vetor."""
    nomes = []
    for base in ('mfcc', 'delta', 'deltadelta'):
        for i in range(N_MFCC):
            for estatistica in ESTATISTICAS:
                nomes.append(f'{base}_{i}_{estatistica}')
    for base in ('centroide', 'zcr', 'rms', 'f0'):
        for estatistica in ESTATISTICAS:
            nomes.append(f'{base}_{estatistica}')
    for i in range(N_BANDAS_CONTRASTE + 1):
        for estatistica in ESTATISTICAS:
            nomes.append(f'contraste_{i}_{estatistica}')
    return nomes


def resumo_descritores() -> str:
    return (f"Vetor de características: {len(nomes_colunas())} "
            "(mfcc + delta + deltadelta + centroide + zcr + rms + f0 + contraste)")


def processar_audio(caminho_audio, nome, rotulo, diretorio_saida):
    """Extrai um áudio e salva em <diretorio_saida>/<rotulo>_<nome>.npz.

    Retorna (nome, True, None) ou (nome, False, erro)."""
    try:
        vetor = extrair_vetor_de_audio(caminho_audio)
        nomes = nomes_colunas()

        destino = Path(diretorio_saida)
        destino.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            destino / f"{rotulo}_{nome}.npz",
            vetor=vetor,
            nomes=np.array(nomes),
            rotulo=rotulo,
            audio=caminho_audio,
        )
        return nome, True, None
    except Exception as e:
        return nome, False, str(e)


def processar_labels(labels, diretorio_saida=PATH_SAIDA_EXTRACAO_AUDIO,
                     max_workers=MAX_WORKERS):
    """Processa todos os áudios das labels em paralelo (ProcessPoolExecutor)."""
    tarefas = [
        (rotulo, caminho, nome)
        for rotulo in labels
        for caminho, nome in listar_audios_label(rotulo)
    ]

    total = len(tarefas)
    processados = 0
    sucessos = 0
    falhas = 0
    erros = []

    sucessos_por_label = {rotulo: 0 for rotulo in labels}
    falhas_por_label = {rotulo: 0 for rotulo in labels}

    inicio = time.time()

    print(f"[Descritores] {resumo_descritores()}")
    print(f"[Paralelismo] ProcessPoolExecutor com {max_workers} processos")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(processar_audio, caminho, nome, rotulo, diretorio_saida): (rotulo, nome)
            for rotulo, caminho, nome in tarefas
        }

        for futuro in as_completed(futuros):
            rotulo, nome = futuros[futuro]
            _, ok, erro = futuro.result()

            processados += 1
            sucessos += int(ok)
            falhas += int(not ok)
            sucessos_por_label[rotulo] += int(ok)
            falhas_por_label[rotulo] += int(not ok)

            if erro is not None:
                erros.append((nome, erro))

            sys.stdout.write(_barra_progresso(processados, total))
            sys.stdout.flush()

    print("\nResumo por label:")
    for rotulo in labels:
        print(f"  {rotulo}: {sucessos_por_label[rotulo]} ok | {falhas_por_label[rotulo]} falhas")

    decorrido = time.time() - inicio
    media = decorrido / processados if processados else 0.0

    print(f"\nFinalizado em {decorrido:.1f}s | {processados} processados | "
          f"{sucessos} sucessos | {falhas} falhas | média {media:.2f}s/áudio "
          f"(MAX_WORKERS={max_workers})")

    if erros:
        print(f"\n{len(erros)} erro(s):")
        for nome, erro in erros[:20]:
            print(f"  - {nome}: {erro}")
        if len(erros) > 20:
            print(f"  ... e mais {len(erros) - 20} erro(s).")

    return processados, sucessos, falhas, erros


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    destino = Path(PATH_SAIDA_EXTRACAO_AUDIO)
    try:
        destino.mkdir(parents=True, exist_ok=True)
        teste = destino / '.teste_escrita'
        teste.write_text('ok')
        teste.unlink(missing_ok=True)
    except Exception as e:
        print(f"[ERRO] Não é possível escrever em {destino}: {e}")
        sys.exit(1)

    labels = listar_labels()[:N_LABELS]
    total_audios = sum(len(listar_audios_label(label)) for label in labels)

    print(f"Processando {len(labels)} labels (primeiras alfabéticas):")
    for label in labels:
        print(f"  - {label}: {len(listar_audios_label(label))} áudios")
    print(f"Total de áudios: {total_audios}")

    print(f"Salvando vetores em {PATH_SAIDA_EXTRACAO_AUDIO}...")
    processar_labels(labels, PATH_SAIDA_EXTRACAO_AUDIO, MAX_WORKERS)

    print("\nDica: para classificar, use carregar_dados(diretorio=PATH_SAIDA_EXTRACAO_AUDIO) "
          "ou aponte TCC_SAIDA_EXTRACAO para extracao_carac_audio/. "
          "Defina APLICAR_SCALER = True (vetor de áudio precisa de escala).")
