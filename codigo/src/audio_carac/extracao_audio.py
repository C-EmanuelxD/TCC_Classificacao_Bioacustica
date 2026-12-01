"""
Extração de características de áudio (Visão 5 do arquitetura.md).

Para cada áudio, extrai e agrega (max/media/desvio sobre os frames):
  - MFCC + delta + delta-delta;
  - Centroide espectral;
  - ZCR (taxa de cruzamento de zero);
  - RMS (energia);
  - F0 (frequência fundamental, via pyin);
  - Contraste espectral.

Sem padronização temporal (usa a duração natural do áudio, preservando as
estatísticas). Gera um .npz por áudio em extracao_carac_audio/ com:
vetor (150,), nomes (150,), rotulo, audio — mesmo formato dos .npz atuais.

Roda via:  python src/audio_carac/extracao_audio.py   (raiz do repo)
"""

from pathlib import Path
import sys
import time
import numpy as np
import librosa
from concurrent.futures import ThreadPoolExecutor, as_completed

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
HOP_LENGTH = 512
N_LABELS = 206             # todas as labels (alfabéticas)
MAX_WORKERS = 14           # threads do ThreadPoolExecutor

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

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta = librosa.feature.delta(mfcc, order=1)
    deltadelta = librosa.feature.delta(mfcc, order=2)

    centroide = librosa.feature.spectral_centroid(y=audio, sr=sr,
                                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)

    f0, _, _ = librosa.pyin(audio, fmin=F0_FMIN, fmax=F0_FMAX, sr=sr,
                            hop_length=HOP_LENGTH, fill_na=0.0)

    contraste = librosa.feature.spectral_contrast(y=audio, sr=sr,
                                                  n_fft=N_FFT, hop_length=HOP_LENGTH,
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
    """Processa todos os áudios das labels em paralelo (ThreadPoolExecutor)."""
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
    print(f"[Paralelismo] ThreadPoolExecutor com {max_workers} threads")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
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
