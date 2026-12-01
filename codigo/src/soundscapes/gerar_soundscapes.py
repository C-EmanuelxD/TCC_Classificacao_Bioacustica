"""
Gera as composições RGB dos trechos rotulados de train_soundscapes.

Cada trecho de 5 s de train_soundscapes_labels.csv vira um PNG pelo MESMO
pipeline do treino do E1 (padroniza 40 s repetindo o trecho -> mel+HPSS -> RGB):
    <PATH_SAIDA_SOUNDSCAPES>/<stem do áudio>/<início em s>.png

Também grava rotulos_soundscapes/todos.csv, lido por avaliar_soundscapes.py
(rotulo = espécies do trecho unidas por ';'; rotulo_id = 0, só para o DatasetCNN).

Roda via:  python src/soundscapes/gerar_soundscapes.py   (raiz do repo)
"""

import sys
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# 1 thread BLAS por processo (mesmo motivo de gerar_dataset_comp.py).
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import pandas as pd
import librosa
import cv2

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
from extracao.extracao_lote import _barra_progresso
from dataset_path import (
    DS_METADATA_PATH, DS_TRAIN_SOUNDSCAPE_PATH,
    PATH_SAIDA_SOUNDSCAPES, PATH_ROTULOS_SOUNDSCAPES,
)

# ============================ PARÂMETROS ============================

# Rótulos dos soundscapes (o CSV original traz cada linha duplicada).
CSV_ROTULOS = DS_METADATA_PATH / 'train_soundscapes_labels.csv'

# Duração de cada trecho rotulado (segundos).
DURACAO_TRECHO_S = 5.0

# Processos em paralelo (padrão 16 na VPS). Não afeta o resultado.
MAX_WORKERS = 16

NOME_CSV_TODOS = 'todos.csv'


def carregar_trechos(csv_rotulos: Path = CSV_ROTULOS) -> pd.DataFrame:
    """
        Trechos únicos, em ordem determinística (o avaliar_soundscapes.py alinha
        as probabilidades salvas por essa ordem).
    """
    df = pd.read_csv(csv_rotulos, dtype=str)
    df = df.drop_duplicates(['filename', 'start'])

    df['inicio_s'] = pd.to_timedelta(df['start']).dt.total_seconds().astype(int)
    df['site'] = df['filename'].str.extract(r'_(S\d+)_', expand=False)
    df['caminho_arq'] = [f"{Path(f).stem}/{i}.png" for f, i in zip(df['filename'], df['inicio_s'])]
    df['rotulo'] = df['primary_label']
    df['rotulo_id'] = 0

    colunas = ['caminho_arq', 'filename', 'site', 'inicio_s', 'rotulo', 'rotulo_id']
    return df[colunas].sort_values(['filename', 'inicio_s']).reset_index(drop=True)


def _processar_trecho(caminho_audio: str, inicio_s: int, caminho_png: str) -> tuple:
    """
        Gera o PNG de um trecho. Retorna (caminho_png, None) ou (caminho_png, erro).
    """
    try:
        audio, _ = librosa.load(caminho_audio, sr=helpers.SR_PADRAO,
                                offset=float(inicio_s), duration=DURACAO_TRECHO_S)
        audio_padronizado = helpers._padronizar_tempo_audio(audio)

        _, _, _, matriz = espectrograma_gen.gerar_espectrogramas(audio_padronizado)
        rgb = espectrograma_gen.matriz_para_rgb(matriz)

        Path(caminho_png).parent.mkdir(parents=True, exist_ok=True)
        # OpenCV espera BGR no disco; a matriz está em RGB.
        cv2.imwrite(caminho_png, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return caminho_png, None
    except Exception as e:
        return caminho_png, str(e)


def rodar():
    trechos = carregar_trechos()
    print(f"[gerar_soundscapes] {len(trechos)} trechos | {trechos['filename'].nunique()} arquivos")

    ausentes = sorted(f for f in trechos['filename'].unique()
                      if not (DS_TRAIN_SOUNDSCAPE_PATH / f).exists())
    if ausentes:
        print(f"[ERRO] {len(ausentes)} áudio(s) ausente(s) em {DS_TRAIN_SOUNDSCAPE_PATH}: {ausentes[:10]}")
        sys.exit(1)

    tarefas = []
    for t in trechos.itertuples():
        caminho_png = PATH_SAIDA_SOUNDSCAPES / t.caminho_arq
        if not caminho_png.exists():
            tarefas.append((str(DS_TRAIN_SOUNDSCAPE_PATH / t.filename), t.inicio_s, str(caminho_png)))
    print(f"[gerar_soundscapes] A gerar: {len(tarefas)} | já existentes: {len(trechos) - len(tarefas)} "
          f"| saída: {PATH_SAIDA_SOUNDSCAPES}")

    erros = []
    inicio = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futuros = [executor.submit(_processar_trecho, *t) for t in tarefas]
        for n, futuro in enumerate(as_completed(futuros), 1):
            caminho_png, erro = futuro.result()
            if erro is not None:
                erros.append((caminho_png, erro))
            sys.stdout.write(_barra_progresso(n, len(tarefas)))
            sys.stdout.flush()
    print(f"\n[gerar_soundscapes] Finalizado em {time.time() - inicio:.1f}s | falhas: {len(erros)}")

    if erros:
        for caminho_png, erro in erros[:20]:
            print(f"  - {caminho_png}: {erro}")
        print("[ERRO] Há trechos com falha: CSV não gravado. Corrija e rode de novo "
              "(os PNGs prontos são reaproveitados).")
        sys.exit(1)

    PATH_ROTULOS_SOUNDSCAPES.mkdir(parents=True, exist_ok=True)
    caminho_csv = PATH_ROTULOS_SOUNDSCAPES / NOME_CSV_TODOS
    trechos.to_csv(caminho_csv, index=False)
    print(f"[gerar_soundscapes] CSV: {caminho_csv}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    helpers.MODO_NAO_BLOQUEANTE = True
    rodar()
