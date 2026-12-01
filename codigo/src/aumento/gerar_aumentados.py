"""
Gera os áudios aumentados das classes raras (treino com as 206 classes).

Cada classe com menos de ALVO_POR_CLASSE áudios ganha min(alvo - n, 10 * n)
variações, distribuídas entre os originais, em três receitas alternadas:
  A    transformações leves: pitch (±1 semitom), filtro suave e deslocamento circular;
  B    fundo de campo: mistura com soundscape sem rótulo (SNR de 5 a 20 dB);
  A+B  as duas.

Ganho e esticar no tempo ficam de fora: o power_to_db(ref=np.max) normaliza cada
áudio, e o recorte aleatório do treino já estica o tempo.

Os 66 soundscapes rotulados ficam FORA do banco de ruído (avaliação em campo).

Saídas:
  <PATH_SAIDA_AUMENTADOS>/audio/<rotulo>/<stem>__aug<NN>.flac  (e .json com os parâmetros)
  <PATH_SAIDA_AUMENTADOS>/png/<rotulo>/<stem>__aug<NN>.png     (mesmo pipeline do E1)
  rotulos_aumentados/catalogo.csv, resumo.md

VAZAMENTO: a coluna `origem` do catálogo diz de qual original a variação veio.
Uma variação só pode entrar no TREINO de um fold em que `origem` esteja no treino;
validação e teste usam só áudios originais.

Roda via:  python src/aumento/gerar_aumentados.py --amostras 12   (conferência, raiz do repo)
           python src/aumento/gerar_aumentados.py                 (rodada completa)
           python src/aumento/gerar_aumentados.py --dry-run       (só planeja, sem ler áudio)
"""

import argparse
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# 1 thread BLAS por processo (mesmo motivo de gerar_dataset_comp.py).
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import cv2
from scipy.signal import butter, sosfiltfilt

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
from extracao.extracao_lote import _barra_progresso
from dataset_path import (
    DS_METADATA_PATH, DS_TRAIN_PATH, DS_TRAIN_SOUNDSCAPE_PATH,
    PATH_SAIDA_AUMENTADOS, PATH_ROTULOS_AUMENTADOS,
)

# ============================ PARÂMETROS ============================

# Completa cada classe até este nº de áudios, sem passar do limite por original.
ALVO_POR_CLASSE = 50
MAX_VARIACOES_POR_ORIGINAL = 10

# Receitas, alternadas em ciclo dentro de cada classe.
RECEITAS = ['A', 'B', 'A+B']

# Transformações leves (A). Faixas de corte (Hz) dos filtros de ordem 2.
PITCH_MAX_SEMITONS = 1.0
ORDEM_FILTRO = 2
CORTE_PASSA_ALTAS_HZ = (100, 800)
CORTE_PASSA_BAIXAS_HZ = (4000, 12000)

# Fundo de campo (B).
SNR_MIN_DB = 5
SNR_MAX_DB = 20
RMS_MIN_RUIDO = 1e-4        # abaixo disso o trecho é considerado silêncio
TENTATIVAS_RUIDO = 5        # trechos candidatos por variação

SEED = 42
MAX_WORKERS = 16            # processos em paralelo (padrão 16 na VPS)

CSV_TREINO = DS_METADATA_PATH / 'train.csv'
CSV_ROTULOS_SOUNDSCAPES = DS_METADATA_PATH / 'train_soundscapes_labels.csv'
NOME_CATALOGO = 'catalogo.csv'
NOME_CATALOGO_AMOSTRAS = 'catalogo_amostras.csv'
NOME_RESUMO = 'resumo.md'


# ============================ BANCO DE RUÍDO ============================

def listar_banco_ruido(pasta: Path = DS_TRAIN_SOUNDSCAPE_PATH,
                       csv_rotulos: Path = CSV_ROTULOS_SOUNDSCAPES) -> list:
    """Soundscapes SEM rótulo (os rotulados são a avaliação em campo). Ordem determinística."""
    rotulados = set(pd.read_csv(csv_rotulos, usecols=['filename'], dtype=str)['filename'])
    banco = sorted(str(p) for p in Path(pasta).glob('*.ogg') if p.name not in rotulados)

    if not banco:
        print(f"[ERRO] Banco de ruído vazio em {pasta}.")
        sys.exit(1)
    if rotulados & {Path(p).name for p in banco}:
        print("[ERRO] Soundscape rotulado no banco de ruído: contaminaria a avaliação em campo.")
        sys.exit(1)

    locais_rotulados = {_local(f) for f in rotulados}
    no_mesmo_local = sum(_local(Path(p).name) in locais_rotulados for p in banco)
    print(f"[aumento] Banco de ruído: {len(banco)} arquivos ({len(rotulados)} rotulados fora) | "
          f"{no_mesmo_local} de locais presentes nos rotulados (limitação a declarar).")
    return banco


def _local(nome_arquivo: str) -> str:
    """Local de gravação no nome do soundscape (ex.: S22)."""
    achado = re.search(r'_(S\d+)_', nome_arquivo)
    return achado.group(1) if achado else '?'


# ============================ PLANEJAMENTO ============================

def n_variacoes(n_originais: int, alvo: int = ALVO_POR_CLASSE,
                maximo: int = MAX_VARIACOES_POR_ORIGINAL) -> int:
    """Nº de variações a gerar para uma classe com n_originais áudios."""
    return max(0, min(alvo - n_originais, maximo * n_originais))


def planejar_variacoes(banco: list = None, csv_treino: Path = CSV_TREINO) -> list:
    """
        Lista de variações com todos os parâmetros já sorteados. Cada variação
        tem seu próprio gerador (seed, stem, variante): o resultado não depende
        da ordem de execução nem de quantas rodaram.

        banco: soundscapes sem rótulo; None só no --dry-run (sem candidatos de ruído).
    """
    treino = pd.read_csv(csv_treino, usecols=['primary_label', 'filename'], dtype=str)

    plano = []
    for rotulo, grupo in treino.groupby('primary_label'):
        originais = sorted(grupo['filename'])
        for v in range(n_variacoes(len(originais))):
            arquivo = originais[v % len(originais)]
            variante = v // len(originais) + 1
            stem = Path(arquivo).stem
            rng = np.random.default_rng([SEED, zlib.crc32(arquivo.encode()), variante])

            receita = RECEITAS[v % len(RECEITAS)]
            tipo_filtro = rng.choice(['passa_altas', 'passa_baixas'])
            faixa = CORTE_PASSA_ALTAS_HZ if tipo_filtro == 'passa_altas' else CORTE_PASSA_BAIXAS_HZ
            pitch = float(rng.uniform(-PITCH_MAX_SEMITONS, PITCH_MAX_SEMITONS))
            corte = float(rng.uniform(*faixa))
            fracao_deslocamento = float(rng.uniform(0, 1))
            snr = float(rng.uniform(SNR_MIN_DB, SNR_MAX_DB))
            candidatos = []
            if banco:
                indices = rng.integers(0, len(banco), TENTATIVAS_RUIDO)
                fracoes = rng.uniform(0, 1, TENTATIVAS_RUIDO)
                candidatos = [(banco[i], float(f)) for i, f in zip(indices, fracoes)]

            nome = f"{stem}__aug{variante:02d}"
            usa_a, usa_b = 'A' in receita, 'B' in receita
            plano.append({
                'rotulo': rotulo,
                'arquivo_original': arquivo,
                'caminho_arq': f"{rotulo}/{nome}.png",
                'origem': f"{rotulo}/{stem}.png",
                'variante': variante,
                'receita': receita,
                'pitch_semitons': round(pitch, 4) if usa_a else None,
                'filtro': str(tipo_filtro) if usa_a else None,
                'corte_hz': round(corte, 1) if usa_a else None,
                'fracao_deslocamento': fracao_deslocamento if usa_a else None,
                'snr_db': round(snr, 3) if usa_b else None,
                'candidatos_ruido': candidatos if usa_b else [],
            })
    return plano


# ============================ TRANSFORMAÇÕES ============================

def aplicar_transformacoes(audio: np.ndarray, pitch: float, filtro: str, corte_hz: float,
                           fracao_deslocamento: float, sr: int = helpers.SR_PADRAO) -> tuple:
    """Receita A: pitch, filtro suave e deslocamento circular. Retorna (audio, deslocamento_s)."""
    saida = librosa.effects.pitch_shift(audio, sr=sr, n_steps=pitch)

    btype = 'highpass' if filtro == 'passa_altas' else 'lowpass'
    sos = butter(ORDEM_FILTRO, corte_hz, btype=btype, fs=sr, output='sos')
    saida = sosfiltfilt(sos, saida)

    amostras = int(fracao_deslocamento * len(saida))
    return np.roll(saida, amostras), amostras / sr


def misturar_ruido(audio: np.ndarray, ruido: np.ndarray, snr_db: float) -> np.ndarray:
    """Receita B: escala o ruído pelo RMS para obter o SNR pedido e soma (sem clipar)."""
    rms_audio = np.sqrt(np.mean(audio ** 2))
    if rms_audio == 0:
        raise ValueError("áudio focal sem energia")

    rms_alvo = rms_audio / (10 ** (snr_db / 20))
    mistura = audio + ruido * (rms_alvo / np.sqrt(np.mean(ruido ** 2)))

    pico = np.max(np.abs(mistura))
    return mistura / pico if pico > 1 else mistura


def carregar_ruido(candidatos: list, n_amostras: int, sr: int = helpers.SR_PADRAO) -> tuple:
    """Primeiro candidato não silencioso, com n_amostras. Retorna (ruido, arquivo, inicio_s)."""
    duracao_s = n_amostras / sr
    for caminho, fracao in candidatos:
        inicio_s = max(0.0, sf.info(caminho).duration - duracao_s) * fracao
        ruido, _ = librosa.load(caminho, sr=sr, offset=inicio_s, duration=duracao_s)
        if len(ruido) and np.sqrt(np.mean(ruido ** 2)) >= RMS_MIN_RUIDO:
            return np.resize(ruido, n_amostras), Path(caminho).name, round(inicio_s, 3)
    raise ValueError(f"{len(candidatos)} trechos de ruído silenciosos ou vazios")


# ============================ GERAÇÃO ============================

def caminhos_saida(variacao: dict, raiz: Path = PATH_SAIDA_AUMENTADOS) -> tuple:
    """(flac, json, png) de uma variação."""
    relativo = Path(variacao['caminho_arq'])
    base_audio = Path(raiz) / 'audio' / relativo.parent / relativo.stem
    return (base_audio.with_name(relativo.stem + '.flac'),
            base_audio.with_name(relativo.stem + '.json'),
            Path(raiz) / 'png' / relativo)


def _processar_variacao(variacao: dict, raiz_audio: str, raiz_saida: str) -> tuple:
    """Gera FLAC, JSON e PNG de uma variação. Retorna (caminho_arq, erro ou None)."""
    try:
        sr = helpers.SR_PADRAO
        audio, _ = librosa.load(str(Path(raiz_audio) / variacao['arquivo_original']), sr=sr)

        deslocamento_s = None
        if 'A' in variacao['receita']:
            audio, deslocamento_s = aplicar_transformacoes(
                audio, variacao['pitch_semitons'], variacao['filtro'], variacao['corte_hz'],
                variacao['fracao_deslocamento'],
            )

        audio = helpers._padronizar_tempo_audio(audio)

        ruido_arquivo, ruido_inicio_s = None, None
        if 'B' in variacao['receita']:
            ruido, ruido_arquivo, ruido_inicio_s = carregar_ruido(variacao['candidatos_ruido'], len(audio))
            audio = misturar_ruido(audio, ruido, variacao['snr_db'])

        audio = audio.astype(np.float32)
        _, _, _, matriz = espectrograma_gen.gerar_espectrogramas(audio)
        rgb = espectrograma_gen.matriz_para_rgb(matriz)

        caminho_flac, caminho_json, caminho_png = caminhos_saida(variacao, raiz_saida)
        caminho_flac.parent.mkdir(parents=True, exist_ok=True)
        caminho_png.parent.mkdir(parents=True, exist_ok=True)

        sf.write(str(caminho_flac), audio, sr, format='FLAC', subtype='PCM_16')
        # OpenCV espera BGR no disco; a matriz está em RGB.
        cv2.imwrite(str(caminho_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # JSON por último: a variação só conta como pronta se tudo foi gravado.
        caminho_json.write_text(json.dumps({
            'caminho_arq': variacao['caminho_arq'], 'rotulo': variacao['rotulo'],
            'origem': variacao['origem'], 'variante': variacao['variante'],
            'receita': variacao['receita'], 'pitch_semitons': variacao['pitch_semitons'],
            'filtro': variacao['filtro'], 'corte_hz': variacao['corte_hz'],
            'deslocamento_s': deslocamento_s, 'ruido_arquivo': ruido_arquivo,
            'ruido_inicio_s': ruido_inicio_s, 'snr_db': variacao['snr_db'],
        }), encoding='utf-8')

        return variacao['caminho_arq'], None
    except Exception as e:
        return variacao['caminho_arq'], f"{type(e).__name__}: {e}"


def _esta_pronta(variacao: dict) -> bool:
    return all(c.exists() for c in caminhos_saida(variacao))


def gerar(plano: list) -> list:
    """Gera as variações que faltam em paralelo. Retorna a lista de erros."""
    tarefas = [v for v in plano if not _esta_pronta(v)]
    print(f"[aumento] A gerar: {len(tarefas)} | já prontas: {len(plano) - len(tarefas)} "
          f"| saída: {PATH_SAIDA_AUMENTADOS}")

    erros = []
    inicio = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futuros = [executor.submit(_processar_variacao, v, str(DS_TRAIN_PATH),
                                   str(PATH_SAIDA_AUMENTADOS)) for v in tarefas]
        for n, futuro in enumerate(as_completed(futuros), 1):
            caminho_arq, erro = futuro.result()
            if erro is not None:
                erros.append((caminho_arq, erro))
            sys.stdout.write(_barra_progresso(n, len(tarefas)))
            sys.stdout.flush()
    print(f"\n[aumento] Finalizado em {time.time() - inicio:.1f}s | falhas: {len(erros)}")
    return erros


# ============================ SAÍDAS ============================

def montar_catalogo(plano: list) -> pd.DataFrame:
    """Catálogo com os parâmetros efetivamente usados (JSON de cada variação)."""
    linhas = [json.loads(caminhos_saida(v)[1].read_text(encoding='utf-8')) for v in plano]
    colunas = ['caminho_arq', 'rotulo', 'origem', 'variante', 'receita', 'pitch_semitons', 'filtro',
               'corte_hz', 'deslocamento_s', 'ruido_arquivo', 'ruido_inicio_s', 'snr_db']
    return pd.DataFrame(linhas)[colunas].sort_values('caminho_arq').reset_index(drop=True)


def escrever_resumo(plano: list, caminho: Path, csv_treino: Path = CSV_TREINO):
    """Originais e variações por classe, e contagem por receita."""
    originais = pd.read_csv(csv_treino, usecols=['primary_label'], dtype=str)['primary_label'].value_counts()
    df = pd.DataFrame(plano)
    variacoes = df['rotulo'].value_counts()
    tabela = pd.DataFrame({'originais': originais[variacoes.index], 'variacoes': variacoes})
    tabela['total'] = tabela['originais'] + tabela['variacoes']
    tabela = tabela.sort_values('originais')

    linhas = [
        "# Áudios aumentados das classes raras\n",
        f"- Classes aumentadas: **{len(tabela)}** | variações: **{len(df)}**",
        f"- Alvo: {ALVO_POR_CLASSE} áudios por classe, no máximo {MAX_VARIACOES_POR_ORIGINAL} "
        "variações por original",
        "- Por receita: " + ", ".join(f"{r}: {n}" for r, n in df['receita'].value_counts().items()),
        "\n| Classe | Originais | Variações | Total |", "|---|---|---|---|",
    ]
    linhas += [f"| {r} | {t.originais} | {t.variacoes} | {t.total} |" for r, t in tabela.iterrows()]
    caminho.write_text("\n".join(linhas) + "\n", encoding='utf-8')


def imprimir_plano(plano: list):
    df = pd.DataFrame(plano)
    por_origem = df['origem'].value_counts()
    print(f"[aumento] Classes aumentadas: {df['rotulo'].nunique()} | variações: {len(df)} | "
          f"máx. por original: {por_origem.max()}")
    print(f"[aumento] Por receita: {df['receita'].value_counts().to_dict()}")


# ============================ MAIN ============================

def rodar(args):
    if args.dry_run:
        plano = planejar_variacoes(banco=None)
        imprimir_plano(plano)
        if args.saida_catalogo:
            colunas = ['caminho_arq', 'rotulo', 'origem', 'variante', 'receita', 'pitch_semitons',
                       'filtro', 'corte_hz', 'snr_db']
            pd.DataFrame(plano)[colunas].to_csv(args.saida_catalogo, index=False)
            print(f"[aumento] Plano: {args.saida_catalogo}")
        return

    plano = planejar_variacoes(listar_banco_ruido())
    imprimir_plano(plano)

    ausentes = [v['arquivo_original'] for v in plano if not (DS_TRAIN_PATH / v['arquivo_original']).exists()]
    if ausentes:
        print(f"[ERRO] {len(set(ausentes))} áudio(s) ausente(s) em {DS_TRAIN_PATH}: {sorted(set(ausentes))[:10]}")
        sys.exit(1)

    # --amostras: espalha as variações pelo plano, para ver classes e receitas diferentes.
    if args.amostras:
        indices = np.linspace(0, len(plano) - 1, min(args.amostras, len(plano))).astype(int)
        plano = [plano[i] for i in indices]

    erros = gerar(plano)
    if erros:
        for caminho_arq, erro in erros[:20]:
            print(f"  - {caminho_arq}: {erro}")
        print("[ERRO] Há variações com falha: catálogo não gravado. Corrija e rode de novo "
              "(as prontas são reaproveitadas).")
        sys.exit(1)

    PATH_ROTULOS_AUMENTADOS.mkdir(parents=True, exist_ok=True)
    nome_catalogo = NOME_CATALOGO_AMOSTRAS if args.amostras else NOME_CATALOGO
    montar_catalogo(plano).to_csv(PATH_ROTULOS_AUMENTADOS / nome_catalogo, index=False)
    if not args.amostras:
        escrever_resumo(plano, PATH_ROTULOS_AUMENTADOS / NOME_RESUMO)
    print(f"[aumento] Catálogo: {PATH_ROTULOS_AUMENTADOS / nome_catalogo}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    helpers.MODO_NAO_BLOQUEANTE = True

    parser = argparse.ArgumentParser(description="Gera os áudios aumentados das classes raras.")
    parser.add_argument('--dry-run', action='store_true', help='Só planeja, sem ler nem gerar áudio.')
    parser.add_argument('--saida-catalogo', type=Path, default=None,
                        help='Com --dry-run: CSV onde gravar o plano.')
    parser.add_argument('--amostras', type=int, default=None,
                        help='Gera só N variações espalhadas pelo plano (conferência).')
    rodar(parser.parse_args())
