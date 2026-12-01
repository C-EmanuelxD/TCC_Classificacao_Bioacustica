"""
Gera os PNGs de fundo de campo usados no treino com --fundo-campo.

Cada PNG é um trecho de 5 s de um soundscape SEM rótulo, pelo mesmo pipeline dos
trechos avaliados. Os 66 arquivos rotulados ficam fora (listar_banco_ruido garante).
Limitações: os fundos podem conter animais, e parte vem dos mesmos locais dos arquivos
avaliados.

Roda via:  python src/soundscapes/gerar_fundos_campo.py   (raiz do repo)
"""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys

import numpy as np
import soundfile as sf

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_FUNDOS
from aumento.gerar_aumentados import listar_banco_ruido
from extracao.extracao_lote import _barra_progresso
from pre_processamento import helpers
from soundscapes.gerar_soundscapes import DURACAO_TRECHO_S, MAX_WORKERS, _processar_trecho

# ============================ PARÂMETROS ============================

# Nº de fundos a gerar.
N_FUNDOS = 3000

SEED = 42


def planejar_fundos(banco: list, n_fundos: int = N_FUNDOS, seed: int = SEED) -> list:
    """Sorteia (áudio, início em s, PNG), com inícios múltiplos de 5 s. Reprodutível."""
    rng = np.random.default_rng(seed)
    plano = []
    for indice in rng.integers(0, len(banco), n_fundos):
        caminho = banco[int(indice)]
        duracao = sf.info(caminho).duration
        inicio = int(rng.integers(0, max(1, int(duracao // DURACAO_TRECHO_S)))) * int(DURACAO_TRECHO_S)
        plano.append((caminho, inicio, str(PATH_SAIDA_FUNDOS / f"{Path(caminho).stem}__{inicio}.png")))
    # Trechos sorteados mais de uma vez viram um único PNG.
    return sorted(set(plano))


def rodar(n_fundos: int = N_FUNDOS):
    plano = planejar_fundos(listar_banco_ruido(), n_fundos)
    pendentes = [t for t in plano if not Path(t[2]).exists()]
    print(f"[fundos] Trechos únicos: {len(plano)} | a gerar: {len(pendentes)} | saída: {PATH_SAIDA_FUNDOS}")

    PATH_SAIDA_FUNDOS.mkdir(parents=True, exist_ok=True)
    erros = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futuros = [executor.submit(_processar_trecho, *t) for t in pendentes]
        for n, futuro in enumerate(as_completed(futuros), 1):
            caminho_png, erro = futuro.result()
            if erro is not None:
                erros.append((caminho_png, erro))
            sys.stdout.write(_barra_progresso(n, len(pendentes)))
            sys.stdout.flush()

    if erros:
        for caminho_png, erro in erros[:20]:
            print(f"  - {caminho_png}: {erro}")
        print(f"\n[ERRO] {len(erros)} trechos com falha. Rode de novo: os PNGs prontos são reaproveitados.")
        sys.exit(1)
    print(f"\n[fundos] Concluído: {len(plano)} PNGs em {PATH_SAIDA_FUNDOS}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    helpers.MODO_NAO_BLOQUEANTE = True

    parser = argparse.ArgumentParser(description="Gera os fundos de campo do treino.")
    parser.add_argument('--n-fundos', type=int, default=N_FUNDOS)
    rodar(parser.parse_args().n_fundos)
