"""Cache dos embeddings do professor (rodado uma vez; nunca a cada época).

Gera saidas/cache/<professor>/<fonte>.npz com:
    caminho [N] (str), inicio [N] (amostras a 32 kHz), emb [N, D] float16

Fontes: focal (até DESTILACAO['janelas_por_focal'] janelas de 5 s por áudio),
lss (janelas rotuladas) e uss (soundscapes sem rótulo, 12 janelas/arquivo).

    python -m lider_comp.extrair_embeddings --professor perch --perch <pasta|onnx> --fontes focal lss uss
    python -m lider_comp.extrair_embeddings --professor protopnet --device cuda --fontes focal uss
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

from . import audio, dados, professores
from . import config as C


def janelas_focal(df, max_janelas, workers=C.N_WORKERS):
    cams = list(df['caminho'])
    duracoes = _paralelo(audio.info_duracao, cams, workers)
    itens = []
    for cam, d in zip(cams, duracoes):
        n = max(1, min(max_janelas, int(np.ceil(d / C.AMOSTRAS))))
        itens += [(cam, k * C.AMOSTRAS) for k in range(n)]
    return itens


def janelas_soundscape(caminhos, workers=C.N_WORKERS):
    cams = list(caminhos)
    duracoes = _paralelo(audio.info_duracao, cams, workers)
    itens = []
    for cam, d in zip(cams, duracoes):
        n = max(1, int(round(d / C.AMOSTRAS)))
        itens += [(cam, k * C.AMOSTRAS) for k in range(n)]
    return itens


def _carregar(item):
    cam, ini = item
    return audio.normalizar_absmax(audio.ler(cam, ini, C.AMOSTRAS))


def extrair(prof, itens, saida, batch, workers, total_real=None, mapa=None):
    """Salva emb e, se `mapa` (Perch), também os logits nativos nas 234 classes
    (`logits_comp`, NaN onde o Perch não tem a espécie) para o rank blending."""
    embs, logs = [], []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i in tqdm(range(0, len(itens), batch), desc=saida.stem, mininterval=30):
            lote = np.stack(list(ex.map(_carregar, itens[i:i + batch])))
            emb, lg = prof(lote)
            embs.append(emb.astype(np.float16))
            if mapa is not None and lg is not None:
                idx, cob = mapa
                lc = np.full((len(lg), len(idx)), np.nan, np.float32)
                lc[:, cob] = lg[:, idx[cob]]
                logs.append(lc.astype(np.float16))
    dt = time.time() - t0
    saida.parent.mkdir(parents=True, exist_ok=True)
    extra = {'logits_comp': np.concatenate(logs)} if logs else {}
    np.savez(saida, caminho=np.array([str(c) for c, _ in itens], dtype=str),
             inicio=np.array([s for _, s in itens], np.int64), emb=np.concatenate(embs), **extra)
    print(f'{saida}: {len(itens)} janelas, dim {embs[0].shape[1]}, {dt / len(itens) * 1000:.1f} ms/janela',
          flush=True)
    if total_real:
        print(f'  estimativa para as {total_real} janelas da fonte: {dt / len(itens) * total_real / 3600:.1f} h')


def _paralelo(func, itens, workers):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(func, itens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--professor', choices=['perch', 'protopnet'], default='perch')
    ap.add_argument('--perch', help='pasta do SavedModel ou .onnx do Perch v2')
    ap.add_argument('--provider', default='CPUExecutionProvider')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--fontes', nargs='+', default=['focal', 'lss', 'uss'])
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=C.N_WORKERS)
    ap.add_argument('--max-janelas', type=int, default=None,
                    help='piloto: extrai só N janelas por fonte (salva <fonte>_piloto.npz) e estima o tempo total')
    ap.add_argument('--refazer', action='store_true', help='refaz fontes cujo .npz já existe')
    a = ap.parse_args()

    prof = professores.carregar(a.professor, a.perch, a.device, a.provider)
    mapa = None
    if a.professor == 'perch':
        try:
            from .perch_nativo import mapear
            mapa = mapear(prof.rotulos())
            print(f'Perch nativo: {mapa[1].sum()}/{len(mapa[0])} classes da competição (writeup: 203)')
        except FileNotFoundError as e:
            print(f'aviso: {e}; logits nativos não serão salvos')
    for fonte in a.fontes:
        nome = f'{fonte}_piloto.npz' if a.max_janelas else f'{fonte}.npz'
        saida = C.CACHE / a.professor / nome
        if saida.exists() and not a.refazer and not a.max_janelas:
            print(f'{saida} já existe: pulando (use --refazer)')
            continue
        if fonte == 'focal':
            itens = janelas_focal(dados.focais(), C.DESTILACAO['janelas_por_focal'], a.workers)
        elif fonte == 'lss':
            df = dados.lss()
            itens = list(zip(df['caminho'], (df['inicio'] * C.SR).astype(int)))
        else:
            itens = janelas_soundscape(dados.uss()['caminho'], a.workers)
        total = len(itens)
        if a.max_janelas:
            sel = np.random.default_rng(C.SEED).permutation(total)[:a.max_janelas]
            itens = [itens[i] for i in sorted(sel)]
        extrair(prof, itens, saida, a.batch, a.workers, total if a.max_janelas else None, mapa)


if __name__ == '__main__':
    main()
