"""Pseudo-rótulos suaves de USS para o Noisy Student [writeup].

O professor (ensemble da iteração anterior, com pós-processamento opcional)
prediz todas as janelas de 5 s dos soundscapes sem rótulo. Guardamos as
probabilidades nas 234 classes (float16); power transform, máscara do Site 22
e teto da soma são aplicados no treino (treino_supervisionado.FontePL).

Peso de amostragem = soma, sobre as classes, do máximo da classe no arquivo,
dividido entre as janelas do arquivo.

    python -m lider_comp.gerar_pseudo_rotulos --checkpoints saidas/modelos/*/sup.pt --saida saidas/pl/iter1
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from . import dados, divisoes
from . import config as C
from .pos_processamento import PosProcessador
from .predicao import Preditor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    ap.add_argument('--saida', type=Path, required=True)
    ap.add_argument('--sem-pos', action='store_true', help='não aplica o pós-processamento')
    ap.add_argument('--divisao', choices=['site22', 'greedy', 'nenhuma'], required=True,
                    help='o prior de site do pós-processamento usa só o LSS de treino desta divisão')
    ap.add_argument('--max-arquivos', type=int, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()

    pred = Preditor(a.checkpoints, a.device)
    # Sem isto o prior de site usaria as janelas LSS de VALIDAÇÃO (vazamento para o PL/NS).
    df_lss = dados.lss()
    valid = divisoes.carregar(a.divisao) if a.divisao != 'nenhuma' else np.zeros(len(df_lss), bool)
    pos = None if a.sem_pos else PosProcessador(df_lss[~valid])
    uss = dados.uss()
    if a.max_arquivos:
        uss = uss.head(a.max_arquivos)
    cams, inis, probs, pesos = [], [], [], []
    for cam, site in tqdm(zip(uss['caminho'], uss['site']), total=len(uss), desc='USS'):
        p, ini = pred.prever_arquivo(cam)
        if pos is not None:
            p = pos.finetuned(p, site)
        w = p.max(0).sum()
        cams += [cam] * len(p)
        inis.append((ini * C.SR).astype(np.int64))
        probs.append(p.astype(np.float16))
        pesos.append(np.full(len(p), w / len(p)))
    a.saida.mkdir(parents=True, exist_ok=True)
    np.savez(a.saida / 'pseudo_rotulos.npz', caminho=np.array(cams, dtype=str),
             inicio=np.concatenate(inis), probs=np.concatenate(probs),
             peso_janela=np.concatenate(pesos), professores=np.array([str(c) for c in a.checkpoints]))
    P = np.concatenate(probs).astype(np.float32)
    print(f'{len(P)} janelas; confiança média top-1 {P.max(1).mean():.3f}; '
          f'{len(np.unique(P.argmax(1)))} classes aparecem como top-1')


if __name__ == '__main__':
    main()
