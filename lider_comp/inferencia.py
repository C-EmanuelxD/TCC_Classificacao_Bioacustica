"""Inferência final [writeup]: ensemble fine-tuned (SED + MLP + especialistas, mascarado)
-> pós-processamento FT; Perch nativo -> pós próprio; rank blending 0,8 / 0,2.

Submissão (test_soundscapes -> submission.csv, row_id = <arquivo>_<fim em s>):
    python -m lider_comp.inferencia --checkpoints a.pt b.pt ... --perch <perch> --saida submission.csv

Validação local nas janelas LSS de uma divisão (use checkpoints treinados com a
MESMA --divisao; o score do writeup é a média de site22 e greedy):
    python -m lider_comp.inferencia --checkpoints a_site22.pt ... --validar site22 [--perch <perch>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from . import dados, divisoes, professores
from . import config as C
from .metricas import auc_macro
from .perch_nativo import PerchCache, PerchNativo
from .pos_processamento import PosProcessador, rank_blend
from .predicao import Preditor


def prever(caminhos, pred, perch, pos):
    ids, bruto, ft, pn = [], [], [], []
    for cam in tqdm(caminhos):
        site = dados.site(Path(cam).name)
        p, ini = pred.prever_arquivo(cam)
        bruto.append(p)
        ft.append(pos.finetuned(p, site) if pos else p)
        if perch is not None:
            q, _ = perch.prever_arquivo(cam)
            pn.append(pos.perch(q[:len(p)]) if pos else q[:len(p)])
        ids += [f'{Path(cam).stem}_{int(s + C.DURACAO)}' for s in ini]
    cat = lambda v: np.concatenate(v) if v else None  # noqa: E731
    return ids, cat(bruto), cat(ft), cat(pn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+', type=Path, required=True)
    ap.add_argument('--perch', help='Perch v2 (SavedModel/ONNX); omita para pular o blending')
    ap.add_argument('--provider', default='CPUExecutionProvider')
    ap.add_argument('--perch-cache', type=Path,
                    help='validação sem TensorFlow: lê os logits nativos de saidas/cache/perch/lss.npz')
    ap.add_argument('--validar', choices=list(divisoes.NOMES))
    ap.add_argument('--sem-pos', action='store_true')
    ap.add_argument('--delta-tta', type=int, default=C.POS_FT['delta_tta_quadros'], help='0 desliga')
    ap.add_argument('--saida', type=Path, default=Path('submission.csv'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()

    pred = Preditor(a.checkpoints, a.device, a.delta_tta)
    if a.perch_cache:
        perch = PerchCache(a.perch_cache)
    else:
        perch = PerchNativo(professores.PerchV2(a.perch, a.provider)) if a.perch else None
    cobertas = perch.cobertas if perch else None
    df_lss = dados.lss()

    if a.validar:
        valid = divisoes.carregar(a.validar)
        pos = None if a.sem_pos else PosProcessador(df_lss[~valid])   # priors só do treino
        df = df_lss[valid]
        ids, bruto, ft, pn = prever(sorted(df['caminho'].unique()), pred, perch, pos)
        alvo = {f'{Path(c).stem}_{int(s + C.DURACAO)}': t
                for c, s, t in zip(df['caminho'], df['inicio'], df['alvo'])}
        m = np.array([i in alvo for i in ids])
        y = np.stack([alvo[i] for i, ok in zip(ids, m) if ok])
        print(f'checkpoints: {", ".join(str(c) for c in a.checkpoints)}')
        print(f'[{a.validar}] AUC bruto        {auc_macro(y, bruto[m]):.4f}  (todas as classes)')
        print(f'[{a.validar}] AUC pós-proc.    {auc_macro(y, ft[m]):.4f}  (todas as classes)')
        if pn is None:
            return
        # Ativação: os modelos são treinados com CE/softmax, então o logit tem um deslocamento
        # livre por janela; softmax é a escolha certa e logit/sigmoide dariam o mesmo AUC entre si.
        cb = cobertas
        blend = rank_blend(ft, pn, cobertas)[m]
        print(f'--- mesmas {int(cb.sum())} classes cobertas pelo Perch (comparação justa) ---')
        print(f'[{a.validar}] AUC bruto        {auc_macro(y[:, cb], bruto[m][:, cb]):.4f}')
        print(f'[{a.validar}] AUC pós-proc.    {auc_macro(y[:, cb], ft[m][:, cb]):.4f}')
        print(f'[{a.validar}] AUC Perch nativo {auc_macro(y[:, cb], pn[m][:, cb]):.4f}')
        print(f'[{a.validar}] AUC rank blend   {auc_macro(y[:, cb], blend[:, cb]):.4f}  '
              f'(todas as classes: {auc_macro(y, blend):.4f})')
        print('--- por grupo taxonômico (FT pós | Perch, nas classes cobertas; n = classes com positivo) ---')
        grupos = dados.taxonomia()['class_name'].values
        for g in np.unique(grupos):
            cols = grupos == g
            cc = cols & cb
            n = int((y[:, cols] > 0).any(0).sum())
            print(f'  {g:10s} n={n:3d}  FT todas {auc_macro(y[:, cols], ft[m][:, cols]):.4f}  '
                  f'FT cobertas {auc_macro(y[:, cc], ft[m][:, cc]):.4f}  '
                  f'Perch {auc_macro(y[:, cc], pn[m][:, cc]):.4f}')
        return

    caminhos = sorted(str(p) for p in C.TEST_SOUNDSCAPES.glob('*.ogg'))
    if not caminhos:
        print('test_soundscapes vazio (normal fora do Kaggle): nada a submeter')
        return
    ids, _, ft, pn = prever(caminhos, pred, perch, None if a.sem_pos else PosProcessador(df_lss))
    sub = pd.DataFrame(rank_blend(ft, pn, cobertas), columns=dados.classes())
    sub.insert(0, 'row_id', ids)
    sub.to_csv(a.saida, index=False)
    print(f'{a.saida}: {len(sub)} linhas x {sub.shape[1] - 1} classes')


if __name__ == '__main__':
    main()
