"""Fase 1 — destilação de embeddings no backbone CNN [writeup].

Backbone + projeção linear imitam o embedding cru do professor (Perch v2; num
dos modelos, AudioProtoPNet) com perda de cosseno. Dados: focais + soundscapes.
11 épocas, lr 5e-4, AdamW, one-cycle cosseno, batch 64, MixUp p 0,5.

Re-destile para cada modelo do ensemble, mesmo com o mesmo backbone: sementes
diferentes dão diversidade [writeup].

    python -m lider_comp.treino_destilacao --backbone nfnet --professor perch --seed 1 \
        --saida saidas/modelos/nfnet_s1/destilacao.pt
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import audio
from . import config as C
from .modelo import EstudanteDestilacao, perda_cosseno, salvar
from .utils import Cronometro, Otimizador, fixar_semente


class DatasetEmb(Dataset):
    def __init__(self, caminhos, inicios, embs):
        self.c, self.i, self.e = caminhos, inicios, embs

    def __len__(self):
        return len(self.c)

    def __getitem__(self, k):
        x = audio.normalizar_absmax(audio.ler(self.c[k], int(self.i[k]), C.AMOSTRAS))
        return torch.from_numpy(x), torch.from_numpy(self.e[k].astype(np.float32))


def mixup(x, e, p, rng):
    """MixUp de waveform. [escolha] alvo = mistura dos embeddings normalizados, com o
    mesmo λ (o writeup não diz como o alvo da mistura é formado)."""
    if rng.random() >= p:
        return x, e
    perm = torch.randperm(len(x))
    lam = float(rng.beta(1.0, 1.0))
    en = torch.nn.functional.normalize(e, dim=-1)
    xm = lam * x + (1 - lam) * x[perm]
    xm = xm / xm.abs().amax(1, keepdim=True).clamp_min(1e-8)
    return xm, lam * en + (1 - lam) * en[perm]


def carregar_cache(professor, fontes):
    cs, ins, es = [], [], []
    for f in fontes:
        z = np.load(C.CACHE / professor / f'{f}.npz', allow_pickle=True)
        cs.append(z['caminho'].astype(str)); ins.append(z['inicio']); es.append(z['emb'])
    return np.concatenate(cs), np.concatenate(ins), np.concatenate(es)


def main():
    H = C.DESTILACAO
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='nfnet')
    ap.add_argument('--perfil', choices=list(C.PERFIS_MEL), help='padrão: o do backbone')
    ap.add_argument('--professor', default='perch', choices=['perch', 'protopnet'])
    ap.add_argument('--fontes', nargs='+', default=['focal', 'lss', 'uss'])
    ap.add_argument('--epocas', type=int, default=H['epocas'])
    ap.add_argument('--lr', type=float, default=H['lr'])
    ap.add_argument('--batch', type=int, default=H['batch'])
    ap.add_argument('--acumular', type=int, default=1, help='acumulação de gradiente (batch efetivo = batch x N)')
    ap.add_argument('--seed', type=int, default=C.SEED)
    ap.add_argument('--workers', type=int, default=C.N_WORKERS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--sem-pretrained', action='store_true')
    ap.add_argument('--max-amostras', type=int, default=None, help='teste de fumaça')
    ap.add_argument('--saida', type=Path, required=True)
    a = ap.parse_args()
    fixar_semente(a.seed)
    rng = np.random.default_rng(a.seed)

    cam, ini, emb = carregar_cache(a.professor, a.fontes)
    ordem = rng.permutation(len(cam))[:a.max_amostras]
    n_val = max(1, int(0.02 * len(ordem)))
    val, tr = ordem[:n_val], ordem[n_val:]
    dl_tr = DataLoader(DatasetEmb(cam[tr], ini[tr], emb[tr]), a.batch, shuffle=True,
                       num_workers=a.workers, drop_last=True, pin_memory=True)
    dl_val = DataLoader(DatasetEmb(cam[val], ini[val], emb[val]), a.batch, num_workers=a.workers)

    m = EstudanteDestilacao(a.backbone, emb.shape[1], a.perfil, not a.sem_pretrained).to(a.device)
    amp = a.device == 'cuda'
    otim = Otimizador(m, a.lr, H['weight_decay'], len(dl_tr), a.epocas, a.acumular, amp)
    crono = Cronometro(a.device)
    print(f'{len(tr)} janelas de treino; batch {a.batch} x {a.acumular} = {a.batch * a.acumular}')
    melhor = math.inf
    for ep in range(a.epocas):
        m.train()
        crono.iniciar()
        tot = 0.0
        for x, e in tqdm(dl_tr, desc=f'destilacao ep {ep + 1}', mininterval=30):
            x, e = mixup(x, e, H['p_mixup'], rng)
            x, e = x.to(a.device, non_blocking=True), e.to(a.device, non_blocking=True)
            with torch.autocast(a.device, enabled=amp):
                loss = perda_cosseno(m(x), e)
            otim.passo(loss)
            tot += loss.item()
        otim.fim_epoca()
        m.eval()
        with torch.no_grad(), torch.autocast(a.device, enabled=amp):
            lv = np.mean([perda_cosseno(m(x.to(a.device)), e.to(a.device)).item() for x, e in dl_val])
        print(f'ep {ep + 1}: treino {tot / len(dl_tr):.4f}  val {lv:.4f} (1 - cosseno)  [{crono.resumo()}]',
              flush=True)
        if lv < melhor:
            melhor = lv
            salvar(m, a.saida, professor=a.professor, epoca=ep + 1, val=lv, seed=a.seed)
    print(f'melhor 1 - cosseno de validacao: {melhor:.4f} -> {a.saida}')


if __name__ == '__main__':
    main()
