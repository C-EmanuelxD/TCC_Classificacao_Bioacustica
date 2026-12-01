import math
import random
import time

import numpy as np
import torch


def fixar_semente(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def one_cycle(opt, lr, passos):
    """[writeup] scheduler one-cycle com anelamento cosseno (passo por atualização)."""
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, passos),
                                               pct_start=0.1, anneal_strategy='cos')


class Otimizador:
    """AdamW + one-cycle + AMP + acumulação de gradiente.

    Com `acumular=N`, o batch efetivo é batch × N (ex.: 32 × 2 = 64 [writeup]) quando a
    VRAM não comporta o batch inteiro. Cada época faz ceil(lotes / N) atualizações.
    """

    def __init__(self, modelo, lr, weight_decay, lotes_por_epoca, epocas, acumular=1, amp=True):
        self.opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
        self.acumular = max(1, acumular)
        self.sch = one_cycle(self.opt, lr, epocas * math.ceil(lotes_por_epoca / self.acumular))
        self.scaler = torch.amp.GradScaler(enabled=amp)
        self.pendentes = 0

    def passo(self, loss):
        self.scaler.scale(loss / self.acumular).backward()
        self.pendentes += 1
        if self.pendentes == self.acumular:
            self._atualizar()

    def _atualizar(self):
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        self.sch.step()
        self.pendentes = 0

    def fim_epoca(self):
        if self.pendentes:
            self._atualizar()


class Cronometro:
    """Tempo da época e pico de VRAM (para dimensionar batch/acumulação na VPS)."""

    def __init__(self, device):
        self.cuda = str(device).startswith('cuda') and torch.cuda.is_available()

    def iniciar(self):
        self.t = time.time()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def resumo(self):
        s = f'{(time.time() - self.t) / 60:.1f} min'
        if self.cuda:
            s += f', VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB'
        return s
