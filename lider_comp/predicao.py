"""Predição por janela de 5 s em soundscapes inteiros, com ensemble mascarado e delta TTA.

Ensemble: cada modelo só contribui nas colunas da submissão que cobre
(`mapa` do checkpoint). Gênero: o valor do gênero vai para todas as suas
espécies; especialista estendido: só para as espécies Amphibia/Insecta da
competição [writeup]. Coluna sem nenhum modelo fica com 0.

Delta TTA [writeup, só SED]: os quadros (atenção e classe) das janelas
consecutivas do arquivo são concatenados; o attention pooling é refeito com a
janela de 5 s deslocada de -d, 0 e +d quadros e fica o máximo.
"""
import numpy as np
import torch

from . import audio
from . import config as C
from .modelo import carregar_modelo


def _pool_deslocado(att, cla, T, d):
    """att, cla: [N, K, T] -> probabilidade por janela com pooling deslocado; máx. em {-d, 0, +d}."""
    N, K, _ = att.shape
    A = att.permute(1, 0, 2).reshape(K, N * T)
    L = cla.permute(1, 0, 2).reshape(K, N * T)
    saidas = []
    for s in sorted({-d, 0, d}):
        ps = []
        for j in range(N):
            a0, a1 = max(0, j * T + s), min(N * T, j * T + T + s)
            w = torch.softmax(A[:, a0:a1], dim=-1)
            ps.append((w * L[:, a0:a1]).sum(-1))
        saidas.append(torch.stack(ps))                       # [N, K] logits
    return torch.stack(saidas).amax(0)


class Preditor:
    def __init__(self, checkpoints, device='cpu', delta_tta=C.POS_FT['delta_tta_quadros']):
        self.device, self.delta = device, delta_tta
        self.modelos = [carregar_modelo(ck, device) for ck in checkpoints]
        self.K = len(self.modelos[0][1]['classes'])

    @torch.no_grad()
    def _logits(self, m, ck, jan, batch=16):
        usar_tta = self.delta and ck['cabeca'] == 'sed'
        atts, clas, lgs = [], [], []
        for i in range(0, len(jan), batch):
            x = torch.from_numpy(np.stack([audio.normalizar_absmax(j) for j in jan[i:i + batch]])).to(self.device)
            with torch.autocast(self.device, enabled=self.device == 'cuda'):
                if usar_tta:
                    a, c = m.quadros(x)
                    atts.append(a.float().cpu()); clas.append(c.float().cpu())
                else:
                    lgs.append(m(x).float().cpu())
        if usar_tta:
            att, cla = torch.cat(atts), torch.cat(clas)
            return _pool_deslocado(att, cla, att.shape[-1], self.delta)
        return torch.cat(lgs)

    def prever_janelas(self, jan, por_modelo=False):
        """-> probs [N, K] (média mascarada); com por_modelo, também a lista por modelo."""
        soma = np.zeros((len(jan), self.K), np.float32)
        cont = np.zeros(self.K, np.float32)
        individuais = []
        for m, ck in self.modelos:
            p = torch.softmax(self._logits(m, ck, jan), dim=1).numpy()
            mapa = np.asarray(ck['mapa'])
            ok = mapa >= 0
            full = np.zeros((len(jan), self.K), np.float32)
            full[:, ok] = p[:, mapa[ok]]
            soma += full
            cont += ok
            individuais.append((full, ok))
        out = soma / np.maximum(cont, 1)
        return (out, individuais) if por_modelo else out

    def prever_arquivo(self, caminho):
        jan, ini = audio.janelas_arquivo(caminho)
        return self.prever_janelas(jan), ini
