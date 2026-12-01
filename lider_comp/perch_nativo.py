"""Perch v2 nativo [writeup]: cabeça linear do próprio Perch, sem fine-tuning, nas
classes da competição que existem no Perch (203 no writeup).

As classes do Perch são identificadas pelo nome científico; casamos com o
`scientific_name` do taxonomy.csv. As demais ficam fora do blending.
"""
import numpy as np

from . import audio, dados


def mapear(rotulos_perch):
    tx = dados.taxonomia()
    pos = {r.strip().lower(): i for i, r in enumerate(rotulos_perch)}
    idx = np.array([pos.get(str(n).strip().lower(), -1) for n in tx['scientific_name']])
    return idx, idx >= 0


class PerchCache:
    """Perch nativo lido do cache de extrair_embeddings (logits_comp), sem TensorFlow.

    Usado na validação local (fonte 'lss'): devolve as janelas pedidas pelo início."""

    def __init__(self, caminho_npz):
        z = np.load(caminho_npz, allow_pickle=True)
        if 'logits_comp' not in z:
            raise ValueError(f'{caminho_npz} não tem logits_comp; rode extrair_embeddings com o Perch')
        lg = z['logits_comp'].astype(np.float32)
        self.cobertas = ~np.isnan(lg).all(0)
        p = 1 / (1 + np.exp(-np.nan_to_num(lg, nan=-30.0)))
        self.tab = {(str(c), int(s)): v for c, s, v in zip(z['caminho'], z['inicio'], p)}
        print(f'Perch nativo (cache): {self.cobertas.sum()}/{len(self.cobertas)} classes cobertas')

    def prever_arquivo(self, caminho):
        jan, ini = audio.janelas_arquivo(caminho)
        K = len(self.cobertas)
        out = np.stack([self.tab.get((str(caminho), int(round(s * 32000))), np.zeros(K, np.float32))
                        for s in ini])
        return out, ini


class PerchNativo:
    def __init__(self, perch):
        self.perch = perch
        self.idx, self.cobertas = mapear(perch.rotulos())
        print(f'Perch nativo: {self.cobertas.sum()}/{len(self.idx)} classes cobertas (writeup: 203)')

    def prever_arquivo(self, caminho, batch=16):
        jan, ini = audio.janelas_arquivo(caminho)
        logs = []
        for i in range(0, len(jan), batch):
            _, lg = self.perch(np.stack([audio.normalizar_absmax(j) for j in jan[i:i + batch]]))
            logs.append(lg)
        lg = np.concatenate(logs)
        out = np.zeros((len(jan), len(self.idx)), np.float32)
        out[:, self.cobertas] = 1 / (1 + np.exp(-lg[:, self.idx[self.cobertas]]))
        return out, ini
