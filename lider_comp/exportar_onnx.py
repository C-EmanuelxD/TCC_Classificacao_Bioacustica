"""Exporta um checkpoint para ONNX (inferência em CPU no Kaggle, com limite de tempo).

O frontend mel fica fora do grafo: o ONNX recebe o log-mel [B, 1, n_mels, quadros]
(128x384 ou 160x512, conforme o perfil do checkpoint) e devolve os logits.

    python -m lider_comp.exportar_onnx --checkpoint m.pt --saida m.onnx
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from . import config as C
from .modelo import carregar_modelo


class SemFrontend(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mel):
        f = self.m.backbone(mel)
        return self.m.cabeca(f)[0] if self.m.tipo_cabeca == 'sed' else self.m.cabeca(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--saida', type=Path, required=True)
    a = ap.parse_args()
    m, ck = carregar_modelo(a.checkpoint)
    p = C.PERFIS_MEL[ck['perfil']]
    mel = torch.randn(1, 1, p['n_mels'], C.AMOSTRAS // p['hop'] + 1)
    torch.onnx.export(SemFrontend(m).eval(), mel, str(a.saida), input_names=['mel'],
                      output_names=['logits'], dynamic_axes={'mel': {0: 'b'}, 'logits': {0: 'b'}},
                      opset_version=17, dynamo=False)
    print(f'{a.saida} exportado; entrada {tuple(mel.shape)}')


if __name__ == '__main__':
    main()
