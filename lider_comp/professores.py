"""Professores da destilação e do blending: Perch v2 e AudioProtoPNet-5-BirdSet-XCL.

Ambos recebem waveform de 5 s a 32 kHz e devolvem (embedding, logits).

Perch v2 — Kaggle Models "google/bird-vocalization-classifier/tensorFlow2/perch_v2"
(SavedModel TF) ou uma exportação ONNX. Embedding de 1536 dims; logits nas
~15 mil classes do Perch (lista em assets/labels.csv do modelo).

AudioProtoPNet — Hugging Face "DBD-research-group/AudioProtoPNet-5-BirdSet-XCL"
(trust_remote_code). O writeup usa um modelo destilado dele, no lugar do Perch,
para dar diversidade ao ensemble.
"""
from pathlib import Path

import numpy as np

DIM_PERCH = 1536


def _escolher_saidas(saidas, dim_emb=DIM_PERCH):
    """Separa embedding e logits pelos formatos das saídas (nomes variam entre exportações)."""
    emb = logit = None
    for v in saidas:
        v = np.asarray(v)
        if v.ndim == 2 and v.shape[1] == dim_emb and emb is None:
            emb = v
        elif v.ndim == 2 and v.shape[1] > 5000 and logit is None:
            logit = v
    if emb is None:
        raise RuntimeError(f'embedding de {dim_emb} dims não encontrado nas saídas: '
                           f'{[np.asarray(v).shape for v in saidas]}')
    return emb, logit


class PerchV2:
    """Perch v2 congelado. `caminho` = pasta do SavedModel ou arquivo .onnx."""

    def __init__(self, caminho, provider='CPUExecutionProvider'):
        self.caminho = Path(caminho)
        if self.caminho.suffix == '.onnx':
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(self.caminho), providers=[provider])
            self.entrada = self.sess.get_inputs()[0].name
            self.modo = 'onnx'
        else:
            import tensorflow as tf
            self.tf = tf
            self.m = tf.saved_model.load(str(self.caminho))
            self.modo = 'tf'

    def rotulos(self):
        """Nomes das classes do Perch (para mapear logits nativos -> classes da competição)."""
        import pandas as pd
        base = self.caminho if self.caminho.is_dir() else self.caminho.parent
        for cand in [base / 'assets' / 'labels.csv', base / 'labels.csv']:
            if cand.exists():
                df = pd.read_csv(cand)
                return df.iloc[:, 0].astype(str).tolist()
        raise FileNotFoundError('labels.csv do Perch não encontrado; passe o arquivo ao lado do modelo')

    def __call__(self, wave):
        """wave: [B, 160000] float32 -> (emb [B, 1536], logits [B, n_perch] ou None)."""
        wave = np.asarray(wave, np.float32)
        if self.modo == 'onnx':
            return _escolher_saidas(self.sess.run(None, {self.entrada: wave}))
        x = self.tf.constant(wave)
        if hasattr(self.m, 'infer_tf'):
            out = self.m.infer_tf(x)
        else:
            out = self.m.signatures['serving_default'](inputs=x)
        if isinstance(out, dict) and 'embedding' in out:
            emb = out['embedding'].numpy()
            log = out['label'].numpy() if 'label' in out else None
            return emb, log
        return _escolher_saidas([v.numpy() for v in (out.values() if isinstance(out, dict) else out)])


class AudioProtoPNet:
    """AudioProtoPNet-5-BirdSet-XCL como extrator de embedding (média das features finais).

    A API do código remoto pode mudar entre versões: se `embedding` vier vazio,
    inspecione `self.modelo` e ajuste `_hook_alvo`.
    """

    NOME = 'DBD-research-group/AudioProtoPNet-5-BirdSet-XCL'

    def __init__(self, device='cpu'):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForSequenceClassification
        self.torch = torch
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(self.NOME, trust_remote_code=True)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(
            self.NOME, trust_remote_code=True).to(device).eval()
        self._feat = None
        alvo = self._hook_alvo()
        alvo.register_forward_hook(lambda m, i, o: setattr(self, '_feat', o))

    def _hook_alvo(self):
        m = self.modelo
        for nome in ['backbone', 'model.backbone', 'encoder', 'model.encoder']:
            obj = m
            try:
                for p in nome.split('.'):
                    obj = getattr(obj, p)
                return obj
            except AttributeError:
                continue
        raise AttributeError('não achei o backbone do AudioProtoPNet; ajuste _hook_alvo()')

    def __call__(self, wave):
        torch = self.torch
        with torch.no_grad():
            x = self.fe(list(np.asarray(wave, np.float32)), return_tensors='pt')
            x = x['input_values'] if hasattr(x, 'keys') and 'input_values' in x else x
            out = self.modelo(x.to(self.device))
            f = self._feat
            f = f[0] if isinstance(f, (tuple, list)) else f
            f = getattr(f, 'last_hidden_state', f)
            emb = f.flatten(2).mean(-1) if f.ndim > 2 else f
            logits = out.logits if hasattr(out, 'logits') else out
        return emb.float().cpu().numpy(), logits.float().cpu().numpy()


def carregar(nome, caminho=None, device='cpu', provider='CPUExecutionProvider'):
    if nome == 'perch':
        if caminho is None:
            raise ValueError('passe --perch com a pasta do SavedModel ou o .onnx do Perch v2')
        return PerchV2(caminho, provider)
    if nome == 'protopnet':
        return AudioProtoPNet(device)
    raise ValueError(nome)
