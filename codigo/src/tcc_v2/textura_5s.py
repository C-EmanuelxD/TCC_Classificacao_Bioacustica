"""
TCC v2, passo 7: textura LPQ + RLBP por janela de 5 s, no mel do vencedor e com banda cheia.

Correções do pipeline clássico antigo aplicadas aqui:
  T1  banda cheia 0–16 kHz (antes: Butterworth 300–6000 Hz, que corta os insetos);
  T2  janelas de 5 s alinhadas às do cache do Perch (antes: 40 s com np.tile + resize);
  T3  mel do vencedor: 32 kHz, abs-max, n_fft 2048, magnitude (power 1), 128 mels × 384
      quadros (hop 417), em dB com faixa de 80 dB (config do lider) -> uint8.
Sem HPSS/ROI (custo; o vencedor não usa).

Descritor por janela: o mel é dividido em 4 FAIXAS de frequência (32 mels cada) e cada faixa
recebe LPQ (256) + RLBP (26) de src/extracao/lpq_rlbp.py (GPU via torch) -> 4 × 282 = 1128.
As faixas preservam a informação de frequência que histogramas globais perdem.

Janelas (mesmas chaves do cache do Perch, para casar com o embedding no CP_precoce):
  focal : até N_JANELAS_FOCAL por arquivo, espaçadas, entre as janelas do focal.npz;
  lss   : as 739;
  uss   : as --pl-top janelas de maior peso do PL (opcional).

Saída: dataset_extracao/textura_5s/<conjunto>.npz com caminho, filename, inicio_s, chave, X.
Retomável: grava partes em dataset_extracao/textura_5s/partes/<conjunto>/ e pula as prontas.

Uso:
    python src/tcc_v2/textura_5s.py --conjunto focal --n-labels 10     # piloto (tempo)
    python src/tcc_v2/textura_5s.py --conjunto lss
    nohup python src/tcc_v2/textura_5s.py --conjunto focal > textura_focal.log 2>&1 &
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import torch

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO
from extracao import lpq_rlbp
from tcc_v2 import dados_v2, lider

# ============================ PARÂMETROS ============================

N_JANELAS_FOCAL = 3
N_FAIXAS = 4
LOTE = 256                 # janelas por lote na GPU
JANELAS_POR_PARTE = 4096   # janelas por arquivo de parte (retomada)
MAX_WORKERS = 16           # leitura de áudio
DIR_SAIDA = RAIZ_REPO / 'dataset_extracao' / 'textura_5s'
DIM_FAIXA = lpq_rlbp.LPQ_N_BINS + lpq_rlbp.RLBP_N_BINS


# ============================ JANELAS ============================

def listar_janelas(conjunto: str, n_labels: int = None, pl_top: int = 20000) -> dict:
    """Chaves (caminho, inicio_amostras) a extrair, na mesma grade do cache do Perch."""
    if conjunto == 'lss':
        c = dados_v2.carregar_cache('lss')
    elif conjunto == 'uss':
        pl = dados_v2.carregar_pl(3, top=pl_top)
        c = {'caminho': pl['caminho'], 'inicio_s': pl['inicio_s'], 'filename': pl['filename']}
    else:
        c = dados_v2.carregar_cache('focal')
        chave = np.array(c['chave'])
        if n_labels:
            rotulos = sorted({k.split('/')[0] for k in chave})[:n_labels]
            m = np.isin([k.split('/')[0] for k in chave], rotulos)
            c = {k: (np.asarray(v)[m] if k != 'X' else None) for k, v in c.items()}
            chave = chave[m]
        sel = []
        ordem = np.lexsort((c['inicio_s'], chave))
        inicio = 0
        for i in range(1, len(ordem) + 1):
            if i == len(ordem) or chave[ordem[i]] != chave[ordem[inicio]]:
                grupo = ordem[inicio:i]
                pos = np.unique(np.linspace(0, len(grupo) - 1, min(N_JANELAS_FOCAL, len(grupo))).round().astype(int))
                sel.extend(grupo[pos])
                inicio = i
        sel = np.array(sorted(sel))
        c = {'caminho': np.asarray(c['caminho'])[sel], 'inicio_s': np.asarray(c['inicio_s'])[sel],
             'filename': np.asarray(c['filename'])[sel]}
    caminho = np.asarray(c['caminho']).astype(str)
    ini = np.asarray(c['inicio_s']).astype(np.int64)
    if conjunto == 'focal':
        chave = np.array([dados_v2.chave_focal(p) for p in caminho])
    else:
        chave = np.array([f'{Path(p).name}|{s}' for p, s in zip(caminho, ini)])
    return {'caminho': caminho, 'inicio_s': ini, 'filename': np.array([Path(p).name for p in caminho]),
            'chave': chave, 'focal': conjunto == 'focal'}


# ============================ ÁUDIO -> MEL uint8 ============================

class MelUint8:
    """Mel do lider (mesmo filterbank/STFT do FrontendMel), em dB com 80 dB de faixa -> uint8."""

    def __init__(self, device):
        cfg = lider.cfg()
        self.cfg = cfg
        self.fm = lider.importar('audio').FrontendMel(cfg.PERFIL_PADRAO).to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, ondas: np.ndarray) -> np.ndarray:
        C = self.cfg
        x = torch.from_numpy(ondas).to(self.device)
        spec = torch.stft(x, C.N_FFT, self.fm.hop, window=self.fm.janela, center=True,
                          return_complex=True).abs() ** C.POWER
        mel = torch.clamp(self.fm.fb @ spec, min=1e-10)
        s = (20 if C.POWER == 1 else 10) * torch.log10(mel)
        topo = s.amax(dim=(1, 2), keepdim=True)
        s = torch.clamp(s, min=topo - C.TOP_DB)
        u8 = ((s - (topo - C.TOP_DB)) / C.TOP_DB * 255).round().clamp(0, 255).to(torch.uint8)
        return u8.cpu().numpy()                         # (B, 128, 384)


def ler_janela(args):
    caminho, ini_s, focal = args
    audio = lider.importar('audio')
    C = lider.cfg()
    if focal:
        k = int(ini_s * C.SR // C.AMOSTRAS)
        onda, _ = audio.recorte_focal(caminho, None, k=k)   # mesma janela do cache (tile se curto)
    else:
        onda = audio.normalizar_absmax(audio.ler(caminho, int(ini_s) * C.SR, C.AMOSTRAS))
    return onda.astype(np.float32)


def descritor(mel_u8: np.ndarray) -> np.ndarray:
    """(B, 128, 384) uint8 -> (B, 1128): LPQ+RLBP em 4 faixas de 32 mels."""
    h = mel_u8.shape[1] // N_FAIXAS
    blocos = []
    for f in range(N_FAIXAS):
        faixa = [m[f * h:(f + 1) * h] for m in mel_u8]
        blocos.append(lpq_rlbp.extrair_lpq_lote(faixa))
        blocos.append(lpq_rlbp.extrair_rlbp_lote(faixa))
    return np.concatenate(blocos, axis=1).astype(np.float32)


# ============================ EXTRAÇÃO ============================

def extrair(conjunto: str, n_labels: int = None, pl_top: int = 20000) -> Path:
    jan = listar_janelas(conjunto, n_labels, pl_top)
    n = len(jan['caminho'])
    nome = conjunto if not n_labels else f'{conjunto}_piloto{n_labels}'
    dir_partes = DIR_SAIDA / 'partes' / nome
    dir_partes.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mel = MelUint8(device)
    n_partes = int(np.ceil(n / JANELAS_POR_PARTE))
    print(f"[textura_5s] {nome}: {n:,} janelas em {n_partes} partes | {device} | dim {N_FAIXAS * DIM_FAIXA}")

    t_ini, feitas = time.time(), 0
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        for p in range(n_partes):
            arq = dir_partes / f'{p:05d}.npy'
            if arq.exists():
                continue
            a, b = p * JANELAS_POR_PARTE, min(n, (p + 1) * JANELAS_POR_PARTE)
            args = [(jan['caminho'][i], int(jan['inicio_s'][i]), jan['focal']) for i in range(a, b)]
            X = []
            for i in range(0, len(args), LOTE):
                ondas = np.stack(list(pool.map(ler_janela, args[i:i + LOTE])))
                X.append(descritor(mel(ondas)))
            np.save(arq, np.concatenate(X))
            feitas += b - a
            dt = time.time() - t_ini
            resta = sum(1 for q in range(p + 1, n_partes) if not (dir_partes / f'{q:05d}.npy').exists())
            print(f"[textura_5s] parte {p + 1}/{n_partes}: {dt / feitas * 1000:.1f} ms/janela | "
                  f"restam ~{resta * JANELAS_POR_PARTE * dt / feitas / 3600:.2f} h", flush=True)

    X = np.concatenate([np.load(dir_partes / f'{p:05d}.npy') for p in range(n_partes)])
    saida = DIR_SAIDA / f'{nome}.npz'
    np.savez_compressed(saida, caminho=jan['caminho'], filename=jan['filename'],
                        inicio_s=jan['inicio_s'], chave=jan['chave'], X=X)
    if feitas:
        seg = (time.time() - t_ini) / feitas
        print(f"[textura_5s] {saida}: {X.shape} | {seg * 1000:.1f} ms/janela")
        if n_labels:
            tot = len(listar_janelas(conjunto)['caminho'])
            print(f"[textura_5s] estimativa {conjunto} completo: {tot:,} janelas ≈ {tot * seg / 3600:.2f} h")
    return saida


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Textura LPQ+RLBP em janelas de 5 s (TCC v2).')
    ap.add_argument('--conjunto', choices=('focal', 'lss', 'uss'), required=True)
    ap.add_argument('--n-labels', type=int, default=None, help='piloto: só as N primeiras classes')
    ap.add_argument('--pl-top', type=int, default=20000, help='uss: janelas de maior peso do PL')
    a = ap.parse_args()
    extrair(a.conjunto, a.n_labels, a.pl_top)
