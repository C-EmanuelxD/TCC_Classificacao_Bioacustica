"""
TCC v2, controle do extrator (H3c): ConvNeXt-ImageNet CONGELADA nas mesmas janelas do H3.

Pergunta: no passo E1 -> H3 mudam quatro coisas ao mesmo tempo (extrator, duração do trecho,
faixa de frequência e classificador). Este controle mantém tudo do H3 e troca SÓ o extrator:
  - janelas: exatamente as do H3 (152.198 focais e 739 de campo, chaves do cache do Perch);
  - entrada: mel do vencedor (STFT/filterbank do audio.FrontendMel, 128×384, 0–16 kHz),
    em dB com 80 dB de faixa -> [0, 1], replicado em 3 canais + normalização ImageNet
    (o mesmo tratamento de imagem do H1 da 1ª fase);
  - extrator: timm 'convnext_base' com pesos ImageNet, congelado, sem a cabeça -> 1024/janela;
  - classificador, C (escolhido só em dev), alvos, pós e fusão: os do H3 (h_perch.py).
Assim, H3c × H3 mede o efeito do extrator (ImageNet × Perch) com todo o resto igual, e
E1 -> H3c mede o efeito do novo formato de entrada e do classificador com uma CNN genérica.

Regras do TCC v2: nada é escolhido nas 262 janelas valid=True (C vem do dev no S22).

Uso (raiz do repo do TCC; caminhos locais por variável de ambiente):
    TCC_DATASET_PATH=... TCC_LIDER_PATH=.../lider_comp python src/tcc_v2/convnext_5s.py --extrair --piloto 512
    ... --extrair                 # focal + lss, retomável (partes em dataset_extracao/convnext_5s/partes)
    ... --site22 --perda hinge2   # H3c_svm (+ _pp, _pp_perch)
    ... --focal --perda hinge2    # H3c_svm no 5-fold focal
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import sys
import time

import numpy as np
import torch

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import RAIZ_REPO
from tcc_v2 import dados_v2, lider

# ============================ PARÂMETROS ============================

EXTRATOR = 'convnext_in'                 # nome usado nos arquivos de C escolhido e na descrição
MODELO_TIMM = 'convnext_base'            # o mesmo backbone do H1/H2/E1 da 1ª fase
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESVIO_IMAGENET = (0.229, 0.224, 0.225)
LOTE = 48
JANELAS_POR_PARTE = 4096
MAX_WORKERS = 8
PREFIXO_VPS = '/workspace/dataset'       # caminhos gravados nos caches (VPS)
DIR_SAIDA = RAIZ_REPO / 'dataset_extracao' / 'convnext_5s'


def caminho_local(c: str) -> str:
    raiz = os.environ.get('TCC_DATASET_PATH')
    return c.replace(PREFIXO_VPS, raiz.rstrip('/\\')) if raiz and c.startswith(PREFIXO_VPS) else c


# ============================ JANELAS ============================

def listar(conjunto: str, n_max: int = None) -> dict:
    """Mesmas janelas (caminho, inicio em amostras) do cache do Perch."""
    z = np.load(lider.saidas() / 'cache' / 'perch' / f'{conjunto}.npz')
    caminho, inicio = z['caminho'].astype(str), z['inicio'].astype(np.int64)
    if n_max:
        sel = np.random.default_rng(0).choice(len(caminho), n_max, replace=False)
        caminho, inicio = caminho[sel], inicio[sel]
    return {'caminho': caminho, 'inicio': inicio, 'focal': conjunto == 'focal'}


def ler_janela(args):
    """Igual a textura_5s.ler_janela: recorte focal alinhado ao cache (tile se curto) ou trecho LSS."""
    caminho, inicio, focal = args
    audio, C = lider.importar('audio'), lider.cfg()
    caminho = caminho_local(caminho)
    if focal:
        onda, _ = audio.recorte_focal(caminho, None, k=int(inicio // C.AMOSTRAS))
    else:
        onda = audio.normalizar_absmax(audio.ler(caminho, int(inicio), C.AMOSTRAS))
    return onda.astype(np.float32)


# ============================ EXTRATOR ============================

class ExtratorConvNeXt:
    def __init__(self, device):
        import timm
        C = lider.cfg()
        self.C, self.device = C, device
        self.fm = lider.importar('audio').FrontendMel(C.PERFIL_PADRAO).to(device)
        self.rede = timm.create_model(MODELO_TIMM, pretrained=True, num_classes=0).to(device).eval()
        self.media = torch.tensor(MEDIA_IMAGENET, device=device).view(1, 3, 1, 1)
        self.desvio = torch.tensor(DESVIO_IMAGENET, device=device).view(1, 3, 1, 1)
        self.dim = self.rede.num_features

    @torch.no_grad()
    def __call__(self, ondas: np.ndarray) -> np.ndarray:
        C = self.C
        x = torch.from_numpy(ondas).to(self.device)
        spec = torch.stft(x, C.N_FFT, self.fm.hop, window=self.fm.janela, center=True,
                          return_complex=True).abs() ** C.POWER
        mel = torch.clamp(self.fm.fb @ spec, min=1e-10)
        s = (20 if C.POWER == 1 else 10) * torch.log10(mel)
        topo = s.amax(dim=(1, 2), keepdim=True)
        img = ((torch.clamp(s, min=topo - C.TOP_DB) - (topo - C.TOP_DB)) / C.TOP_DB)  # [0, 1], (B, 128, 384)
        img = img.unsqueeze(1).expand(-1, 3, -1, -1)
        img = (img - self.media) / self.desvio
        return self.rede(img).float().cpu().numpy()


def extrair(conjunto: str, n_max: int = None) -> Path:
    jan = listar(conjunto, n_max)
    nome = conjunto if not n_max else f'{conjunto}_piloto{n_max}'
    dir_partes = DIR_SAIDA / 'partes' / nome
    dir_partes.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ext = ExtratorConvNeXt(device)
    n = len(jan['caminho'])
    n_partes = int(np.ceil(n / JANELAS_POR_PARTE))
    print(f"[convnext_5s] {nome}: {n:,} janelas em {n_partes} partes | {device} | dim {ext.dim}", flush=True)
    t_ini, feitas = time.time(), 0
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        for p in range(n_partes):
            arq = dir_partes / f'{p:05d}.npy'
            if arq.exists():
                continue
            a, b = p * JANELAS_POR_PARTE, min(n, (p + 1) * JANELAS_POR_PARTE)
            args = [(jan['caminho'][i], int(jan['inicio'][i]), jan['focal']) for i in range(a, b)]
            X = []
            for i in range(0, len(args), LOTE):
                X.append(ext(np.stack(list(pool.map(ler_janela, args[i:i + LOTE])))))
            np.save(arq, np.concatenate(X).astype(np.float16))
            feitas += b - a
            dt = time.time() - t_ini
            resta = sum(1 for q in range(p + 1, n_partes) if not (dir_partes / f'{q:05d}.npy').exists())
            print(f"[convnext_5s] parte {p + 1}/{n_partes}: {dt / feitas * 1000:.1f} ms/janela | "
                  f"restam ~{resta * JANELAS_POR_PARTE * dt / feitas / 3600:.2f} h", flush=True)
    X = np.concatenate([np.load(dir_partes / f'{p:05d}.npy') for p in range(n_partes)])
    assert len(X) == n and np.isfinite(X.astype(np.float32)).all(), 'extração incompleta ou com NaN'
    saida = DIR_SAIDA / f'{nome}.npz'
    np.savez(saida, caminho=jan['caminho'], inicio=jan['inicio'], emb=X)
    if feitas:
        print(f"[convnext_5s] {saida}: {X.shape} | {(time.time() - t_ini) / feitas * 1000:.1f} ms/janela",
              flush=True)
    return saida


# ============================ H3c: mesmo pipeline do H3 ============================

def carregar_features() -> dict:
    """Como h_perch.carregar_features, mas com os embeddings da ConvNeXt (uss vazio: não usado no H3)."""
    def cache(nome):
        z = np.load(DIR_SAIDA / f'{nome}.npz')
        caminho = z['caminho'].astype(str)
        ini = dados_v2.inicio_s(z['inicio'])
        if nome == 'focal':
            chave = [dados_v2.chave_focal(c) for c in caminho]
        else:
            chave = list(zip([Path(c).name for c in caminho], ini.tolist()))
        return caminho, chave, z['emb'].astype(np.float32)

    f_cam, f_chave, f_X = cache('focal')
    _, l_chave, l_X = cache('lss')
    # mesmas chaves do H3 (cache do Perch), na mesma ordem; lê só os caminhos, não os
    # embeddings do Perch (economiza ~1 GB de RAM)
    z = np.load(lider.saidas() / 'cache' / 'perch' / 'focal.npz')
    chaves_perch = [dados_v2.chave_focal(c) for c in z['caminho'].astype(str)]
    assert chaves_perch == f_chave, 'janelas focais diferentes das do H3'
    del z, chaves_perch
    X_lss = l_X[dados_v2.alinhar(l_chave, dados_v2.chaves_lss())]
    d = f_X.shape[1]
    return {'focal_X': f_X, 'focal_chave': np.array(f_chave), 'focal_caminho': f_cam,
            'lss_X': X_lss, 'uss_X': np.zeros((0, d), np.float32), 'uss_chave': [], 'extrator': EXTRATOR}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Controle do extrator: ConvNeXt-ImageNet congelada em 5 s (H3c).')
    ap.add_argument('--extrair', action='store_true')
    ap.add_argument('--piloto', type=int, default=None, help='extrai só N janelas focais (tempo)')
    ap.add_argument('--site22', action='store_true')
    ap.add_argument('--focal', action='store_true')
    ap.add_argument('--perda', choices=('hinge2', 'logistica'), default='hinge2')
    a = ap.parse_args()

    if a.extrair:
        if a.piloto:
            extrair('focal', a.piloto)
        else:
            extrair('lss')
            extrair('focal')
    if a.site22 or a.focal:
        from tcc_v2 import h_perch
        feats = carregar_features()
        h_perch.definir_C(a.perda, EXTRATOR, feats)
        idm = f"H3c_{h_perch.SIGLA[a.perda]}"
        if a.site22:
            h_perch.rodar_site22(a.perda, 0.0, 0, h_perch.PL_ITER_PADRAO, idm, EXTRATOR, feats)
        if a.focal:
            for k in range(5):
                h_perch.rodar_focal(k, a.perda, idm, EXTRATOR, feats)
