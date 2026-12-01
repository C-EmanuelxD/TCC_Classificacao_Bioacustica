from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy import ndimage

# ============================ PARÂMETROS ============================
TAMANHO_FILTRO = 5          # filtro 5x5
N_BITS = 8                  # 8 filtros -> código de 8 bits
LIMIAR = 0.0                # binarização pelo sinal (estrito >)
N_BINS = 2 ** N_BITS        # 256 bins de histograma

NOME_ARQUIVO = 'ICAtextureFilters_5x5_8bit.mat'
CAMINHO_FILTROS = Path(__file__).resolve().parent / 'filtros_bsif' / NOME_ARQUIVO

# ============================ CACHE (lazy) ============================
_filtros = None            # numpy (TAMANHO_FILTRO, TAMANHO_FILTRO, N_BITS) float32
_filtros_torch = None      # tensor (N_BITS, 1, TAMANHO_FILTRO, TAMANHO_FILTRO) na GPU
_usa_torch = None          # bool (lazy)


def carregar_filtros() -> np.ndarray:
    """
        Carrega o banco de filtros ICA do arquivo .mat e o cacheia.

        Aceita tanto a variável com shape (l*l, n_bits) quanto (l, l, n_bits),
        normalizando sempre para (TAMANHO_FILTRO, TAMANHO_FILTRO, N_BITS).
    """
    global _filtros

    if _filtros is None:
        if not CAMINHO_FILTROS.exists():
            raise FileNotFoundError(
                f"Filtros BSIF não encontrados: {CAMINHO_FILTROS}\n"
                "Baixe ICAtextureFilters_5x5_8bit.mat para essa pasta. Ex.:\n"
                "  curl -L -o src/extracao/filtros_bsif/ICAtextureFilters_5x5_8bit.mat "
                "'https://raw.githubusercontent.com/Guiliang/FingerprintLivenessDetection-project/"
                "master/BSIF_feature/texturefilters/ICAtextureFilters_5x5_8bit.mat'"
            )

        dados = loadmat(str(CAMINHO_FILTROS))

        if 'ICAtextureFilters' not in dados:
            raise ValueError(
                f"Variável 'ICAtextureFilters' ausente em {CAMINHO_FILTROS}. "
                f"Chaves encontradas: {[k for k in dados if not k.startswith('__')]}"
            )

        filtros = dados['ICAtextureFilters'].astype(np.float32)

        # Normaliza para (l, l, n_bits)
        if filtros.ndim == 2:
            filtros = filtros.reshape(TAMANHO_FILTRO, TAMANHO_FILTRO, N_BITS)
        elif filtros.ndim == 3 and filtros.shape[2] == N_BITS:
            pass
        else:
            raise ValueError(f"Shape inesperado dos filtros: {filtros.shape}")

        if filtros.shape != (TAMANHO_FILTRO, TAMANHO_FILTRO, N_BITS):
            raise ValueError(
                f"Esperado filtros ({TAMANHO_FILTRO},{TAMANHO_FILTRO},{N_BITS}), "
                f"obtido {filtros.shape}"
            )

        _filtros = filtros

    return _filtros


def _inicializar_torch() -> bool:
    """
        Move os filtros para a GPU (uma única vez) e retorna True se a GPU deve
        ser usada. Se torch/CUDA ausente, cai para CPU (lazy, como no gabor).
    """
    global _filtros_torch, _usa_torch

    if _usa_torch is None:
        try:
            import torch
        except ImportError:
            _usa_torch = False
            return _usa_torch

        _usa_torch = bool(torch.cuda.is_available())

        if _usa_torch:
            filtros = carregar_filtros()                       # (l, l, n_bits)
            # (n_bits, l, l) -> (n_bits, 1, l, l) [out_ch, in_ch, kh, kw]
            kernels = np.transpose(filtros, (2, 0, 1))[:, None, :, :]
            _filtros_torch = torch.from_numpy(np.ascontiguousarray(kernels)).to('cuda')

    return _usa_torch


# ============================ CPU ============================
def _extrair_bsif_cpu(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        BSIF de uma janela em CPU (numpy/scipy).
        Convolve cada filtro (correlação, zero-padding), binariza por sinal,
        empacota em código de N_BITS bits e devolve o histograma (N_BINS,).
    """
    imagem = imagem_uint8.astype(np.float32)
    filtros = carregar_filtros()

    codigo = np.zeros(imagem.shape, dtype=np.int64)

    for i in range(N_BITS):
        resp = ndimage.correlate(imagem, filtros[:, :, i], mode='constant', cval=0)
        bit = (resp > LIMIAR).astype(np.int64)
        codigo += bit << i

    return np.bincount(codigo.ravel(), minlength=N_BINS)[:N_BINS].astype(np.float64)


def extrair_bsif(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        Extrai o descritor BSIF (histograma de N_BINS) de uma imagem uint8.
    """
    return _extrair_bsif_cpu(imagem_uint8)


def _extrair_bsif_gpu(janelas_uint8: list) -> np.ndarray:
    """
        BSIF batcheado na GPU: conv2d (correlação) com N_BITS filtros,
        binariza por sinal, empacota os bits e faz o histograma via
        scatter_add_ (torch.bincount é CPU-only).

        As janelas podem ter larguras ligeiramente diferentes (a última janela
        é maior); elas são igualadas com padding de zeros e, antes do
        histograma, a resposta é recortada para a largura original de cada
        janela (mantém a contagem correta de pixels).
    """
    import torch
    import torch.nn.functional as F

    altura = janelas_uint8[0].shape[0]
    larguras = [j.shape[1] for j in janelas_uint8]
    largura_max = max(larguras)

    tensores = []
    for janela in janelas_uint8:
        t = torch.from_numpy(np.ascontiguousarray(janela, dtype=np.float32)).unsqueeze(0)
        if t.shape[2] < largura_max:
            # padding com zeros (consistente com o CPU) apenas para igualar a
            # largura; a resposta é recortada antes do histograma
            t = F.pad(t, (0, largura_max - t.shape[2]), mode='constant', value=0)
        tensores.append(t)

    batch = torch.stack(tensores).to('cuda')               # (B, 1, H, W_max)

    resp = torch.nn.functional.conv2d(batch, _filtros_torch, padding=TAMANHO_FILTRO // 2)
                                                           # (B, N_BITS, H, W_max)

    bits = (resp > LIMIAR).to(torch.int64)                 # (B, N_BITS, H, W_max)

    pesos = torch.tensor([2 ** i for i in range(N_BITS)], dtype=torch.int64, device='cuda')

    codigo = (bits * pesos.view(N_BITS, 1, 1)).sum(dim=1)  # (B, H, W_max)

    B = batch.shape[0]
    resultado = []
    for i in range(B):
        plano = codigo[i, :, :larguras[i]].reshape(-1)
        hist = torch.zeros(N_BINS, dtype=torch.float64, device='cuda')
        hist.scatter_add_(0, plano, torch.ones_like(plano, dtype=torch.float64))
        resultado.append(hist.cpu().numpy())

    return np.array(resultado)


def extrair_bsif_lote(janelas_uint8: list) -> np.ndarray:
    """
        Aplica BSIF a várias janelas de uma vez (batch).
        Retorna (n_janelas, N_BINS).
        Usa GPU (torch) se disponível; senão fallback CPU por janela.
    """
    if _inicializar_torch():
        return _extrair_bsif_gpu(janelas_uint8)

    return np.array([_extrair_bsif_cpu(j) for j in janelas_uint8])


# ============================ NOMES ============================
def nome_colunas_bsif() -> list:
    """
        Nomes das colunas na mesma ordem do vetor retornado por extrair_bsif.
    """
    return [f'bsif_{i}' for i in range(N_BINS)]


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(128, 834), dtype=np.uint8)

    print(f"Filtros shape: {carregar_filtros().shape}")
    print(f"GPU disponível: {_inicializar_torch()}")

    t0 = time.perf_counter()
    cpu = extrair_bsif(img)
    t_cpu = time.perf_counter() - t0

    t0 = time.perf_counter()
    lote = extrair_bsif_lote([img, img, img])
    t_lote = time.perf_counter() - t0

    print(f"CPU  : {t_cpu*1000:.1f} ms | hist.sum={cpu.sum()} | shape={cpu.shape}")
    print(f"LOTE : {t_lote*1000:.1f} ms | shape={lote.shape}")
    print("hist_0 == hist_1 (mesma imagem, GPU):", np.allclose(lote[0], lote[1]))

    if _usa_torch:
        print("CPU vs GPU idêntico:", np.allclose(cpu, lote[0]))