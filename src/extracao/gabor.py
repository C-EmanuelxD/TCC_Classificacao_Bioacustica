import numpy as np
import cv2

# ============================ PARÂMETROS ============================
THETAS_GRAUS = [0, 45, 90, 135]
SIGMAS = [3.0, 5.0]
LAMBDAS = [0.78, 1.57]
GAMMA = 0.5
KSIZE = (21, 21)
PSI = 0.5 * np.pi

# True usa a GPU (torch conv2d) quando CUDA estiver disponível; False força CPU
USAR_GPU = True

# ============================ BANCO DE FILTROS ============================
_kernels = None            # lista de kernels numpy (CPU)
_kernels_torch = None      # tensor (n_filtros, 1, kh, kw) na GPU
_usa_torch = None          # bool (lazy)


def _gerar_kernels():
    """
        Gera o banco de filtros de Gabor (mesma ordem de THETAS x SIGMAS x LAMBDAS
        usada em extrair_gabor) e o cacheia.
    """
    global _kernels

    if _kernels is None:
        kernels = []
        for theta_graus in THETAS_GRAUS:
            theta = np.deg2rad(theta_graus)
            for sigma in SIGMAS:
                for lambd in LAMBDAS:
                    kernels.append(cv2.getGaborKernel(KSIZE, sigma, theta, lambd, GAMMA, PSI))
        _kernels = kernels

    return _kernels


def _inicializar_torch():
    """
        Inicializa (uma única vez) o tensor de kernels na GPU.
        Retorna True se a GPU deve ser usada.
        A primeira chamada concorrente pode recompilar o tensor (benigno).
    """
    global _kernels_torch, _usa_torch

    if _usa_torch is None:
        try:
            import torch
        except ImportError:
            # torch não instalado: cai para o caminho CPU sem travar o pipeline
            _usa_torch = False
            return _usa_torch

        _usa_torch = bool(USAR_GPU and torch.cuda.is_available())

        if _usa_torch:
            kernels = np.array(_gerar_kernels(), dtype=np.float32)          # (n, kh, kw)
            _kernels_torch = torch.from_numpy(kernels).unsqueeze(1).to('cuda')

    return _usa_torch


# ============================ EXTRAÇÃO ============================
def extrair_gabor(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        Aplica o banco de filtros de Gabor e faz pooling espacial de cada
        resposta com média e variância. Retorna 2 características por filtro
        (padrão: 4 x 2 x 2 x 2 = 32).
    """
    caracteristicas = []

    for kernel in _gerar_kernels():
        resposta = cv2.filter2D(imagem_uint8, cv2.CV_64F, kernel)
        caracteristicas.append(resposta.mean())
        caracteristicas.append(resposta.var())

    return np.array(caracteristicas, dtype=np.float64)


def extrair_gabor_lote(janelas_uint8: list) -> np.ndarray:
    """
        Aplica Gabor a várias janelas de uma vez (batch).

        Retorna (n_janelas, n_filtros * 2) na MESMA ordem de colunas de
        extrair_gabor (por filtro: [média, variância]).

        Usa a GPU (torch conv2d) se disponível; senão, fallback CPU por janela.
    """
    if _inicializar_torch():
        return _extrair_gabor_gpu(janelas_uint8)

    return np.array([extrair_gabor(janela) for janela in janelas_uint8])


def _extrair_gabor_gpu(janelas_uint8: list) -> np.ndarray:
    """
        Versão batcheada na GPU: empilha as janelas em (N, 1, H, W), aplica o
        banco de kernels com torch.nn.functional.conv2d (padding 'reflect',
        equivalente ao BORDER_REFLECT_101 do cv2) e reduz com média/variância.

        As janelas podem ter larguras ligeiramente diferentes (última janela
        maior); elas são igualadas com padding 'reflect' e, antes das
        estatísticas, a resposta é recortada para a largura original de cada
        janela.
    """
    import torch
    import torch.nn.functional as F

    kh, kw = KSIZE
    pad = (kw // 2, kw // 2, kh // 2, kh // 2)

    larguras = [janela.shape[1] for janela in janelas_uint8]
    altura = janelas_uint8[0].shape[0]

    # Alvo maior que a maior janela + alcance do kernel: garante que a região
    # original nunca toque a reflexão do próprio padding do conv (bordas iguais
    # ao cv2 BORDER_REFLECT_101).
    largura_max = max(larguras)
    largura_alvo = largura_max + 2 * (kw // 2)

    tensores = []
    for janela in janelas_uint8:
        tensor = torch.from_numpy(np.ascontiguousarray(janela, dtype=np.float32))
        tensor = tensor.unsqueeze(0).unsqueeze(0).to('cuda')               # (1, 1, H, W_i)
        if tensor.shape[3] < largura_alvo:
            tensor = F.pad(tensor, (0, largura_alvo - tensor.shape[3], 0, 0), mode='reflect')
        tensores.append(tensor)

    batch = torch.cat(tensores, dim=0)                                     # (N, 1, H, W_alvo)
    batch_pad = F.pad(batch, pad, mode='reflect')
    respostas = F.conv2d(batch_pad, _kernels_torch)                        # (N, n_filtros, H, W_alvo)

    caracteristicas = []
    for i, largura in enumerate(larguras):
        resp = respostas[i, :, :, :largura]                                # (n_filtros, H, W_i)
        media = resp.mean(dim=(1, 2))                                      # (n_filtros,)
        variancia = resp.var(dim=(1, 2), unbiased=False)                   # (n_filtros,)
        caracteristicas.append(torch.stack([media, variancia], dim=1).reshape(-1))

    return torch.stack(caracteristicas).cpu().numpy().astype(np.float64)


def nome_colunas_gabor() -> list:
    """
        Nomes das colunas na mesma ordem do vetor retornado por extrair_gabor.
    """
    return [
        f'gabor_t{theta}_s{sigma}_l{lambd}_{pooling}'
        for theta in THETAS_GRAUS
        for sigma in SIGMAS
        for lambd in LAMBDAS
        for pooling in ['media', 'variancia']
    ]