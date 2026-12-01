from pathlib import Path
import sys
import threading
import time
import numpy as np
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor, as_completed

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
import pre_processamento.segmentacao as segmentacao
import extracao.agregacao as agregacao
from extracao import extrator as extrator_mod          # reusa TIPOS e _para_uint8
from extracao.extracao_lote import (
    listar_labels,
    listar_audios_label,
    MAX_WORKERS,
    _barra_progresso,
)
from dataset_path import PATH_SAIDA_EXTRACAO

# ============================ PARÂMETROS ============================
# LPQ (Ojansivu & Heikkila, 2008) — STFT uniforme, decorrelação com ρ
LPQ_M = 7                # janela M x M
LPQ_RHO = 0.9            # correlação (1ª ordem) p/ a covariância do whitening
LPQ_N_BINS = 256         # 2^8 (4 frequências STFT -> real+imag -> 8 bits)

# RLBP (Robust LBP simplificado) — mesmo P/R do LBP atual, com limiar T
RLBP_P = 24              # vizinhos (mesmo PONTOS do lbp.py)
RLBP_R = 3               # raio (mesmo RAIO do lbp.py)
RLBP_LIMIAR = 3          # T pequeno fixo: ignora diferenças < T (robustez a ruído)
RLBP_N_BINS = RLBP_P + 2 # uniforme -> P + 2 bins

# Quantas labels processar no batch (__main__)
N_LABELS = 206

# Blocos de colunas por descritor no vetor da janela (ordem p/ agregacao.agregar)
DESCRITORES = [
    ('lpq', 0, LPQ_N_BINS),
    ('rlbp', LPQ_N_BINS, LPQ_N_BINS + RLBP_N_BINS),
]

# Tipos de espectrograma (mesmo do extrator)
TIPOS = extrator_mod.TIPOS


# ============================ KERNELS (unificados CPU/GPU) ============================
# Pré-computados uma vez em numpy float32; os MESMOS kernels são usados no CPU
# (torch) e na GPU (torch) -> consistência CPU==GPU.
_k_lpq = None            # (8, LPQ_M, LPQ_M) filtros whitened float32
_k_rlbp = None           # (RLBP_P, 7, 7) kernels "bilinear - centro" float32
_k_lpq_torch = None      # tensor torch (8, 1, LPQ_M, LPQ_M) [CPU; movido p/ device]
_k_rlbp_torch = None     # tensor torch (RLBP_P, 1, 7, 7) [CPU; movido p/ device]
_usa_torch = None        # None (lazy) | True = torch disponível
_usar_cuda = False       # True se devemos usar CUDA

# Número máximo de threads que podem usar a GPU simultaneamente.
# Conservador: mantém a VRAM longe do OOM mesmo com os tensores int64 do RLBP.
N_GPU_CONCORRENTE = 4

# Limita o acesso concorrente à GPU (torch conv2d), evitando OOM do
# CUDACachingAllocator quando várias threads do ThreadPoolExecutor alocam
# simultaneamente.
_semaforo_gpu = threading.BoundedSemaphore(N_GPU_CONCORRENTE)


def _montar_kernels_lpq() -> np.ndarray:
    """
        Gera os 8 filtros LPQ whitened (M x M) a partir da STFT uniforme e da
        decorrelação (covariância Markov com rho). Retorna (8, M, M) float32.
    """
    r = (LPQ_M - 1) // 2
    coords = np.arange(-r, r + 1)
    xp, yp = np.meshgrid(coords, coords)               # (M, M) coordenadas centradas

    a = 1.0 / LPQ_M
    frequencias = [(a, 0.0), (0.0, a), (a, a), (a, -a)]

    base = []
    for ux, uy in frequencias:
        f = np.exp(-1j * 2 * np.pi * (ux * xp + uy * yp))   # (M, M)
        base.append(f.real.ravel())
        base.append(f.imag.ravel())
    W = np.array(base).T                              # (M^2, 8)

    px = xp.ravel()
    py = yp.ravel()
    C = LPQ_RHO ** (np.abs(px[:, None] - px[None, :]) + np.abs(py[:, None] - py[None, :]))
    D = W.T @ C @ W                                   # (8, 8)

    U, S, _ = np.linalg.svd(D)
    S = np.maximum(S, 1e-12)                          # proteção numérica
    V_white = U @ np.diag(1.0 / np.sqrt(S))
    W_whitened = W @ V_white                          # (M^2, 8)

    kernels = W_whitened.reshape(LPQ_M, LPQ_M, 8).transpose(2, 0, 1)  # (8, M, M)
    return kernels.astype(np.float32)


def _montar_kernels_rlbp() -> np.ndarray:
    """
        Gera os 24 kernels 7x7 do RLBP: cada kernel amostra um vizinho do
        círculo (interpolação bilinear) e SUBTRAI o centro, de modo que a
        correlação devolva `g_p - g_c` em cada pixel.
        Retorna (RLBP_P, 7, 7) float32.
    """
    meio = RLBP_R                          # centro do kernel 7x7 (índice 3)
    tam = 2 * RLBP_R + 1                   # 7
    kernels = np.zeros((RLBP_P, tam, tam), dtype=np.float32)

    angulos = 2 * np.pi * np.arange(RLBP_P) / RLBP_P

    def _idx(valor):
        # Vizinhos exatamente no limite do raio têm pesos 0 fora da janela;
        # clampar é matematicamente inócuo (só evita indexar fora do kernel).
        return int(np.clip(valor, 0, tam - 1))

    for p in range(RLBP_P):
        # deslocamento do vizinho em relação ao centro (mesmo do CPU map_coordinates)
        dx = RLBP_R * np.cos(angulos[p])   # coluna
        dy = -RLBP_R * np.sin(angulos[p])  # linha (y-down)

        x0 = int(np.floor(dx)); x1 = x0 + 1
        y0 = int(np.floor(dy)); y1 = y0 + 1
        wx = dx - x0
        wy = dy - y0

        k = kernels[p]
        k[_idx(meio + y0), _idx(meio + x0)] += (1 - wx) * (1 - wy)
        k[_idx(meio + y0), _idx(meio + x1)] += wx * (1 - wy)
        k[_idx(meio + y1), _idx(meio + x0)] += (1 - wx) * wy
        k[_idx(meio + y1), _idx(meio + x1)] += wx * wy
        k[meio, meio] -= 1.0               # subtrai o centro

    return kernels


def _carregar_kernels():
    """
        Carrega (uma única vez) os kernels numpy de LPQ e RLBP.
        Retorna (k_lpq, k_rlbp).
    """
    global _k_lpq, _k_rlbp

    if _k_lpq is None:
        _k_lpq = _montar_kernels_lpq()
        _k_rlbp = _montar_kernels_rlbp()

    return _k_lpq, _k_rlbp


def _inicializar_torch() -> bool:
    """
        Inicializa (uma única vez) o torch e os kernels em tensores torch.
        Retorna True se o torch está disponível (CPU ou GPU). Quando CUDA está
        disponível, `_usar_cuda` fica True (as extrações rodam na GPU).
    """
    global _k_lpq_torch, _k_rlbp_torch, _usa_torch, _usar_cuda

    if _usa_torch is None:
        try:
            import torch
        except ImportError:
            _usa_torch = False
            return False

        _usa_torch = True
        _usar_cuda = bool(torch.cuda.is_available())

        k_lpq, k_rlbp = _carregar_kernels()
        _k_lpq_torch = torch.from_numpy(np.ascontiguousarray(k_lpq[:, None]))   # (8,1,M,M)
        _k_rlbp_torch = torch.from_numpy(np.ascontiguousarray(k_rlbp[:, None])) # (P,1,7,7)

    return _usa_torch


def _dispositivo() -> str:
    """
        Device usado: 'cuda' se disponível, senão 'cpu'.
    """
    _inicializar_torch()
    return 'cuda' if _usar_cuda else 'cpu'


# ============================ HELPERS TORCH ============================
def _empilhar_janelas(janelas_uint8: list, device: str):
    """
        Empilha as janelas em (B, 1, H, W_max) no `device`, igualando a largura
        com zeros (as janelas podem ter larguras ligeiramente diferentes).
        A resposta é recortada para a largura original antes do histograma.
        Retorna (batch, larguras).
    """
    import torch
    import torch.nn.functional as F

    larguras = [j.shape[1] for j in janelas_uint8]
    largura_max = max(larguras)

    tensores = []
    for janela in janelas_uint8:
        t = torch.from_numpy(np.ascontiguousarray(janela, dtype=np.float32)).unsqueeze(0)
        if t.shape[2] < largura_max:
            t = F.pad(t, (0, largura_max - t.shape[2]), mode='constant', value=0)
        tensores.append(t)

    return torch.stack(tensores).to(device), larguras


def _histograma_torch(codigo, larguras, n_bins) -> np.ndarray:
    """
        Histograma por janela (recortando para a largura original) via
        scatter_add_, normalizado para soma = 1. Retorna (B, n_bins).
    """
    import torch

    resultado = []

    for i in range(codigo.shape[0]):
        plano = codigo[i, :, :larguras[i]].reshape(-1)
        hist = torch.zeros(n_bins, dtype=torch.float64, device=codigo.device)
        hist.scatter_add_(0, plano, torch.ones_like(plano, dtype=torch.float64))

        soma = hist.sum().item()
        if soma > 0:
            hist = hist / soma

        resultado.append(hist.cpu().numpy())

    return np.array(resultado)


# ============================ LPQ ============================
def _extrair_lpq_torch(janelas_uint8: list, device: str) -> np.ndarray:
    """
        LPQ batcheado (torch conv2d): correlaciona os 8 filtros whitened,
        binariza o sinal (>= 0), empacota os bits e faz o histograma (256 bins).
        Roda no `device` ('cuda' ou 'cpu').
    """
    import torch
    import torch.nn.functional as F

    batch, larguras = _empilhar_janelas(janelas_uint8, device)   # (B, 1, H, W_max)

    resp = F.conv2d(batch, _k_lpq_torch.to(device), padding=LPQ_M // 2)  # (B, 8, H, W_max)

    bits = (resp >= 0).to(torch.int64)                    # (B, 8, H, W_max)

    pesos = torch.tensor([2 ** i for i in range(8)], dtype=torch.int64, device=device)
    codigo = (bits * pesos.view(8, 1, 1)).sum(dim=1)      # (B, H, W_max) em [0, 255]

    return _histograma_torch(codigo, larguras, LPQ_N_BINS)


def _extrair_lpq_scipy(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        LPQ (CPU, scipy) — usado APENAS se o torch estiver indisponível
        (caso extremo). Pode divergir levemente da GPU.
    """
    img = imagem_uint8.astype(np.float32)
    kernels = _carregar_kernels()[0]

    codigo = np.zeros(img.shape, dtype=np.int64)

    for j in range(8):
        resp = ndimage.correlate(img, kernels[j], mode='constant', cval=0)
        codigo += (resp >= 0).astype(np.int64) << j

    histograma = np.bincount(codigo.ravel(), minlength=LPQ_N_BINS)[:LPQ_N_BINS]

    soma = histograma.sum()
    if soma > 0:
        histograma = histograma / soma

    return histograma.astype(np.float64)


def extrair_lpq_lote(janelas_uint8: list) -> np.ndarray:
    """
        Aplica LPQ a várias janelas de uma vez (batch).
        Retorna (n_janelas, LPQ_N_BINS). Usa GPU (torch cuda) se disponível;
        senão torch CPU (consistente com a GPU); só usa scipy se o torch não
        existir no ambiente.
    """
    if _inicializar_torch():
        with _semaforo_gpu:
            return _extrair_lpq_torch(janelas_uint8, _dispositivo())

    print("[lpq_rlbp] torch indisponível; usando scipy (CPU, pode divergir da GPU).")
    return np.array([_extrair_lpq_scipy(janela) for janela in janelas_uint8])


def _extrair_lpq(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        LPQ de uma única janela (delega ao lote).
    """
    return extrair_lpq_lote([imagem_uint8])[0]


# ============================ RLBP ============================
def _extrair_rlbp_torch(janelas_uint8: list, device: str) -> np.ndarray:
    """
        RLBP batcheado (torch conv2d): correlaciona os 24 kernels
        "vizinho - centro", binariza por >= RLBP_LIMIAR, mapeia para padrões
        uniformes e faz o histograma (26 bins).
    """
    import torch
    import torch.nn.functional as F

    batch, larguras = _empilhar_janelas(janelas_uint8, device)   # (B, 1, H, W_max)

    resp = F.conv2d(batch, _k_rlbp_torch.to(device), padding=RLBP_R)  # (B, P, H, W_max) = g_p - g_c

    bits = (resp >= RLBP_LIMIAR).to(torch.int64)          # (B, P, H, W_max)

    rolado = torch.roll(bits, -1, dims=1)
    transicoes = (bits != rolado).sum(dim=1)              # (B, H, W_max)
    popcount = bits.sum(dim=1)
    rotulos = torch.where(
        transicoes <= 2,
        popcount,
        torch.tensor(RLBP_P + 1, dtype=torch.int64, device=device),
    )                                                     # (B, H, W_max)

    return _histograma_torch(rotulos, larguras, RLBP_N_BINS)


def _extrair_rlbp_scipy(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        RLBP (CPU, scipy) — usado APENAS se o torch estiver indisponível
        (caso extremo). Pode divergir levemente da GPU.
    """
    img = imagem_uint8.astype(np.float32)
    kernels = _carregar_kernels()[1]

    resp = np.stack([
        ndimage.correlate(img, kernel, mode='constant', cval=0)
        for kernel in kernels
    ], axis=0)                                            # (P, H, W)

    bits = (resp >= RLBP_LIMIAR).astype(np.int64)         # (P, H, W)

    rolado = np.roll(bits, -1, axis=0)
    transicoes = (bits != rolado).sum(axis=0)             # (H, W)
    popcount = bits.sum(axis=0)
    rotulos = np.where(transicoes <= 2, popcount, RLBP_P + 1)

    histograma = np.bincount(rotulos.ravel(), minlength=RLBP_N_BINS)[:RLBP_N_BINS]

    soma = histograma.sum()
    if soma > 0:
        histograma = histograma / soma

    return histograma.astype(np.float64)


def extrair_rlbp_lote(janelas_uint8: list) -> np.ndarray:
    """
        Aplica RLBP a várias janelas de uma vez (batch).
        Retorna (n_janelas, RLBP_N_BINS). Usa GPU (torch cuda) se disponível;
        senão torch CPU (consistente com a GPU); só usa scipy se o torch não
        existir no ambiente.
    """
    if _inicializar_torch():
        with _semaforo_gpu:
            return _extrair_rlbp_torch(janelas_uint8, _dispositivo())

    print("[lpq_rlbp] torch indisponível; usando scipy (CPU, pode divergir da GPU).")
    return np.array([_extrair_rlbp_scipy(janela) for janela in janelas_uint8])


def _extrair_rlbp(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        RLBP de uma única janela (delega ao lote).
    """
    return extrair_rlbp_lote([imagem_uint8])[0]


# ============================ NOMES ============================
def nomes_colunas_lpq_rlbp() -> list:
    """
        Nomes das colunas na ordem do vetor final:
        <tipo>_<descritor>_<bin>_<estatistica>.
    """
    nomes = []

    for tipo in TIPOS:
        for nome_bloco, inicio, fim in DESCRITORES:
            if nome_bloco == 'lpq':
                bins = [f'lpq_{i}' for i in range(LPQ_N_BINS)]
            else:
                bins = [f'rlbp_{i}' for i in range(RLBP_N_BINS)]

            for estatistica in agregacao.ESTATISTICAS:
                for bin_nome in bins:
                    nomes.append(f'{tipo}_{bin_nome}_{estatistica}')

    return nomes


def resumo_descritores() -> str:
    """
        Texto informativo: tamanho do vetor + descritores usados.
    """
    return f"Vetor de características: {len(nomes_colunas_lpq_rlbp())} (lpq + rlbp)"


# ============================ PIPELINE ============================
def extrair_vetor_de_janelas_lpq_rlbp(janelas_por_tipo: dict) -> np.ndarray:
    """
        Constrói o vetor final LPQ+RLBP a partir das janelas em memória.

        Para cada tipo (TIPOS), converte as janelas para uint8, extrai
        [LPQ | RLBP] de cada janela em lote (GPU, fallback torch CPU) e agrega
        as 5 janelas em max/media/desvio -> (846,) por tipo.
        Concatena os tipos -> (3384,).
    """
    vetores_por_tipo = []

    for tipo in TIPOS:
        janelas = janelas_por_tipo[tipo]
        janelas_uint8 = [extrator_mod._para_uint8(janela) for janela in janelas]

        matriz_lpq = extrair_lpq_lote(janelas_uint8)       # (n_janelas, 256)
        matriz_rlbp = extrair_rlbp_lote(janelas_uint8)     # (n_janelas, 26)

        matriz = np.concatenate([matriz_lpq, matriz_rlbp], axis=1)   # (n_janelas, 282)

        vetores_por_tipo.append(agregacao.agregar(matriz, DESCRITORES))

    return np.concatenate(vetores_por_tipo).astype(np.float32)


def extrair_vetor_de_audio_lpq_rlbp(caminho_audio) -> np.ndarray:
    """
        Pipeline completo de um áudio até o vetor LPQ+RLBP:
        carregar -> padronizar 40s -> espectrogramas -> janelas -> máscara -> extração.
    """
    import librosa

    audio, _ = librosa.load(caminho_audio, sr=helpers.SR_PADRAO)
    audio_padronizado = helpers._padronizar_tempo_audio(audio)

    mel_db, _, _, matriz = espectrograma_gen.gerar_espectrogramas(audio_padronizado)

    janelas_por_tipo, _ = segmentacao.segmentar_janelas_np(matriz)

    recortes_mascara = segmentacao.gerar_recortes_mascara(mel_db)

    dados_janelas = {
        'mel': janelas_por_tipo['mel'],
        'harmonic': janelas_por_tipo['harmonic'],
        'percussive': janelas_por_tipo['percussive'],
        segmentacao.NOME_TIPO_MASCARA: recortes_mascara,
    }

    return extrair_vetor_de_janelas_lpq_rlbp(dados_janelas)


# ============================ BATCH ============================
def processar_audio(caminho_audio, nome, rotulo, diretorio_saida):
    """
        Processa um áudio: extrai o vetor LPQ+RLBP e salva em
        diretorio_saida/<rotulo>_<nome>.npz (vetor + nomes + rotulo + audio).

        Retorna (nome, True, None) ou (nome, False, erro).
    """
    try:
        vetor = extrair_vetor_de_audio_lpq_rlbp(caminho_audio)
        nomes = nomes_colunas_lpq_rlbp()

        destino = Path(diretorio_saida)
        destino.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            destino / f"{rotulo}_{nome}.npz",
            vetor=vetor,
            nomes=np.array(nomes),
            rotulo=rotulo,
            audio=caminho_audio,
        )

        return nome, True, None
    except Exception as e:
        return nome, False, str(e)


def processar_labels_lpq_rlbp(labels: list, diretorio_saida=PATH_SAIDA_EXTRACAO, max_workers=MAX_WORKERS):
    """
        Processa todos os áudios das labels em paralelo (ThreadPoolExecutor),
        com barra de progresso e resumo por label.

        Retorna (processados, sucessos, falhas, erros).
    """
    tarefas = [
        (rotulo, caminho, nome)
        for rotulo in labels
        for caminho, nome in listar_audios_label(rotulo)
    ]

    total = len(tarefas)
    processados = 0
    sucessos = 0
    falhas = 0
    erros = []

    sucessos_por_label = {rotulo: 0 for rotulo in labels}
    falhas_por_label = {rotulo: 0 for rotulo in labels}

    inicio = time.time()

    print(f"[Descritores] {resumo_descritores()}")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(processar_audio, caminho, nome, rotulo, diretorio_saida): (rotulo, nome)
            for rotulo, caminho, nome in tarefas
        }

        for futuro in as_completed(futuros):
            rotulo, nome = futuros[futuro]
            _, ok, erro = futuro.result()

            processados += 1
            sucessos += int(ok)
            falhas += int(not ok)
            sucessos_por_label[rotulo] += int(ok)
            falhas_por_label[rotulo] += int(not ok)

            if erro is not None:
                erros.append((nome, erro))

            sys.stdout.write(_barra_progresso(processados, total))
            sys.stdout.flush()

    print("\nResumo por label:")
    for rotulo in labels:
        print(f"  {rotulo}: {sucessos_por_label[rotulo]} ok | {falhas_por_label[rotulo]} falhas")

    decorrido = time.time() - inicio
    media = decorrido / processados if processados else 0.0

    print(f"\nFinalizado em {decorrido:.1f}s | {processados} processados | "
          f"{sucessos} sucessos | {falhas} falhas | média {media:.2f}s/áudio "
          f"(MAX_WORKERS={max_workers})")

    if erros:
        print(f"\n{len(erros)} erro(s):")
        for nome, erro in erros[:20]:
            print(f"  - {nome}: {erro}")
        if len(erros) > 20:
            print(f"  ... e mais {len(erros) - 20} erro(s).")

    return processados, sucessos, falhas, erros


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    import argparse

    parser = argparse.ArgumentParser(description="Extração LPQ+RLBP (3384). APAGA a pasta de saída antes.")
    parser.add_argument('--n-labels', type=int, default=N_LABELS,
                        help=f'Quantas labels processar (padrão: {N_LABELS}). Piloto de tempo: '
                             f'--n-labels 10 (~146 áudios) com TCC_SAIDA_EXTRACAO=dataset_extracao_piloto.')
    args = parser.parse_args()

    print(f"[lpq_rlbp] device: {_dispositivo()}")

    # Verifica se a pasta de saída é gravável antes de prosseguir (disco da VPS)
    from dataset_path import verificar_dirs_saida

    resultado = verificar_dirs_saida()
    if not resultado['extracao'][0]:
        print(f"[ERRO] Não é possível escrever na pasta de extração "
              f"{resultado['extracao'][1]}: {resultado['extracao'][2]}")
        print("       Crie com: sudo mkdir -p /extracao && sudo chown -R $USER /extracao")
        sys.exit(1)

    # A VPS tem pouco espaço: apaga TODO o conteúdo da pasta de extração
    # antes de extrair, para o novo vetor LPQ+RLBP ocupar o diretório.
    print(f"Limpando {PATH_SAIDA_EXTRACAO} antes da extração LPQ+RLBP...")
    helpers._limpar_e_garantir_diretorio(PATH_SAIDA_EXTRACAO)

    labels = listar_labels()[:args.n_labels]

    total_audios = sum(len(listar_audios_label(label)) for label in labels)

    print(f"Processando {len(labels)} labels (primeiras alfabéticas):")
    for label in labels:
        print(f"  - {label}: {len(listar_audios_label(label))} áudios")
    print(f"Total de áudios: {total_audios}")

    print(f"Salvando vetores em {PATH_SAIDA_EXTRACAO}...")
    processar_labels_lpq_rlbp(labels)

    print("\nDica: rode o classificador (separados/svm_rf/xg_rf) para avaliar "
          "os vetores LPQ+RLBP. Antes, defina APLICAR_SCALER = False em "
          "src/classificador/treino.py (este vetor não usa StandardScaler).")