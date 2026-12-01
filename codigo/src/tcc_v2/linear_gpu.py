"""
Classificador linear OvR em GPU (L-BFGS) para o TCC v2: SVM hinge² e logística.

Generaliza src/classificador/cnn_hibrido/cnn_svm.py: treinar_ovr_gpu (que NÃO é
alterado; H1/H2 continuam idênticos). Diferenças:
  - alvo Y (n, K) em [0, 1]: aceita multirrótulo, secundários (0,5) e
    pseudo-rótulos suaves;
  - peso por amostra (ex.: janelas LSS com peso 3, PL com peso_janela);
  - duas perdas, as duas com L2 (0,5·||w||²) e bias penalizado (como o liblinear):
      'hinge2'    : C · Σ_i S_ik · max(0, 1 − y_ik·z_ik)²   (y = +1 se Y ≥ 0,5)
      'logistica' : C · Σ_i S_ik · [softplus(z_ik) − Y_ik·z_ik]  (BCE com alvo suave)
  - classes sem positivo no treino ficam fora da otimização e recebem NaN no score.

S_ik = balanceamento da classe k (n/(2·n_pos) ou n/(2·n_neg), igual ao
class_weight='balanced') × peso da amostra i.

Parada igual à do cnn_svm.py (critério primal do liblinear):
||∇f_k|| ≤ tol · max(min(n_pos, n_neg), 1)/n · ||∇f_k(0)|| para todas as classes,
ou max_iter iterações.

Regras do TCC v2 (valem para todo src/tcc_v2/):
  - nada é escolhido nas 262 janelas valid=True da Site-22; hiperparâmetros só
    em dev (OOF por arquivo no LSS do S22);
  - o StandardScaler é ajustado só no treino.

Teste rápido (sintético, CPU, segundos):
    python src/tcc_v2/linear_gpu.py --teste
"""

from pathlib import Path
import argparse
import sys
import time

import numpy as np
import torch

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from extracao.extracao_lote import _barra_progresso

# ============================ PARÂMETROS ============================

PERDAS = ('hinge2', 'logistica')
C_PADRAO = 1.0
TOL_PADRAO = 1e-4               # mesma tolerância do cnn_svm.py
MAX_ITER_PADRAO = 5000
ITER_POR_BLOCO = 50             # iterações do L-BFGS entre checagens de convergência
LIMIAR_POSITIVO = 0.5           # Y ≥ 0,5 conta como positivo (balanceamento e hinge²)
LOTE_PREDICAO = 65536           # linhas por lote na predição (economiza VRAM)


# ============================ ESCALONADOR ============================

class Escalonador:
    """
        StandardScaler em numpy, ajustado só no treino, com a guarda do
        cnn_svm.py: dimensões constantes ficam com escala 1 (evita NaN).
    """

    def __init__(self):
        self.media = None
        self.escala = None

    def ajustar(self, X: np.ndarray) -> 'Escalonador':
        X = np.asarray(X, dtype=np.float64)
        self.media = X.mean(axis=0)
        self.escala = X.std(axis=0)
        constantes = int(np.sum(self.escala == 0))
        if constantes:
            self.escala[self.escala == 0] = 1.0
            print(f"[Scaler] {constantes} dimensão(ões) constante(s) no treino -> escala 1")
        return self

    def transformar(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.media) / self.escala).astype(np.float32)


# ============================ CLASSIFICADOR ============================

class ClassificadorLinear:
    """
        OvR linear (hinge² ou logística) resolvido por L-BFGS em PyTorch.

        Uso:
            clf = ClassificadorLinear(perda='logistica').ajustar(X, Y, peso_amostra=p)
            scores = clf.decidir(X_teste)       # (n, K); NaN nas classes inativas
            probs  = clf.probabilidade(X_teste) # só logística (sigmoide)
    """

    def __init__(self, perda: str = 'hinge2', C: float = C_PADRAO, balanceado: bool = True,
                 max_iter: int = MAX_ITER_PADRAO, tol: float = TOL_PADRAO,
                 dtype: torch.dtype = torch.float32, device: str = None,
                 escalonar: bool = True, verboso: bool = True):
        if perda not in PERDAS:
            raise ValueError(f"perda deve ser uma de {PERDAS}, recebido {perda!r}")
        self.perda = perda
        self.C = C
        self.balanceado = balanceado
        self.max_iter = max_iter
        self.tol = tol
        self.dtype = dtype
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.escalonar = escalonar
        self.verboso = verboso

        self.escalonador = None
        self.W = None             # (d+1, K_ativas) no device
        self.ativas = None        # (K,) bool: classes com positivo no treino
        self.n_classes = None
        self.diagnostico = {}

    # ---------------------------------------------------------------- treino

    def _com_bias(self, X: np.ndarray) -> torch.Tensor:
        X = torch.as_tensor(np.ascontiguousarray(X), dtype=self.dtype, device=self.device)
        return torch.cat([X, torch.ones((X.shape[0], 1), dtype=self.dtype, device=self.device)], dim=1)

    def ajustar(self, X: np.ndarray, Y: np.ndarray, peso_amostra: np.ndarray = None) -> 'ClassificadorLinear':
        """
            X (n, d); Y (n, K) em [0, 1] (ou (n,) inteiro, convertido para one-hot
            com K = max+1); peso_amostra (n,) ≥ 0 opcional.
        """
        Y = np.asarray(Y)
        if Y.ndim == 1:
            one_hot = np.zeros((len(Y), int(Y.max()) + 1), dtype=np.float32)
            one_hot[np.arange(len(Y)), Y.astype(int)] = 1.0
            Y = one_hot
        if Y.shape[0] != X.shape[0]:
            raise ValueError(f"X tem {X.shape[0]} linhas e Y tem {Y.shape[0]}")

        self.n_classes = Y.shape[1]
        positivos = (Y >= LIMIAR_POSITIVO).sum(axis=0)
        self.ativas = positivos > 0
        if self.verboso and (~self.ativas).any():
            print(f"[Linear] {int((~self.ativas).sum())}/{self.n_classes} classes sem positivo "
                  f"no treino -> score NaN")

        if self.escalonar:
            self.escalonador = Escalonador().ajustar(X)
            X = self.escalonador.transformar(X)

        dev, dt = self.device, self.dtype
        Xa = self._com_bias(X)
        n = Xa.shape[0]
        Yt = torch.as_tensor(Y[:, self.ativas], dtype=dt, device=dev)
        K = Yt.shape[1]
        positivo = Yt >= LIMIAR_POSITIVO

        n_pos = positivo.sum(dim=0).to(dt)
        n_neg = n - n_pos
        if self.balanceado:
            S = torch.where(positivo, n / (2 * n_pos), n / (2 * torch.clamp(n_neg, min=1)))
        else:
            S = torch.ones_like(Yt)
        if peso_amostra is not None:
            p = torch.as_tensor(np.asarray(peso_amostra, dtype=np.float32), dtype=dt, device=dev)
            S = S * p[:, None]
        CS = self.C * S

        if self.perda == 'hinge2':
            Ysinal = torch.where(positivo, 1.0, -1.0).to(dt)

            def perda_e_derivada(Z):
                margem = torch.clamp(1 - Ysinal * Z, min=0)
                return (CS * margem * margem).sum(), -2 * CS * Ysinal * margem
        else:
            def perda_e_derivada(Z):
                valor = (CS * (torch.nn.functional.softplus(Z) - Yt * Z)).sum()
                return valor, CS * (torch.sigmoid(Z) - Yt)

        W = torch.zeros((Xa.shape[1], K), dtype=dt, device=dev, requires_grad=True)

        def gradiente(W_):
            valor, dZ = perda_e_derivada(Xa @ W_)
            return W_ + Xa.T @ dZ, valor

        with torch.no_grad():
            g0, _ = gradiente(W)
            limiar = (self.tol * torch.clamp(torch.minimum(n_pos, n_neg), min=1) / n
                      * torch.linalg.norm(g0, dim=0))

        otimizador = torch.optim.LBFGS([W], lr=1, max_iter=ITER_POR_BLOCO, history_size=20,
                                       tolerance_grad=0, tolerance_change=1e-15,
                                       line_search_fn='strong_wolfe')

        def closure():
            with torch.no_grad():
                g, valor = gradiente(W)
                total = 0.5 * (W * W).sum() + valor
            W.grad = g
            return total

        if self.verboso:
            print(f"[Linear] {self.perda} | L-BFGS em {dev} | n={n} d={Xa.shape[1] - 1} "
                  f"K={K} | até {self.max_iter} iterações")
        iteracoes, convergidas = 0, 0
        inicio = time.perf_counter()
        while iteracoes < self.max_iter:
            otimizador.step(closure)
            anterior, iteracoes = iteracoes, otimizador.state[W]['n_iter']
            with torch.no_grad():
                g, _ = gradiente(W)
                convergidas = int((torch.linalg.norm(g, dim=0) <= limiar).sum())
            if self.verboso:
                sys.stdout.write(_barra_progresso(convergidas, K) + f" classes convergidas | "
                                 f"iter {iteracoes}/{self.max_iter} | {time.perf_counter() - inicio:.0f}s")
                sys.stdout.flush()
            if convergidas == K or iteracoes == anterior:
                break
        if self.verboso:
            print()
            if convergidas < K:
                print(f"[Linear] [Aviso] {K - convergidas}/{K} classes sem atingir a tolerância "
                      f"(iter={iteracoes}).")

        self.W = W.detach()
        self.diagnostico = {'perda': self.perda, 'device': dev, 'iteracoes': int(iteracoes),
                            'classes_convergidas': convergidas, 'classes_ativas': K,
                            'n_treino': int(n), 'tempo_s': round(time.perf_counter() - inicio, 1)}
        del Xa, Yt, S, CS
        if dev == 'cuda':
            torch.cuda.empty_cache()
        return self

    # ---------------------------------------------------------------- predição

    def decidir(self, X: np.ndarray) -> np.ndarray:
        """Scores lineares (n, K) em float32; NaN nas classes inativas."""
        if self.W is None:
            raise RuntimeError("Chame ajustar() antes de decidir().")
        if self.escalonador is not None:
            X = self.escalonador.transformar(X)
        saida = np.full((X.shape[0], self.n_classes), np.nan, dtype=np.float32)
        with torch.no_grad():
            for i in range(0, X.shape[0], LOTE_PREDICAO):
                Z = (self._com_bias(X[i:i + LOTE_PREDICAO]) @ self.W).float().cpu().numpy()
                saida[i:i + LOTE_PREDICAO, self.ativas] = Z
        return saida

    def probabilidade(self, X: np.ndarray) -> np.ndarray:
        """Sigmoide dos scores (só faz sentido com perda='logistica')."""
        if self.perda != 'logistica':
            raise ValueError("probabilidade() só existe para perda='logistica'; use decidir().")
        Z = self.decidir(X)
        return (1.0 / (1.0 + np.exp(-Z))).astype(np.float32)

    def pontuar(self, X: np.ndarray) -> np.ndarray:
        """Score padrão para AUC/fusão: probabilidade (logística) ou decisão (hinge²)."""
        return self.probabilidade(X) if self.perda == 'logistica' else self.decidir(X)


# ============================ TESTE SINTÉTICO ============================

def _teste_sintetico():
    """Separável por construção: as duas perdas devem passar de 0,9 de acurácia."""
    rng = np.random.default_rng(42)
    n, d, K = 500, 20, 5
    centros = rng.normal(0, 3, size=(K, d))
    y = rng.integers(0, K, size=n)
    X = (centros[y] + rng.normal(0, 1, size=(n, d))).astype(np.float32)
    Y = np.zeros((n, K + 1), dtype=np.float32)       # coluna extra sem positivo -> NaN
    Y[np.arange(n), y] = 1.0
    ok = True
    for perda in PERDAS:
        clf = ClassificadorLinear(perda=perda, device='cpu', verboso=False).ajustar(X[:400], Y[:400])
        S = clf.pontuar(X[400:])
        acc = float((np.nanargmax(S, axis=1) == y[400:]).mean())
        nan_ok = bool(np.isnan(S[:, -1]).all())
        print(f"[teste] {perda:9s} acurácia={acc:.3f} | coluna sem positivo NaN={nan_ok} | "
              f"{clf.diagnostico}")
        ok &= acc > 0.9 and nan_ok
    print("[teste] OK" if ok else "[teste] FALHOU")
    return ok


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description="Classificador linear OvR em GPU (TCC v2).")
    parser.add_argument('--teste', action='store_true', help='teste sintético rápido (CPU)')
    args = parser.parse_args()
    if args.teste:
        sys.exit(0 if _teste_sintetico() else 1)
    parser.print_help()
