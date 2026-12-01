"""
Classificador do cenário 2 (híbrido): deep features + SVM linear.

Carrega os vetores deep (3072 dims) gerados por extrair_deep_features.py,
aplica StandardScaler AJUSTADO SOMENTE NO TREINO e classifica com um SVM
linear balanceado por classe (objetivo do LinearSVC; SVM_BACKEND = 'gpu'
resolve por L-BFGS em PyTorch, 'liblinear' usa o sklearn).

Dois modos:
  - sem --fold : split antigo da CNN (treino.csv -> test.csv de rotulos_cnn/);
  - --fold k   : protocolo unificado (rotulos_cv/fold_<k>/), grava em
                 avaliacoes/cv/<ID>/fold_<k>/. IDs: H1 = backbone ImageNet
                 congelado (deep_extracao_base/), H2 = backbone fine-tuned do
                 fold k (deep_extracao_ft/fold_<k>/).

Roda via:  python src/classificador/cnn_hibrido/cnn_svm.py   (raiz do repo)
           python src/classificador/cnn_hibrido/cnn_svm.py --fold 0 --id H1 --deep-dir deep_extracao_base
"""

from pathlib import Path
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[2]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_EXTRACAO_DEEP, RAIZ_REPO
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador import dados as dados_mod
from classificador import protocolo_cv
from cnn_ponto_ponto import extrair_deep_features as deep_mod
from cnn_ponto_ponto import dataset_cnn as dataset_cnn_mod
from extracao.extracao_lote import _barra_progresso

# ============================ PARÂMETROS ============================

# SVM linear balanceado por classe.
SVM_C = 1.0
SVM_CLASS_WEIGHT = 'balanced'
SVM_MAX_ITER = 3000
SVM_TOL = 1e-4          # tolerância default do sklearn (1e-2 convergia prematuramente)
SVM_DUAL = False        # primal (n_amostras > n_features)
SVM_RANDOM_STATE = 42

# Backend do SVM:
#   'gpu'       -> mesmo objetivo do LinearSVC (L2 + hinge², bias penalizado,
#                  class_weight balanced) resolvido por L-BFGS em PyTorch, com as
#                  K classes do OvR de uma vez (CUDA; sem CUDA, torch na CPU).
#   'liblinear' -> LinearSVC do sklearn, OvR manual em N_JOBS_SVM processos
#                  (~29 h/fold no H1 da VPS; mantido como referência).
SVM_BACKEND = 'gpu'
GPU_MAX_ITER = 5000             # teto de iterações do L-BFGS
GPU_ITER_POR_BLOCO = 50         # iterações entre checagens de convergência
GPU_DTYPE = torch.float64       # precisão do liblinear

# Processos do OvR manual (backend 'liblinear'): cada classe treina um
# LinearSVC binário independente (resultado idêntico ao serial). Teto 16, como
# extracao_lote.MAX_WORKERS (na VPS os.cpu_count() reporta 128).
N_JOBS_SVM = min(os.cpu_count() or 1, 16)

# Diagnóstico do último treino em GPU (vai para os parâmetros da avaliação).
_ULTIMO_TREINO_GPU = {}

# Aplicar StandardScaler (ajustado SOMENTE no treino) antes do SVM.
APLICAR_SCALER = True

# Splits da CNN (gerados por estratificacao.py — 70/15/15).
CSV_TREINO = RAIZ_REPO / 'rotulos_cnn' / 'treino.csv'
CSV_TESTE = RAIZ_REPO / 'rotulos_cnn' / 'test.csv'

# Pasta com os vetores deep (.npz).
DIR_DEEP = PATH_SAIDA_EXTRACAO_DEEP

# Nome exibido/modelo na avaliação.
NOME_MODELO_AVAL = 'CNN (deep features) + SVM linear (híbrido)'

# ID padrão no protocolo unificado (H1 = ImageNet congelado; H2 = fine-tuned).
ID_MODELO = 'H1'


# ============================ CARREGAMENTO ============================

def _carregar_split(csv_path: Path, dir_deep: Path = DIR_DEEP):
    """
        Lê um CSV de split e carrega o vetor deep de cada amostra
        (dados.carregar_por_csv, ordem do CSV preservada).

        Retorna (X, y): X (N, n_features) float32; y (N,) taxon id (string).
    """
    X, _, rotulos, _, _ = dados_mod.carregar_por_csv(csv_path, dir_deep)
    return X, rotulos


def carregar_splits(csv_treino: Path = CSV_TREINO,
                    csv_teste: Path = CSV_TESTE,
                    dir_deep: Path = DIR_DEEP):
    """
        Carrega treino e teste, codifica os rótulos com um LabelEncoder sobre a
        união (mesmo mapeamento nos dois splits).

        Retorna (X_train, y_train, X_test, y_test, encoder).
    """
    print(f"Carregando treino ({csv_treino.name})...")
    X_train, y_train_str = _carregar_split(csv_treino, dir_deep)

    print(f"Carregando teste ({csv_teste.name})...")
    X_test, y_test_str = _carregar_split(csv_teste, dir_deep)

    encoder = LabelEncoder()
    encoder.fit(np.concatenate([y_train_str, y_test_str]))

    y_train = encoder.transform(y_train_str)
    y_test = encoder.transform(y_test_str)

    return X_train, y_train, X_test, y_test, encoder


# ============================ CLASSIFICADOR ============================

def criar_modelo():
    """
        LinearSVC binário balanceado por classe (liblinear), single-thread.
        É chamado uma vez POR classe no OvR manual (ver treinar_e_avaliar),
        com N_JOBS_SVM classes em paralelo.
    """
    return LinearSVC(
        C=SVM_C,
        class_weight=SVM_CLASS_WEIGHT,
        dual=SVM_DUAL,
        tol=SVM_TOL,
        max_iter=SVM_MAX_ITER,
        random_state=SVM_RANDOM_STATE,
    )


def _treinar_classe(indice: int, classe, X_train, y_train, X_test):
    """
        Um passo do OvR: LinearSVC binário (classe vs resto).
        Retorna (indice, decision_function no teste).
    """
    y_bin = (y_train == classe).astype(np.int32)
    clf = criar_modelo()
    clf.fit(X_train, y_bin)
    return indice, clf.decision_function(X_test)


def treinar_ovr_gpu(X_train, y_train, X_test, rotulos) -> np.ndarray:
    """
        OvR do LinearSVC resolvido em GPU: minimiza, para cada classe k,

            f_k(w) = 0.5·||w||² + C · Σ_i s_ik · max(0, 1 − y_ik·(x_i·w))²

        com x_i = [x | 1] (bias penalizado, intercept_scaling=1 do liblinear),
        y_ik = +1/−1 (classe k vs resto) e s_ik = pesos 'balanced' do problema
        binário. As K funções são independentes, então otimizamos a soma com
        uma matriz W (d+1, K) num único L-BFGS.

        Parada igual à do liblinear (primal): ||∇f_k|| ≤ tol · max(min(n+, n−), 1)/n · ||∇f_k(0)||
        para todas as classes, ou GPU_MAX_ITER iterações.

        Retorna a decision_function no teste, shape (n_teste, K).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("[SVM] [Aviso] CUDA indisponível — L-BFGS em torch na CPU (mais lento).")

    def com_bias(X):
        X = torch.as_tensor(X, dtype=GPU_DTYPE, device=device)
        return torch.cat([X, torch.ones((X.shape[0], 1), dtype=GPU_DTYPE, device=device)], dim=1)

    Xa = com_bias(X_train)
    Xte = com_bias(X_test)
    n, K = Xa.shape[0], len(rotulos)

    y_t = torch.as_tensor(np.array(y_train), device=device)   # cópia: o array original é somente leitura
    alvo = torch.as_tensor(rotulos, device=device)
    positivo = y_t[:, None] == alvo[None, :]                        # (n, K)
    Y = torch.where(positivo, 1.0, -1.0).to(GPU_DTYPE)

    n_pos = positivo.sum(dim=0).to(GPU_DTYPE)
    n_neg = n - n_pos
    if SVM_CLASS_WEIGHT == 'balanced':
        S = torch.where(positivo, n / (2 * n_pos), n / (2 * n_neg))
    else:
        S = torch.ones_like(Y)
    coef = 2 * SVM_C * S * Y                                        # derivada do hinge²

    W = torch.zeros((Xa.shape[1], K), dtype=GPU_DTYPE, device=device, requires_grad=True)

    def gradiente(W_):
        margem = torch.clamp(1 - Y * (Xa @ W_), min=0)
        return W_ - Xa.T @ (coef * margem), margem

    with torch.no_grad():
        g0, _ = gradiente(W)
        limiar = (SVM_TOL * torch.clamp(torch.minimum(n_pos, n_neg), min=1) / n
                  * torch.linalg.norm(g0, dim=0))

    otimizador = torch.optim.LBFGS([W], lr=1, max_iter=GPU_ITER_POR_BLOCO, history_size=20,
                                   tolerance_grad=0, tolerance_change=1e-15,
                                   line_search_fn='strong_wolfe')

    def closure():
        with torch.no_grad():
            g, margem = gradiente(W)
            perda = 0.5 * (W * W).sum() + SVM_C * (S * margem * margem).sum()
        W.grad = g
        return perda

    print(f"[SVM] L-BFGS em {device} ({K} classes de uma vez, até {GPU_MAX_ITER} iterações)...")
    iteracoes, convergidas = 0, 0
    inicio = time.perf_counter()
    while iteracoes < GPU_MAX_ITER:
        otimizador.step(closure)
        anterior, iteracoes = iteracoes, otimizador.state[W]['n_iter']

        with torch.no_grad():
            g, _ = gradiente(W)
            convergidas = int((torch.linalg.norm(g, dim=0) <= limiar).sum())

        sys.stdout.write(_barra_progresso(convergidas, K) + f" classes convergidas | "
                         f"iter {iteracoes}/{GPU_MAX_ITER} | {time.perf_counter() - inicio:.0f}s")
        sys.stdout.flush()

        if convergidas == K or iteracoes == anterior:   # convergiu ou o L-BFGS estagnou
            break
    print()

    if convergidas < K:
        print(f"[SVM] [Aviso] {K - convergidas}/{K} classes sem atingir a tolerância "
              f"(iter={iteracoes}).")

    _ULTIMO_TREINO_GPU.update({'device': device, 'iteracoes': iteracoes,
                               'classes_convergidas': convergidas})

    with torch.no_grad():
        return (Xte @ W).cpu().numpy()


def treinar_e_avaliar(X_train, y_train, X_test, y_test):
    """
        Treina e avalia o SVM linear no split treino/teste.

        Aplica StandardScaler AJUSTADO SOMENTE NO TREINO (fit no treino,
        transform nos dois), evitando vazamento.

        O multiclasse é resolvido por OvR MANUAL (um LinearSVC binário por
        classe), com N_JOBS_SVM classes em paralelo (joblib) e barra de
        progresso por classe concluída. A predição é o argmax das
        decision_function.

        Retorna (y_test, y_pred, scaler, scores, rotulos):
        - y_test : rótulos reais do teste (int);
        - y_pred : predições do teste (int);
        - scaler : StandardScaler usado (ou None se APLICAR_SCALER=False);
        - scores : decision_function (n_test, n_classes) — top-k;
        - rotulos: classe de cada coluna de scores.
    """
    scaler = None

    if APLICAR_SCALER:
        inicio_scaler = time.perf_counter()
        scaler = StandardScaler()
        scaler.fit(X_train)

        # Guarda contra variância zero: dimensões constantes no treino têm
        # scale_ == 0 -> divisão por zero -> NaN. Forçamos scale_ = 1 nessas
        # colunas (deixam de ser escaladas, sem gerar NaN) ANTES de transformar.
        constantes = int(np.sum(scaler.scale_ == 0))
        if constantes:
            scaler.scale_[scaler.scale_ == 0] = 1.0
            print(f"[Scaler] {constantes} dimensão(ões) constante(s) no treino "
                  f"-> scale_ forçado a 1 (evita NaN)")

        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        print(f"[Scaler] ajuste + transformação em {time.perf_counter() - inicio_scaler:.2f}s")

    rotulos = np.unique(y_train)
    n_classes = len(rotulos)
    inicio_svm = time.perf_counter()

    if SVM_BACKEND == 'gpu':
        decisao = treinar_ovr_gpu(X_train, y_train, X_test, rotulos).T   # (K, n_test)
    else:
        decisao = np.zeros((n_classes, X_test.shape[0]), dtype=np.float64)
        print(f"[SVM] Treinando LinearSVC (OvR manual, {n_classes} classes, "
              f"{N_JOBS_SVM} processos)...")

        tarefas = (delayed(_treinar_classe)(i, classe, X_train, y_train, X_test)
                   for i, classe in enumerate(rotulos))
        resultados = Parallel(n_jobs=N_JOBS_SVM, return_as='generator_unordered')(tarefas)

        for concluidas, (i, decisao_classe) in enumerate(resultados, start=1):
            decisao[i] = decisao_classe   # (n_test,) por classe
            sys.stdout.write(_barra_progresso(concluidas, n_classes))
            sys.stdout.flush()
        print()

    print(f"[SVM] treino em {time.perf_counter() - inicio_svm:.2f}s")

    y_pred = rotulos[np.argmax(decisao, axis=0)]

    return y_test, y_pred, scaler, decisao.T, rotulos


# ============================ PARÂMETROS (AVALIAÇÃO) ============================

def montar_parametros(scaler, n_treino: int, n_teste: int) -> dict:
    """
        Dict de parâmetros com o detalhamento pedido: backbone utilizado,
        agregação e se houve normalização — além da configuração do SVM e
        do split.
    """
    return {
        # ---- Backbone / extração ----
        'backbone': deep_mod.NOME_MODELO,
        'pretrained': deep_mod.PRETRAINED,
        'num_classes_extrator': deep_mod.NUM_CLASSES,
        'agregacao': 'max/media/desvio (5 janelas)',
        'estatisticas': list(deep_mod.ESTATISTICAS),
        'janelas_por_amostra': dataset_cnn_mod.N_JANELAS_TESTE,
        'largura_alvo_colunas': dataset_cnn_mod.TAMANHO_ALVO_COLUNAS,
        'dir_deep': str(DIR_DEEP),
        # ---- Normalização ----
        'normalizado': bool(scaler is not None),
        'scaler': 'StandardScaler (fit apenas no treino)' if scaler is not None else 'nenhum',
        # ---- Classificador ----
        'classificador': ('SVM linear L2/hinge² (objetivo do LinearSVC) — L-BFGS em GPU'
                          if SVM_BACKEND == 'gpu'
                          else f'LinearSVC (OvR manual, {N_JOBS_SVM} processos)'),
        'svm_backend': SVM_BACKEND,
        'svm_c': SVM_C,
        'class_weight': SVM_CLASS_WEIGHT,
        'svm_tol': SVM_TOL,
        **({'gpu_max_iter': GPU_MAX_ITER, **_ULTIMO_TREINO_GPU} if SVM_BACKEND == 'gpu'
           else {'svm_max_iter': SVM_MAX_ITER, 'svm_dual': SVM_DUAL,
                 'random_state': SVM_RANDOM_STATE}),
        # ---- Split ----
        'split': 'CNN 70/15/15 (treino=treino.csv, teste=test.csv)',
        'n_amostras_treino': n_treino,
        'n_amostras_teste': n_teste,
    }


# ============================ MAIN ============================

def rodar():
    """
        Orquestra: carrega splits -> treina/evalua -> salva avaliação em
        avaliacoes/avaliacao_<NNN>_<ts>/.
    """
    print("CNN (deep features) + SVM linear — avaliação no split de teste\n")

    for csv in (CSV_TREINO, CSV_TESTE):
        if not csv.exists():
            print(f"[ERRO] {csv} não encontrado. Rode gerar_dataset_comp.py antes.")
            sys.exit(1)

    if not Path(DIR_DEEP).exists():
        print(f"[ERRO] {DIR_DEEP} não encontrado. Rode extrair_deep_features.py antes.")
        sys.exit(1)

    X_train, y_train, X_test, y_test, encoder = carregar_splits()

    if len(np.unique(y_train)) < 2:
        raise ValueError("Dataset de treino insuficiente (classes < 2).")

    classes = [str(c) for c in encoder.classes_]

    print(f"[Descritores] deep features | dim={X_train.shape[1]} | "
          f"treino={len(X_train)} | teste={len(X_test)} | classes={len(classes)}")
    print(f"[Scaler] {'StandardScaler (fit no treino)' if APLICAR_SCALER else 'desativado'}")

    inicio = time.perf_counter()
    y_test, y_pred, scaler, _, _ = treinar_e_avaliar(X_train, y_train, X_test, y_test)
    tempo = time.perf_counter() - inicio

    metricas = metricas_mod.calcular_metricas(y_test, y_pred, classes)

    print(f"\nAcurácia (teste): {metricas['accuracy']:.4f}")
    print(f"Precisão (macro): {metricas['precision_macro']:.4f}")
    print(f"Recall (macro): {metricas['recall_macro']:.4f}")
    print(f"F1-Score (macro): {metricas['f1_macro']:.4f}")

    parametros = montar_parametros(scaler, len(X_train), len(X_test))

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(
        pasta, NOME_MODELO_AVAL, metricas,
        acuracias_fold=[metricas['accuracy']],
        tempo=tempo, parametros=parametros, eh_cv=False,
    )
    avaliacao_mod.plotar_matriz_confusao(
        metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png'
    )
    avaliacao_mod.plotar_metricas_classes(
        metricas['por_classe'], pasta / 'metricas_classes.png'
    )

    print("Arquivos gerados: resumo.txt, metricas.json, matriz_confusao.png, metricas_classes.png")

    return pasta


def rodar_fold(fold: int, id_modelo: str = ID_MODELO, dir_deep: Path = DIR_DEEP):
    """
        Protocolo unificado: SVM linear nos deep features de `dir_deep`,
        treino = rotulos_cv/fold_<k>/treino.csv, teste = teste.csv.
        Grava em avaliacoes/cv/<id_modelo>/fold_<k>/.
    """
    dir_deep = Path(dir_deep)
    if not dir_deep.is_absolute():
        dir_deep = RAIZ_REPO / dir_deep
    if not dir_deep.exists():
        print(f"[ERRO] {dir_deep} não encontrado. Rode extrair_deep_features.py antes.")
        sys.exit(1)

    print(f"[{id_modelo}] Deep features + SVM linear ({SVM_BACKEND}) | fold {fold} | "
          f"vetores: {dir_deep}")

    X_tr, y_tr, X_te, y_te, caminhos_te, nomes = protocolo_cv.carregar_fold(fold, dir_deep)
    classes = protocolo_cv.ler_classes()
    print(f"[Descritores] deep features | dim={X_tr.shape[1]} | treino={len(X_tr)} | "
          f"teste={len(X_te)} | classes={len(classes)}")

    inicio = time.perf_counter()
    y_te, y_pred, scaler, scores, ids = treinar_e_avaliar(X_tr, y_tr, X_te, y_te)
    tempo = time.perf_counter() - inicio

    parametros = montar_parametros(scaler, len(X_tr), len(X_te))
    parametros.update({
        'split': f'rotulos_cv/fold_{fold} (treino.csv -> teste.csv)',
        'dir_deep': str(dir_deep),
        'dim_vetor': int(X_tr.shape[1]),
        'extrator': 'ImageNet congelado' if id_modelo == 'H1' else 'fine-tuned (checkpoint do fold)',
    })

    # Treino e predição acontecem no mesmo laço OvR (decision_function por
    # classe): o tempo total é registrado como treino; inferência ~0.
    protocolo_cv.avaliar_fold(id_modelo, fold, NOME_MODELO_AVAL, y_te, y_pred, caminhos_te,
                              tempo, 0.0, parametros, scores=scores, ids_classes=ids,
                              classes=classes)


def _args_extra(parser):
    parser.add_argument('--deep-dir', type=Path, default=DIR_DEEP,
                        help='Pasta dos .npz deep (padrão: PATH_SAIDA_EXTRACAO_DEEP). '
                             'H2: deep_extracao_ft/fold_<k>.')


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    args = protocolo_cv.argumentos("Deep features + SVM linear (cenário híbrido).",
                                   id_padrao=ID_MODELO, extra=_args_extra)
    if args.fold is None:
        rodar()
    else:
        rodar_fold(args.fold, args.id, args.deep_dir)
