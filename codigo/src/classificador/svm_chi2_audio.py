"""
Classificador híbrido multimodal (5 visões):
  - 4 visões de imagem (mel, harmonic, percussive, ROI) com SVM chi² (aproximado),
    soft voting entre elas (reusa SVMChi2PorEspectrograma de svm_chi2.py).
  - 1 visão de áudio (150 features) com XGBoost (GPU, multi:softprob).
  - Votação final: soft voting ponderado entre o ensemble de imagem e o XGBoost.

Sem normalização (StandardScaler): os histogramas LPQ+RLBP somam 1 e o
XGBoost não exige escala.

Dados:
  - imagem: dataset_extracao/      (PATH_SAIDA_EXTRACAO)      — LPQ+RLBP (3384).
  - áudio : extracao_carac_audio/  (PATH_SAIDA_EXTRACAO_AUDIO) — vetor (150).
  Ambas são alinhadas pelo nome do arquivo <rotulo>_<nome>.npz.

Roda via:  python src/classificador/svm_chi2_audio.py  (raiz do repo)
"""

from pathlib import Path
import os
import sys
import gc
import time
import numpy as np
from joblib import Parallel, delayed

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import dados as dados_mod
from classificador import treino as treino_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador.svm_chi2 import (
    SVMChi2PorEspectrograma,
    mascaras_por_tipo,
    TIPOS_ESPECTROGRAMA,
    N_THREADS_SVM,
    SVM_C,
    SVM_CLASS_WEIGHT,
    SVM_MAX_ITER,
    CHI2_SAMPLE_STEPS,
    CALIB_CV,
)
from classificador.xg_rf import (
    _detectar_device,
    _XGBBalanceado,
    XGB_N_ESTIMATORS,
    XGB_MAX_DEPTH,
    XGB_LEARNING_RATE,
    XGB_TREE_METHOD,
    XGB_OBJECTIVE,
    XGB_EVAL_METRIC,
    XGB_DEVICE,
)

# ============================ PARÂMETROS ============================
# Pesos do soft voting final (imagem vs áudio) — ajuste livre aqui.
PESO_IMAGEM = 0.5
PESO_AUDIO = 0.5

# Folds em paralelo via joblib loky. Cada fold treina o ensemble SVM chi²
# (4 SVMs em threads) sequencialmente seguido do XGBoost (GPU).
# X_img é memmap compartilhado entre processos.
N_JOBS_FOLDS = 5

# Teto de threads do XGBoost quando em CPU (os.cpu_count() retorna 128 na VPS).
MAX_N_JOBS_XGB_CPU = 16


# ============================ MODELO ============================
def criar_xgb_audio(num_class: int, device: str):
    """
        XGBoost da visão de áudio (150 features), multi:softprob, GPU (fallback
        CPU). Reusa _XGBBalanceado (balanceamento de classes via sample_weight).
        n_jobs=1 no GPU (não beneficia); no CPU usa até MAX_N_JOBS_XGB_CPU threads.
    """
    n_jobs_xgb = 1 if device == 'cuda' else min(os.cpu_count() or 1, MAX_N_JOBS_XGB_CPU)
    return _XGBBalanceado(
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        tree_method=XGB_TREE_METHOD,
        device=device,
        objective=XGB_OBJECTIVE,
        num_class=num_class,
        n_jobs=n_jobs_xgb,
        eval_metric=XGB_EVAL_METRIC,
        random_state=treino_mod.RANDOM_STATE,
    )


# ============================ FOLD ============================
def _avaliar_fold(X_img, X_audio, y, mascaras, idx_tr, idx_te, fold, num_class):
    """
        Treina o ensemble de imagem (4 SVMs chi², soft voting) sequencialmente
        seguido do XGBoost de áudio, prevê o teste e faz o soft voting final.
        Retorna (fold, device, y_teste, pred, acuracia, t_svm, t_xgb).
    """
    device = _detectar_device()

    # 1) Ensemble de imagem — SVM chi² (CPU, N_THREADS_SVM threads internos)
    t0 = time.perf_counter()
    ens_img = SVMChi2PorEspectrograma(mascaras)
    ens_img.fit(X_img[idx_tr], y[idx_tr])
    t_svm = time.perf_counter() - t0

    # 2) XGBoost de áudio (GPU)
    xgb = criar_xgb_audio(num_class, device)
    t0 = time.perf_counter()
    xgb.fit(X_audio[idx_tr], y[idx_tr])
    t_xgb = time.perf_counter() - t0

    proba_img = ens_img.predict_proba(X_img[idx_te])   # (N_te, C)
    proba_aud = xgb.predict_proba(X_audio[idx_te])     # (N_te, C)
    proba = PESO_IMAGEM * proba_img + PESO_AUDIO * proba_aud
    pred = np.argmax(proba, axis=1)
    acuracia = float(np.mean(pred == y[idx_te]))

    resultado = (fold, device, y[idx_te].copy(), pred.copy(), acuracia, t_svm, t_xgb)

    del ens_img, xgb, proba_img, proba_aud, proba, pred
    gc.collect()

    return resultado


# ============================ CV ============================
def avaliar_cv_multimodal(X_img, X_audio, y, mascaras, num_class,
                          n_splits=treino_mod.K_FOLDS,
                          random_state=treino_mod.RANDOM_STATE):
    """
        CV estratificado paralelo via joblib loky. Cada fold é processado por
        um worker separado, treinando o ensemble SVM chi² e o XGBoost
        sequencialmente (sem ThreadPoolExecutor aninhado). Retorna
        (y_true_out, y_pred_out, acuracias_por_fold).
    """
    folds = treino_mod.obter_folds(X_img, y, n_splits, random_state)
    splits = list(folds.split(X_img, y))
    total = len(splits)

    def gerar_tarefas():
        for fold, (idx_tr, idx_te) in enumerate(splits, start=1):
            yield delayed(_avaliar_fold)(
                X_img, X_audio, y, mascaras, idx_tr, idx_te, fold, num_class
            )

    n_jobs = min(N_JOBS_FOLDS, total)
    print(f"Treinando {total} folds em paralelo (n_jobs={n_jobs})...")

    inicio = time.time()
    sys.stdout.write(f"\r[0/{total}] folds concluídos (  0.0%)  {0.0:5.1f}s")
    sys.stdout.flush()

    resultados = []
    concluidos = 0
    for resultado in Parallel(
        n_jobs=n_jobs, backend='loky', return_as='generator_unordered'
    )(gerar_tarefas()):
        resultados.append(resultado)
        concluidos += 1
        decorrido = time.time() - inicio
        sys.stdout.write(f"\r[{concluidos}/{total}] folds concluídos "
                         f"({100.0 * concluidos / total:5.1f}%)  {decorrido:5.1f}s")
        sys.stdout.flush()

    print()

    resultados.sort(key=lambda r: r[0])

    y_true_out, y_pred_out, acuracias = [], [], []
    soma_svm = 0.0
    soma_xgb = 0.0
    devices = []
    for fold, device, y_t, pred, acc, t_svm, t_xgb in resultados:
        y_true_out.extend(y_t)
        y_pred_out.extend(pred)
        acuracias.append(acc)
        soma_svm += t_svm
        soma_xgb += t_xgb
        devices.append(device)
        print(f"  Fold {fold}: acurácia = {acc:.4f}  "
              f"| SVM {t_svm:.1f}s  XGB {t_xgb:.1f}s  [{device}]")

    print(f"  Totais: SVM {soma_svm:.1f}s | XGBoost {soma_xgb:.1f}s "
          f"| devices={set(devices)}")

    return np.array(y_true_out), np.array(y_pred_out), np.array(acuracias)


# ============================ MAIN ============================
def rodar():
    print("Híbrido multimodal: SVM chi² (imagem) + XGBoost (áudio), soft voting")

    inicio_carga = time.perf_counter()
    X_img, X_audio, y, nomes_img, encoder = dados_mod.carregar_dados_multimodais()
    X_img, X_audio, y, encoder = dados_mod.filtrar_multimodal(X_img, X_audio, y, encoder)
    t_carga = time.perf_counter() - inicio_carga
    print(f"[Carga] {t_carga:.1f}s")

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset insuficiente para classificação (classes < 2).")

    mascaras = mascaras_por_tipo(nomes_img)
    tipo_cols = {t: int(m.sum()) for t, m in mascaras.items()}
    num_class = len(encoder.classes_)

    print(f"[Descritores] imagem: {dados_mod.resumo_vetor(nomes_img)} | "
          f"áudio: {X_audio.shape[1]} features")
    print(f"[Espectrogramas] {tipo_cols}")
    print(f"[Votação final] imagem={PESO_IMAGEM} + áudio={PESO_AUDIO}")
    print(f"[XGBoost] device_config={XGB_DEVICE} | "
          f"n_estimators={XGB_N_ESTIMATORS} | "
          f"n_jobs_cpu_fallback={min(os.cpu_count() or 1, MAX_N_JOBS_XGB_CPU)}")

    inicio = time.perf_counter()
    y_true, y_pred, acuracias = avaliar_cv_multimodal(
        X_img, X_audio, y, mascaras, num_class
    )
    tempo = time.perf_counter() - inicio

    classes = [str(c) for c in encoder.classes_]
    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)

    print(f"\nAcurácia média: {np.mean(acuracias):.4f} ± {np.std(acuracias):.4f}")
    print(f"Accuracy (out-of-fold): {metricas['accuracy']:.4f}")
    print(f"Precision (macro): {metricas['precision_macro']:.4f}")
    print(f"Recall (macro): {metricas['recall_macro']:.4f}")
    print(f"F1 (macro): {metricas['f1_macro']:.4f}")

    parametros = {
        'k_folds': treino_mod.K_FOLDS,
        'random_state': treino_mod.RANDOM_STATE,
        'min_amostras_por_classe': dados_mod.MIN_AMOSTRAS_POR_CLASSE,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
        'peso_imagem': PESO_IMAGEM,
        'peso_audio': PESO_AUDIO,
        'n_jobs_folds': N_JOBS_FOLDS,
        't_carga_s': round(t_carga, 1),
        'tipos_imagem': TIPOS_ESPECTROGRAMA,
        'svm_c': SVM_C,
        'svm_class_weight': SVM_CLASS_WEIGHT,
        'svm_max_iter': SVM_MAX_ITER,
        'chi2_sample_steps': CHI2_SAMPLE_STEPS,
        'calib_cv': CALIB_CV,
        'n_threads_svm': N_THREADS_SVM,
        'xgb_n_estimators': XGB_N_ESTIMATORS,
        'xgb_max_depth': XGB_MAX_DEPTH,
        'xgb_learning_rate': XGB_LEARNING_RATE,
        'xgb_tree_method': XGB_TREE_METHOD,
        'xgb_device_config': XGB_DEVICE,
        'xgb_objective': XGB_OBJECTIVE,
        'xgb_n_jobs_cpu_fallback': min(os.cpu_count() or 1, MAX_N_JOBS_XGB_CPU),
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(
        pasta, "SVM chi² (imagem) + XGBoost (áudio) — soft voting",
        metricas, acuracias, tempo, parametros,
    )
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes,
                                         pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')

    print("Arquivos gerados: resumo.txt, metricas.json, matriz_confusao.png, metricas_classes.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
