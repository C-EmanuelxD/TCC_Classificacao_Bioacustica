from pathlib import Path
import sys
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import dados as dados_mod
from classificador import treino as treino_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod

# ============================ PARÂMETROS ============================
# SVM
SVM_KERNEL = 'rbf'
SVM_C = 1.0
SVM_GAMMA = 'scale'
SVM_CLASS_WEIGHT = 'balanced'   # pondera classes pelo inverso da frequência
CALIB_CV = 3

# Random Forest
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 30        # limitado para reduzir memória (evita OOM na VPS)
RF_MIN_SAMPLES_LEAF = 10 # cap garantido de folhas (~10x menos memória)
RF_N_JOBS = 3            # 5 folds x 3 threads = 15 núcleos (16 na VPS)
RF_RANDOM_STATE = treino_mod.RANDOM_STATE

TOP_N_FEATURES = metricas_mod.TOP_N_FEATURES

# Quais classificadores executar: 'ambos', 'svm' ou 'rf'
CLASSIFICADORES = 'ambos'


def criar_svm():
    return CalibratedClassifierCV(
        SVC(
            kernel=SVM_KERNEL,
            C=SVM_C,
            gamma=SVM_GAMMA,
            class_weight=SVM_CLASS_WEIGHT,
            random_state=treino_mod.RANDOM_STATE,
        ),
        ensemble=False,
        cv=CALIB_CV,
    )


def criar_rf():
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        random_state=RF_RANDOM_STATE,
        n_jobs=RF_N_JOBS,
    )


def rodar_svm(X, y, classes, encoder):
    print("\n" + "=" * 50)
    print("SVM (RBF) — classificação separada")
    print("=" * 50)

    modelo = criar_svm()
    inicio = time.perf_counter()
    y_true, y_pred, acuracias = treino_mod.avaliar_cv(modelo, X, y)
    tempo = time.perf_counter() - inicio

    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)
    _imprimir_resumo("SVM (RBF)", metricas, acuracias)

    parametros = {
        'k_folds': treino_mod.K_FOLDS,
        'random_state': treino_mod.RANDOM_STATE,
        'min_amostras_por_classe': dados_mod.MIN_AMOSTRAS_POR_CLASSE,
        'svm_kernel': SVM_KERNEL,
        'svm_C': SVM_C,
        'svm_gamma': SVM_GAMMA,
        'svm_class_weight': SVM_CLASS_WEIGHT,
        'svm_calib_cv': CALIB_CV,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")
    avaliacao_mod.salvar_avaliacao(pasta, "SVM (RBF)", metricas, acuracias, tempo, parametros)
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')


def rodar_rf(X, y, nomes, classes, encoder):
    print("\n" + "=" * 50)
    print("Random Forest — classificação separada")
    print("=" * 50)

    modelo = criar_rf()
    inicio = time.perf_counter()
    y_true, y_pred, acuracias, importancias_folds = treino_mod.avaliar_cv(modelo, X, y, retornar_importancias=True)
    tempo = time.perf_counter() - inicio

    metricas = metricas_mod.calcular_metricas(y_true, y_pred, classes)
    _imprimir_resumo("Random Forest", metricas, acuracias)

    importancias, nomes_imp = metricas_mod.importancias_rf(importancias_folds, nomes)
    top = metricas_mod.top_features(importancias, nomes_imp, TOP_N_FEATURES)

    print("\nTop características mais importantes (média entre folds):")
    for nome, importancia in top:
        print(f"  {importancia:.5f}  {nome}")

    agregado = metricas_mod.agregar_importancia(importancias, nomes_imp)
    print("\nImportância agregada:")
    for chave, sub in agregado.items():
        ordenado = sorted(sub.items(), key=lambda kv: -kv[1])
        texto = ", ".join(f"{k}={v:.3f}" for k, v in ordenado)
        print(f"  {chave}: {texto}")

    parametros = {
        'k_folds': treino_mod.K_FOLDS,
        'random_state': treino_mod.RANDOM_STATE,
        'min_amostras_por_classe': dados_mod.MIN_AMOSTRAS_POR_CLASSE,
        'rf_n_estimators': RF_N_ESTIMATORS,
        'rf_max_depth': RF_MAX_DEPTH,
        'rf_random_state': RF_RANDOM_STATE,
        'top_n_features': TOP_N_FEATURES,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")
    avaliacao_mod.salvar_avaliacao(pasta, "Random Forest", metricas, acuracias, tempo, parametros)
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')
    avaliacao_mod.plotar_importancia_features(importancias, nomes_imp, pasta / 'importancia_features.png', TOP_N_FEATURES)

    try:
        with open(pasta / 'top_features.txt', 'w', encoding='utf-8') as f:
            f.write("Top características mais importantes (Random Forest):\n")
            for nome, importancia in top:
                f.write(f"  {importancia:.5f}  {nome}\n")
            f.write("\nImportância agregada:\n")
            for chave, sub in agregado.items():
                ordenado = sorted(sub.items(), key=lambda kv: -kv[1])
                f.write(f"  {chave}: " + ", ".join(f"{k}={v:.3f}" for k, v in ordenado) + "\n")
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {pasta / 'top_features.txt'}: {e}")


def _imprimir_resumo(nome, metricas, acuracias):
    print(f"\n{nome}")
    print(f"Acurácia média ± desvio: {np.mean(acuracias):.4f} ± {np.std(acuracias):.4f}")
    print(f"Accuracy (out-of-fold): {metricas['accuracy']:.4f}")
    print(f"Precision (macro): {metricas['precision_macro']:.4f}")
    print(f"Recall (macro): {metricas['recall_macro']:.4f}")
    print(f"F1 (macro): {metricas['f1_macro']:.4f}")


def rodar(classificadores=None):
    if classificadores is None:
        classificadores = CLASSIFICADORES

    classificadores = str(classificadores).strip().lower()

    if classificadores not in ('ambos', 'svm', 'rf'):
        raise ValueError(
            f"Opção inválida '{classificadores}'. Use 'ambos', 'svm' ou 'rf'."
        )

    print(f"Classificadores selecionados: {classificadores}")

    X, y, nomes, encoder = dados_mod.carregar_dados()
    X, y, encoder = dados_mod.filtrar_classes(X, y, nomes, dados_mod.MIN_AMOSTRAS_POR_CLASSE, encoder)
    X, y, encoder = dados_mod.subamostrar_labels(X, y, encoder, dados_mod.N_LABELS_TREINO)

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset insuficiente para classificação (classes < 2).")

    classes = [str(c) for c in encoder.classes_]
    print(f"[Descritores] {dados_mod.resumo_vetor(nomes)} | Classificador: SVM/RF (separados)")

    if classificadores in ('ambos', 'svm'):
        rodar_svm(X, y, classes, encoder)

    if classificadores in ('ambos', 'rf'):
        rodar_rf(X, y, nomes, classes, encoder)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    escolha = sys.argv[1] if len(sys.argv) > 1 else CLASSIFICADORES
    rodar(escolha)