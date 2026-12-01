from pathlib import Path
import sys
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import dados as dados_mod
from classificador import treino as treino_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod

# ============================ PARÂMETROS ============================
# Modo de votação do ensemble: 'soft' ou 'hard'
VOTING = 'hard'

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


def criar_modelo():
    """
        Cria o VotingClassifier com SVM (RBF) + RandomForest.
        Soft voting exige predict_proba — usa CalibratedClassifierCV no SVM
        (recomendado pelo sklearn 1.9 no lugar de SVC(probability=True)).
    """
    svm_base = SVC(
        kernel=SVM_KERNEL,
        C=SVM_C,
        gamma=SVM_GAMMA,
        class_weight=SVM_CLASS_WEIGHT,
        random_state=treino_mod.RANDOM_STATE,
    )

    if VOTING == 'soft':
        svm = CalibratedClassifierCV(svm_base, ensemble=False, cv=CALIB_CV)
    else:
        svm = svm_base

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        random_state=RF_RANDOM_STATE,
        n_jobs=RF_N_JOBS,
    )

    return VotingClassifier(
        estimators=[('svm', svm), ('rf', rf)],
        voting=VOTING,
    )


def rodar():
    """
        Executa o ensemble SVM + RandomForest com voting (soft/hard) via CV 5-fold
        e salva a avaliação em avaliacoes/avaliacao_<NNN>_<ts>/.
    """
    print(f"Ensemble SVM + RandomForest (voting={VOTING})")

    X, y, nomes, encoder = dados_mod.carregar_dados()
    X, y, encoder = dados_mod.filtrar_classes(X, y, nomes, dados_mod.MIN_AMOSTRAS_POR_CLASSE, encoder)
    X, y, encoder = dados_mod.subamostrar_labels(X, y, encoder, dados_mod.N_LABELS_TREINO)

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset insuficiente para classificação (classes < 2).")

    print(f"[Descritores] {dados_mod.resumo_vetor(nomes)} | Classificador: SVM+RF (voting={VOTING})")

    modelo = criar_modelo()

    print("Executando cross-validation 5-fold (80/20)...")
    inicio = time.perf_counter()
    y_true, y_pred, acuracias = treino_mod.avaliar_cv(modelo, X, y)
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
        'voting': VOTING,
        'svm_kernel': SVM_KERNEL,
        'svm_C': SVM_C,
        'svm_gamma': SVM_GAMMA,
        'svm_class_weight': SVM_CLASS_WEIGHT,
        'svm_calib_cv': CALIB_CV,
        'rf_n_estimators': RF_N_ESTIMATORS,
        'rf_max_depth': RF_MAX_DEPTH,
        'rf_random_state': RF_RANDOM_STATE,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(pasta, f"SVM+RF (voting={VOTING})", metricas, acuracias, tempo, parametros)
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')

    print("Arquivos gerados: resumo.txt, metricas.json, matriz_confusao.png, metricas_classes.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()