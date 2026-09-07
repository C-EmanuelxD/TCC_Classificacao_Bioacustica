"""
Classificador SVM com kernel chi-quadrado (aproximado) + soft voting por tipo de espectrograma.

Estratégia:
  1. Divide o vetor LPQ+RLBP (3384 cols) em 4 subvetores por tipo de espectrograma
     (mel, harmonic, percussive, mascara — 846 cols cada).
  2. Para cada tipo, treina um LinearSVC envolvido por AdditiveChi2Sampler
     (aproximação do kernel chi-quadrado aditivo) e CalibratedClassifierCV
     (adiciona predict_proba ao LinearSVC).
  3. No predict, faz soft voting (média das predict_proba dos 4 SVMs).

Roda via:  python src/classificador/svm_chi2.py  (raiz do repo)
"""

from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import dados as dados_mod
from classificador import treino as treino_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
import pre_processamento.segmentacao as segmentacao

# ============================ PARÂMETROS ============================
# SVM linear (calibrado p/ predict_proba)
SVM_C = 1.0
SVM_CLASS_WEIGHT = 'balanced'
SVM_MAX_ITER = 10000
SVM_RANDOM_STATE = treino_mod.RANDOM_STATE

# Aproximação do kernel chi-quadrado (aditivo)
CHI2_SAMPLE_STEPS = 2       # 846 → 846*(2*2+1) = 4230 features por tipo

# Calibração (gera predict_proba a partir de decision_function do LinearSVC)
CALIB_CV = 3

# Tipos de espectrograma presentes no vetor lpq_rlbp
TIPOS_ESPECTROGRAMA = ['mel', 'harmonic', 'percussive', segmentacao.NOME_TIPO_MASCARA]

# Folds em série (linear é leve em memória, mas 4 SVMs por fold)
N_JOBS_FOLDS = 3

# Threads para treinar os 4 SVMs (um por espectrograma) em paralelo.
# A liblinear libera o GIL (with nogil), então threads dão paralelismo real.
N_THREADS_SVM = 4


# ============================ FUNÇÕES ============================
def criar_estimador_chi2():
    """
        Pipeline [AdditiveChi2Sampler → LinearSVC].
        AdditiveChi2Sampler mapeia as features para um espaço que aproxima
        o kernel chi-quadrado aditivo, permitindo usar SVM linear em vez de O(n²).
        LinearSVC: dual='auto' escolhe primal/solver automaticamente; max_iter alto
        para garantir convergência com ~170 classes (OvR).
    """
    return Pipeline([
        ('chi2', AdditiveChi2Sampler(sample_steps=CHI2_SAMPLE_STEPS)),
        ('svm', LinearSVC(
            C=SVM_C,
            class_weight=SVM_CLASS_WEIGHT,
            dual='auto',
            max_iter=SVM_MAX_ITER,
            random_state=SVM_RANDOM_STATE,
        )),
    ])


def criar_svm_chi2_calibrado():
    """
        CalibratedClassifierCV envolve o LinearSVC (que só tem decision_function)
        e gera predict_proba via calibração sigmoid (Platt) com cv=CALIB_CV folds.
    """
    return CalibratedClassifierCV(criar_estimador_chi2(), cv=CALIB_CV)


def _treinar_tipo(tipo, X_tipo, y):
    """Treina um SVM chi² calibrado num subvetor de um espectrograma."""
    modelo = criar_svm_chi2_calibrado()
    modelo.fit(X_tipo, y)
    return tipo, modelo


def mascaras_por_tipo(nomes):
    """
        Retorna dict {tipo: np.ndarray(bool)} indicando as colunas de cada
        espectrograma. Funciona para qualquer ordenação do vetor, desde que
        os nomes sigam o padrão '{tipo}_{descritor}_{bin}_{estatistica}'.
    """
    nomes = [str(n) for n in nomes]
    return {
        tipo: np.array([n.split('_')[0] == tipo for n in nomes])
        for tipo in TIPOS_ESPECTROGRAMA
    }


# ============================ COMPOSITE ============================
class SVMChi2PorEspectrograma:
    """
        Ensemble: um SVM chi² (aproximado) por tipo de espectrograma,
        com soft voting (média das predict_proba).
    """

    def __init__(self, mascaras):
        self.mascaras = mascaras
        self.modelos = {}

    def fit(self, X, y):
        with ThreadPoolExecutor(max_workers=N_THREADS_SVM) as executor:
            futuros = {
                executor.submit(_treinar_tipo, tipo, X[:, mascara], y): tipo
                for tipo, mascara in self.mascaras.items()
            }
            for futuro in as_completed(futuros):
                tipo = futuros[futuro]
                _, modelo = futuro.result()
                self.modelos[tipo] = modelo
        return self

    def predict_proba(self, X):
        probas = np.stack([
            self.modelos[tipo].predict_proba(X[:, mascara])
            for tipo, mascara in self.mascaras.items()
        ], axis=0)
        return np.mean(probas, axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ============================ MAIN ============================
def rodar():
    """
        Executa SVM chi² (aproximado, soft voting por espectrograma) via CV 5-fold
        (folds em série) e salva a avaliação em avaliacoes/avaliacao_<NNN>_<ts>/.
    """
    # Vetor LPQ+RLBP: sem StandardScaler (histogramas já somam 1; scaler geraria negativos
    # que quebram o AdditiveChi2Sampler, que exige features >= 0)
    treino_mod.APLICAR_SCALER = False

    print("SVM chi² (aproximado) + soft voting por espectrograma")

    X, y, nomes, encoder = dados_mod.carregar_dados()
    X, y, encoder = dados_mod.filtrar_classes(X, y, nomes, dados_mod.MIN_AMOSTRAS_POR_CLASSE, encoder)
    X, y, encoder = dados_mod.subamostrar_labels(X, y, encoder, dados_mod.N_LABELS_TREINO)

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset insuficiente para classificação (classes < 2).")

    mascaras = mascaras_por_tipo(nomes)
    tipo_cols = {t: int(m.sum()) for t, m in mascaras.items()}
    print(f"[Descritores] {dados_mod.resumo_vetor(nomes)} | Classificador: SVM chi² (aprox.)")
    print(f"[Espectrogramas] {tipo_cols}")

    modelo = SVMChi2PorEspectrograma(mascaras)

    print(f"Executando cross-validation 5-fold (80/20) — folds em série (n_jobs={N_JOBS_FOLDS})...")
    inicio = time.perf_counter()
    y_true, y_pred, acuracias = treino_mod.avaliar_cv(modelo, X, y, n_jobs=N_JOBS_FOLDS)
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
        'svm_c': SVM_C,
        'svm_class_weight': SVM_CLASS_WEIGHT,
        'svm_max_iter': SVM_MAX_ITER,
        'chi2_sample_steps': CHI2_SAMPLE_STEPS,
        'calib_cv': CALIB_CV,
        'tipos': TIPOS_ESPECTROGRAMA,
        'n_threads_svm': N_THREADS_SVM,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(pasta, "SVM chi² (aprox.) + soft voting/espectrograma",
                                   metricas, acuracias, tempo, parametros)
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes,
                                         pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')

    print("Arquivos gerados: resumo.txt, metricas.json, matriz_confusao.png, metricas_classes.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    rodar()
