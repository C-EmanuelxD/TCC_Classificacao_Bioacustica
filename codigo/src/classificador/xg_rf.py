from pathlib import Path
import sys
import time
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from classificador import dados as dados_mod
from classificador import treino as treino_mod
from classificador import metricas as metricas_mod
from classificador import avaliacao as avaliacao_mod
from classificador import protocolo_cv
from dataset_path import PATH_SAIDA_EXTRACAO

# ============================ PARÂMETROS ============================
# Modo de votação: soft (média das probabilidades) — exige predict_proba
VOTING = 'soft'

# XGBoost (GPU)
XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.3
XGB_TREE_METHOD = 'hist'
XGB_OBJECTIVE = 'multi:softprob'   # probabilidades por classe (p/ soft voting)
XGB_N_JOBS = 1                     # 1 thread de CPU; o pesado fica na GPU
XGB_EVAL_METRIC = 'mlogloss'

# Device desejado ('cuda'). Detectado de fato em _detectar_device() (fallback CPU).
XGB_DEVICE = 'cuda'

# Balanceamento de classes via sample_weight (XGBoost não tem class_weight nativo).
XGB_BALANCEAR_CLASSES = True

# Random Forest (mesmos valores do svm_rf)
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 30
RF_MIN_SAMPLES_LEAF = 10
RF_N_JOBS = 3
RF_RANDOM_STATE = treino_mod.RANDOM_STATE

# Folds em série (1 XGBoost por vez na GPU) para não estourar VRAM
N_JOBS_FOLDS = 1

# ID do modelo no protocolo unificado (avaliacoes/cv/<ID>/) — modo --fold.
ID_MODELO = 'C1'

# ============================ DETECÇÃO DE DEVICE ============================
_device = None   # cache: 'cuda' ou 'cpu'


def _detectar_device() -> str:
    """
        Retorna o device a usar no XGBoost ('cuda' ou 'cpu'), cacheado.

        Faz uma probe real (fit minúsculo) porque alguns builds/wheels do
        XGBoost não têm kernel para a GPU (ex.: Pascal/GTX 1050 Ti com wheel
        recente). Se CUDA falhar, cai para CPU com aviso.
    """
    global _device

    if _device is not None:
        return _device

    if XGB_DEVICE != 'cuda':
        _device = XGB_DEVICE
        return _device

    try:
        rng = np.random.default_rng(0)
        Xp = rng.normal(size=(32, 5)).astype(np.float32)
        yp = np.random.default_rng(1).integers(0, 3, size=32)
        XGBClassifier(
            n_estimators=1, max_depth=1, tree_method='hist',
            device='cuda', objective=XGB_OBJECTIVE, num_class=3,
            n_jobs=1, random_state=treino_mod.RANDOM_STATE,
        ).fit(Xp, yp)
        _device = 'cuda'
    except Exception as e:
        print(f"[xg_rf] CUDA indisponível para o XGBoost ({e}). Usando CPU.")
        _device = 'cpu'

    return _device


# ============================ MODELO ============================
class _XGBBalanceado(XGBClassifier):
    """
        XGBClassifier com balanceamento de classes via sample_weight.

        O XGBoost não tem `class_weight` nativo (só `scale_pos_weight`, binário).
        Aqui o `fit` calcula o peso balanceado (inverso da frequência) a partir
        do próprio `y` de treino, aplicando a cada fold sem vazamento.
    """
    def fit(self, X, y, sample_weight=None, **kwargs):
        if XGB_BALANCEAR_CLASSES and sample_weight is None:
            sample_weight = compute_sample_weight('balanced', y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def criar_modelo(num_class: int):
    """
        Cria o VotingClassifier com XGBoost (GPU) + RandomForest, soft voting.
        num_class = nº de classes (necessário p/ multi:softprob).
    """
    device = _detectar_device()

    xgb = _XGBBalanceado(
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        tree_method=XGB_TREE_METHOD,
        device=device,
        objective=XGB_OBJECTIVE,
        num_class=num_class,
        n_jobs=XGB_N_JOBS,
        eval_metric=XGB_EVAL_METRIC,
        random_state=treino_mod.RANDOM_STATE,
    )

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        random_state=RF_RANDOM_STATE,
        n_jobs=RF_N_JOBS,
    )

    return VotingClassifier(
        estimators=[('xgb', xgb), ('rf', rf)],
        voting=VOTING,
    )


def rodar():
    """
        Executa o ensemble XGBoost + RandomForest (soft voting) via CV 5-fold
        (folds em série, para limitar VRAM) e salva a avaliação em
        avaliacoes/avaliacao_<NNN>_<ts>/.
    """
    print(f"Ensemble XGBoost + RandomForest (voting={VOTING}, xgb device={_detectar_device()})")

    X, y, nomes, encoder = dados_mod.carregar_dados()
    X, y, encoder = dados_mod.filtrar_classes(X, y, nomes, dados_mod.MIN_AMOSTRAS_POR_CLASSE, encoder)
    X, y, encoder = dados_mod.subamostrar_labels(X, y, encoder, dados_mod.N_LABELS_TREINO)

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset insuficiente para classificação (classes < 2).")

    print(f"[Descritores] {dados_mod.resumo_vetor(nomes)} | Classificador: XGB+RF (voting={VOTING})")

    num_class = len(encoder.classes_)
    modelo = criar_modelo(num_class)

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
        'voting': VOTING,
        'xgb_n_estimators': XGB_N_ESTIMATORS,
        'xgb_max_depth': XGB_MAX_DEPTH,
        'xgb_learning_rate': XGB_LEARNING_RATE,
        'xgb_tree_method': XGB_TREE_METHOD,
        'xgb_device': _detectar_device(),
        'xgb_objective': XGB_OBJECTIVE,
        'xgb_n_jobs': XGB_N_JOBS,
        'rf_n_estimators': RF_N_ESTIMATORS,
        'rf_max_depth': RF_MAX_DEPTH,
        'rf_min_samples_leaf': RF_MIN_SAMPLES_LEAF,
        'rf_n_jobs': RF_N_JOBS,
        'n_labels_treino': dados_mod.N_LABELS_TREINO,
    }

    pasta = avaliacao_mod.criar_pasta_avaliacao()
    print(f"\nSalvando avaliação em: {pasta}")

    avaliacao_mod.salvar_avaliacao(pasta, f"XGB+RF (voting={VOTING})", metricas, acuracias, tempo, parametros)
    avaliacao_mod.plotar_matriz_confusao(metricas['matriz_confusao'], classes, pasta / 'matriz_confusao.png')
    avaliacao_mod.plotar_metricas_classes(metricas['por_classe'], pasta / 'metricas_classes.png')

    print("Arquivos gerados: resumo.txt, metricas.json, matriz_confusao.png, metricas_classes.png")


def parametros_modelo() -> dict:
    """Hiperparâmetros registrados na avaliação (CV antigo e modo --fold)."""
    return {
        'voting': VOTING,
        'xgb_n_estimators': XGB_N_ESTIMATORS,
        'xgb_max_depth': XGB_MAX_DEPTH,
        'xgb_learning_rate': XGB_LEARNING_RATE,
        'xgb_tree_method': XGB_TREE_METHOD,
        'xgb_device': _detectar_device(),
        'xgb_objective': XGB_OBJECTIVE,
        'xgb_n_jobs': XGB_N_JOBS,
        'xgb_balancear_classes': XGB_BALANCEAR_CLASSES,
        'rf_n_estimators': RF_N_ESTIMATORS,
        'rf_max_depth': RF_MAX_DEPTH,
        'rf_min_samples_leaf': RF_MIN_SAMPLES_LEAF,
        'rf_n_jobs': RF_N_JOBS,
    }


def rodar_fold(fold: int, id_modelo: str = ID_MODELO):
    """
        Protocolo unificado: treina em rotulos_cv/fold_<k>/treino.csv e testa
        em teste.csv (vetores de PATH_SAIDA_EXTRACAO). StandardScaler ajustado
        só no treino (Pipeline). Grava em avaliacoes/cv/<id_modelo>/fold_<k>/.
    """
    print(f"[{id_modelo}] XGB+RF (voting={VOTING}) | fold {fold} | vetores: {PATH_SAIDA_EXTRACAO}")

    X_tr, y_tr, X_te, y_te, caminhos_te, nomes = protocolo_cv.carregar_fold(fold, PATH_SAIDA_EXTRACAO)
    classes = protocolo_cv.ler_classes()
    print(f"[Descritores] {dados_mod.resumo_vetor(nomes)} | treino={len(X_tr)} | "
          f"teste={len(X_te)} | classes={len(classes)}")

    modelo = Pipeline([('scaler', StandardScaler()), ('clf', criar_modelo(len(classes)))])

    inicio = time.perf_counter()
    modelo.fit(X_tr, y_tr)
    tempo_treino = time.perf_counter() - inicio

    inicio = time.perf_counter()
    probas = modelo.predict_proba(X_te)
    tempo_inf = time.perf_counter() - inicio

    ids = modelo.classes_
    y_pred = ids[np.argmax(probas, axis=1)]

    parametros = parametros_modelo()
    parametros.update({'scaler': 'StandardScaler (fit no treino)', 'dim_vetor': X_tr.shape[1],
                       'dir_vetores': str(PATH_SAIDA_EXTRACAO)})

    protocolo_cv.avaliar_fold(id_modelo, fold, f"XGB+RF (voting={VOTING})", y_te, y_pred,
                              caminhos_te, tempo_treino, tempo_inf, parametros,
                              scores=probas, ids_classes=ids, classes=classes)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    args = protocolo_cv.argumentos("XGBoost + RandomForest (soft voting).", id_padrao=ID_MODELO)
    if args.fold is None:
        rodar()
    else:
        rodar_fold(args.fold, args.id)