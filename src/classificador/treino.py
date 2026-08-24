import sys
import copy
import numpy as np
from sklearn.model_selection import StratifiedKFold

# ============================ PARÂMETROS ============================
K_FOLDS = 5
RANDOM_STATE = 42


def obter_folds(X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE):
    """
        Retorna o StratifiedKFold (5 folds -> 80% treino / 20% teste por fold).
        Cada classe precisa ter >= n_splits amostras.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def avaliar_cv(modelo, X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE, retornar_modelos=False):
    """
        Roda a validação cruzada com StratifiedKFold.

        Retorna (y_true_out, y_pred_out, acuracias_por_fold) e, se
        retornar_modelos=True, também a lista de modelos fitados por fold.
    """
    folds = obter_folds(X, y, n_splits, random_state)

    y_true_out = []
    y_pred_out = []
    acuracias = []
    modelos = []

    for fold, (idx_treino, idx_teste) in enumerate(folds.split(X, y), start=1):
        modelo_cv = copy.deepcopy(modelo)
        modelo_cv.fit(X[idx_treino], y[idx_treino])
        pred = modelo_cv.predict(X[idx_teste])

        y_true_out.extend(y[idx_teste])
        y_pred_out.extend(pred)
        modelos.append(modelo_cv)

        acuracia = float(np.mean(pred == y[idx_teste]))
        acuracias.append(acuracia)
        print(f"  Fold {fold}: acurácia = {acuracia:.4f}")

    y_true_out = np.array(y_true_out)
    y_pred_out = np.array(y_pred_out)
    acuracias = np.array(acuracias)

    if retornar_modelos:
        return y_true_out, y_pred_out, acuracias, modelos

    return y_true_out, y_pred_out, acuracias