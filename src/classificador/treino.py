import sys
import copy
import time
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

# ============================ PARÂMETROS ============================
K_FOLDS = 5
RANDOM_STATE = 42
N_JOBS_FOLDS = -1  # -1 = todos os núcleos


def obter_folds(X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE):
    """
        Retorna o StratifiedKFold (5 folds -> 80% treino / 20% teste por fold).
        Cada classe precisa ter >= n_splits amostras.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _avaliar_fold(modelo, X, y, idx_treino, idx_teste, fold, retornar_modelo):
    """
        Treina o modelo em idx_treino, testa em idx_teste e retorna
        (fold, y_teste, pred, acuracia, modelo_fitado_ou_None).

        Executado dentro do worker (processo) do joblib.
    """
    modelo_cv = copy.deepcopy(modelo)
    modelo_cv.fit(X[idx_treino], y[idx_treino])
    pred = modelo_cv.predict(X[idx_teste])
    acuracia = float(np.mean(pred == y[idx_teste]))
    return fold, y[idx_teste], pred, acuracia, (modelo_cv if retornar_modelo else None)


def avaliar_cv(modelo, X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE,
               retornar_modelos=False, n_jobs=N_JOBS_FOLDS):
    """
        Roda a validação cruzada com StratifiedKFold, treinando os folds em
        paralelo (joblib loky) e exibindo uma barra de progresso ao vivo.

        Retorna (y_true_out, y_pred_out, acuracias_por_fold) e, se
        retornar_modelos=True, também a lista de modelos fitados por fold.
    """
    folds = obter_folds(X, y, n_splits, random_state)
    splits = list(folds.split(X, y))
    total = len(splits)

    def gerar_tarefas():
        for fold, (idx_treino, idx_teste) in enumerate(splits, start=1):
            yield delayed(_avaliar_fold)(
                modelo, X, y, idx_treino, idx_teste, fold, retornar_modelos
            )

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

    resultados.sort(key=lambda r: r[0])  # reordena por número do fold

    y_true_out = []
    y_pred_out = []
    acuracias = []
    modelos = []

    for fold, y_t, pred, acc, mod in resultados:
        y_true_out.extend(y_t)
        y_pred_out.extend(pred)
        acuracias.append(acc)
        modelos.append(mod)
        print(f"  Fold {fold}: acurácia = {acc:.4f}")

    y_true_out = np.array(y_true_out)
    y_pred_out = np.array(y_pred_out)
    acuracias = np.array(acuracias)

    if retornar_modelos:
        return y_true_out, y_pred_out, acuracias, modelos

    return y_true_out, y_pred_out, acuracias