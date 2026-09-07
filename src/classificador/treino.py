import sys
import copy
import time
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ============================ PARÂMETROS ============================
K_FOLDS = 5
RANDOM_STATE = 42
N_JOBS_FOLDS = -1  # -1 = todos os núcleos

# Aplica StandardScaler DENTRO de cada fold do cross-validation (fit no treino,
# transform no teste), evitando vazamento de dados (sem normalização global).
#   True  -> vetores GLCM+LBP+Gabor (1416), que precisam de escala.
#   False -> vetores LPQ+RLBP (3384), cujos histogramas já somam 1 (sem scaler).
APLICAR_SCALER = True

# Redução de dimensionalidade via PCA antes de classificar.
# None/0 desativa. O PCA é ajustado dentro de cada fold (sem vazamento).
N_COMPONENTES_PCA = 300


def envolver_pca(modelo, n_componentes=N_COMPONENTES_PCA):
    """
        Envolve o classificador em um Pipeline [PCA -> classificador].
        O PCA é ajustado apenas no fold de treino e aplicado ao de teste,
        evitando vazamento de informação. Os vetores reduzidos ficam em memória
        (transitórios), sem gravar em disco.
    """
    if not n_componentes:
        return modelo

    pca = PCA(
        n_components=n_componentes,
        svd_solver='randomized',
        random_state=RANDOM_STATE,
    )
    return Pipeline([('pca', pca), ('clf', modelo)])


def obter_folds(X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE):
    """
        Retorna o StratifiedKFold (5 folds -> 80% treino / 20% teste por fold).
        Cada classe precisa ter >= n_splits amostras.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _avaliar_fold(modelo, X, y, idx_treino, idx_teste, fold, retornar_importancia):
    """
        Treina o modelo em idx_treino, testa em idx_teste e retorna
        (fold, y_teste, pred, acuracia, importancias_ou_None).

        Quando retornar_importancia=True, devolve apenas o array de
        feature_importances_ (pequeno) em vez do modelo inteiro, evitando
        serializar ~GB de árvores de volta para o processo pai (causa de OOM).

        Se APLICAR_SCALER=True, o modelo é envolto em Pipeline
        [StandardScaler -> modelo]: o scaler é ajustado só no treino do fold.
        Executado dentro do worker (processo) do joblib.
    """
    modelo_cv = copy.deepcopy(modelo)

    if APLICAR_SCALER:
        # StandardScaler ajustado apenas no treino do fold (fit) e aplicado ao
        # teste (transform) — sem estatísticas do teste vazando para o treino.
        pipeline = Pipeline([('scaler', StandardScaler()), ('clf', modelo_cv)])
        pipeline.fit(X[idx_treino], y[idx_treino])
        pred = pipeline.predict(X[idx_teste])
        modelo_fitado = pipeline.named_steps['clf']
    else:
        modelo_cv.fit(X[idx_treino], y[idx_treino])
        pred = modelo_cv.predict(X[idx_teste])
        modelo_fitado = modelo_cv

    acuracia = float(np.mean(pred == y[idx_teste]))
    if retornar_importancia:
        return fold, y[idx_teste], pred, acuracia, modelo_fitado.feature_importances_
    return fold, y[idx_teste], pred, acuracia, None


def avaliar_cv(modelo, X, y, n_splits=K_FOLDS, random_state=RANDOM_STATE,
               retornar_importancias=False, n_jobs=N_JOBS_FOLDS):
    """
        Roda a validação cruzada com StratifiedKFold, treinando os folds em
        paralelo (joblib loky) e exibindo uma barra de progresso ao vivo.
        Aplica StandardScaler por fold conforme APLICAR_SCALER.

        Retorna (y_true_out, y_pred_out, acuracias_por_fold) e, se
        retornar_importancias=True, também a lista de feature_importances_
        (um array por fold).
    """
    folds = obter_folds(X, y, n_splits, random_state)
    splits = list(folds.split(X, y))
    total = len(splits)

    def gerar_tarefas():
        for fold, (idx_treino, idx_teste) in enumerate(splits, start=1):
            yield delayed(_avaliar_fold)(
                modelo, X, y, idx_treino, idx_teste, fold, retornar_importancias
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
    importancias = []

    for fold, y_t, pred, acc, imp in resultados:
        y_true_out.extend(y_t)
        y_pred_out.extend(pred)
        acuracias.append(acc)
        importancias.append(imp)
        print(f"  Fold {fold}: acurácia = {acc:.4f}")

    y_true_out = np.array(y_true_out)
    y_pred_out = np.array(y_pred_out)
    acuracias = np.array(acuracias)

    if retornar_importancias:
        return y_true_out, y_pred_out, acuracias, importancias

    return y_true_out, y_pred_out, acuracias