import sys
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ============================ PARÂMETROS ============================
TOP_N_FEATURES = 20


def calcular_metricas(y_true, y_pred, classes):
    """
        Calcula as métricas da classificação.

        Retorna um dict com:
        - accuracy, precision_macro, recall_macro, f1_macro;
        - precision_recall_f1_por_classe: lista de dicts (por classe);
        - matriz_confusao: np.ndarray.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acuracia = float(accuracy_score(y_true, y_pred))

    # labels fixo (0..len(classes)-1): garante um valor por classe mesmo quando
    # nem todas aparecem em y_true/y_pred (ex.: predição CNN que não cobre todas).
    rotulos_indices = np.arange(len(classes))

    precision_macro = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    precision_por = precision_score(y_true, y_pred, average=None, zero_division=0,
                                    labels=rotulos_indices)
    recall_por = recall_score(y_true, y_pred, average=None, zero_division=0,
                              labels=rotulos_indices)
    f1_por = f1_score(y_true, y_pred, average=None, zero_division=0,
                      labels=rotulos_indices)

    metricas_por_classe = []
    for i, classe in enumerate(classes):
        metricas_por_classe.append({
            'classe': str(classe),
            'precisao': float(precision_por[i]),
            'recall': float(recall_por[i]),
            'f1': float(f1_por[i]),
        })

    matriz = confusion_matrix(y_true, y_pred, labels=rotulos_indices)

    return {
        'accuracy': acuracia,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'por_classe': metricas_por_classe,
        'matriz_confusao': matriz,
        'classes': [str(c) for c in classes],
    }


def importancias_rf(modelos_rf, nomes):
    """
        Média das feature_importances_ de vários folds (Random Forest).

        modelos_rf: lista de np.ndarray (n_features,) — um array de
        importâncias por fold (o modelo em si não é devolvido, só o vetor).

        Retorna (importancias, nomes):
        - importancias: np.ndarray (n_features,) com a média;
        - nomes: list de str.
    """
    if not modelos_rf:
        return np.array([]), nomes

    importancias = np.mean(modelos_rf, axis=0)
    return importancias, nomes


def agregar_importancia(importancias, nomes):
    """
        Soma a importância por 'tipo', 'descritor' e 'estatística' das colunas,
        parseando os nomes (formato <tipo>_<descritor>..._<estatistica>).

        Retorna dict {'tipo': {...}, 'descritor': {...}, 'estatistica': {...}}.
    """
    agregado = {'tipo': {}, 'descritor': {}, 'estatistica': {}}

    for nome, importancia in zip(nomes, importancias):
        partes = nome.split('_')

        tipo = partes[0]
        estatistica = partes[-1]

        if 'glcm' in partes:
            descritor = 'glcm'
        elif 'lbp' in partes:
            descritor = 'lbp'
        elif 'gabor' in partes:
            descritor = 'gabor'
        elif 'bsif' in partes:
            descritor = 'bsif'
        elif 'lpq' in partes:
            descritor = 'lpq'
        elif 'rlbp' in partes:
            descritor = 'rlbp'
        else:
            descritor = 'outros'

        agregado['tipo'][tipo] = agregado['tipo'].get(tipo, 0.0) + importancia
        agregado['descritor'][descritor] = agregado['descritor'].get(descritor, 0.0) + importancia
        agregado['estatistica'][estatistica] = agregado['estatistica'].get(estatistica, 0.0) + importancia

    return agregado


def top_features(importancias, nomes, top_n=TOP_N_FEATURES):
    """
        Retorna lista de (nome, importancia) das `top_n` features mais importantes.
    """
    indices = np.argsort(importancias)[::-1][:top_n]
    return [(nomes[i], float(importancias[i])) for i in indices]