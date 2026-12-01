"""Métrica da competição: ROC-AUC macro, ignorando classes sem positivos."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc_macro(y, p):
    y = np.asarray(y) > 0
    aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])
            if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(aucs)) if aucs else float('nan')
