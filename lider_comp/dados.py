"""Metadados: classes, alvos focais, LSS (rotulados) e USS (sem rótulo)."""
import ast

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Classes (ordem da submissão)
# ---------------------------------------------------------------------------
def classes():
    """Lista das classes na ordem das colunas do sample_submission (234 no 2026)."""
    if C.SAMPLE_SUB.exists():
        return list(pd.read_csv(C.SAMPLE_SUB, nrows=0).columns[1:])
    return list(pd.read_csv(C.TAXONOMY_CSV)['primary_label'].astype(str))


def indice_classes():
    return {c: i for i, c in enumerate(classes())}


def taxonomia():
    """taxonomy.csv indexado pela classe, com coluna 'genero' (1ª palavra do nome científico)."""
    tx = pd.read_csv(C.TAXONOMY_CSV, dtype={'primary_label': str})
    tx['genero'] = tx['scientific_name'].str.split().str[0]
    return tx.set_index('primary_label').loc[classes()]


# ---------------------------------------------------------------------------
# Focais (train_audio)
# ---------------------------------------------------------------------------
def _lista(s):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else []
        return [str(x) for x in v]
    except (ValueError, SyntaxError):
        return []


def focais():
    """DataFrame dos focais com 'caminho' e 'alvo' (vetor multi-hot float32)."""
    df = pd.read_csv(C.TRAIN_CSV, dtype={'primary_label': str})
    idx = indice_classes()
    n = len(idx)
    alvos = np.zeros((len(df), n), np.float32)
    for i, (p, sec) in enumerate(zip(df['primary_label'], df['secondary_labels'])):
        for s in _lista(sec):
            if s in idx:
                alvos[i, idx[s]] = C.PESO_SECUNDARIO
        alvos[i, idx[p]] = 1.0
    df['caminho'] = [str(C.TRAIN_AUDIO / f) for f in df['filename']]
    df['alvo'] = list(alvos)
    return df


# ---------------------------------------------------------------------------
# Soundscapes
# ---------------------------------------------------------------------------
def _seg(t):
    h, m, s = (int(v) for v in str(t).split(':'))
    return h * 3600 + m * 60 + s


def site(nome_arquivo):
    """'BC2026_Train_0039_S22_2021...' -> 'S22'."""
    for parte in str(nome_arquivo).split('_'):
        if len(parte) >= 2 and parte[0] == 'S' and parte[1:].isdigit():
            return parte
    return 'desconhecido'


def lss():
    """Janelas rotuladas de 5 s (LSS): filename, inicio (s), caminho, site, alvo.

    O CSV original repete cada linha (1478 -> 739): duplicatas são removidas.
    """
    df = pd.read_csv(C.LSS_CSV, dtype={'primary_label': str}).drop_duplicates()
    idx = indice_classes()
    df['inicio'] = df['start'].map(_seg)
    df = df.drop_duplicates(['filename', 'inicio']).reset_index(drop=True)
    alvos = np.zeros((len(df), len(idx)), np.float32)
    for i, rot in enumerate(df['primary_label']):
        for r in str(rot).split(';'):
            r = r.strip()
            if r in idx:
                alvos[i, idx[r]] = 1.0
    df['caminho'] = [str(C.TRAIN_SOUNDSCAPES / f) for f in df['filename']]
    df['site'] = df['filename'].map(site)
    df['alvo'] = list(alvos)
    return df[['filename', 'inicio', 'caminho', 'site', 'alvo']]


def uss():
    """Soundscapes sem rótulo (USS) = train_soundscapes - arquivos que aparecem no LSS."""
    rotulados = set(pd.read_csv(C.LSS_CSV)['filename'])
    arqs = sorted(p for p in C.TRAIN_SOUNDSCAPES.glob('*.ogg') if p.name not in rotulados)
    return pd.DataFrame({'filename': [p.name for p in arqs],
                         'caminho': [str(p) for p in arqs],
                         'site': [site(p.name) for p in arqs]})
