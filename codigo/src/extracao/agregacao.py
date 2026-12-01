import numpy as np

# ============================ PARÂMETROS ============================
# Ordem das estatísticas de agregação dentro de cada bloco
ESTATISTICAS = ['maximo', 'media', 'desvio']


def agregar(matriz_janelas: np.ndarray, limites_blocos: list) -> np.ndarray:
    """
        Agrega a matriz de características (janelas x características) por coluna.

        Para cada bloco (nome, inicio, fim) em limites_blocos, calcula as
        estatísticas de ESTATISTICAS sobre as linhas (janelas) e concatena:
        [Bloco1 max, Bloco1 media, Bloco1 desvio, Bloco2 max, ...].

        matriz_janelas: np.ndarray (n_janelas, n_caracteristicas).
    """
    partes = []

    for nome, inicio, fim in limites_blocos:
        bloco = matriz_janelas[:, inicio:fim]

        for estatistica in ESTATISTICAS:
            if estatistica == 'maximo':
                partes.append(bloco.max(axis=0))
            elif estatistica == 'media':
                partes.append(bloco.mean(axis=0))
            elif estatistica == 'desvio':
                partes.append(bloco.std(axis=0))

    return np.concatenate(partes)
