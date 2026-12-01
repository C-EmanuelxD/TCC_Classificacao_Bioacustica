"""Divisões de validação sobre as janelas LSS [writeup]; o score é a média das duas.

- site22: todas as janelas do Site 22 vão para o TREINO; valida no restante
  (generalização para locais não vistos).
- greedy: leva o máximo de espécies para a validação, deixando ao menos uma
  amostra de cada espécie no treino (cobertura máxima da métrica por espécie).

    python -m lider_comp.divisoes
gera saidas/divisoes/{site22,greedy}.csv com a coluna 'valid' por janela LSS.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import dados

NOMES = ('site22', 'greedy')


def divisao_site22(df):
    return (df['site'] != C.SITE_22).values


def divisao_greedy(df, seed=C.SEED):
    """Por janela. Espécies mais raras primeiro; uma janela só vai para a validação
    se nenhuma das suas espécies perder a última amostra de treino."""
    Y = np.stack(df['alvo'].values) > 0
    no_treino = Y.sum(0).astype(int)
    valid = np.zeros(len(df), bool)
    coberta = np.zeros(Y.shape[1], bool)
    rng = np.random.default_rng(seed)
    for k in np.argsort(no_treino, kind='stable'):
        if no_treino[k] < 2 or coberta[k]:
            continue
        for j in rng.permutation(np.where(Y[:, k] & ~valid)[0]):
            especies = Y[j]
            if (no_treino[especies] >= 2).all():
                valid[j] = True
                no_treino[especies] -= 1
                coberta |= especies
                break
    return valid


def carregar(nome):
    """Máscara booleana 'valid' alinhada a dados.lss()."""
    d = pd.read_csv(C.DIVISOES / f'{nome}.csv')
    m = dados.lss().merge(d, on=['filename', 'inicio'], how='left')
    return m['valid'].fillna(False).astype(bool).values


def main():
    C.DIVISOES.mkdir(parents=True, exist_ok=True)
    df = dados.lss()
    Y = np.stack(df['alvo'].values) > 0
    for nome, mask in [('site22', divisao_site22(df)), ('greedy', divisao_greedy(df))]:
        out = df[['filename', 'inicio']].copy()
        out['valid'] = mask
        out.to_csv(C.DIVISOES / f'{nome}.csv', index=False)
        print(f'{nome}: {mask.sum()} janelas de validação; '
              f'{int(Y[mask].any(0).sum())} espécies na validação; '
              f'{int((Y[mask].any(0) & ~Y[~mask].any(0)).sum())} espécies só na validação')


if __name__ == '__main__':
    main()
