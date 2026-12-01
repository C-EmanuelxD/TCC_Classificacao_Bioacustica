# E206 (206 classes + aumento) × E1 (170 classes)

## E206 nas 202 classes com teste

| F1-macro OOF | F1-macro por fold | Acurácia | Top-5 |
|---|---|---|---|
| 0.723 | 0.730 ± 0.011 | 0.802 ± 0.008 | 0.917 |

## Mesmas 170 classes e mesmas 35297 amostras

| F1 E206 | F1 E1 | ΔF1 (E206 − E1) | IC95% do Δ | p |
|---|---|---|---|---|
| 0.778 | 0.787 | -0.0098 | [-0.0148, -0.0051] | 4.58e-05 |

O E206 tem mais classes para confundir, e prever uma classe nova conta como erro aqui.

## Por nº de áudios originais da classe

| Áudios originais | Classes | Com teste | F1 E206 | F1 E1 |
|---|---|---|---|---|
| 1 (sem teste) | 4 | 0 | — | — |
| 2–4 | 10 | 10 | 0.254 | — |
| 5–19 | 22 | 22 | 0.527 | — |
| 20–49 | 16 | 16 | 0.665 | 0.692 |
| ≥ 50 | 154 | 154 | 0.787 | 0.797 |

## Ressalvas

- O E206 muda classes e aumento ao mesmo tempo: sem uma rodada `--sem-aumento`, a diferença não separa os dois efeitos.
- Classes com poucos áudios têm F1 instável (1 a 4 amostras de teste no total).
- As 4 classes com 1 áudio não têm teste focal; só dá para avaliá-las em campo, se aparecerem nos soundscapes.
