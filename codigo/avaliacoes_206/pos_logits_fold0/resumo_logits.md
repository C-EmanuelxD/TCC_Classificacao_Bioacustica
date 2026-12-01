# Janelas de inferência nos soundscapes (logit recentrado)

- Espécies conhecidas: **47** | checkpoints: **1** (folds [0])
- Regra: trocar a configuração atual só com ganho ≥ 0.01 em desenvolvimento.

## Desenvolvimento

| Janelas | Fração | AUC desenvolvimento | AUC desenvolvimento + arquivo |
|---|---|---|---|
| 5 | 0.5 | 0.739 | 0.765 |
| 3 | 0.5 | 0.739 | 0.764 |
| 5 | 0.3 | 0.734 | 0.761 |
| 1 | 1.0 | 0.731 | 0.770 |
| 5 | nenhuma | 0.727 | 0.741 |

Melhor: janelas 5, fração 0.5; ganho de +0.013. **Escolhida: janelas 5, fração 0.5.**

## Teste

| Configuração | AUC | AUC + arquivo |
|---|---|---|
| atual | 0.748 | 0.777 |
| escolhida | 0.752 | 0.778 |

Escolhida − atual, no teste: +0.003, IC95% [-0.012, +0.023].
