# Janelas de inferência nos soundscapes (logit recentrado)

- Espécies conhecidas: **47** | checkpoints: **5** (folds [0, 1, 2, 3, 4])
- Regra: trocar a configuração atual só com ganho ≥ 0.01 em desenvolvimento.

## Desenvolvimento

| Janelas | Fração | AUC desenvolvimento | AUC desenvolvimento + arquivo |
|---|---|---|---|
| 1 | 1.0 | 0.764 | 0.787 |
| 5 | 0.3 | 0.757 | 0.772 |
| 3 | 0.5 | 0.753 | 0.763 |
| 5 | 0.5 | 0.752 | 0.763 |
| 5 | nenhuma | 0.742 | 0.752 |

Melhor: janelas 1, fração 1.0; ganho de +0.022. **Escolhida: janelas 1, fração 1.0.**

## Teste

| Configuração | AUC | AUC + arquivo |
|---|---|---|
| atual | 0.765 | 0.798 |
| escolhida | 0.749 | 0.788 |

Escolhida − atual, no teste: -0.016, IC95% [-0.040, +0.009].
