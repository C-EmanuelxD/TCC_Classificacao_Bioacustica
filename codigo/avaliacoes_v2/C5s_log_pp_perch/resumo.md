# C5s_log_pp_perch

textura 3384d + logistica (C=0.01); treino: focais + LSS S22 (peso 10) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8106 | [0.7343, 0.8537] | 35 |
| todas (desconhecidas = 0,5) | 0.6782 | — | 61 |
| 203 cobertas pelo Perch | 0.8340 | [0.7627, 0.8868] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8684 | 0.8597 |
| Aves | 19 | 19 | 0.8091 | 0.8091 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6662 | 1.0000 |
| Reptilia | 1 | 1 | 0.3750 | — |
