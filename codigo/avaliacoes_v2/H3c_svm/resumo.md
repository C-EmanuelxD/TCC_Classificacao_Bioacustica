# H3c_svm

convnext_in 1024d + hinge2 (C=1e-05); treino: focais

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7203 | [0.6684, 0.7688] | 33 |
| todas (desconhecidas = 0,5) | 0.6192 | — | 61 |
| 203 cobertas pelo Perch | 0.7220 | [0.6622, 0.774] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.6871 | 0.6871 |
| Aves | 19 | 19 | 0.7280 | 0.7280 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8619 | 0.9907 |
| Reptilia | 1 | 1 | 0.6568 | — |
