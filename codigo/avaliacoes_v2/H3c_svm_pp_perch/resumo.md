# H3c_svm_pp_perch

convnext_in 1024d + hinge2 (C=1e-05); treino: focais + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8021 | [0.7488, 0.8592] | 33 |
| todas (desconhecidas = 0,5) | 0.6634 | — | 61 |
| 203 cobertas pelo Perch | 0.8072 | [0.7515, 0.87] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7972 | 0.7972 |
| Aves | 19 | 19 | 0.8028 | 0.8028 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8783 | 1.0000 |
| Reptilia | 1 | 1 | 0.6911 | — |
