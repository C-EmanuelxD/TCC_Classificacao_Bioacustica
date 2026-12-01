# H3c_svm_pp

convnext_in 1024d + hinge2 (C=1e-05); treino: focais + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7361 | [0.6819, 0.8038] | 33 |
| todas (desconhecidas = 0,5) | 0.6277 | — | 61 |
| 203 cobertas pelo Perch | 0.7369 | [0.6765, 0.8096] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7353 | 0.7353 |
| Aves | 19 | 19 | 0.7240 | 0.7240 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8783 | 1.0000 |
| Reptilia | 1 | 1 | 0.6911 | — |
