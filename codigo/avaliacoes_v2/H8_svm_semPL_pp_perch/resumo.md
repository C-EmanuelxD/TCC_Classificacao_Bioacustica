# H8_svm_semPL_pp_perch

perch 1536d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9190 | [0.8768, 0.9439] | 35 |
| todas (desconhecidas = 0,5) | 0.7404 | — | 61 |
| 203 cobertas pelo Perch | 0.9367 | [0.9039, 0.971] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9001 | 0.9007 |
| Aves | 19 | 19 | 0.9561 | 0.9561 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7522 | 1.0000 |
| Reptilia | 1 | 1 | 0.7918 | — |
