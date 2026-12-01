# CP_precoce_svm_pp_perch

textura PCA256 + perch 1792d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000 + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9213 | [0.8774, 0.9463] | 35 |
| todas (desconhecidas = 0,5) | 0.7417 | — | 61 |
| 203 cobertas pelo Perch | 0.9418 | [0.9087, 0.9739] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9076 | 0.9068 |
| Aves | 19 | 19 | 0.9609 | 0.9609 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7164 | 1.0000 |
| Reptilia | 1 | 1 | 0.7575 | — |
