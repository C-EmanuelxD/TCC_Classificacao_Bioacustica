# CP_precoce_svm

textura PCA256 + perch 1792d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9098 | [0.87, 0.9292] | 35 |
| todas (desconhecidas = 0,5) | 0.7351 | — | 61 |
| 203 cobertas pelo Perch | 0.9284 | [0.8954, 0.9539] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8976 | 0.8968 |
| Aves | 19 | 19 | 0.9446 | 0.9446 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7354 | 1.0000 |
| Reptilia | 1 | 1 | 0.7572 | — |
