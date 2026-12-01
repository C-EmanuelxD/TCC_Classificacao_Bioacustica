# C5s_svm_pp_perch

textura 3384d + hinge2 (C=0.0001); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000 + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8031 | [0.7332, 0.8489] | 35 |
| todas (desconhecidas = 0,5) | 0.6739 | — | 61 |
| 203 cobertas pelo Perch | 0.8223 | [0.7519, 0.8812] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8533 | 0.8437 |
| Aves | 19 | 19 | 0.7995 | 0.7995 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7319 | 1.0000 |
| Reptilia | 1 | 1 | 0.3639 | — |
