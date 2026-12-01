# H3_svm_pp_perch

perch 1536d + hinge2 (C=1e-05); treino: focais + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8862 | [0.8299, 0.9175] | 33 |
| todas (desconhecidas = 0,5) | 0.7089 | — | 61 |
| 203 cobertas pelo Perch | 0.9148 | [0.8717, 0.9634] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.8645 | 0.8645 |
| Aves | 19 | 19 | 0.9395 | 0.9395 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6291 | 1.0000 |
| Reptilia | 1 | 1 | 0.6265 | — |
