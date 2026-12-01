# CP_tardio_svm_pp_perch

rank blend 0.1·C5s + 0.9·H8 (hinge2) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9103 | [0.8644, 0.9342] | 35 |
| todas (desconhecidas = 0,5) | 0.7354 | — | 61 |
| 203 cobertas pelo Perch | 0.9335 | [0.8972, 0.9669] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9147 | 0.9138 |
| Aves | 19 | 19 | 0.9425 | 0.9425 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6679 | 1.0000 |
| Reptilia | 1 | 1 | 0.7247 | — |
