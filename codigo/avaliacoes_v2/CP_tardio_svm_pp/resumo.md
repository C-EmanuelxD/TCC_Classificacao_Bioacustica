# CP_tardio_svm_pp

rank blend 0.1·C5s + 0.9·H8 (hinge2) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8889 | [0.8407, 0.9142] | 35 |
| todas (desconhecidas = 0,5) | 0.7231 | — | 61 |
| 203 cobertas pelo Perch | 0.9102 | [0.8683, 0.9447] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9155 | 0.9147 |
| Aves | 19 | 19 | 0.9026 | 0.9026 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6679 | 1.0000 |
| Reptilia | 1 | 1 | 0.7247 | — |
