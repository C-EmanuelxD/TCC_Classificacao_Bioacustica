# H3_svm

perch 1536d + hinge2 (C=1e-05); treino: focais

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8623 | [0.8108, 0.8983] | 33 |
| todas (desconhecidas = 0,5) | 0.6960 | — | 61 |
| 203 cobertas pelo Perch | 0.8884 | [0.8482, 0.9401] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.8150 | 0.8150 |
| Aves | 19 | 19 | 0.9251 | 0.9251 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6525 | 1.0000 |
| Reptilia | 1 | 1 | 0.6086 | — |
