# H3_svm_pp

perch 1536d + hinge2 (C=1e-05); treino: focais + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8658 | [0.8073, 0.9003] | 33 |
| todas (desconhecidas = 0,5) | 0.6979 | — | 61 |
| 203 cobertas pelo Perch | 0.8931 | [0.8466, 0.9457] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.8528 | 0.8528 |
| Aves | 19 | 19 | 0.9109 | 0.9109 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6291 | 1.0000 |
| Reptilia | 1 | 1 | 0.6265 | — |
