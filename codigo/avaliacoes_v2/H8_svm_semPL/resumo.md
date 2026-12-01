# H8_svm_semPL

perch 1536d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8913 | [0.8571, 0.9184] | 35 |
| todas (desconhecidas = 0,5) | 0.7245 | — | 61 |
| 203 cobertas pelo Perch | 0.9062 | [0.8768, 0.9422] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8591 | 0.8565 |
| Aves | 19 | 19 | 0.9326 | 0.9326 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7688 | 1.0000 |
| Reptilia | 1 | 1 | 0.7720 | — |
