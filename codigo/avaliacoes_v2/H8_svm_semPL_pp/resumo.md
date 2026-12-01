# H8_svm_semPL_pp

perch 1536d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9008 | [0.8601, 0.9271] | 35 |
| todas (desconhecidas = 0,5) | 0.7299 | — | 61 |
| 203 cobertas pelo Perch | 0.9168 | [0.8832, 0.9513] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8936 | 0.8936 |
| Aves | 19 | 19 | 0.9271 | 0.9271 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7522 | 1.0000 |
| Reptilia | 1 | 1 | 0.7918 | — |
