# C5s_svm

textura 3384d + hinge2 (C=0.0001); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7281 | [0.6607, 0.7732] | 35 |
| todas (desconhecidas = 0,5) | 0.6309 | — | 61 |
| 203 cobertas pelo Perch | 0.7397 | [0.6667, 0.7944] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8009 | 0.7902 |
| Aves | 19 | 19 | 0.6941 | 0.6941 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7492 | 1.0000 |
| Reptilia | 1 | 1 | 0.3862 | — |
