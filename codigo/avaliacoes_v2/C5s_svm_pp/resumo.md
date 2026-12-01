# C5s_svm_pp

textura 3384d + hinge2 (C=0.0001); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000 + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7464 | [0.6694, 0.7973] | 35 |
| todas (desconhecidas = 0,5) | 0.6414 | — | 61 |
| 203 cobertas pelo Perch | 0.7603 | [0.6797, 0.8238] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8286 | 0.8169 |
| Aves | 19 | 19 | 0.7119 | 0.7119 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7319 | 1.0000 |
| Reptilia | 1 | 1 | 0.3639 | — |
