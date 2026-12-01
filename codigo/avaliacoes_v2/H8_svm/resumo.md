# H8_svm

perch 1536d + hinge2 (C=1e-05); treino: focais + LSS S22 (peso 10) + PL it.3 top-20000

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9031 | [0.8623, 0.9213] | 35 |
| todas (desconhecidas = 0,5) | 0.7313 | — | 61 |
| 203 cobertas pelo Perch | 0.9260 | [0.8947, 0.9508] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9076 | 0.9089 |
| Aves | 19 | 19 | 0.9329 | 0.9329 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6804 | 1.0000 |
| Reptilia | 1 | 1 | 0.7260 | — |
