# H3c_log

convnext_in 1024d + logistica (C=0.0001); treino: focais

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7120 | [0.6562, 0.765] | 33 |
| todas (desconhecidas = 0,5) | 0.6147 | — | 61 |
| 203 cobertas pelo Perch | 0.7133 | [0.6519, 0.7718] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.6795 | 0.6795 |
| Aves | 19 | 19 | 0.7180 | 0.7180 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8650 | 0.9950 |
| Reptilia | 1 | 1 | 0.6503 | — |
