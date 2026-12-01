# H8_log_pp_perch

perch 1536d + logistica (C=0.001); treino: focais + LSS S22 (peso 10) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9099 | [0.8564, 0.935] | 35 |
| todas (desconhecidas = 0,5) | 0.7352 | — | 61 |
| 203 cobertas pelo Perch | 0.9317 | [0.8906, 0.9666] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8957 | 0.9008 |
| Aves | 19 | 19 | 0.9477 | 0.9477 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7057 | 1.0000 |
| Reptilia | 1 | 1 | 0.7841 | — |
