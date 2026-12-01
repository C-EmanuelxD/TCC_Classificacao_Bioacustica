# H3_log_pp_perch

perch 1536d + logistica (C=0.001); treino: focais + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8791 | [0.8131, 0.9138] | 33 |
| todas (desconhecidas = 0,5) | 0.7051 | — | 61 |
| 203 cobertas pelo Perch | 0.9065 | [0.8535, 0.9524] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.8565 | 0.8565 |
| Aves | 19 | 19 | 0.9305 | 0.9305 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6327 | 1.0000 |
| Reptilia | 1 | 1 | 0.6447 | — |
