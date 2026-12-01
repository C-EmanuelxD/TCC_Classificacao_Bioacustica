# CP_tardio_log_pp_perch

rank blend 0.0·C5s + 1.0·H8 (logistica) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8936 | [0.8449, 0.922] | 35 |
| todas (desconhecidas = 0,5) | 0.7258 | — | 61 |
| 203 cobertas pelo Perch | 0.9135 | [0.8761, 0.9511] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8705 | 0.8738 |
| Aves | 19 | 19 | 0.9340 | 0.9340 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7278 | 1.0000 |
| Reptilia | 1 | 1 | 0.7563 | — |
