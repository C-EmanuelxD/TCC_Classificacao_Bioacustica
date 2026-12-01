# CP_tardio_log_pp

rank blend 0.0·C5s + 1.0·H8 (logistica) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8569 | [0.8067, 0.8878] | 35 |
| todas (desconhecidas = 0,5) | 0.7048 | — | 61 |
| 203 cobertas pelo Perch | 0.8734 | [0.8339, 0.9135] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8433 | 0.8444 |
| Aves | 19 | 19 | 0.8851 | 0.8851 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7278 | 1.0000 |
| Reptilia | 1 | 1 | 0.7563 | — |
