# C5s_log_pp

textura 3384d + logistica (C=0.01); treino: focais + LSS S22 (peso 10) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7594 | [0.6711, 0.808] | 35 |
| todas (desconhecidas = 0,5) | 0.6488 | — | 61 |
| 203 cobertas pelo Perch | 0.7781 | [0.6921, 0.8368] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8580 | 0.8484 |
| Aves | 19 | 19 | 0.7220 | 0.7220 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6662 | 1.0000 |
| Reptilia | 1 | 1 | 0.3750 | — |
