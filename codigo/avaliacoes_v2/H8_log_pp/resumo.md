# H8_log_pp

perch 1536d + logistica (C=0.001); treino: focais + LSS S22 (peso 10) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8870 | [0.8248, 0.9135] | 35 |
| todas (desconhecidas = 0,5) | 0.7221 | — | 61 |
| 203 cobertas pelo Perch | 0.9067 | [0.8546, 0.9438] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8909 | 0.8956 |
| Aves | 19 | 19 | 0.9088 | 0.9088 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7057 | 1.0000 |
| Reptilia | 1 | 1 | 0.7841 | — |
