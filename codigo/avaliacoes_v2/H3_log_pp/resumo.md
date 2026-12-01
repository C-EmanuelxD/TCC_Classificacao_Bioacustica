# H3_log_pp

perch 1536d + logistica (C=0.001); treino: focais + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8527 | [0.7837, 0.8877] | 33 |
| todas (desconhecidas = 0,5) | 0.6908 | — | 61 |
| 203 cobertas pelo Perch | 0.8784 | [0.8152, 0.9261] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.8395 | 0.8395 |
| Aves | 19 | 19 | 0.8944 | 0.8944 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6327 | 1.0000 |
| Reptilia | 1 | 1 | 0.6447 | — |
