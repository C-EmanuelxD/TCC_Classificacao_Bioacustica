# H3c_log_pp

convnext_in 1024d + logistica (C=0.0001); treino: focais + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7258 | [0.6693, 0.7992] | 33 |
| todas (desconhecidas = 0,5) | 0.6222 | — | 61 |
| 203 cobertas pelo Perch | 0.7263 | [0.6635, 0.8025] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7273 | 0.7273 |
| Aves | 19 | 19 | 0.7113 | 0.7113 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8757 | 1.0000 |
| Reptilia | 1 | 1 | 0.6858 | — |
