# H3c_log_pp_perch

convnext_in 1024d + logistica (C=0.0001); treino: focais + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7877 | [0.7316, 0.8492] | 33 |
| todas (desconhecidas = 0,5) | 0.6556 | — | 61 |
| 203 cobertas pelo Perch | 0.7921 | [0.7321, 0.8586] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7835 | 0.7835 |
| Aves | 19 | 19 | 0.7861 | 0.7861 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8757 | 1.0000 |
| Reptilia | 1 | 1 | 0.6858 | — |
