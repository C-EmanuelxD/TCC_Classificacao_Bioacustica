# E206_pp

E206: convnext_base fine-tuned (206 classes + aumento), comitê dos 5 folds + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8206 | [0.7476, 0.8579] | 33 |
| todas (desconhecidas = 0,5) | 0.6734 | — | 61 |
| 203 cobertas pelo Perch | 0.8459 | [0.7876, 0.8928] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.9108 | 0.9108 |
| Aves | 19 | 19 | 0.8003 | 0.8003 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6438 | 1.0000 |
| Reptilia | 1 | 1 | 0.5681 | — |
