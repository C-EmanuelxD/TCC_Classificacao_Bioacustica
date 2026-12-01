# E1_pp

E1: convnext_base fine-tuned (170 classes), comitê dos 5 folds + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 41.0%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7848 | [0.7027, 0.8641] | 25 |
| todas (desconhecidas = 0,5) | 0.6167 | — | 61 |
| 203 cobertas pelo Perch | 0.7848 | [0.7027, 0.8641] | 25 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 6 | 0.8250 | 0.8250 |
| Aves | 19 | 19 | 0.7721 | 0.7721 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 0 | — | — |
| Reptilia | 1 | 0 | — | — |
