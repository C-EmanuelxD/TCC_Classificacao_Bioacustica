# E206_pp_perch

E206: convnext_base fine-tuned (206 classes + aumento), comitê dos 5 folds + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8507 | [0.7809, 0.8823] | 33 |
| todas (desconhecidas = 0,5) | 0.6897 | — | 61 |
| 203 cobertas pelo Perch | 0.8780 | [0.8231, 0.9188] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.9116 | 0.9116 |
| Aves | 19 | 19 | 0.8521 | 0.8521 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6438 | 1.0000 |
| Reptilia | 1 | 1 | 0.5681 | — |
