# E1_pp_perch

E1: convnext_base fine-tuned (170 classes), comitê dos 5 folds + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 41.0%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8345 | [0.768, 0.898] | 25 |
| todas (desconhecidas = 0,5) | 0.6371 | — | 61 |
| 203 cobertas pelo Perch | 0.8345 | [0.768, 0.898] | 25 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 6 | 0.8723 | 0.8723 |
| Aves | 19 | 19 | 0.8226 | 0.8226 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 0 | — | — |
| Reptilia | 1 | 0 | — | — |
