# E1

E1: convnext_base fine-tuned (170 classes), comitê dos 5 folds

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 41.0%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7344 | [0.6599, 0.8079] | 25 |
| todas (desconhecidas = 0,5) | 0.5961 | — | 61 |
| 203 cobertas pelo Perch | 0.7344 | [0.6599, 0.8079] | 25 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 6 | 0.7860 | 0.7860 |
| Aves | 19 | 19 | 0.7181 | 0.7181 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 0 | — | — |
| Reptilia | 1 | 0 | — | — |
