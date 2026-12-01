# E206

E206: convnext_base fine-tuned (206 classes + aumento), comitê dos 5 folds

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7142 | [0.6359, 0.7788] | 33 |
| todas (desconhecidas = 0,5) | 0.6159 | — | 61 |
| 203 cobertas pelo Perch | 0.7267 | [0.6533, 0.8033] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7438 | 0.7438 |
| Aves | 19 | 19 | 0.7025 | 0.7025 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7275 | 1.0000 |
| Reptilia | 1 | 1 | 0.5860 | — |
