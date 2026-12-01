# CP_precoce_log_pp_perch

textura PCA256 + perch 1792d + logistica (C=0.001); treino: focais + LSS S22 (peso 10) + pós + fusão Perch 0,8/0,2

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.9038 | [0.852, 0.9404] | 35 |
| todas (desconhecidas = 0,5) | 0.7317 | — | 61 |
| 203 cobertas pelo Perch | 0.9184 | [0.8757, 0.9603] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8640 | 0.8627 |
| Aves | 19 | 19 | 0.9493 | 0.9493 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7983 | 1.0000 |
| Reptilia | 1 | 1 | 0.7665 | — |
