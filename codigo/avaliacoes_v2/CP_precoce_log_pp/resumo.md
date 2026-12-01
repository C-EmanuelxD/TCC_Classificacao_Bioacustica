# CP_precoce_log_pp

textura PCA256 + perch 1792d + logistica (C=0.001); treino: focais + LSS S22 (peso 10) + pós-processamento (T6)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8803 | [0.8239, 0.9205] | 35 |
| todas (desconhecidas = 0,5) | 0.7182 | — | 61 |
| 203 cobertas pelo Perch | 0.8927 | [0.8402, 0.938] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8504 | 0.8480 |
| Aves | 19 | 19 | 0.9153 | 0.9153 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7983 | 1.0000 |
| Reptilia | 1 | 1 | 0.7665 | — |
