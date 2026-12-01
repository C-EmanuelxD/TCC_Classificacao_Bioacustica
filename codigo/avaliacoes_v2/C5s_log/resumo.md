# C5s_log

textura 3384d + logistica (C=0.01); treino: focais + LSS S22 (peso 10)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.7312 | [0.6618, 0.7734] | 35 |
| todas (desconhecidas = 0,5) | 0.6326 | — | 61 |
| 203 cobertas pelo Perch | 0.7436 | [0.6738, 0.7913] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.7901 | 0.7785 |
| Aves | 19 | 19 | 0.7081 | 0.7081 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7362 | 1.0000 |
| Reptilia | 1 | 1 | 0.3936 | — |
