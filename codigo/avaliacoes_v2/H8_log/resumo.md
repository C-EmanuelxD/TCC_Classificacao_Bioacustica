# H8_log

perch 1536d + logistica (C=0.001); treino: focais + LSS S22 (peso 10)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8669 | [0.8217, 0.8908] | 35 |
| todas (desconhecidas = 0,5) | 0.7105 | — | 61 |
| 203 cobertas pelo Perch | 0.8850 | [0.8483, 0.9159] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8450 | 0.8480 |
| Aves | 19 | 19 | 0.9023 | 0.9023 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.7444 | 1.0000 |
| Reptilia | 1 | 1 | 0.7251 | — |
