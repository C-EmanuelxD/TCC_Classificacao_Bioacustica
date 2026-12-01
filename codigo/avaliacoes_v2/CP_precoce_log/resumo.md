# CP_precoce_log

textura PCA256 + perch 1792d + logistica (C=0.001); treino: focais + LSS S22 (peso 10)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8596 | [0.8174, 0.8922] | 35 |
| todas (desconhecidas = 0,5) | 0.7063 | — | 61 |
| 203 cobertas pelo Perch | 0.8722 | [0.8343, 0.9088] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.8019 | 0.8000 |
| Aves | 19 | 19 | 0.9111 | 0.9111 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.8159 | 1.0000 |
| Reptilia | 1 | 1 | 0.7195 | — |
