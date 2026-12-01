# CP_tardio_svm

rank blend 0.1·C5s + 0.9·H8 (hinge2)

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 57.4%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8981 | [0.8569, 0.9208] | 35 |
| todas (desconhecidas = 0,5) | 0.7284 | — | 61 |
| 203 cobertas pelo Perch | 0.9202 | [0.8886, 0.948] | 32 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 13 | 0.9091 | 0.9092 |
| Aves | 19 | 19 | 0.9228 | 0.9228 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6828 | 1.0000 |
| Reptilia | 1 | 1 | 0.7161 | — |
