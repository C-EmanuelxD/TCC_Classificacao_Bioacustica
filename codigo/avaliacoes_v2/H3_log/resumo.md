# H3_log

perch 1536d + logistica (C=0.001); treino: focais

Validação Site-22: 262 janelas, 26 arquivos, 61 classes com positivo; cobertura 54.1%.

| Recorte | AUC | IC95% | classes |
|---|---|---|---|
| todas (conhecidas) | 0.8334 | [0.7737, 0.8696] | 33 |
| todas (desconhecidas = 0,5) | 0.6804 | — | 61 |
| 203 cobertas pelo Perch | 0.8577 | [0.8064, 0.908] | 31 |

| Grupo | n | avaliadas | AUC | AUC (203) |
|---|---|---|---|---|
| Amphibia | 14 | 11 | 0.7835 | 0.7835 |
| Aves | 19 | 19 | 0.8932 | 0.8932 |
| Insecta | 25 | 0 | — | — |
| Mammalia | 2 | 2 | 0.6653 | 1.0000 |
| Reptilia | 1 | 1 | 0.5842 | — |
