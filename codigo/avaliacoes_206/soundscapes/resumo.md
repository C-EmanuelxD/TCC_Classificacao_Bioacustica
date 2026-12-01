# AUC-ROC do E1 nos soundscapes (cenário real)

Modelo treinado só em `train_audio`, avaliado nos trechos rotulados de `train_soundscapes`, sem nenhum treino novo.

- Trechos: **739** de 5 s | arquivos: **66** | checkpoints: **5**
- Cobertura: **47/75** espécies do soundscape estão no modelo, somando **68.9%** dos rótulos positivos

## AUC-ROC macro

| Recorte | Média ± desvio (checkpoints) | Ensemble | IC95% (ensemble) |
|---|---|---|---|
| Espécies em comum (47) | 0.689 ± 0.015 | 0.715 | [0.673, 0.754] |
| Com ≥ 5 positivos (32) | 0.689 ± 0.009 | 0.726 | [0.682, 0.770] |
| Todas as 75, desconhecidas = 0,5 | — | 0.635 | — |

## Por táxon (espécies em comum, ensemble)

| taxon | especies | AUC_macro |
|---|---|---|
| Amphibia | 14 | 0.735 |
| Aves | 28 | 0.709 |
| Mammalia | 4 | 0.723 |
| Reptilia | 1 | 0.573 |

## Por local (ensemble)

| Local | Trechos | Espécies avaliáveis | AUC macro |
|---|---|---|---|
| S22 | 477 | 27 | 0.697 |
| Demais locais | 262 | 33 | 0.714 |

## Limitações

- S22 concentra 477 dos 739 trechos: o resultado representa pouco a diversidade de locais.
- 15 espécies em comum têm menos de 5 trechos positivos, e o AUC delas é instável.
- O rótulo vale para o trecho inteiro: a espécie pode soar em só parte dos 5 s.
- O E1 usa softmax de classe única, mas os trechos são multirrótulo: espécies simultâneas competem pela mesma probabilidade.
- AUC-ROC e F1-macro medem coisas diferentes: não compare esses valores diretamente com o F1 do protocolo 5-fold.
