# AUC-ROC do E1 nos soundscapes (cenário real)

Modelo treinado só em `train_audio`, avaliado nos trechos rotulados de `train_soundscapes`, sem nenhum treino novo.

- Trechos: **739** de 5 s | arquivos: **66** | checkpoints: **5**
- Cobertura: **35/75** espécies do soundscape estão no modelo, somando **43.8%** dos rótulos positivos

## AUC-ROC macro

| Recorte | Média ± desvio (checkpoints) | Ensemble | IC95% (ensemble) |
|---|---|---|---|
| Espécies em comum (35) | 0.677 ± 0.013 | 0.705 | [0.673, 0.750] |
| Com ≥ 5 positivos (22) | 0.687 ± 0.017 | 0.725 | [0.689, 0.771] |
| Todas as 75, desconhecidas = 0,5 | — | 0.596 | — |

## Por táxon (espécies em comum, ensemble)

| taxon | especies | AUC_macro |
|---|---|---|
| Amphibia | 7 | 0.816 |
| Aves | 27 | 0.672 |
| Mammalia | 1 | 0.817 |

## Por local (ensemble)

| Local | Trechos | Espécies avaliáveis | AUC macro |
|---|---|---|---|
| S22 | 477 | 19 | 0.675 |
| Demais locais | 262 | 25 | 0.734 |

## Limitações

- S22 concentra 477 dos 739 trechos: o resultado representa pouco a diversidade de locais.
- 13 espécies em comum têm menos de 5 trechos positivos, e o AUC delas é instável.
- O rótulo vale para o trecho inteiro: a espécie pode soar em só parte dos 5 s.
- O E1 usa softmax de classe única, mas os trechos são multirrótulo: espécies simultâneas competem pela mesma probabilidade.
- AUC-ROC e F1-macro medem coisas diferentes: não compare esses valores diretamente com o F1 do protocolo 5-fold.
