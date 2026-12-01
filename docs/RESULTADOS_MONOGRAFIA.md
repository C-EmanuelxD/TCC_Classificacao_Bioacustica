# Resultados para a monografia — replicação do 1º lugar do BirdCLEF+ 2026

**Objetivo do documento:** guardar, num formato pronto para escrever a monografia, todos os
resultados, a metodologia e as ressalvas da replicação. Complementa
`RESULTADOS_REPLICACAO.md` (relatório técnico) e `lider_comp/RESUMO_CONVERSA.md` (histórico).
Os números foram reconferidos nos logs em 07/11/2026. A seção 8 diz de onde vem cada um.

**Notação:**
- **FT:** modelo ajustado (*fine-tuned*);
- **LSS:** soundscape rotulado;
- **USS:** soundscape sem rótulo;
- **PL:** pseudo-rótulo;
- **NS:** Noisy Student;
- **AUC:** ROC-AUC macro.

Todos os AUCs são da validação **Site-22** (§2.2).

---

## 1. Metodologia (base para o capítulo de métodos)

### 1.1 Visão geral
A solução vencedora (*"Noisy Student Meets Distillation"*, N. Babych, 1º lugar com 0,96574 no LB
privado) foi reimplementada do zero a partir do writeup, porque o código de treino não é público.
O sistema tem seis estágios:

1. **Destilação do conhecimento.** Uma CNN (backbone timm com pesos ImageNet + projeção linear)
   aprende a reproduzir o embedding de 1536 dimensões do **Perch v2**, um modelo de fundação do
   Google para bioacústica. A perda é de cosseno, e o treino usa áudios focais e soundscapes **sem
   usar rótulos**. Assim, o modelo herda a representação do Perch numa arquitetura menor e
   ajustável. Uma variante usa o **AudioProtoPNet** como professor.
2. **Ajuste supervisionado.** O backbone destilado recebe uma cabeça de classificação:
   - **SED:** atenção por quadro temporal; ou
   - **MLP:** com a destilação mantida como perda auxiliar.

   Ele é treinado com entropia cruzada sobre alvo normalizado (rótulo primário 1, secundários 0,5)
   e MixUp. O **injetor LSS** mistura janelas de soundscape rotuladas aos áudios focais, com o alvo
   sendo o máximo dos dois. Isso aproxima o treino do domínio de campo.
3. **Noisy Student.**
   - O ensemble de todos os modelos (professor) prediz as ~127 mil janelas USS.
   - As predições viram pseudo-rótulos, com transformação de potência, soma limitada a 0,75 e
     máscara de espécies por site.
   - Um novo modelo (aluno), com mais ruído (drop-path 0,15), treina com focais, LSS e janelas
     USS pseudo-rotuladas.
   - O processo se repete por 1 a 3 iterações.
4. **Ensemble.** 9 modelos com backbones, cabeças, sementes e espaços de saída diferentes
   (espécie, gênero e especialista Amphibia/Insecta). Cada modelo vota só nas classes que cobre
   (média mascarada).
5. **Pós-processamento.**
   - prior de presença da espécie no site;
   - reforço com o máximo da espécie no arquivo;
   - suavização temporal por classe;
   - suavização por gênero;
   - TTA com deslocamento de ±2 quadros.
6. **Fusão.** Média ponderada de ranks: 0,8 do ensemble + 0,2 do classificador nativo do Perch,
   nas 203 classes que o Perch cobre.

### 1.2 Representação de entrada
- **Janela:** 5 s de áudio a 32 kHz, com normalização abs-max.
- **Mel:** power 1, n_fft 2048, 0–16 kHz.
- **Resoluções:** 128 bandas × 384 quadros (hop 417), ou 160 × 512 (hop 313) no efficientnetv2_s.

### 1.3 Os nove modelos do ensemble
| # | Backbone | Cabeça | Saídas | Professor | Semente | Iterações de NS |
|---|---|---|---|---|---|---|
| 1 | eca_nfnet_l0 | SED | 234 espécies | Perch | 1 | 2 |
| 2 | eca_nfnet_l0 | SED | 234 espécies | AudioProtoPNet | 2 | 2 |
| 3 | eca_nfnet_l0 | MLP | 234 espécies | Perch | 3 | 2 |
| 4 | eca_nfnet_l0 | SED | gêneros | Perch | 4 | 2 |
| 5 | regnety_032 | SED | 234 espécies | Perch | 1 | 2 |
| 6 | regnety_032 | SED | 234 espécies | Perch | 2 | 3 |
| 7 | efficientnetv2_s | SED | 234 espécies | Perch | 1 | 1 |
| 8 | efficientnetv2_s | SED | 234 espécies | Perch | 2 | 2 |
| 9 | efficientnet_b3 | SED | 63 (Amphibia/Insecta) | Perch | 1 | 0 (40 épocas sup) |

---

## 2. Configuração experimental

### 2.1 Dados (BirdCLEF+ 2026, o mesmo do TCC)
| Conjunto | Tamanho | Uso |
|---|---|---|
| Áudios focais (`train_audio`) | 35.549 arquivos, 234 classes | destilação, supervisionado e NS |
| Soundscapes rotulados (LSS) | 739 janelas de 5 s | 477 (site S22) no treino; 262 (outros sites) na validação |
| Soundscapes sem rótulo (USS) | ~127 mil janelas de 5 s | destilação (só o sinal do professor) e pseudo-rótulos |

### 2.2 Protocolo de avaliação
- **Divisão Site-22:** o LSS do site S22 vai para o treino e o dos demais sites para a
  validação. Ela simula um local de gravação não visto.
- **Validação:** **262 janelas** de gravação de campo, com ~61 classes que têm ao menos um
  positivo.
- **Métrica:** ROC-AUC por classe e média macro sobre as classes com positivo (`metricas.auc_macro`).
- **Três recortes:**
  - **203 classes cobertas pelo Perch:** a comparação justa com o Perch;
  - **todas as classes;**
  - **por grupo taxonômico.**
- **Diferença para o TCC original:** a avaliação aqui é em soundscape, com várias espécies e
  ruído. O TCC original usa F1-macro em 5 folds de áudios focais. **As duas métricas não são
  comparáveis.**

### 2.3 Hiperparâmetros
**Do writeup:**
- destilação com 11 épocas, lr 5e-4, batch 64, one-cycle e MixUp 0,5;
- supervisionado com lr 2e-4, 12 épocas e MixUp 0,5;
- razão do injetor LSS de 0,25 no sup e 0,1875 no NS;
- injeção de PL de 0,75 e drop-path de 0,15 no NS;
- pós-processamento: λ do prior 0,5, α do máximo do arquivo 0,2, núcleos de suavização
  [⅓,⅓,⅓] em Amphibia/Insecta e [0,2;0,6;0,2] nas demais, suavização por gênero α 0,15 e por
  classe α 0,05, delta TTA ±2;
- fusão de 0,8 / 0,2.

**Escolhas próprias**, onde o writeup é omisso (marcadas `[escolha]` em `lider_comp/config.py`):
- faixa dinâmica de 80 dB;
- peso de 0,5 nos rótulos secundários;
- weight decay de 1e-2;
- 6 janelas cacheadas por focal;
- λ de 0,5 na mistura de waveform;
- MixUp com λ ~ Beta(2,2) e rótulo = máximo;
- alvo da destilação no MixUp = mistura dos embeddings normalizados;
- fórmula do prior de site (soma λ ao logit);
- potência de 2,0 no PL;
- arquitetura da cabeça SED;
- softmax na inferência.

### 2.4 Ambiente e custo computacional
- **Hardware:** uma GPU **NVIDIA RTX 4000 Ada (20 GB)** e 128 CPUs (16 workers de dados).
- **Software:** PyTorch 2.8 (CUDA 12.8) e timm. O Perch v2 roda em TensorFlow 2.21 com GPU.

| Etapa | Tempo |
|---|---|
| Destilação (11 épocas): nfnet / regnety / effv2s / effb3 | ~3h40 / ~3h35 / ~4h50 / ~3h45 |
| Supervisionado (12 épocas): nfnet / regnety / effv2s | ~37 / ~36 / ~47 min |
| Supervisionado do especialista effb3 (40 épocas, 650 focais) | ~4,5 min |
| Pseudo-rótulos do ensemble (9 modelos × 127 mil janelas) | ~2 h por iteração |
| NS, por modelo e iteração | ~38–48 min |
| Cache de embeddings do AudioProtoPNet | 3h24 |
| **Fila completa dos 9 modelos** | **~56 h** |
| VRAM por treino | 3–8 GB |

---

## 3. Resultados

Todas as tabelas são da validação Site-22, com o FT pós-processado, salvo indicação.

### Tabela 1: resumo (203 classes cobertas pelo Perch)
| Sistema | AUC |
|---|---|
| Perch v2 nativo (sem treino) | 0,911 |
| eca_nfnet_l0, só supervisionado | 0,900 |
| eca_nfnet_l0 + NS (PL próprio) | 0,924 |
| eca_nfnet_l0 + NS (PL do ensemble) | 0,931 |
| Ensemble de 7 modelos de espécie | **0,946** |
| Ensemble de 7 + fusão com o Perch | **0,949** |

### Tabela 2: resultado por modelo (último checkpoint)
| Modelo | Ckpt | Bruto (todas) | Pós (todas) | Bruto (203) | Pós (203) | Fusão (203) |
|---|---|---|---|---|---|---|
| effv2s s1 | ns1 | 0,804 | 0,842 | 0,935 | **0,952** | 0,954 |
| regnety s1 | ns2 | 0,791 | 0,836 | 0,942 | 0,950 | 0,953 |
| effv2s s2 | ns2 | 0,800 | 0,832 | 0,931 | 0,948 | 0,950 |
| nfnet protopnet s2 | ns2 | 0,789 | 0,815 | 0,933 | 0,937 | 0,942 |
| regnety s2 | ns3 | 0,790 | 0,803 | 0,934 | 0,931 | 0,938 |
| nfnet s1 | ns2 | 0,779 | 0,803 | 0,916 | 0,931 | 0,937 |
| nfnet gênero s4 | ns2 | 0,781 | 0,799 | 0,924 | 0,928 | 0,934 |
| nfnet mlp s3 | ns2 | 0,760 | 0,807 | 0,909 | 0,914 | 0,925 |
| effb3 especialista | sup | 0,568 | 0,610 | 0,586 | 0,588 | 0,878 |
| *Perch nativo* | — | — | — | — | 0,911 | — |

O pós-processamento soma de +0,01 a +0,05 em todas as classes, e a fusão com o Perch soma de
+0,002 a +0,011 nas 203 classes.

### Tabela 3: variantes do ensemble
| Ensemble | Pós (203) | Pós (todas) | Fusão (203) | Amphibia | Insecta |
|---|---|---|---|---|---|
| 9 modelos | 0,919 | 0,805 | 0,926 | 0,872 | 0,687 |
| 8 (sem o especialista) | 0,944 | 0,825 | 0,948 | 0,941 | 0,696 |
| **7 de espécie** | **0,946** | **0,828** | **0,949** | 0,940 | 0,704 |
| top-3 (escolhido na validação) | 0,950 | 0,840 | 0,953 | 0,938 | 0,722 |

A média dos 7 membros de espécie é ~0,938 nas 203 classes.

### Tabela 4: por grupo taxonômico (ensemble de 7)
| Grupo | Classes com positivo | FT (todas) | FT (cobertas) | Perch nativo |
|---|---|---|---|---|
| Amphibia | 14 | 0,940 | 0,957 | 0,843 |
| Aves | 19 | 0,937 | 0,937 | 0,950 |
| Insecta | 25 | 0,704 | — | — (não cobre) |
| Mammalia | 2 | — | — | — |
| Reptilia | 1 | — | — | — |

Mammalia e Reptilia não entram na análise por terem poucas classes.

### Tabela 5: evolução do eca_nfnet_l0 (semente 1) e efeito do vazamento
| Etapa | Bruto (todas) | Pós (todas) | Pós (203) | Fusão (203) |
|---|---|---|---|---|
| Supervisionado | 0,794 | 0,806 | 0,900 | 0,913 |
| NS1, PL com vazamento ❌ | 0,780 | 0,810 | 0,919 | 0,930 |
| NS2, PL com vazamento ❌ | 0,799 | 0,827 | 0,934 | 0,940 |
| NS2, PL próprio, **sem vazamento** | 0,779 | 0,812 | 0,924 | 0,932 |
| NS2, PL do ensemble, sem vazamento | 0,779 | 0,803 | 0,931 | 0,937 |

O vazamento estava no gerador de PL: ele aplicava o prior de site usando os rótulos da validação.
Ele inflava o ganho do NS de +0,024 para +0,034, ou seja, ~30% do ganho aparente era artefato.

### Tabela 6: destilação (1 − cosseno de validação, menor é melhor)
| Backbone | 1 − cos |
|---|---|
| eca_nfnet_l0 (s1, s3, s4) | 0,080 |
| efficientnetv2_s (s1, s2) | 0,083 |
| efficientnet_b3 | 0,091 |
| regnety_032 (s1, s2) | 0,094–0,095 |
| eca_nfnet_l0, professor AudioProtoPNet | 0,012 (outro espaço de embedding; não comparável) |

O 1 − cos do nfnet com o Perch caiu de 0,165 para 0,080 ao longo das 11 épocas.

### Tabela 7: o que se reproduziu
| Afirmação do writeup | Resultado aqui | Reproduziu? |
|---|---|---|
| A destilação do Perch é um bom ponto de partida | todos os backbones convergem (1−cos 0,08–0,095) | Sim |
| O FT supera o Perch nativo | 0,93–0,95 contra 0,911 | Sim |
| O NS melhora a cada iteração | 0,900 → 0,924 → 0,931 | Sim |
| PL do ensemble é melhor que PL próprio | 0,931 contra 0,924 | Sim |
| A fusão com o Perch soma | +0,002 a +0,011 | Sim |
| CV local de 0,935 → 0,950 | ensemble 0,946; modelos 0,91–0,95 | Sim (ordem de grandeza) |
| O ensemble supera os membros | só sem o especialista | Parcial |
| O especialista Amphibia/Insecta ajuda | AUC 0,59, atrapalha | Não (sem os dados extras) |
| LB de 0,966 | teste oculto indisponível | Não mensurável |

---

## 4. Discussão (pontos para o texto)

1. **A destilação transfere o conhecimento do Perch.** Backbones genéricos (ImageNet) chegam
   perto do embedding do Perch (cosseno ~0,92) e, depois de ajustados, superam o próprio Perch
   nas classes que ele cobre.
2. **O Noisy Student funciona, e o professor importa.**
   - Pseudo-rotular os USS somou +0,024, e o PL do ensemble somou mais +0,007.
   - Uma fonte de dado sem rótulo, abundante e do domínio-alvo melhora o modelo.
   - O ganho é menor do que pareceu antes da correção do vazamento.
3. **FT e Perch se complementam.**
   - O FT é muito melhor em anfíbios (0,96 contra 0,84), porque viu soundscapes do domínio.
   - O Perch é um pouco melhor em aves, porque foi treinado em muito mais aves.
   - Por isso a fusão por rank supera os dois.
4. **Os insetos são o limite do sistema.**
   - São 25 das ~61 classes com positivo, com AUC ~0,70, e o Perch não cobre nenhuma.
   - Muitas não têm áudio focal e aprendem só com as 477 janelas do S22.
   - Só esse grupo derruba o AUC "todas as classes" de ~0,95 para ~0,83.
5. **Combinar saídas com espaços diferentes exige calibração.**
   - O especialista (softmax sobre 63 classes) gera probabilidades maiores que os modelos de
     234 classes.
   - Mesmo quase aleatório, ele dominou a média nas colunas de anfíbios e insetos e derrubou o
     ensemble de 0,946 para 0,919.
   - Lição: normalizar por modelo (rank ou z-score) antes da média, ou ponderar.
6. **O pós-processamento é barato e consistente:** soma de +0,01 a +0,05 sem treino nenhum.
7. **Comparabilidade:** os números não se comparam ao LB (0,966, teste oculto) nem ao F1 focal do
   TCC original (outra métrica e outro conjunto).

---

## 5. Ameaças à validade

1. **Seleção na validação.** O checkpoint de cada modelo é o da melhor época nas mesmas 262
   janelas, então os números por modelo são otimistas. Apontar o melhor modelo (0,952) ou o top-3
   também é seleção. **O número de referência é o ensemble de 7 (0,946).**
2. **Amostra pequena:** 262 janelas e ~61 classes com positivo. Diferenças menores que ~0,01
   devem ser tratadas como empate. Não foi calculado IC por bootstrap.
3. **Uma divisão só.** O writeup faz a média de Site-22 e Greedy; aqui só a Site-22 foi rodada.
4. **Dados extras ausentes** no especialista Amphibia/Insecta.
5. **Vazamentos:**
   - *(corrigido)* PL com prior de site usando rótulos de validação;
   - *(corrigido)* a validação usava o checkpoint errado (ns1 em vez de ns2);
   - *(mantido, leve)* a destilação usa o embedding do Perch das janelas de validação, só o sinal
     do professor e sem rótulos.
6. **Implementação própria.** As escolhas da §2.3 podem diferir do autor.

---

## 6. Figuras sugeridas (dados já disponíveis nos logs)

1. **AUC de validação por época:** sup, ns1 e ns2 de cada modelo. Fonte: as linhas
   `ep N: perda … AUC LSS-val …` em `saidas/logs/site22/<modelo>/{sup,ns1,ns2}.log`.
2. **Curva da destilação:** 1 − cos por época. Fonte: `destilar.log`.
3. **Barras por modelo** (Tabela 2), com uma linha horizontal no Perch (0,911).
4. **Barras por grupo** (Tabela 4): FT contra Perch.
5. **Evolução do nfnet** (Tabela 5): sup → NS solo → NS com ensemble, com e sem vazamento.
6. **Diagrama do pipeline** (§1.1).

---

## 7. Lições para o pipeline original do TCC

Resumo; o detalhe está em `PLANO.md`.
- **Representação importa mais que classificador:** trocar o extrator ImageNet do híbrido (H1) por
  um embedding de bioacústica (Perch) é a melhoria mais barata e provável.
- **Domínio de treino:**
  - usar banda de 0–16 kHz, porque o filtro de 300–6000 Hz corta os insetos;
  - usar janelas de 5 s;
  - usar soundscapes rotulados no treino.
- **Pós-processamento e fusão** se aplicam a qualquer modelo que dê probabilidades.
- **Rigor de avaliação:**
  - comparar nas mesmas classes;
  - escolher hiperparâmetros fora do conjunto de teste;
  - auditar vazamento em priors e pseudo-rótulos.

---

## 8. Rastreabilidade (de onde vem cada número)

Os caminhos são relativos a `/workspace/pasta_mae/lider_comp/saidas/`. O pacote baixado
`replicacao_lider.7z` contém tudo o que está em `logs/`. Os `validar_*.log` dentro de `modelos/`
(Tabela 5) e as pastas `solo/` e `vazado/` **ficaram só na VPS**. Os números deles estão copiados
nas tabelas acima.

| Número | Arquivo |
|---|---|
| Tabela 2 | `logs/site22/<modelo>/validar.log` |
| Tabela 3 | `logs/site22/ensemble.log` (9) e `ensemble_{sem_effb3,so_especie,top3}.log` |
| Tabela 4 | `logs/site22/ensemble_so_especie.log` |
| Tabela 5, sup e NS com vazamento | `modelos/site22/nfnet_sed_especie_perch_s1/validar_{sup,ns1,ns2}.log` |
| Tabela 5, NS solo | `modelos/site22/nfnet_sed_especie_perch_s1/solo/validar_solo.log` |
| Tabela 6 | `logs/site22/<modelo>/destilar.log` (linha "melhor 1 - cosseno") |
| AUC por época | `logs/site22/<modelo>/{sup,ns1,ns2,ns3}.log` |
| Tempos | `logs/fila_ensemble.out` (horários de início e fim de cada etapa) |
| Estatísticas dos PLs | `logs/site22/nfnet_sed_especie_perch_s1/pl{1,2,3}.log` |
| Log da execução do NS sem vazamento | `logs/ns_sem_vazamento.out` |

**Para reproduzir qualquer validação** (~40 s), a partir de `/workspace/pasta_mae`:
`python3 -m lider_comp.inferencia --checkpoints <lista de .pt> --validar site22 --perch-cache lider_comp/saidas/cache/perch/lss.npz`
