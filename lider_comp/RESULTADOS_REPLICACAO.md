# Resultados da replicação do 1º lugar do BirdCLEF+ 2026

**Solução replicada:** *"Noisy Student Meets Distillation"*, de Nikita Babych (1º lugar no LB
público e privado, 0,96574).
**Código:** `/workspace/pasta_mae/lider_comp/`, escrito do zero a partir do writeup, porque o
código de treino do autor não é público.
**Período:** 03 a 06/11/2026. Data do relatório: 06/11/2026.
**Documentos relacionados:**
- `lider_comp/RESUMO_CONVERSA.md`: histórico completo;
- `lider_comp/README.md`: o pipeline e os comandos;
- `PLANO.md`: como levar estas técnicas ao pipeline original do TCC.

---

## 1. Resumo

O pipeline do vencedor foi reproduzido de ponta a ponta, numa única GPU (RTX 4000 Ada, 20 GB):
- **destilação do Perch v2;**
- **ajuste supervisionado com injetor de soundscapes rotulados;**
- **3 iterações de Noisy Student com pseudo-rótulos do ensemble;**
- **ensemble de 9 modelos;**
- **pós-processamento;**
- **fusão com o Perch.**

A fila completa levou ~56 h e terminou sem falhas.

Resultados na validação Site-22, AUC-ROC macro nas **203 classes cobertas pelo Perch**:

| Sistema | AUC |
|---|---|
| Perch v2 nativo (sem treino) | 0,911 |
| eca_nfnet_l0, só supervisionado | 0,900 |
| Melhor modelo único (efficientnetv2_s, ns1) | 0,952 |
| **Ensemble de 7 modelos de espécie** | **0,946** |
| **Ensemble de 7 + fusão com o Perch** | **0,949** |

**O que se reproduziu:**
- a destilação converge;
- o modelo ajustado supera o Perch nas mesmas classes;
- o Noisy Student melhora;
- o PL do ensemble é melhor que o PL de um modelo só;
- a fusão com o Perch soma.

A ordem de grandeza bate com o CV local do writeup, que vai de 0,935 a 0,950.

**O que não se reproduziu:**
- o especialista Amphibia/Insecta, que treinou sem os dados extras do autor e ficou com AUC 0,59;
- o ganho do ensemble com os 9 modelos, que só apareceu depois de tirar esse especialista;
- o desempenho em insetos, que fica em ~0,70.

---

## 2. Protocolo de avaliação

### 2.1 Onde o AUC é medido
- **Só em soundscapes rotulados (LSS).** Nenhum AUC desta replicação vem de áudio focal ou
  aumentado.
- **Divisão Site-22:** das 739 janelas LSS de 5 s, as **477 do site S22 vão para o treino** e as
  **262 dos outros sites são a validação**. Ela simula um local de gravação novo
  (`lider_comp/saidas/divisoes/site22.csv`).
- **Métrica:** ROC-AUC por classe, com média macro sobre as classes que têm pelo menos um positivo
  na validação (~61). Função: `lider_comp/metricas.py: auc_macro`.
- **Três recortes reportados:**
  - **203 classes cobertas pelo Perch:** a comparação justa com o Perch nativo;
  - **todas as classes (234):** inclui as que o Perch não cobre, quase todas de insetos;
  - **por grupo taxonômico.**

### 2.2 O que entra no treino
| Dado | Uso |
|---|---|
| 35.549 áudios focais (`train_audio`) | recortes aleatórios de 5 s; destilação e ajuste supervisionado |
| 477 janelas LSS do S22 | injetor LSS (misturadas aos focais) e 2 janelas limpas por lote |
| ~127 mil janelas de soundscape sem rótulo (USS) | destilação (só o embedding do Perch) e Noisy Student (pseudo-rótulos) |

### 2.3 Diferença para o TCC original
O TCC antigo reporta **F1-macro em 5 folds sobre os focais**: E1 0,787 e H2 0,781. São canto limpo,
um rótulo por áudio. Os números daqui são **AUC em gravação de campo**, com várias espécies e ruído.
**Não são comparáveis entre si.** Para comparar, o modelo antigo precisa ser avaliado nas mesmas
262 janelas (item T4 do `PLANO.md`).

---

## 3. Pipeline e configuração

| Etapa | Configuração |
|---|---|
| Entrada | 5 s a 32 kHz, normalização abs-max, mel power 1, n_fft 2048, 0–16 kHz. Perfis 128×384 (hop 417) e 160×512 (hop 313, effv2s) |
| Destilação | backbone + projeção imitam o embedding do Perch v2 (1536) com perda de cosseno; 11 épocas, lr 5e-4, batch 64, one-cycle, MixUp 0,5 |
| Supervisionado | cabeça SED (ou MLP); CE com alvo normalizado; lr 2e-4; 12 épocas (40 no especialista); MixUp 0,5; injetor LSS com razão 0,25 |
| Noisy Student | PL dos USS pelo ensemble da etapa anterior (power transform, soma ≤ 0,75); injeção de PL 0,75 e LSS 0,1875; drop-path 0,15; máscara do Site 22 |
| Pós-processamento | prior de site λ 0,5; máximo do arquivo α 0,2; suavização temporal por classe; suavização por gênero/classe; delta TTA ±2 quadros |
| Fusão | rank blending de 0,8 do FT com 0,2 do Perch nativo (203 classes) |

### 3.1 Os 9 modelos (tabela do ensemble final do writeup)
| Modelo | Iterações de NS |
|---|---|
| eca_nfnet_l0, SED, espécie, professor Perch, semente 1 | 2 |
| eca_nfnet_l0, SED, espécie, **professor AudioProtoPNet**, semente 2 | 2 |
| eca_nfnet_l0, **cabeça MLP**, espécie, semente 3 | 2 |
| eca_nfnet_l0, SED, **espaço de gênero**, semente 4 | 2 |
| regnety_032, SED, semente 1 | 2 |
| regnety_032, SED, semente 2 | 3 |
| efficientnetv2_s, SED, semente 1 | 1 |
| efficientnetv2_s, SED, semente 2 | 2 |
| efficientnet_b3, **especialista Amphibia/Insecta** (espaço estendido, 63 saídas, 40 épocas) | 0 |

### 3.2 Tempos medidos
| Etapa | Tempo |
|---|---|
| Cache de embeddings do Perch (focal + LSS + USS, ~280 mil janelas) | várias horas, com TF-GPU num venv isolado |
| Cache do AudioProtoPNet | 3h24 |
| Destilação: nfnet / regnety / effv2s / effb3 | ~3h40 / ~3h35 / ~4h50 / ~3h45 |
| Supervisionado: nfnet / regnety / effv2s / effb3 | ~37 / ~36 / ~47 / ~4,5 min |
| PL do ensemble (9 modelos × 127 mil janelas) | ~1h55–2h por iteração |
| Noisy Student, por modelo e iteração | ~38–48 min |
| **Fila completa dos 9 modelos** | **~56 h** (04/11 13:57 → 06/11 22:21) |

O uso de VRAM ficou entre 3 e 8 GB por treino.

---

## 4. Resultados por etapa

### 4.1 Destilação (1 − cosseno de validação, menor é melhor)
| Backbone | 1 − cos |
|---|---|
| eca_nfnet_l0 (sementes 1, 3, 4) | 0,080 |
| regnety_032 (sementes 1 e 2) | 0,094–0,095 |
| efficientnetv2_s (sementes 1 e 2) | 0,083 |
| efficientnet_b3 | 0,091 |
| eca_nfnet_l0 com professor AudioProtoPNet | 0,012 (outro embedding, não comparável) |

Todos convergiram.

### 4.2 AUC de validação durante o treino
O AUC abaixo é o bruto, em **todas as classes**, na melhor época. Ele mistura insetos (~0,7) e
anfíbios/aves (~0,9+). Por isso fica bem abaixo dos números das 203 classes e quase não se mexe
entre as etapas. A melhora do NS aparece nas 203 classes pós-processadas (§4.3).

| Modelo | sup | ns1 | ns2 | ns3 |
|---|---|---|---|---|
| nfnet s1 | 0,795 | 0,769 | 0,778 | |
| nfnet protopnet s2 | 0,783 | 0,770 | 0,784 | |
| nfnet mlp s3 | 0,786 | 0,774 | 0,760 | |
| nfnet gênero s4 | 0,799 | 0,765 | 0,775 | |
| regnety s1 | 0,757 | 0,785 | 0,783 | |
| regnety s2 | 0,778 | 0,801 | 0,788 | 0,791 |
| effv2s s1 | 0,784 | 0,802 | | |
| effv2s s2 | 0,792 | 0,794 | 0,797 | |
| effb3 especialista | 0,611 | | | |

### 4.3 Evolução do eca_nfnet_l0 (semente 1), validação completa
O AUC é o do FT pós-processado nas 203 classes.

| Etapa | AUC | Observação |
|---|---|---|
| Supervisionado (sup) | 0,900 | |
| NS2 com PL **vazado** | 0,934 | inválido; ver §8 |
| NS2 com PL próprio (solo), sem vazamento | 0,924 | +0,024 sobre o sup |
| NS2 com PL do **ensemble** | **0,931** | +0,007 sobre o solo |

Cerca de 1/3 do ganho aparente do NS vinha do vazamento, que foi corrigido.

Estatísticas dos PLs (PL1 → PL3 do ensemble): confiança média top-1 de 0,368 → 0,358, e de 171 a
185 classes aparecendo como top-1.

### 4.4 Resultado final por modelo (último checkpoint)
| Modelo | 203 cobertas | todas | fusão com o Perch (203) |
|---|---|---|---|
| effv2s s1 (ns1) | **0,952** | 0,842 | 0,954 |
| regnety s1 (ns2) | 0,950 | 0,836 | 0,953 |
| effv2s s2 (ns2) | 0,948 | 0,832 | 0,950 |
| nfnet protopnet s2 (ns2) | 0,937 | 0,815 | 0,942 |
| regnety s2 (ns3) | 0,931 | 0,803 | 0,938 |
| nfnet s1 (ns2) | 0,931 | 0,803 | 0,937 |
| nfnet gênero s4 (ns2) | 0,928 | 0,799 | 0,934 |
| nfnet mlp s3 (ns2) | 0,914 | 0,807 | 0,925 |
| effb3 especialista (sup) | 0,588 | 0,610 | 0,878 |
| *Perch nativo* | *0,911* | — | — |

O AUC é o do FT pós-processado. Logs: `lider_comp/saidas/logs/site22/<modelo>/validar.log`.

---

## 5. Ensemble

| Ensemble | 203 cobertas | todas | fusão (203) | Amphibia | Insecta |
|---|---|---|---|---|---|
| 9 modelos (com o especialista) | 0,919 | 0,805 | 0,926 | 0,872 | 0,687 |
| 8 (sem o effb3) | 0,944 | 0,825 | 0,948 | 0,941 | 0,696 |
| **7 de espécie** (sem o effb3 e sem o de gênero) | **0,946** | 0,828 | **0,949** | 0,940 | 0,704 |
| top-3 (escolhidos na validação; otimista) | 0,950 | 0,840 | 0,953 | 0,938 | 0,722 |

- **O que derrubava o ensemble de 9 era o especialista effb3.** O ensemble faz a média mascarada
  das probabilidades softmax (`lider_comp/predicao.py`).
  - O effb3 faz softmax sobre só 63 classes, então suas probabilidades são maiores que as dos
    modelos com 234 classes.
  - Mesmo quase aleatório (0,59), ele dominava as colunas de Amphibia/Insecta.
- **Comparação justa:** o ensemble de 7 (0,946) supera a **média dos seus membros** (~0,938).
  Escolher o "melhor de 9" (0,952) ou o top-3 é uma seleção feita na própria validação, então
  esses números são otimistas.
- **O número recomendado para o TCC** é o ensemble de 7: **0,946, ou 0,949 com a fusão com o
  Perch.**
- Logs: `lider_comp/saidas/logs/site22/ensemble.log` (9 modelos) e `ensemble_{sem_effb3,so_especie,top3}.log`.

---

## 6. Por grupo taxonômico

Ensemble de 7, FT pós-processado. "n" é o número de classes com positivo na validação.

| Grupo | n | FT (todas) | FT (cobertas) | Perch |
|---|---|---|---|---|
| Amphibia | 14 | 0,940 | 0,957 | 0,843 |
| Aves | 19 | 0,937 | 0,937 | 0,950 |
| Insecta | 25 | **0,704** | — (nenhuma coberta) | — |
| Mammalia | 2 | — | — | — |
| Reptilia | 1 | — | — | — |

Mammalia e Reptilia têm classes demais poucas para conclusão.

- **O FT e o Perch se complementam.** O FT é muito melhor em anfíbios (0,96 contra 0,84), e o
  Perch é um pouco melhor em aves. Por isso a fusão ganha dos dois.
- **Os insetos são o gargalo.**
  - São 25 das ~61 classes com positivo, com AUC ~0,70, e o Perch não cobre nenhuma.
  - Muitas não têm áudio focal e aprendem só pelo LSS do S22.
  - Só eles derrubam o AUC de "todas as classes" de ~0,95 para ~0,83.

---

## 7. Comparação com o writeup

| Afirmação do writeup | Aqui | Reproduziu? |
|---|---|---|
| A destilação do Perch dá um bom ponto de partida | 1−cos 0,08–0,095 em todos os backbones | ✅ |
| O FT supera o Perch nativo | 0,93–0,95 contra 0,911 (mesmas 203 classes) | ✅ |
| O Noisy Student melhora a cada iteração | nfnet: 0,900 → 0,924 → 0,931 | ✅ |
| PL do ensemble é melhor que PL próprio | 0,931 contra 0,924 (mesmo nfnet) | ✅ |
| A fusão com o Perch soma | +0,002 a +0,01 em todos os modelos | ✅ |
| CV local de ~0,935 → 0,946 → 0,950 | modelos 0,93–0,95; ensemble de 7 com 0,946 | ✅ ordem de grandeza |
| O ensemble supera os membros | só sem o especialista (0,946 contra média de 0,938) | ⚠️ parcial |
| O especialista Amphibia/Insecta ajuda | 0,59; atrapalha | ❌ (sem os dados extras) |
| LB de 0,966 | não mensurável (teste oculto) | — |

---

## 8. Limitações e vieses

1. **Seleção de época na validação:** cada checkpoint é o da melhor época nas mesmas 262 janelas
   em que o AUC é reportado. Os números por modelo são **otimistas**.
2. **Seleção de modelo:** apontar o melhor de 9 também é otimista. Use o ensemble de 7.
3. **Validação pequena:** 262 janelas e ~61 classes com positivo. Diferenças < ~0,01 podem ser ruído.
4. **Só a divisão Site-22:** o writeup faz a média com a divisão Greedy, que não foi rodada.
5. **Especialista sem dados extras:** o autor usou dados externos para anfíbios e insetos.
6. **Vazamento leve, não corrigido:** a destilação usa o embedding do Perch das janelas LSS de
   validação. É só o sinal do professor, sem rótulos.
7. **Sem teste oculto:** não há número comparável ao LB.

---

## 9. Problemas encontrados e corrigidos

| Problema | Efeito | Correção |
|---|---|---|
| A validação pegava o `ns1.pt` em vez do `ns2.pt` (`ls ns2.pt ns1.pt \| head -1` ordena os nomes) | levou à conclusão errada de que o "Perch supera o FT" | `rodar_vps.sh: ultimo_ckpt` |
| Comparação de 234 contra 203 classes | idem | `inferencia --validar` passou a mostrar as 203 cobertas e os grupos |
| O PL aplicava o prior de site com **todo** o LSS, incluindo a validação | inflou o NS (0,934 contra 0,924 real) | `gerar_pseudo_rotulos --divisao`; NS refeito sem vazamento |
| `rodar_vps.sh` editado durante a execução | `syntax error near unexpected token ';;'` no fim do log, sem efeito nos resultados | regra: gravar com outro nome e trocar com `mv` |
| `transformers` 5.x quebra o código remoto do AudioProtoPNet | `no attribute 'all_tied_weights_keys'` | `transformers>=4.45,<5` (instalado 4.57.6) |
| Especialista dominando o ensemble | ensemble 0,919 | ensemble sem o effb3 (0,946); correção de código pendente (§11) |

---

## 10. Onde estão os artefatos

Os caminhos são relativos a `/workspace/pasta_mae/lider_comp/saidas/`.

| Artefato | Caminho |
|---|---|
| Logs da fila | `logs/fila_ensemble.out` |
| Logs por modelo e etapa | `logs/site22/<modelo>/{destilar,sup,pl*,ns*,validar}.log` |
| Validação dos ensembles | `logs/site22/ensemble*.log` |
| Checkpoints | `modelos/site22/<modelo>/{dest,sup,ns1,ns2,ns3}.pt` |
| NS solo do nfnet e versão vazada | `modelos/site22/nfnet_sed_especie_perch_s1/{solo,vazado}/` |
| Pseudo-rótulos | `pl/site22/ensemble/{1,2,3}/`, `pl/site22/nfnet_solo/`, `pl/site22_vazado/` |
| Embeddings dos professores | `cache/perch/`, `cache/protopnet/` |
| Divisões | `divisoes/{site22,greedy}.csv` |

Para revalidar um conjunto de checkpoints (~40 s), a partir de `/workspace/pasta_mae`:
`python3 -m lider_comp.inferencia --checkpoints <lista de .pt> --validar site22 --perch-cache lider_comp/saidas/cache/perch/lss.npz`

---

## 11. Próximos passos

1. **Normalizar por modelo antes da média do ensemble** (rank ou z-score por coluna, em
   `predicao.py`). Isso deixaria o especialista entrar sem dominar.
2. **Treinar o especialista com dados extras** de anfíbios e insetos, como o writeup.
3. **Rodar a divisão Greedy** e fazer a média com a Site-22 (~60 h de fila). Lembrar que o
   pós-processamento infla o Greedy.
4. **Escolher a época sem olhar a validação** (épocas fixas, ou a última) para ter números sem viés
   de seleção.
5. **Levar as técnicas ao pipeline original do TCC:** ver `PLANO.md`. A prioridade é o H3
   (embedding do Perch + SVM).
