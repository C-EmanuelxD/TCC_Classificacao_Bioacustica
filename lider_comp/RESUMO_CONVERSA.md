# Resumo — Replicação do 1º lugar do BirdCLEF+ 2026 (`lider_comp/`)

**Período:** 03 a 06/11/2026. **Última atualização:** 06/11/2026, 23h.
**Documentos completos (na pasta-mãe):**
- `../RESULTADOS_REPLICACAO.md`: todos os resultados, tabelas, limitações e artefatos;
- `../PLANO.md`: como levar estas técnicas aos cenários C, H e E do TCC original.

## 1. Objetivo e contexto

**TCC original:**
- **Tema:** classificação de espécies por espectrogramas.
- **Cenários:**
  - C1/C2: texturas + SVM/XGB;
  - H1/H2: deep features + SVM;
  - E1/E206: convnext_base ajustado.
- **Protocolo:** 5 folds focais.
- **Melhores resultados (F1-macro focal):** E1 0,787 e H2 0,781.
- **Descrição:** `../*_antigo.md`.

**Pedido:** replicar o sistema do vencedor do BirdCLEF+ 2026, Nikita Babych, em *"Noisy Student
Meets Distillation"* (1º no LB público e privado, 0,96574). O dataset é o mesmo do TCC:
- 234 classes;
- 35.549 áudios focais;
- 10.658 soundscapes;
- 739 janelas LSS.

**Fontes:**
- o writeup, colado pelo usuário;
- o plano público GrayBloom/Reproduction-For-BirdCLEF2026, usado onde o writeup é omisso.

O código de treino do autor não é público. O código daqui foi escrito do zero.

## 2. Estado atual

- **Nada rodando; a GPU está livre.**
  - A fila do ensemble (`fila_ensemble.sh`) terminou em **06/11 às 22:21, sem falhas**: ~56 h,
    9 modelos e 3 iterações de Noisy Student.
- **Ensemble validado em variantes:** o de 7 modelos de espécie é o resultado recomendado (§5).
- **Documentos produzidos:**
  - `../RESULTADOS_REPLICACAO.md`: o relatório final da replicação;
  - `../PLANO.md`: o plano para melhorar o pipeline original do TCC.

## 3. Ambiente e regras da VPS

- **Pastas:**
  - código em `/workspace/pasta_mae/lider_comp/`;
  - dataset em `/workspace/dataset`;
  - CSVs em `/workspace/pasta_mae/dataset_caracteristicas/`.
- **Python:** o `python3` do sistema, com torch 2.8.0+cu128.
  - O `rodar_vps.sh` usa por padrão `PY=python3` e `PYPERCH=/workspace/venv_perch/bin/python`
    (TF 2.21 com GPU).
  - **Limpeza de 07/11:** foram apagados o `.venv_lider`, o `.venv_perch`, os caches
    duplicados e o `replicacao_lider.7z` (já baixado), liberando de 9,9 GB para 25 GB livres.
  - O Perch SavedModel fica em `saidas/modelos_externos/perch_v2/`.
  - Documento para a monografia: `../RESULTADOS_MONOGRAFIA.md`.
  - **`transformers>=4.45,<5`** (instalado 4.57.6). A 5.x quebra o AudioProtoPNet.
- **Hardware:** RTX 4000 Ada (20 GB) e 128 CPUs (16 workers). Há ~14 GB livres em disco.
- **Regras:**
  - rodar sempre a partir de `/workspace/pasta_mae` com `python3 -m lider_comp.<módulo>`;
  - uma GPU, um treino por vez (`ps aux | grep lider_comp`);
  - treinos longos com `nohup` e log em `saidas/logs/`;
  - **nunca editar nem salvar um `.sh` enquanto ele roda** (nem pelo Jupyter). Grave com outro nome
    e troque com `mv`;
  - não apagar checkpoints nem PLs durante uma fila: o `rodar_vps.sh` refaz toda etapa cujo
    arquivo sumiu;
  - comandos para o usuário colar vão em **uma linha só**.

## 4. O que foi implementado

**Pipeline:**
1. **Entrada:** 5 s a 32 kHz, abs-max, mel power 1, n_fft 2048, 0–16 kHz. Perfis 128×384 e
   160×512 (effv2s).
2. **Destilação:** o backbone imita o embedding do Perch v2 (1536) com perda de cosseno. 11 épocas,
   lr 5e-4, MixUp 0,5. Um modelo usa o AudioProtoPNet como professor.
3. **Supervisionado:** cabeça SED ou MLP; CE com alvo normalizado; lr 2e-4; 12 épocas; MixUp 0,5.
4. **Injetor LSS:** o soundscape rotulado é misturado ao focal, com o alvo sendo o máximo dos dois.
   A razão é 0,25 no supervisionado.
5. **Noisy Student:**
   - PL dos USS pelo ensemble da etapa anterior (power transform, soma ≤ 0,75);
   - injeção de PL 0,75 e de LSS 0,1875;
   - drop-path 0,15;
   - máscara do Site 22.
6. **Ensemble:** média mascarada; cada modelo só vota nas colunas que cobre.
7. **Pós-processamento:**
   - prior de site λ 0,5;
   - máximo do arquivo α 0,2;
   - suavização temporal por classe;
   - suavização por gênero e por classe;
   - delta TTA ±2.
8. **Fusão:** rank blending de 0,8 do FT com 0,2 do Perch nativo (203 classes).
9. **Validação:** divisão Site-22. As 477 janelas LSS do S22 vão para o treino e as 262 dos outros
   sites são a validação, com AUC-macro. A divisão Greedy existe, mas não foi rodada.

**Arquivos:**
- `config.py`, `audio.py`, `dados.py`, `divisoes.py`, `professores.py`;
- `extrair_embeddings.py`, `modelo.py`, `treino_destilacao.py`, `treino_supervisionado.py`;
- `gerar_pseudo_rotulos.py`, `predicao.py`, `pos_processamento.py`, `perch_nativo.py`;
- `inferencia.py`, `metricas.py`, `exportar_onnx.py`, `verificar_ambiente.py`;
- `rodar_vps.sh`: as etapas de um modelo (`plN`/`nsN` para qualquer N, `validar` e `ensemble`);
- `fila_ensemble.sh`: os 9 modelos em sequência.

**Interpretações próprias:** o writeup não especifica estes pontos, e eles estão marcados como
`[escolha]` em `config.py`:
- normalização do espectrograma;
- arquitetura da cabeça SED;
- λ das misturas;
- potência do PL (2,0);
- peso dos secundários (0,5);
- fórmulas do prior e da suavização;
- ativação softmax.

## 5. Resultados principais

O AUC é medido **só nas 262 janelas de soundscape rotulado** da validação Site-22, nunca nos
focais. Valores do FT pós-processado nas **203 classes cobertas pelo Perch**:

| Sistema | AUC |
|---|---|
| Perch v2 nativo | 0,911 |
| nfnet supervisionado (sup) | 0,900 |
| nfnet NS2 com PL próprio (solo, sem vazamento) | 0,924 |
| nfnet NS2 com PL do ensemble | 0,931 |
| Melhor modelo único (effv2s s1; otimista, escolhido na validação) | 0,952 |
| **Ensemble de 7 modelos de espécie** | **0,946** (todas as classes: 0,828) |
| **Ensemble de 7 + fusão com o Perch** | **0,949** |
| Ensemble dos 9 (com o especialista effb3) | 0,919 |

**Por grupo** (ensemble de 7):

| Grupo | AUC |
|---|---|
| Amphibia | 0,957 (Perch 0,843) |
| Aves | 0,937 (Perch 0,950) |
| Insecta | **0,704**, o gargalo (o Perch não cobre nenhuma) |

**Conclusão:** os mecanismos do writeup se reproduziram:
- a destilação converge;
- o FT supera o Perch;
- o Noisy Student melhora;
- o PL do ensemble é melhor que o PL próprio;
- a fusão soma.

A ordem de grandeza bate com o CV local do writeup (0,935 → 0,950). O que não se reproduziu:
- o especialista Amphibia/Insecta (AUC 0,59, porque treinou sem os dados extras);
- o ganho do ensemble com os 9 modelos.

Tabelas completas em `../RESULTADOS_REPLICACAO.md`.

## 6. Problemas encontrados e corrigidos

| Problema | Correção |
|---|---|
| A validação usava o `ns1.pt` em vez do `ns2.pt` (o `ls` ordena os nomes) | `ultimo_ckpt` no `rodar_vps.sh` |
| Comparação de 234 contra 203 classes levou a concluir que o "Perch supera o FT" | `inferencia --validar` mostra as 203 cobertas e os grupos |
| O PL aplicava o prior de site com o LSS de validação (vazamento: 0,934 contra 0,924 real) | `gerar_pseudo_rotulos --divisao`; o NS foi refeito. A versão vazada ficou em `vazado/` e `pl/site22_vazado/` |
| `syntax error near unexpected token ';;'` no fim de uma execução | o script foi editado enquanto rodava; sem efeito nos resultados |
| O `transformers` 5.x quebra o AudioProtoPNet | `transformers<5` |
| O especialista effb3 dominava o ensemble (softmax sobre 63 classes) | validar o ensemble sem ele; a correção de código está pendente (§8) |

## 7. Limitações conhecidas

- **Seleção na validação:** a época e o "melhor modelo" foram escolhidos nas mesmas 262 janelas,
  então os números por modelo são otimistas. Use o ensemble de 7.
- **Validação pequena:** 262 janelas e ~61 classes com positivo. Diferenças < ~0,01 podem ser ruído.
- **Só a divisão Site-22:** o writeup faz a média com a Greedy.
- **Especialista sem dados extras.**
- **Vazamento leve, não corrigido:** a destilação usa os embeddings do Perch das janelas de
  validação, mas sem rótulos.
- **Sem teste oculto:** não há número comparável ao LB de 0,966.

## 8. Próximos passos

1. **Ensemble:** normalizar por modelo antes da média (rank ou z-score por coluna, em
   `predicao.py`), para o especialista entrar sem dominar.
2. **Especialista:** treinar o effb3 com dados extras de anfíbios e insetos.
3. **Greedy:** rodar a divisão Greedy (~60 h) e fazer a média com a Site-22. O pós-processamento
   infla o Greedy.
4. **Épocas fixas:** usar épocas fixas (ou a última) para ter números sem viés de seleção.
5. **Aplicar o `../PLANO.md` ao TCC original:** começar pelo **H3** (embedding do Perch em cache +
   LinearSVC) e pelo pós-processamento com fusão com o Perch.

## 9. Comandos úteis

Rodar sempre a partir de `/workspace/pasta_mae`.

- **Progresso de uma fila:**
  `grep -a "^\[" lider_comp/saidas/logs/fila_ensemble.out | tail`
- **Validar um conjunto de checkpoints** (~40 s):
  `python3 -m lider_comp.inferencia --checkpoints <lista .pt> --validar site22 --perch-cache lider_comp/saidas/cache/perch/lss.npz`
- **Uma etapa de um modelo:**
  `PY=python3 DIV=site22 BACKBONE=nfnet SEED=1 bash lider_comp/rodar_vps.sh <etapas>`
- **Fila completa** (simulação antes com `SECO=1`):
  `nohup bash lider_comp/fila_ensemble.sh > lider_comp/saidas/logs/fila_ensemble.out 2>&1 &`
- **Resultados:**
  `lider_comp/saidas/logs/site22/<modelo>/validar.log` e `lider_comp/saidas/logs/site22/ensemble*.log`
