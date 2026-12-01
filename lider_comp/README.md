# lider_comp — Replicação do 1º lugar do BirdCLEF+ 2026

Implementação própria da solução vencedora de **Nikita Babych**, *"Noisy Student Meets
Distillation"* (1º no público e no privado, 0,96574), sobre o mesmo dataset do TCC
(234 classes, 35.549 focais, 10.658 soundscapes). Os parâmetros seguem o writeup; em
`config.py` cada valor está marcado como **[writeup]**, **[repro]** (plano público de
reprodução, não confirmado no writeup) ou **[escolha]** (o writeup não especifica).

## A solução em resumo

- **Entrada de 5 s** (abs-max por recorte). Durações maiores pioraram neste ano.
- **Duas fases para todo modelo**:
  1. *Destilação*: backbone + projeção linear imitam o embedding do Perch v2 (perda de
     cosseno, 11 ép, lr 5e-4, batch 64, one-cycle, MixUp 0,5, focais + soundscapes). Um
     modelo usa AudioProtoPNet-5-BirdSet-XCL no lugar do Perch. Cada modelo é re-destilado,
     mesmo com backbone repetido — sementes diferentes já dão ganho no ensemble.
  2. *Ajuste fino*: lr 2e-4, 8–15 ép (40 no especialista), CE com alvo normalizado,
     MixUp 0,5, batch 64; depois Noisy Student. Na cabeça MLP a destilação segue ativa.
- **Injetor de LSS**: mistura uma janela LSS em parte dos focais; alvo = máximo entre o
  focal e o LSS com **soma normalizada para 0,5** (sem isso, overfit rápido); +2 LSS limpos
  por batch.
- **Noisy Student** (receita de 2025 com ajustes): PL com power transform e amostragem pela
  soma dos máximos; **soma do PL limitada a 0,75** (abaixo do focal); LSS (0,1875) e PL (0,75)
  no mesmo batch, **nunca no mesmo focal**; no **Site 22** o PL só mantém espécies vistas no
  LSS de lá. Resultado (2 sementes eca_nfnet_l0 SED): 0,935 → 0,946 → **0,950** → 0,949
  (supervisionado, 1ª, 2ª, 3ª iteração).
- **Validação** em duas divisões de LSS, com média dos scores: *Site-22* (S22 no treino,
  valida no resto) e *Greedy* (máximo de espécies na validação, ≥1 de cada no treino).
- **Pós-processamento** separado para fine-tuned e Perch, ajustado na validação.
- **Rank blending**: 0,8 · ensemble fine-tuned + 0,2 · Perch v2 nativo (cabeça linear do
  Perch, sem ajuste). A maior parte do ganho do Perch veio das espécies sem LSS.
- Dados externos pioraram; só o especialista Amphibia/Insecta usou extras
  (Xeno-Canto + iNaturalist, 41.127 amostras, 1.903 espécies).

### Ensemble final do writeup

| Backbone (`--backbone`) | Cabeça | Rótulos (`--espaco`) | Professor | Iterações PL | Mel |
|---|---|---|---|---|---|
| regnety_032 (`regnety032`) | SED | espécie | Perch v2 | 2 | 128×384 |
| regnety_032 | SED | espécie | Perch v2 | 3 | 128×384 |
| eca_nfnet_l0 (`nfnet`) | SED | espécie | Perch v2 | 2 | 128×384 |
| eca_nfnet_l0 | SED | espécie | AudioProtoPNet | 2 | 128×384 |
| efficientnetv2_s (`effv2s`) | SED | espécie | Perch v2 | 1 | 160×512 |
| efficientnetv2_s | SED | espécie | Perch v2 | 2 | 160×512 |
| efficientnet_b3 (`effb3`) | SED | estendido (Amphibia+Insecta) | Perch v2 | só supervisionado | 128×384 |
| eca_nfnet_l0 | MLP | espécie | Perch v2 | 2 | 128×384 |
| eca_nfnet_l0 | SED | gênero | Perch v2 | 2 | 128×384 |
| Perch v2 nativo | linear | 203 classes em comum | — | — | próprio |

## Arquivos

| Arquivo | Função |
|---|---|
| `config.py` | Caminhos (`TCC_DATASET_PATH`, `LIDER_SAIDAS`) e hiperparâmetros |
| `audio.py` | Leitura 32 kHz, chunks de 5 s, abs-max, log-mel power 1 (perfis 128×384 / 160×512) |
| `dados.py` | Classes, alvos focais, LSS, USS, gênero |
| `divisoes.py` | Divisões Site-22 e Greedy |
| `professores.py` | Perch v2 (SavedModel TF ou ONNX) e AudioProtoPNet (Hugging Face) |
| `extrair_embeddings.py` | Cache dos embeddings do professor (focal / lss / uss) |
| `modelo.py` | Backbones, cabeças SED/MLP, estudante da destilação |
| `treino_destilacao.py` | Fase 1 |
| `treino_supervisionado.py` | Fase 2, Noisy Student, MLP, gênero, especialista estendido |
| `gerar_pseudo_rotulos.py` | PL dos USS + pesos de amostragem |
| `predicao.py` | Ensemble mascarado por colunas e delta TTA (±2 quadros, SED) |
| `pos_processamento.py` | Cadeias FT e Perch, rank blending |
| `perch_nativo.py` | Logits do Perch mapeados às classes por nome científico |
| `inferencia.py` | Submissão ou validação local |
| `exportar_onnx.py` | Exportação para inferência em CPU |

## Ordem de execução

Da pasta `codigo/`. Na VPS: `export TCC_DATASET_PATH=/workspace/dataset`.

```bash
pip install -r lider_comp/requirements.txt
python -m lider_comp.divisoes
python -m lider_comp.extrair_embeddings --professor perch --perch <perch_v2> --fontes focal lss uss
python -m lider_comp.extrair_embeddings --professor protopnet --device cuda --fontes focal lss uss

# Para CADA modelo da tabela (ex.: nfnet, semente 1); DIV = site22 | greedy | nenhuma
B=nfnet; M=lider_comp/saidas/modelos/${B}_s1
python -m lider_comp.treino_destilacao --backbone $B --seed 1 --saida $M/dest.pt
python -m lider_comp.treino_supervisionado --backbone $B --init-destilado $M/dest.pt \
    --razao-lss 0.25 --divisao $DIV --saida $M/sup.pt

# Noisy Student: PL do ensemble da etapa anterior -> estudante novo (sempre do destilado)
python -m lider_comp.gerar_pseudo_rotulos --checkpoints lider_comp/saidas/modelos/*/sup.pt --divisao $DIV --saida lider_comp/saidas/pl/iter1
python -m lider_comp.treino_supervisionado --backbone $B --init-destilado $M/dest.pt \
    --pl lider_comp/saidas/pl/iter1 --razao-lss 0.1875 --drop-path 0.15 --divisao $DIV --saida $M/ns1.pt
#   iteração 2: PL com os ns1.pt -> ns2.pt

# Variantes:  --cabeca mlp   |   --espaco genero
#             --backbone effb3 --espaco estendido --extra-csv extras.csv --epocas 40   (sem --pl)

python -m lider_comp.inferencia --checkpoints <modelos da divisão> --perch <perch_v2> --validar site22
python -m lider_comp.inferencia --checkpoints <modelos finais> --perch <perch_v2> --saida submission.csv
```

Teste de fumaça (CPU): `--sem-pretrained --epocas 1 --batch 4 --max-amostras 12 --workers 0 --device cpu`.

## Rodar na VPS

Testado no Windows (CPU/GTX 1050 Ti). Tudo roda da pasta que **contém** `lider_comp/`.

> **VPS atual** (difere dos passos 4–5 abaixo):
> - **Hardware e ambiente:** RTX 4000 Ada 20 GB, Python do sistema com torch 2.8.0+cu128, sem
>   `.venv_lider`.
> - **Perch:** TensorFlow com CUDA em `/workspace/venv_perch`.
> - **Pastas:** código em `/workspace/pasta_mae/lider_comp/`, dataset em `/workspace/dataset`.
> - **Como rodar:** `PY=python3 PYPERCH=/workspace/venv_perch/bin/python bash lider_comp/rodar_vps.sh ...`
>   (ou `python3 -m lider_comp.<módulo>`), a partir de `/workspace/pasta_mae`.
>   `CK=<arquivo.pt>` escolhe o checkpoint do `validar`.
> - **Desde 07/11:** os padrões do `rodar_vps.sh` já são `PY=python3` e
>   `PYPERCH=/workspace/venv_perch/bin/python`, e os `.venv_lider`/`.venv_perch` foram apagados.
>   Os passos 4–6 abaixo valem só para montar uma máquina nova.

1. **Copiar a pasta**: `scp -r lider_comp/ <vps>:/workspace/pasta_mae/` (sem `saidas/`).
2. **Dataset**: o código acha sozinho `/workspace/dataset`. Se os CSVs (`train.csv`,
   `taxonomy.csv`, `train_soundscapes_labels.csv`, `sample_submission.csv`) não estiverem na
   raiz do dataset, ele procura em `dataset_caracteristicas/` ao lado de `lider_comp/`; ou
   `export TCC_METADADOS_PATH=<pasta>`.
3. **Credencial do Kaggle** (para baixar o Perch v2): token em kaggle.com → Settings → API,
   salvo em `~/.kaggle/kaggle.json` com `chmod 600`.
4. **Ambientes**: `bash lider_comp/setup_vps.sh` → `.venv_lider` (torch 2.6.0 cu124, treino) e
   `.venv_perch` (TensorFlow CPU + Perch v2 em `saidas/modelos_externos/perch_v2`).
   `PERCH_GPU=1` tenta TensorFlow na GPU.
5. **Checar**: `.venv_lider/bin/python -m lider_comp.verificar_ambiente --vram`
   (se algum backbone não couber com batch 64: `BATCH=32 ACUMULAR=2`).
6. **Piloto do Perch** (tempo antes de rodar horas):
   `.venv_perch/bin/python -m lider_comp.extrair_embeddings --perch lider_comp/saidas/modelos_externos/perch_v2 --max-janelas 500`
   → imprime ms/janela e a estimativa por fonte (~210 mil janelas focais + ~127 mil USS).
7. **Rodar** em `tmux` ou `nohup` (logs em `saidas/logs/<div>/<modelo>/`):

```bash
B=lider_comp/rodar_vps.sh
bash $B divisoes embeddings                                 # uma vez (CPU, horas)
# 1º modelo (é o da tabela de iterações do writeup): eca_nfnet_l0 SED
DIV=site22 bash $B destilar sup
DIV=site22 PL_PROFESSORES=proprio bash $B pl1 ns1 pl2 ns2 validar
# demais modelos: troque BACKBONE/SEED/CABECA/ESPACO/PROFESSOR; com PL_PROFESSORES=ensemble
# (padrão) o PL vem de TODOS os modelos da divisão — rode 'sup' em todos antes de 'pl1'.
BACKBONE=effv2s BATCH=32 ACUMULAR=2 DIV=site22 bash $B destilar sup
# AudioProtoPNet: bash $B embeddings_protopnet ; PROFESSOR=protopnet bash $B destilar sup ...
# modelos finais: DIV=nenhuma (todo o LSS no treino)
```

Validação com o Perch nativo sem TensorFlow: `inferencia --perch-cache lider_comp/saidas/cache/perch/lss.npz`
(a extração salva os logits do Perch nas 234 classes).

Retomada: etapa cujo checkpoint já existe é pulada; uma etapa interrompida recomeça do
início (o treino não salva estado do otimizador). Disco: caches ~1–2 GB por professor,
checkpoints ~50–200 MB cada.

## Ensemble completo na VPS (`fila_ensemble.sh`)

Treina os 9 modelos da tabela do writeup em `DIV=site22`, um por vez, e no fim valida cada um e
o ensemble. São ~55 h de GPU.

| Modelo (pasta) | Iterações NS |
|---|---|
| `nfnet_sed_especie_perch_s1` | 2 |
| `nfnet_sed_especie_protopnet_s2` | 2 |
| `nfnet_mlp_especie_perch_s3` | 2 |
| `nfnet_sed_genero_perch_s4` | 2 |
| `regnety032_sed_especie_perch_s1` | 2 |
| `regnety032_sed_especie_perch_s2` | 3 |
| `effv2s_sed_especie_perch_s1` | 1 |
| `effv2s_sed_especie_perch_s2` | 2 |
| `effb3_sed_estendido_perch_s1` (especialista, 40 ép., sem extras) | 0 |

```bash
pip install transformers   # AudioProtoPNet; teste antes com o piloto abaixo
python3 -m lider_comp.extrair_embeddings --professor protopnet --device cuda --fontes lss --max-janelas 200
SECO=1 bash lider_comp/fila_ensemble.sh   # confere os comandos sem rodar
nohup bash lider_comp/fila_ensemble.sh > lider_comp/saidas/logs/fila_ensemble.out 2>&1 &
```

- **PL do ensemble:** o `plN` usa o checkpoint mais avançado até a etapa N−1 de **cada** modelo
  da divisão. O especialista (só `sup`) e o effv2s de 1 iteração continuam ensinando nas
  iterações seguintes.
- **Resultado solo:** antes de começar, a fila guarda o NS solo do nfnet (PL de um modelo só) em
  `modelos/site22/nfnet_sed_especie_perch_s1/solo/` e `pl/site22/nfnet_solo/`.
- **Falhas e retomada:** um modelo que falhar (por exemplo, o AudioProtoPNet) é registrado e a
  fila segue sem ele. Para retomar, rode a fila de novo; as etapas prontas são puladas.
- **Resultado do ensemble:** fica em `saidas/logs/site22/ensemble.log`.
- **Atualizar o `rodar_vps.sh` com algo rodando:** copie o arquivo novo com outro nome e use
  `mv` (`mv rodar_vps.sh.novo rodar_vps.sh`), nunca sobrescreva no lugar. O bash lê o script
  aos poucos, e sobrescrever no meio da execução corrompe o processo em andamento.

## Interpretações ([escolha]) — onde o writeup não dá a fórmula

- Prior de site: +λ no logit das espécies que aparecem no LSS do site.
- Mistura de waveform nos injetores com λ 0,5; MixUp focal-focal com λ ~ Beta(2,2) e rótulo = máximo.
- Alvo do MixUp na destilação: mistura dos embeddings normalizados.
- Suavização taxonômica: mistura com a média do gênero/classe.
- Janelas do Perch: p' = (1−0,7−0,05)·p + 0,7·máx(5 chunks) + 0,05·máx(12 chunks).
- Delta TTA: máximo do attention pooling com a janela deslocada −2/0/+2 quadros.
- Peso da perda de destilação na cabeça MLP: 1,0. Potência do PL: 2,0 [repro].
- Média do ensemble: pesos iguais por coluna coberta.

## Pontos de atenção

- O score de validação do writeup é a **média** de Site-22 e Greedy: treine uma vez por divisão
  (`--divisao`) e avalie cada uma com `inferencia --validar`. Modelos finais: `--divisao nenhuma`.
- Na divisão Greedy, validação e treino compartilham arquivos/sites: o prior de site e o
  reforço pelo máximo do arquivo inflam o AUC pós-processado (num modelo sem treino foi de
  0,49 para 0,88). Compare modelos pelo AUC bruto ou pela Site-22.
- 28 classes não têm áudio focal: aprendem só via LSS/PL e pelo Perch nativo.
- Sem os dados extras, o especialista estendido cobre só as Amphibia/Insecta da competição.
- AudioProtoPNet: se o embedding vier vazio, ajuste `_hook_alvo()` em `professores.py`.
- Kaggle: inferência em CPU com limite de tempo — meça antes de usar os 9 modelos + TTA.
