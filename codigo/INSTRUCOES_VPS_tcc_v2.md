# TCC v2 — Instruções para o agente da VPS

**Data:** 06/11/2026. **Executor-alvo:** Claude Opus.
**Leia antes:** `details_antigo.md` §2.1 (é o `details.md` do repo), `PLANO.md` (é o
`PLANO_melhoras_capeao.md`), `RESULTADOS_REPLICACAO.md` e `lider_comp/RESUMO_CONVERSA.md`. Todos
estão em `/workspace/pasta_mae/`. **O `AGENTS.md` do repo não foi enviado para a VPS.**

> **Estado da VPS conferido em 07/11/2026:**
> - O `codigo.7z` foi extraído em `/workspace/pasta_mae/codigo/`, e os `.zip` e o `.7z` foram
>   apagados. Os `rotulos_cv/` e `rotulos_soundscapes/` vieram em zip e **já estão extraídos**.
> - Do `avaliacoes_206.zip`, foi extraído tudo **menos os 5 checkpoints** `melhor_modelo_f1.pt`
>   (5,2 GB, não usados neste plano; os originais estão na máquina local).
> - Dependências instaladas no `python3` do sistema: scikit-image, opencv-python-headless, xgboost
>   e matplotlib. Antes faltavam, e o `linear_gpu.py --teste` quebrava no import de
>   `extracao.glcm`. Agora o teste dá **OK**.
> - Há ~23 GB livres em disco.
> - **Alinhamentos conferidos:**
>   - `rotulos_cv/todos.csv`: 35.297 amostras e 170 classes. **Todas** casam com o cache focal do
>     Perch pela chave `<rotulo>/<stem>` (`caminho_arq` sem `.png` contra o final de `caminho`
>     sem `.ogg`).
>   - `rotulos_soundscapes/todos.csv` × `divisoes/site22.csv`: **739/739** casam por
>     (`filename`, `inicio_s`), e 262 delas são `valid=True`.
> - **Código:** só o passo 3 (`linear_gpu.py`) existe. Os passos 0, 1 e 2 são pré-requisito de
>   todos os cenários; comece por eles.
> - **Unidade do `inicio`:** nos caches do lider (`cache/perch/*.npz`, `cache/protopnet/*.npz`) e
>   nos PLs (`pl/.../pseudo_rotulos.npz`), o `inicio` está em **amostras a 32 kHz** (0, 160000…).
>   No `divisoes/site22.csv`, no `lider.dados.lss()` e no `rotulos_soundscapes/todos.csv`
>   (`inicio_s`), ele está em **segundos**. Converta sempre com `inicio_s = inicio // 32000` antes
>   de casar as chaves.

## 1. Contexto

- O TCC compara 3 cenários em 5-fold focal (F1-macro, 170 classes):
  - **C:** textura + classificador clássico;
  - **H:** deep features + SVM (H2 = 0,781);
  - **E:** CNN ponta a ponta (E1 = 0,787).
- A replicação do 1º lugar do BirdCLEF+ 2026 (`lider_comp/`) chegou a AUC **0,946** (ensemble de 7)
  e **0,949** (com fusão Perch) na validação **Site-22** (262 janelas, 203 classes cobertas pelo
  Perch). Perch nativo = 0,911. Insetos (~0,70) são o gargalo.
- O PDF "Adaptação do pipeline vencedor ao TCC — versão enxuta" reduziu o
  `PLANO_melhoras_capeao.md` a 4 itens: avaliador único Site-22, H3, H8 e T6 + fusão Perch.
- **Decisões do usuário:**
  - versão enxuta **mais o cenário C**, com o C **fundido com os embeddings do Perch**, buscando
    algo minimamente competitivo (meta: ≥ 0,90 nas 203 classes);
  - classificador do H3/H8/C: **LinearSVC em GPU (igual ao H1/H2) e logística OvR**, reportando
    os dois.
- **Pergunta central da monografia:** quanto do ganho vem do extrator e quanto vem do resto do
  pipeline (LSS/PL, pós-processamento, fusão).

## 2. Estrutura de pastas na VPS

O repositório do TCC fica **ao lado** do `lider_comp/`, como pasta irmã. Não copie nada para dentro
do `lider_comp/` e **não edite o `lider_comp/`**.

```
/workspace/
├── dataset/                      # já existe: train_audio/, train_soundscapes/
└── pasta_mae/
    ├── lider_comp/               # já existe: replicação + saidas/ (caches, PLs, divisões)
    ├── dataset_caracteristicas/  # já existe
    └── codigo/                   # NOVO: repositório do TCC
        ├── src/                  # inclui src/tcc_v2/
        ├── dataset_caracteristicas/
        ├── rotulos_cv/           # necessário (ver §4)
        ├── rotulos_soundscapes/  # necessário para o E1/E206
        ├── avaliacoes/           # só soundscapes/ do E1 (probs_fold_*.npy)
        ├── avaliacoes_206/       # E206: soundscapes/probs_fold_*.npy (739×206), soundscapes_logits/, cv/E206/ (sem checkpoints)
        └── avaliacoes_v2/        # criada pelo código novo
```

- A pasta `codigo_lider/` existe só na máquina local do usuário (cópia para leitura). Na VPS, as
  variáveis de ambiente apontam direto para o `lider_comp/` original.
- Variáveis (já lidas por `src/dataset_path.py`):

```bash
export TCC_LIDER_PATH=/workspace/pasta_mae/lider_comp TCC_LIDER_SAIDAS=/workspace/pasta_mae/lider_comp/saidas
```

- `TCC_SAIDA_V2` é opcional (padrão: `codigo/avaliacoes_v2/`).
- O dataset é encontrado pelo fallback `/workspace/dataset` do `dataset_path.py`.
- Rodar sempre a partir de `/workspace/pasta_mae/codigo`, com o **`python3` do sistema** (torch
  2.8 + CUDA). Não usar `.venv_lider` nem subir a `.venv/` local.
- Exemplo: `cd /workspace/pasta_mae/codigo && python3 src/tcc_v2/linear_gpu.py --teste`

## 3. O que já está feito (na máquina local)

- `src/dataset_path.py`: três caminhos novos, cada um ajustável por variável de ambiente:
  - `PATH_LIDER` (`TCC_LIDER_PATH`, padrão `codigo_lider/`);
  - `PATH_LIDER_SAIDAS` (`TCC_LIDER_SAIDAS`, padrão `PATH_LIDER/saidas`);
  - `PATH_SAIDA_V2` (`TCC_SAIDA_V2`, padrão `avaliacoes_v2/`).
- `src/tcc_v2/__init__.py`.
- `src/tcc_v2/linear_gpu.py` (**passo 3 do plano**): `ClassificadorLinear` com perdas `hinge2` e
  `logistica`, L-BFGS em PyTorch.
  - Aceita alvo suave `Y (n, K)` (multirrótulo, secundários 0,5, PL) e `peso_amostra`.
  - Usa `Escalonador` (StandardScaler ajustado só no treino).
  - Classes sem positivo recebem NaN no score.
  - Métodos: `ajustar`, `decidir`, `probabilidade`, `pontuar`.
  - Não altera o `cnn_svm.py`, então H1 e H2 ficam iguais.
  - Teste sintético local: as duas perdas tiveram acurácia 1,000 e o teste deu OK.
- **Falta:** passos 0–2 e 4–10 do plano (§6). O passo 0 depende de ler o código real do
  `lider_comp/`, que só existe na VPS, então **comece por ele**.

### 3.1 Implementado e rodado na VPS (07/11/2026)

**Código:** todos os scripts do §6 existem em `codigo/src/tcc_v2/`:
- `lider.py`;
- `dados_v2.py`;
- `avaliar_site22.py`;
- `pos_proc_v2.py`;
- `h_perch.py`;
- `textura_5s.py`;
- `c_perch.py`;
- `tabela_v2.py`.

Também foram criados as filas `codigo/fila_v2.sh` (H) e `codigo/fila_c.sh` (C) e a §2.2 nova no
`details.md`. O `dataset_path.py` acha `../lider_comp` sozinho na VPS.

**Decisões tomadas na implementação** (registrar na monografia):
1. **Sanidade do avaliador:** o Perch nativo deu 0,9121 nas 203 classes, contra 0,9112 do lider.
2. **C do classificador linear escolhido em dev**, nas 477 janelas `valid=False` do S22.
   - Com C=1 (o valor do H1/H2), nenhuma classe convergia em 5000 iterações (15–29 min por
     treino) e o H3 bruto ficava em 0,80.
   - Grade: C ∈ {1e-5, 1e-4, 1e-3, 1e-2}.
   - Escolhidos: logística **1e-3**; SVM **1e-5** (ponta da grade).
   - Arquivos: `avaliacoes_v2/C_escolhido_*.json`/`.csv`.
3. **`MAX_ITER = 300`.** O critério de parada do liblinear (herdado do `cnn_svm.py`) não é
   atingido pelo L-BFGS. Medido: 100/300/5000 iterações dão AUC de dev 0,8488/0,8497/0,8497, em
   7 s/51 s/29 min.
4. **Grade do H8 reduzida** a W ∈ {1, 3, 10} × N ∈ {0, 20k}.
   - Escolhidos: logística **W=10, N=0**; SVM **W=10, N=20k**.
   - W=10 é a ponta da grade e vale estender.

**Resultados** (Site-22, AUC nas 203 classes cobertas pelo Perch; tabela completa em
`codigo/avaliacoes_v2/tabela_monografia.md`):

| Cenário | Bruto | + pós | + pós + Perch |
|---|---|---|---|
| Perch nativo | 0,896 | 0,912 | — |
| E1 | 0,734 | 0,785 | 0,835 |
| E206 | 0,727 | 0,846 | 0,878 |
| H3 logística | 0,858 | 0,878 | 0,906 |
| H3 SVM | 0,888 | 0,893 | 0,915 |
| H8 logística | 0,885 | 0,907 | 0,932 |
| **H8 SVM** | **0,926** | **0,929** | **0,943** |
| E2 (lider, ensemble de 7) | — | 0,946 | 0,949 |

**Comparações pareadas** (bootstrap de arquivos):
- H8 SVM (pós + Perch) × Perch nativo: **+0,030** [0,013; 0,056], p=0,004;
- H8 SVM (pós + Perch) × E206 (pós + Perch): **+0,065**, p=0,004;
- H8 × H3, com SVM: +0,037, p=0,002.

**5-fold focal (F1-macro):**
- H3 logística: **0,820** (folds de 0,813 a 0,825);
- H3 SVM: **0,814** (de 0,803 a 0,826).

Os dois ficam acima do E1 (0,787) e do H2 (0,781), mas o número é otimista porque o Perch foi
treinado em Xeno-canto/iNaturalist.

**Insetos:** nenhum cenário H conhece as classes de inseto com positivo na validação, então o
AUC de Insecta fica "—" (cobertura de 57%).

**Cenário C** (fila `fila_c.sh`, 04:40 → 06:59; logs em `codigo/avaliacoes_v2/logs/`):

- **Extração da textura** (passo 7): focal (até 3 janelas por arquivo), LSS 739 e USS top-20k.
  Levou ~15 min no total.
- **Escolhas feitas em dev** (OOF no S22; nada foi escolhido nas 262):
  - C da textura sozinha: SVM 1e-4, logística 1e-2;
  - C da textura + Perch: SVM 1e-5 (ponta da grade), logística 1e-3;
  - PCA do CP_precoce: **256** para as duas perdas (128/256/512 dão 0,889/0,894/0,887 com SVM);
  - w do CP_tardio: SVM **0,1** (dev 0,8866 contra 0,8864 com w=0), logística **0,0**. Com w=0,
    o CP_tardio logístico é igual ao H8 logístico.

| Cenário (AUC 203) | Bruto | + pós | + pós + Perch |
|---|---|---|---|
| C5s logística (só textura) | 0,744 | 0,778 | 0,834 |
| C5s SVM (só textura) | 0,740 | 0,760 | 0,822 |
| C + Perch precoce, logística | 0,872 | 0,893 | 0,918 |
| **C + Perch precoce, SVM** | **0,928** | **0,929** | **0,942** [0,909; 0,974] |
| C + Perch tardio, logística (= H8) | 0,885 | 0,873* | 0,913 |
| C + Perch tardio, SVM | 0,920 | 0,910* | 0,934 |

\* O CP_tardio fica em espaço de ranks (o `rank_blend` devolve postos), e não em
probabilidade. Por isso o pós (prior do site em logit, máximo do arquivo) piora o resultado. Se
o tardio for usado, o pós deve vir antes do blend.

**Pareadas (AUC 203):**
- C5s × H8 (SVM): **−0,186**, p<0,001;
- C + Perch precoce × H8 (SVM): +0,002 [−0,010; 0,012], p=0,67;
- C + Perch tardio × H8 (SVM): −0,006, p=0,19;
- C + Perch precoce × H8 (logística): −0,013, p=0,25.

**5-fold focal (F1-macro):**
- C5s: SVM **0,295** e logística **0,306** (folds de 0,287 a 0,318);
- C + Perch precoce: SVM **0,809** e logística **0,819**.

  A comparação é com o H3 (0,814 / 0,820).

**Leitura:**
- A textura sozinha em 5 s fica muito abaixo dos embeddings (0,74–0,78 bruto ou com pós), mas
  ganha bastante com a fusão Perch (0,82–0,83).
- Somar a textura ao Perch (precoce ou tardio) **não muda** o resultado de forma significativa:
  a informação da textura já está contida no embedding.
- Melhor configuração geral: **H8 SVM ≈ CP_precoce SVM**, ~0,94 nas 203 classes com pós + Perch,
  acima do Perch nativo (+0,03, p=0,004) e perto do E2 do vencedor (0,946/0,949).
- O CP_precoce SVM tem o maior AUC em "todas" (0,921 com pós + Perch).

## 4. Pendências e cuidados antes de rodar

1. **`rotulos_cv/` e `rotulos_soundscapes/` já estão na VPS** (vieram como zip e foram extraídos).
   - **`rotulos_cv/`:** `todos.csv` (`caminho_arq` = `<rotulo>/<stem>.png`, `rotulo`,
     `rotulo_id`), `folds.csv` e `fold_0..4/{treino,val,teste}.csv`. São as 170 classes.
   - **`rotulos_soundscapes/todos.csv`:** 739 linhas (`filename`, `site`, `inicio_s`, `rotulo`).
     É a ordem das linhas dos `probs_fold_*.npy` do E1 (739×170) e do E206 (739×206).
2. **Disco:** ~23 GB livres depois da extração. Se for preciso subir algo de novo, **não** suba
   `.venv/`, os checkpoints `avaliacoes_206/checkpoints_cnn/*.pt` nem `codigo_lider/`.
3. **Uma GPU, um treino por vez:** confira com `ps aux | grep -E "lider_comp|tcc_v2"`. Processos
   longos com `nohup` e log.
4. **Nunca edite um `.sh` enquanto ele roda.** Grave com outro nome e troque com `mv`.
5. Comandos para o usuário colar: **uma linha só**.

## 5. Ordem de execução resumida

0 → 1 → 2 (sanidade: Perch nativo ≈ 0,911) → 3 (feito) → 4 → 5 → 6 (E206/E1 podem rodar logo após
o 2) → 7 (piloto, depois completo com `nohup`) → 8 → 9 → 10.

## 6. Plano detalhado (aprovado pelo usuário)

**Nota:** a cópia local do `lider_comp/` chama-se `codigo_lider/`. Na VPS, onde o plano abaixo diz
`codigo_lider/`, use o `lider_comp/` original apontado por `TCC_LIDER_PATH`.

### Regras invariantes (copiar para o docstring de cada script novo)

- **Sem vazamento:** nada escolhido nas 262 janelas `valid=True`. Hiperparâmetros/pesos de fusão só
  em **dev = OOF por arquivo no LSS do S22** (`GroupKFold(5)` sobre `filename` das janelas
  `valid=False`). Prior de site só com LSS `valid=False`. PL: usar só `pl/site22/...` (gerado sem a
  validação).
- **Dois protocolos:** (a) 5-fold focal `rotulos_cv/` (F1-macro, 170 classes, mesmos folds,
  `protocolo_cv.avaliar_fold`) e (b) Site-22 (AUC-macro). Reportar ambos quando aplicável.
- **Toda tabela de AUC tem 3 recortes:** todas as classes com positivo, 203 cobertas pelo Perch,
  por grupo taxonômico (Amphibia, Aves, Insecta, Mammalia, Reptilia) + IC95% bootstrap por arquivo.
- **Limitação a registrar:** o Perch foi treinado em Xeno-canto/iNaturalist → F1 focal do H3/C+P é
  otimista vs H1/H2. No soundscape não vale.
- Na máquina local (Windows) só smoke tests de segundos (`py_compile`, `--help`, `--dry-run`).
  Execuções reais na VPS.

### Estrutura nova

```
src/tcc_v2/
  __init__.py
  lider.py            # passo 0 — ponte para codigo_lider/
  dados_v2.py         # passo 1 — carregar caches, rótulos, espaço de 234 classes
  avaliar_site22.py   # passo 2 — avaliador único (protocolo b)
  linear_gpu.py       # passo 3 — SVM hinge² e logística OvR em L-BFGS (alvos suaves + pesos)
  h_perch.py          # passo 4/5 — H3 e H8 (focal 5-fold + Site-22)
  pos_proc_v2.py      # passo 6 — T6 + rank blend com Perch em qualquer probs[N,234]
  textura_5s.py       # passo 7 — LPQ+RLBP por janela de 5 s (mel do vencedor, banda cheia)
  c_perch.py          # passo 8 — C5s, C+Perch (precoce) e C+Perch (tardio)
  tabela_v2.py        # passo 9 — tabela única da monografia
```
Saídas: `avaliacoes_v2/<ID>/` (cada uma com `probs_site22.npz`, `resumo.md`, `metricas.json`);
focal 5-fold continua em `avaliacoes/cv/<ID>/fold_k/` via `protocolo_cv.avaliar_fold`.

---

### Passo 0 — Ponte com o lider (`src/tcc_v2/lider.py`) + caminhos

- Em `src/dataset_path.py` adicionar (padrão do arquivo: env var com fallback):
  - `PATH_LIDER = Path(os.environ.get('TCC_LIDER_PATH', RAIZ_REPO / 'codigo_lider'))`
  - `PATH_LIDER_SAIDAS = Path(os.environ.get('TCC_LIDER_SAIDAS', PATH_LIDER / 'saidas'))`
  - `PATH_SAIDA_V2 = Path(os.environ.get('TCC_SAIDA_V2', RAIZ_REPO / 'avaliacoes_v2'))`
- `lider.py`: **primeiro ler os imports internos de `codigo_lider/`**. O lider rodava como
  `python3 -m lider_comp.<mod>`; se ele usa `from lider_comp import ...` ou imports relativos, a
  pasta renomeada quebra. Solução: carregar o pacote com
  `importlib.util.spec_from_file_location('lider_comp', PATH_LIDER/'__init__.py', submodule_search_locations=[str(PATH_LIDER)])`,
  registrar em `sys.modules['lider_comp']` e expor `importar(nome) -> module`
  (ex.: `importar('metricas')`). **Não editar nada em `codigo_lider/`.**
- Depois de ler o código real, anotar no topo de `lider.py` as assinaturas usadas:
  `metricas.auc_macro`, `dados.classes`, `dados.lss`, `pos_processamento.{priors_site, prior_site,
  reforco_max_arquivo, suavizar_por_classe, suavizar_grupo, rank_blend}`, `perch_nativo.PerchCache`,
  `config.POS_FT`, `audio.FrontendMel`, `audio.janelas_arquivo`. Se alguma não existir com esse
  nome, adaptar o plano ao que existe (não reimplementar sem necessidade).
- **Na VPS (conferido):** a pasta já se chama `lider_comp`, e todos os imports internos do lider
  são relativos (`from . import config as C`). Basta `sys.path.insert(0, str(PATH_LIDER.parent))` e
  `importlib.import_module(f'lider_comp.{nome}')`. O truque do `spec_from_file_location` só é
  necessário na máquina local, onde a pasta se chama `codigo_lider/`. Implemente os dois: se
  `PATH_LIDER.name == 'lider_comp'`, use o caminho simples.
- O `lider_comp/config.py` acha os CSVs sozinho (`/workspace/pasta_mae/dataset_caracteristicas/`)
  e o dataset em `/workspace/dataset`.
- **Assinaturas conferidas na VPS** (todas existem com esses nomes):
  - `metricas.auc_macro(y, p)`;
  - `dados.classes()`, `dados.indice_classes()`, `dados.taxonomia()`;
  - `dados.lss()`: DataFrame com `filename`, `inicio` (s), `caminho`, `site`, `alvo` (vetor 234);
  - `pos_processamento.priors_site(df_lss)`, `prior_site(p, presenca, lam)`,
    `reforco_max_arquivo(p, alfa)`, `suavizar_por_classe(p, kernels_por_coluna)`,
    `suavizar_grupo(p, grupos, alfa)`, `rank_blend(p_ft, p_perch, cobertas=None, w_ft, w_perch)`
    e a classe `PosProcessador`;
  - `perch_nativo.PerchCache(caminho_npz)`: `.cobertas` (234 bool, a partir das colunas NaN de
    `logits_comp`) e `.tab[(caminho, inicio_amostras)]` = sigmoide;
  - `config.POS_FT`;
  - `audio.FrontendMel`, `audio.janelas_arquivo(caminho)`.
- Pronto: `python -c "import sys; sys.path.insert(0,'src'); from tcc_v2 import lider; print(lider.importar('metricas').auc_macro)"`.

### Passo 1 — Dados (`src/tcc_v2/dados_v2.py`)

Funções (todas puras, retornando numpy/pandas):
- `classes_234() -> list[str]` e `grupos_234() -> np.ndarray[str]` (classe taxonômica, de
  `taxonomy.csv` em `dataset_caracteristicas/`) — via `lider.dados.classes()`.
- `cobertas_perch() -> np.ndarray[bool]` (234) — do `PerchCache`/mapeamento do lider.
- `carregar_cache(nome: 'focal'|'lss'|'uss', campo='emb') -> (caminho, inicio, X)`; converter `emb`
  para float32.
- `alvos_focais(caminhos) -> Y (N,234) float32`: 1 no `primary_label`, 0,5 nos `secondary_labels`
  (`train.csv`); chave = nome do arquivo em `caminho`.
- `alvos_lss(df) -> Y (N,234)` multirrótulo, a partir do LSS (reaproveitar `lider.dados.lss()`).
- `divisao_site22() -> DataFrame` (`filename`, `inicio` **em segundos**, `valid`);
  `indices_site22(caminho, inicio, valid: bool)` para alinhar qualquer cache à divisão.
  - A chave é `(basename, inicio_s)`.
  - O `inicio` dos caches e PLs vem **em amostras**: use `inicio_s = int(inicio) // 32000`.
  - Faça um `assert` de que as 739 janelas LSS casam.
- `carregar_pl(iteracao=3, top=20000) -> (caminho, inicio, probs, peso)`: janelas USS de maior
  `peso_janela`.
- `mapear_rotulos_cv(caminhos) -> fold/rotulo_id` usando `rotulos_cv/todos.csv` e `folds.csv`
  (casar por stem do arquivo; logar quantos casaram).

Pronto: script `--resumo` imprime contagens (esperado: 152.198 / 739 / 127.104 janelas; 262 valid).

### Passo 2 — Avaliador único Site-22 (`src/tcc_v2/avaliar_site22.py`)

- Entrada: `.npz` com `caminho`, `inicio`, `probs` (N×234; colunas de classes que o modelo não
  conhece = `NaN`).
- `avaliar(probs, caminho, inicio, classes_ref=None) -> dict`:
  1. alinha às 262 janelas `valid=True` (erro se faltar alguma);
  2. AUC por classe só onde há ≥1 positivo **e** score não-NaN; usa `lider.metricas.auc_macro`
     quando a assinatura permitir, senão `sklearn.metrics.roc_auc_score` por coluna;
  3. recortes: `todas`, `cobertas_203`, `comuns_ref` (opcional, interseção com `classes_ref`),
     cada grupo taxonômico; também `n_classes` e cobertura (classes conhecidas / com positivo);
  4. IC95%: bootstrap de **arquivos** (1000, seed 42) — copiar a lógica de
     `src/soundscapes/avaliar_soundscapes.py: ic95_por_arquivo`.
- CLI: `python src/tcc_v2/avaliar_site22.py --probs <npz> --id <ID>` → grava
  `avaliacoes_v2/<ID>/{resumo.md, metricas.json}` e acrescenta linha em
  `avaliacoes_v2/tabela_site22.csv` (sobrescreve a linha do mesmo ID).
- **Sanidade obrigatória:** `--perch-nativo` monta probs a partir de `lss.npz: logits_comp` e deve
  dar **≈ 0,911** nas 203 cobertas (bate com o lider). Se não bater, parar e corrigir alinhamento.

### Passo 3 — Classificador linear em GPU (`src/tcc_v2/linear_gpu.py`) — ✅ FEITO (teste OK na VPS em 07/11)

> **API real:** a classe `ClassificadorLinear(perda='hinge2'|'logistica', C=..., balanceado=True, ...)`
> com os métodos `.ajustar(X, Y, peso_amostra=None)`, `.decidir(X)`, `.probabilidade(X)` (só na
> logística) e `.pontuar(X)`, mais o `Escalonador`. A descrição em funções abaixo é a especificação
> original.

Generalizar `src/classificador/cnn_hibrido/cnn_svm.py: treinar_ovr_gpu` **sem editar o original**
(H1/H2 continuam idênticos):
- `ajustar(X, Y, peso_amostra=None, perda='hinge2'|'logistica', C=1.0, balanceado=True,
  max_iter=5000) -> W (d+1, K)`; `decidir(X, W) -> scores`; `probabilidade(X, W)` = sigmoide (só
  logística).
  - `Y` (n,K) em [0,1] (alvo suave). Hinge²: usa `y=+1` se `Y≥0,5`, senão −1. Logística: BCE com o
    alvo suave.
  - Peso efetivo `S_ik = balanceado_ik × peso_amostra_i`; balanceado como no original
    (`n/(2·n_pos)` / `n/(2·n_neg)`, com n_pos = Σ Y≥0,5); classes com 0 positivos → coluna `NaN`
    no score.
  - Mesmo L-BFGS (`strong_wolfe`, blocos de 50 iterações, critério de parada do original), dtype
    float32 por padrão (152k×1536 cabe; float64 opcional).
- `StandardScaler` ajustado só no treino (mesma guarda de variância zero do `cnn_svm.py`).
- Pronto: teste sintético rápido `python src/tcc_v2/linear_gpu.py --teste` (n=500, d=20, K=5, CPU,
  < 5 s) imprime acurácia > 0,9 nas duas perdas.

### Passo 4 — H3: embedding do Perch + classificador (`src/tcc_v2/h_perch.py`)

**Correção do PDF:** treinar **por janela de 5 s** (1536 dims) com o rótulo do arquivo; agregar
só para o F1 focal. Nada de vetor 4608 agregado.

- Modo `--protocolo focal --fold k --perda {hinge2,logistica}`:
  - janelas de `focal.npz` cujos arquivos estão em `rotulos_cv/` (170 classes; `rotulo_id`);
  - treino = janelas dos arquivos de `fold_k/treino.csv`; teste = janelas de `fold_k/teste.csv`;
  - score do arquivo = **média** dos scores das janelas → argmax → `protocolo_cv.avaliar_fold(
    'H3_svm' | 'H3_log', fold, ..., scores=..., ids_classes=..., classes=...)`.
- Modo `--protocolo site22 --perda ...`:
  - treino = **todas** as janelas focais (espaço 234, alvos de `alvos_focais`);
  - prediz `lss.npz` (todas as 739 janelas, para o pós-proc ter contexto do arquivo) e grava
    `avaliacoes_v2/H3_<perda>/probs_lss.npz` (logística → sigmoide; SVM → decision_function);
  - chama `avaliar_site22.avaliar` nas 262 válidas.
- Aceite: F1 focal ≥ H1; AUC Site-22 ≥ 0,85 (203). Comparar com Perch nativo (0,911).
- Comandos (VPS):
  `for k in 0 1 2 3 4; do python src/tcc_v2/h_perch.py --protocolo focal --fold $k --perda logistica; done`
  `python src/tcc_v2/h_perch.py --protocolo site22 --perda logistica` (repetir com `hinge2`).

### Passo 5 — H8: H3 + LSS do S22 + USS com PL (mesmo script, flags)

- `--lss-peso W` (padrão 3,0): acrescenta as 477 janelas `valid=False` com `alvos_lss` e peso W.
  Cobre as espécies sem áudio focal (insetos).
- `--pl-top N` (padrão 20000) e `--pl-iter 3`: acrescenta janelas USS do `uss.npz` pareadas com o
  PL por `(caminho, inicio)`. Logística: alvo = `probs` (suave), peso = `peso_janela`. SVM: alvo =
  `probs ≥ 0,5`; descartar janelas sem nenhuma classe ≥ 0,5.
- Escolha de `W` e `N` **só em dev** (`--dev`): GroupKFold(5) nos arquivos S22; treina com focal +
  4/5 do S22 (+PL), prevê 1/5; AUC OOF. Grade pequena: W ∈ {1,3,10}, N ∈ {0,10k,20k,40k}. Grava
  `avaliacoes_v2/H8_dev.csv` e usa o melhor no modo final.
- Só no protocolo Site-22 (o PL não entra no 5-fold focal).
- Aceite: AUC Site-22 ≥ H3 + 0,02; Insecta > 0,6 (reportar à parte).
- Comando: `python src/tcc_v2/h_perch.py --protocolo site22 --perda logistica --lss-peso 3 --pl-top 20000 --id H8_log`.

### Passo 6 — T6 + fusão Perch (`src/tcc_v2/pos_proc_v2.py`)

- `pos_processar(probs_lss_739, caminho, inicio, Y_lss_treino) -> probs`: na ordem do lider —
  prior de site (λ 0,5, **só LSS valid=False**), reforço do máximo do arquivo (α 0,2), suavização
  temporal por classe, suavização por gênero/classe (α 0,15 / 0,05). Parâmetros fixos de
  `config.POS_FT` (não tunar → sem vazamento). Chamar as funções de `lider.pos_processamento`.
- `fundir_perch(probs, logits_comp, peso=0,8)` → `rank_blend` nas 203 cobertas; demais colunas
  ficam com o modelo.
- `--entrada <npz> --id <ID>` gera `<ID>_pp` e `<ID>_pp_perch` e avalia ambos.
- **Adaptador E206/E1:** ler `avaliacoes_206/soundscapes/probs_fold_*.npy`. Na VPS não há a pasta
  `folds_completos/`; cada arquivo é 739×206 e o E1 é 739×170. A ordem das linhas é a de
  `rotulos_soundscapes/todos.csv` (`filename`, `inicio_s`). As colunas seguem a ordem das classes
  do fold, então conferir em `avaliar_soundscapes.py` como elas são montadas. Comitê = média dos
  5 folds; mapear as 206 (ou 170)
  colunas para o espaço 234 (desconhecidas = NaN), alinhar por `(arquivo, início)` e gravar como
  `avaliacoes_v2/E206/probs_lss.npz`. Mesmo para E1 com `avaliacoes/soundscapes/`.
- Há também `avaliacoes_206/soundscapes_logits/logits_fold_k_n<janelas>_f<fração>.npy` (logits
  antes do softmax, várias grades de janelas). Use se for preciso aplicar sigmoide em vez de
  softmax.
- Aplicar a: E1, E206, H3_log, H8_log (e os C do passo 8).
- Aceite: ganho ≥ 0,01 do pós-proc (lido na tabela, sem reescolher nada na validação).

### Passo 7 — Textura em janelas de 5 s (`src/tcc_v2/textura_5s.py`)

Correções do plano original aplicadas: banda cheia 0–16 kHz (T1), janelas de 5 s (T2), mel do
vencedor (T3). Sem HPSS/ROI (custo; o vencedor não usa).

- Janelas a extrair (mesmas chaves `(caminho, inicio)` do cache Perch, para casar com o embedding):
  - focal: até `N_JANELAS_FOCAL = 3` janelas por arquivo, espaçadas, escolhidas entre as de
    `focal.npz` (~100 mil);
  - LSS: as 739;
  - USS: as `--pl-top` do passo 5 (opcional, `--uss`).
- Por janela: carregar 5 s a 32 kHz (`librosa.load(..., sr=32000, offset, duration)`), abs-max,
  `lider.audio.FrontendMel` (128×384) → dB (`10·log10(max(S,1e-10)/max(S))`, clip [−80,0]) →
  uint8 (0–255).
- Descritor: dividir em **4 faixas de frequência** (32 mels cada) e, por faixa, LPQ + RLBP com
  `src/extracao/lpq_rlbp.py: extrair_lpq_lote` e `extrair_rlbp_lote` (GPU via torch; conferir a
  dimensão real devolvida e registrar no log). Vetor = concatenação das 4 faixas (≈ 4×282).
  As faixas preservam a informação de frequência, que histogramas globais perdem.
- Saída: `dataset_extracao/textura_5s/{focal,lss,uss}.npz` com `caminho`, `inicio`, `X` (float32).
  Retomável (pular lotes já gravados em `partes/`); `ThreadPoolExecutor` ≤ 16 para I/O + lote GPU.
- **Piloto obrigatório:** `--n-labels 10` imprime `s/janela` e estimativa total; só seguir se
  total ≤ ~12 h.
- Comando: `python src/tcc_v2/textura_5s.py --conjunto focal --n-janelas 3` (depois `lss`, `uss`).

### Passo 8 — Cenário C com Perch (`src/tcc_v2/c_perch.py`)

Três variantes, todas com o `linear_gpu` (logística e hinge²), mesmos dados de treino do H8
(focal + LSS S22 com peso + PL quando houver textura USS):

| ID | Entrada | Pergunta que responde |
|---|---|---|
| `C5s` | textura → `AdditiveChi2Sampler` (sample_steps=2) → scaler | quanto a textura sozinha alcança em campo |
| `CP_precoce` | [PCA(textura χ²) → 256, Perch 1536] → scaler | a textura acrescenta algo ao Perch? |
| `CP_tardio` | rank blend `w·C5s + (1−w)·H8` | complementaridade sem retreino |

- PCA e scaler ajustados só no treino. Nas variantes com Perch, treinar só nas janelas com as duas
  representações (interseção por `(caminho, inicio)`); registrar N.
- `w` do tardio e `n_componentes` do PCA (∈ {128,256,512}) escolhidos **só em dev** (mesmo
  GroupKFold S22 do passo 5); `w ∈ {0; 0,1; …; 0,5}`.
- Focal 5-fold: `C5s` e `CP_precoce` também com `--protocolo focal --fold k` (média das ≤3
  janelas por arquivo), IDs `C5s_log`, `CP_log` em `avaliacoes/cv/`.
- Pós-proc + fusão Perch (passo 6) em todas.
- **Critério "minimamente competitivo" do C:** `CP_precoce` ou `CP_tardio` ≥ 0,90 nas 203 e
  ≥ H8 + 0,005 com IC pareado (bootstrap de arquivos sobre a diferença). Se ficar ≈ H8, a conclusão
  científica é "a textura não acrescenta ao modelo de fundação" — também é resultado.
- Comandos: `python src/tcc_v2/c_perch.py --variante C5s --perda logistica`,
  `--variante CP_precoce`, `--variante CP_tardio --dev`.

### Passo 9 — Tabela da monografia (`src/tcc_v2/tabela_v2.py`)

- Lê `avaliacoes_v2/tabela_site22.csv` e gera `avaliacoes_v2/tabela_monografia.md`: linhas =
  C5s, CP, H1/H2 (se houver probs de soundscape; senão “—”), H3, H8, E1, E206, E2 (lider: números
  fixos do `RESULTADOS_REPLICACAO.md`, ensemble de 7 = 0,946 / 0,949); colunas = extrator, +LSS/PL,
  +pós-proc, +fusão Perch; AUC 203 [IC], todas, Insecta, Amphibia, Aves.
- Acrescentar diferença pareada (bootstrap de arquivos) para: H3×Perch nativo, H8×H3, CP×H8,
  `_pp`×bruto.
- Comando: `python src/tcc_v2/tabela_v2.py`.

### Passo 10 — Documentação

- `details.md`: nova seção “2.2 Protocolo Site-22 (TCC v2)” com a ordem de execução dos passos
  0–9 (tabela comando / gera / para quê), env vars `TCC_LIDER_PATH`, `TCC_LIDER_SAIDAS`,
  `TCC_SAIDA_V2`.
- `AGENTS.md`: uma linha sobre `src/tcc_v2/` e `codigo_lider/` (somente leitura).
- `PLANO_melhoras_capeao.md`: marcar itens feitos com os números obtidos.

### Ordem de execução (VPS) e dependências

0 → 1 → 2 (sanidade Perch 0,911) → 3 → 4 → 5 → 6 (E206/E1 podem rodar logo após o 2) → 7 (piloto,
depois completo em background com `nohup`) → 8 → 9 → 10. Uma GPU, um processo por vez.

### Verificação

- Local (Windows, segundos): `.venv\Scripts\python.exe -m py_compile src/tcc_v2/*.py`;
  `python src/tcc_v2/<script>.py --help` em cada um; `python src/tcc_v2/linear_gpu.py --teste`.
- VPS:
  1. `python src/tcc_v2/dados_v2.py --resumo` → contagens 152.198 / 739 / 127.104 / 262.
  2. `python src/tcc_v2/avaliar_site22.py --perch-nativo --id perch_nativo` → ≈ 0,911 (203).
  3. `h_perch.py --protocolo focal --fold 0` → F1 impresso e `avaliacoes/cv/H3_log/fold_0/` criado;
     `--protocolo site22` → linha em `tabela_site22.csv`.
  4. `pos_proc_v2.py --entrada avaliacoes_v2/E206/probs_lss.npz --id E206` → 3 linhas (bruto, pp,
     pp+Perch).
  5. `textura_5s.py --n-labels 10` → tempo por janela e `.npz` com dimensão esperada.
  6. `tabela_v2.py` → `tabela_monografia.md` com todas as linhas preenchidas.
