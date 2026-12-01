# PLANO — Levar o pipeline vencedor do BirdCLEF+ 2026 para o pipeline original do TCC

**Para quem é:** um agente (ou pessoa) que vai melhorar o pipeline antigo do TCC, os cenários C, H
e E, usando o que foi aprendido na replicação do 1º lugar ("Noisy Student Meets Distillation").
**Foco principal:** cenários **C** (características handcraft) e **H** (deep features com
classificador clássico). O cenário E também recebe melhorias, em menos detalhe.
**Data:** 06/11/2026.

---

## 0. Como usar este documento

### 0.1 Onde está cada coisa
| O quê | Onde |
|---|---|
| Descrição do pipeline antigo | `/workspace/pasta_mae/details_antigo.md` (completo), `arquitetura_antigo.md`, `parametros_antigo.md`, `chat_anterior_antigo.md` (estado e resultados finais) |
| Código do pipeline antigo | **Não está na VPS.** Fica no repositório do TCC (`src/...`), na máquina do usuário. Os caminhos citados aqui (ex.: `src/classificador/cnn_hibrido/cnn_svm.py`) são desse repo. |
| Replicação do vencedor | `/workspace/pasta_mae/lider_comp/` (leia `AGENT.md`, `RESUMO_CONVERSA.md` e `README.md`) |
| Dataset (áudio) | `/workspace/dataset/train_audio`, `/workspace/dataset/train_soundscapes` |
| CSVs (train, taxonomy, rótulos dos soundscapes) | `/workspace/pasta_mae/dataset_caracteristicas/` |
| Embeddings do Perch v2 já extraídos | `lider_comp/saidas/cache/perch/{focal,lss,uss}.npz`: chaves `caminho` (absoluto na VPS), `inicio` (em amostras a 32 kHz; ÷32000 = s), `emb` (N×1536, float16) e `logits_comp` (N×234, logits nativos do Perch nas classes da competição) |
| Embeddings do AudioProtoPNet | `lider_comp/saidas/cache/protopnet/{focal,lss,uss}.npz` (N×1024) |
| Pseudo-rótulos dos USS (ensemble de 9 modelos) | `lider_comp/saidas/pl/site22/ensemble/{1,2,3}/pseudo_rotulos.npz`: `caminho`, `inicio`, `probs` (N×234) e `peso_janela` |
| Divisões do LSS | `lider_comp/saidas/divisoes/{site22,greedy}.csv` (`filename`, `inicio`, `valid`) |
| Checkpoints treinados | `lider_comp/saidas/modelos/site22/<modelo>/{dest,sup,ns1,ns2,ns3}.pt` |

Os números são os 152.198 / 739 / 127.104 janelas de 5 s (focal / LSS / USS). O focal tem várias
janelas por arquivo, e `caminho` identifica o arquivo.

### 0.2 Siglas
- **Focal:** os 35.549 áudios de `train_audio`, um por espécie (o dado do 5-fold antigo).
- **LSS:** *labeled soundscapes*, as 739 janelas de 5 s rotuladas de `train_soundscapes`.
- **USS:** *unlabeled soundscapes*, ~127 mil janelas de 5 s sem rótulo.
- **PL:** pseudo-rótulo, a probabilidade prevista por um modelo "professor" numa janela USS.
- **Site-22:** divisão da replicação. O LSS do site S22 vai para o treino e os outros sites ficam
  na validação (262 janelas). Simula um local novo.
- **Perch v2:** modelo do Google para bioacústica. Gera embedding de 1536 dimensões e cobre
  203 das 234 classes.

### 0.3 Números de referência (base para dizer se melhorou)
**Pipeline antigo** (5 folds focais, 170 classes; detalhes em `chat_anterior_antigo.md`):

| Modelo | F1-macro focal | Observação |
|---|---|---|
| E1 (convnext_base fine-tuned) | **0,787** ± 0,003 | AUC focal 0,990 |
| H2 (convnext fine-tuned + LinearSVC) | 0,781 | empate estatístico com o E1 |
| E206 (206 classes + aumento) | 0,730 (202 classes) | 0,778 nas 170 comuns |

Soundscapes, avaliados em AUC pelo E206:
- **75 espécies:** 0,635.
- **47 espécies:** 0,715. Com CLR e máximo no arquivo, 0,807.
- **Espécies sem áudio focal:** 28 (25 insetos e 3 anfíbios), com 31% dos positivos. Elas limitam
  o AUC.

**Replicação do vencedor** (validação Site-22, 262 janelas):
- **Modelo ajustado (nfnet), pós-processado, nas 203 classes:** sup 0,900, Noisy Student (ns2)
  sem vazamento 0,924.
- **Perch nativo:** 0,911.
- **Fusão por rank:** 0,932.
- **Insetos:** AUC ~0,70, o gargalo.
- **Resultado do ensemble de 9 modelos:** `lider_comp/saidas/logs/site22/ensemble.log`, quando a
  fila terminar.

**O que é "minimamente competitivo":** no protocolo Site-22, nas 203 classes cobertas pelo Perch,
**chegar perto do Perch nativo (≥ 0,90)**. Nas 234 classes, ficar acima de 0,80. A fusão com o
Perch deve somar sobre isso.

### 0.4 Regras que valem para todos os itens
1. **Dois protocolos, sempre os dois:**
   - **(a)** o 5-fold focal antigo, com F1-macro em 170 classes, para manter a comparabilidade com
     a monografia;
   - **(b)** o soundscape, com AUC-macro na divisão Site-22, que é a métrica da competição.

   As mudanças deste plano miram (b) e podem mexer pouco em (a). Reporte as duas.
2. **Comparar nas mesmas classes.** Toda tabela de AUC deve ter três linhas: todas as classes, as
   203 cobertas pelo Perch e as espécies em comum com o modelo de referência. Classe ausente com
   AUC 0,5 mistura cobertura com qualidade.
3. **Não vazar:**
   - escolher a época, o hiperparâmetro ou o pós-processamento **só em desenvolvimento**, nunca nas
     janelas em que se reporta;
   - priors e pseudo-rótulos **não podem usar rótulos da validação**. Na replicação, isso inflou o
     ganho do Noisy Student em ~1/3; ver `lider_comp/RESUMO_CONVERSA.md` §6.
4. **Uma GPU, um treino por vez.** Confira com `ps aux | grep lider_comp`. Treinos longos vão com
   `nohup` e log.
5. **Formato de cada item abaixo:** *no vencedor* → *como adaptar* → *onde* → *custo* → *critério de
   aceite*.

---

## 1. Mudanças transversais (valem para C, H e E)

Faça estas primeiro: são baratas e mudam a entrada de todos os cenários.

### T1. Faixa de frequência de 0 a 16 kHz
- **No vencedor:** mel de 0 a 16 kHz, sem passa-banda.
- **No antigo:** Butterworth de **300 a 6000 Hz** (`espectrograma_gen.py`: `LIMITE_MIN_FREQ` e
  `LIMITE_MAX_FREQ`). Isso corta a maioria dos insetos (agudos, muitas vezes acima de 6 kHz) e os
  anfíbios mais graves.
- **Como adaptar:**
  - `LIMITE_MIN_FREQ = 0` ou um corte suave em ~50 Hz contra o vento;
  - `LIMITE_MAX_FREQ = 16000`;
  - re-extrair tudo.
- **Custo:** re-extração (~5–10 h por vetor clássico) e retreino.
- **Aceite:** AUC de Insecta e Amphibia no soundscape ≥ +0,03, com perda de F1 focal ≤ 0,01.

### T2. Janelas de 5 s em vez de áudio de 40 s com `np.tile`
- **No vencedor:** cada amostra é uma janela de 5 s. No treino, o recorte é aleatório no focal
  (`lider_comp/audio.py: recorte_focal`). Na inferência, o soundscape é cortado em janelas de 5 s
  seguidas (`janelas_arquivo`).
- **No antigo:**
  - o áudio é repetido até 40 s (`TEMPO_PADRAO_AUDIO = 40`, com `np.tile`), o que cria repetição
    artificial;
  - a avaliação em campo usa trechos de 5 s, mas o treino viu imagens de 40 s com resize para
    512 colunas. A escala temporal muda entre treino e campo.
- **Como adaptar:**
  - gerar features **por janela de 5 s** (N janelas por focal);
  - no treino, cada janela herda o rótulo do arquivo;
  - na predição focal, agregar as janelas do arquivo (média ou máximo das probabilidades);
  - o 5-fold continua por **arquivo**, e todas as janelas de um arquivo ficam no mesmo fold.
- **Custo:** re-extração.
- **Aceite:** AUC no soundscape ≥ +0,02.

### T3. Representação: mel padronizado do vencedor
- **No vencedor:** 32 kHz, normalização abs-max da onda, mel power 1 com n_fft 2048, 0–16 kHz,
  128 mels × 384 quadros (hop 417) por janela de 5 s (`lider_comp/config.py: PERFIS_MEL`,
  `audio.py: FrontendMel`).
- **No antigo:** PNG RGB uint8 (mel/harmônica/percussiva em −120 a 0 dB) com normalização
  ImageNet.
- **Como adaptar:** usar o mel do vencedor como **visão "mel"** padrão. Para o handcraft, converter
  para dB e quantizar para uint8 só na hora de extrair a textura. A HPSS (harmônica/percussiva)
  fica como ablação, porque custa caro e o vencedor não usa.
- **Aceite:** o F1 focal da visão mel não cai mais que 0,01 em relação ao PNG antigo.

### T4. Protocolo de soundscape com divisão por site
- **No vencedor:** divisão Site-22 (S22 no treino, os outros sites na validação) e Greedy. O score
  é a média das duas. Arquivos: `lider_comp/saidas/divisoes/*.csv`, gerados por `divisoes.py`.
- **No antigo:** os soundscapes servem só de avaliação, com 35 arquivos de desenvolvimento e 31 de
  teste para o pós-processamento.
- **Como adaptar:**
  - adotar `site22.csv` como divisão oficial do soundscape: as janelas `valid=True` são o teste de
    campo;
  - as `valid=False` podem entrar no **treino** (ver C4/H6/E3);
  - a métrica é o `lider_comp/metricas.py: auc_macro`.

  Assim, C, H, E e o lider ficam comparáveis no mesmo conjunto.
- **Atenção:** são só 262 janelas. Reporte o IC95% por bootstrap sobre os **arquivos** (o
  `avaliar_soundscapes.py` antigo já faz isso).

### T5. Multirrótulo e rótulos secundários
- **No vencedor:** o alvo é um vetor, com 1 no primário e 0,5 nos `secondary_labels`. A perda é CE
  com alvo normalizado. O LSS tem várias espécies por janela.
- **No antigo:** um rótulo por áudio (exceto no E206_campo `--multirrotulo`).
- **Como adaptar:**
  - **C/H:** OvR com probabilidade por classe (ver H7). O secundário entra como positivo de peso
    0,5 (`sample_weight`) no classificador binário daquela classe.
  - **E:** como no vencedor.

### T6. Pós-processamento do vencedor (sem treino, vale para qualquer modelo que dê probabilidades)
O código está em `lider_comp/pos_processamento.py`, com parâmetros em `config.py: POS_FT`.

| Passo | Função | Parâmetro do vencedor |
|---|---|---|
| Prior de site (presença da espécie no site, vinda do LSS de **treino**) | `priors_site`, `prior_site` | λ 0,5 |
| Reforço com o máximo do arquivo | `reforco_max_arquivo` | α 0,2 |
| Suavização temporal por classe | `suavizar_por_classe` | [⅓,⅓,⅓] em Amphibia/Insecta; [0,2;0,6;0,2] nas demais |
| Suavização por gênero e por classe | `suavizar_grupo` | α 0,15 e α 0,05 |
| Fusão por rank com o Perch nativo | `rank_blend` | 0,8 modelo + 0,2 Perch |

- **No antigo:** já existem o CLR e o máximo do arquivo com peso 1,0
  (`src/soundscapes/pos_processar_soundscapes.py`). Isso levou o E206 de 0,715 para 0,807.
- **Como adaptar:**
  - acrescentar a suavização temporal e o reforço com α 0,2 (comparar com o peso 1,0 no
    desenvolvimento);
  - acrescentar a **fusão por rank com o Perch**: os logits nativos já estão em
    `cache/perch/lss.npz: logits_comp`, e `perch_nativo.py: PerchCache` os lê;
  - o prior de site **só com o LSS de treino**.
- **Custo:** minutos, sem GPU.
- **Aceite:** ganho em desenvolvimento ≥ 0,01 (a mesma regra antiga `GANHO_MINIMO`).

---

## 2. Cenário C: características handcraft + classificador clássico

**Estado atual:**
- **C1:** GLCM + LBP + Gabor (1416 dimensões) com XGB+RF.
- **C2:** LPQ + RLBP (3384 dimensões por espectrograma, 4 visões) com SVM χ² e soft voting.
- **Visão 5:** 150 features de áudio (MFCC etc.) com XGBoost.
- **Avaliação:** focal, uma predição por arquivo.

**Por que tende a falhar em campo:** a textura é extraída de imagens de 40 s, filtradas em
300–6000 Hz e com repetição. O treino só vê canto limpo, enquanto a janela de campo tem ruído e
várias espécies. E as 28 espécies sem áudio focal não existem para o modelo.

### C1. Re-extrair C1/C2 sobre as janelas de 5 s em banda cheia (T1 + T2 + T3)
- **Como:** rodar o extrator LPQ+RLBP e o GLCM/LBP/Gabor **por janela de 5 s** sobre o mel do
  vencedor (T3). Aproveitar o fatiamento do `lider_comp/audio.py`: `janelas_arquivo` para os
  soundscapes e janelas fixas por focal.
- **Visões:** manter a visão mel (obrigatória). A HPSS só se o custo couber. Na janela de 5 s, a
  visão ROI perde sentido; testar como ablação.
- **Agregação no focal:** a predição do arquivo é a média das probabilidades das janelas.
- **Custo:** a extração é o gargalo (o antigo media ~1,6 s por áudio de 40 s). Com 5 s por
  janela, o custo por janela cai, mas o número de janelas sobe. Rode um piloto em 10 classes antes.
- **Aceite:** AUC Site-22 ≥ AUC atual do C2 + 0,03.

### C2. Classificador probabilístico multirrótulo
- **No vencedor:** saída por classe, usada no AUC, no pós-processamento e na fusão.
- **Como:**
  - **SVM χ²:** `LinearSVC` OvR sobre `AdditiveChi2Sampler`, com probabilidade por
    `CalibratedClassifierCV(method='sigmoid', cv=3)`. Calibrar no **treino** do fold.
  - **XGBoost:** `multi:softprob` ou um binário por classe se usar multirrótulo.
  - **Secundários:** positivo de peso 0,5 (T5).
- **Aceite:** o AUC no soundscape é calculável para todas as classes, e o F1 focal não cai.

### C3. Aumento de domínio: "injetor LSS" adaptado ao handcraft
- **No vencedor:** com probabilidade 0,25, uma janela LSS rotulada é misturada ao focal. O alvo é o
  máximo dos dois alvos, com o LSS normalizado para soma 0,5. Também entram 2 janelas LSS limpas
  por lote. Ver `lider_comp/treino_supervisionado.py` e `config.py`.
- **Como adaptar (sem gradiente):** gerar **amostras aumentadas offline**:
  - misturar a onda de 5 s do focal com uma janela de soundscape (rotulada de treino ou USS sem
    rótulo, como o "fundo de campo" do E206_campo), com SNR de 0 a 15 dB;
  - extrair a textura da mistura;
  - o rótulo é o do focal mais as espécies da janela LSS (multirrótulo).

  Usar 1 ou 2 misturas por focal e só no treino do fold. O código antigo já tem
  `src/aumento/gerar_aumentados.py` (receita B, fundo de campo) e `gerar_fundos_campo.py`; é
  estender para rótulos.
- **Aceite:** AUC Site-22 ≥ +0,02 e F1 focal ≥ −0,01.

### C4. Treinar também com as janelas LSS de treino (cobre as espécies sem áudio focal)
- **No vencedor:** o LSS de treino (S22) entra direto no treino. É o único sinal das espécies sem
  áudio focal, quase todas insetos.
- **Como:**
  - acrescentar as janelas `valid=False` de `site22.csv` ao treino do classificador, com seus
    rótulos multirrótulo e peso maior (ex.: 3×, a ajustar no desenvolvimento);
  - incluir as classes que só existem no LSS (ver `lider_comp/dados.py: lss()` e o espaço de 234
    classes em `classes()`).
- **Aceite:** o AUC de Insecta sai de ~0,5 (classe ausente) para > 0,6. Reportar em separado o
  AUC das 28 espécies sem focal.

### C5. Self-training com USS (o "Noisy Student" do clássico)
- **No vencedor:** o professor gera PL nos USS com transformação de potência e soma ≤ 0,75, e o
  aluno treina com essas janelas injetadas. O ganho foi de +0,024 por iteração, sem vazamento.
- **Como adaptar:**
  - **Opção barata (recomendada):** usar os **PL prontos** do ensemble do lider
    (`saidas/pl/site22/ensemble/<n>/pseudo_rotulos.npz`). Extrair a textura das janelas USS de maior
    `peso_janela` (ex.: as 20 mil mais confiantes) e treinar o C com rótulo = classes com
    `probs ≥ 0,5`, ou com peso = prob. Isso é destilação do ensemble para o handcraft.
  - **Opção pura:** usar o próprio C2 como professor (1–2 iterações). Mesma seleção por confiança,
    e máscara para espécies que nunca aparecem no site (como a máscara do Site 22 do vencedor).
- **Cuidado:**
  - os PL do lider foram gerados com `--divisao site22`, então não vazam a validação Site-22;
  - não use para o 5-fold focal nada derivado de modelos treinados nos focais de teste daquele fold
    (aplicar o PL só no protocolo de soundscape).
- **Aceite:** AUC Site-22 ≥ +0,02 sobre o C4.

### C6. C3-fusão: handcraft + embedding do Perch
- **Como:** dois jeitos, e o tardio é o recomendado.
  - **(a) Concatenar:** juntar o vetor handcraft (após PCA para ~512) e o embedding Perch (1536),
    passar pelo StandardScaler e depois pelo LinearSVC.
  - **(b) Fusão tardia:** fazer o rank blend das probabilidades do C2 com as do H3 ou com os logits
    nativos do Perch (`rank_blend`). O peso é escolhido no desenvolvimento.
- **Por que interessa ao TCC:** mede se a textura ainda acrescenta algo a um modelo de fundação.
  Use a análise de complementaridade que já existe (`graficos_monografia.py`, oráculo e acertos
  exclusivos).
- **Aceite:** a fusão fica ≥ 0,005 acima do melhor membro isolado, com IC pareado.

### C7. Pós-processamento
Aplicar o T6 inteiro nas probabilidades do C (suavização, máximo do arquivo e fusão com o Perch).

**Entregáveis do cenário C:**
- `C2_5s` (C1);
- `C2_5s_mix` (C3);
- `C2_5s_lss` (C4);
- `C2_5s_pl` (C5);
- `C2+Perch` (C6).

Para cada um: F1 focal (5-fold) e AUC Site-22 (todas, 203 e Insecta), antes e depois do T6.

---

## 3. Cenário H: deep features + classificador clássico

**Estado atual:**
- **H1:** `convnext_base` ImageNet congelado, 1024 dimensões por janela × 3 estatísticas (máximo,
  média e desvio-padrão) = 3072, com LinearSVC balanceado. O backend GPU (L-BFGS) está em
  `src/classificador/cnn_hibrido/cnn_svm.py`.
- **H2:** o mesmo, com o convnext ajustado no fold. F1 0,781.

**Ideia central:** o vencedor mostrou que o **extrator** é o que importa. Um embedding de áudio
treinado em bioacústica (Perch) ou um backbone destilado dele vale muito mais que o ImageNet. O
cenário H é o lugar natural para testar isso, porque troca só o extrator e mantém o SVM.

### H3. Perch v2 (1536) + LinearSVC — prioridade nº 1
- **No vencedor:** o Perch é o professor da destilação e entra na fusão final. Sozinho, deu 0,911
  nas 203 classes.
- **Como:**
  - ler `cache/perch/focal.npz` (`emb`, por janela) e agregar por arquivo com máximo, média e
    desvio-padrão (4608 dimensões), igual ao H1;
  - juntar ao `rotulos_cv/` pelo nome do arquivo (`caminho`);
  - rodar o `cnn_svm.py` com `--deep-dir` apontando para um `.npz` no formato que ele espera (é
    preciso um conversor pequeno);
  - **soundscape:** classificar cada janela de `lss.npz` direto, sem agregação.
- **Por que o cache já serve:** foi extraído de todos os focais, LSS e USS. Não precisa de GPU nem
  de TensorFlow.
- **Custo:** horas (o SVM em GPU leva minutos por fold).
- **Aceite:**
  - F1 focal ≥ H1;
  - AUC Site-22 ≥ 0,85 nas 203 classes;
  - **comparar com o Perch nativo** (`logits_comp`): o SVM em cima do embedding deve igualar ou
    passar o classificador do próprio Perch nas classes cobertas, e cobrir as 31 que ele não cobre.

### H4. Backbone destilado do lider como extrator (o "H1 de bioacústica")
- **No vencedor:** a CNN (eca_nfnet_l0, regnety_032, efficientnetv2_s ou b3) é treinada para imitar
  o embedding do Perch (perda de cosseno, 11 épocas) **antes** de ver rótulos.
- **Como:**
  - carregar `saidas/modelos/site22/<modelo>/dest.pt` (backbone + projeção para 1536);
  - extrair o embedding projetado, ou o pool do backbone, por janela de 5 s com o frontend mel do
    lider (`audio.FrontendMel`);
  - agregar e classificar como no H3.

  Os pesos estão em `lider_comp/modelo.py: carregar_modelo`.
- **Cuidado:** a destilação usou focais e soundscapes, mas **sem rótulos**. Ela não vaza rótulos
  do 5-fold, só o sinal do professor (já é o caso do LSS na replicação).
- **Aceite:** ficar perto do H3, com um extrator de ~3 GB de VRAM que roda sem TensorFlow.

### H5. Backbone ajustado do lider como extrator (equivalente ao H2)
- **Como:** igual ao H4, mas com `sup.pt` ou `ns2.pt`.
- **Vazamento no 5-fold focal:** esses modelos viram **todos** os focais no treino. Então o H5 só
  vale no protocolo de **soundscape** (Site-22), não no 5-fold focal. Se quiser no 5-fold, retreine
  o sup por fold, que é a mesma lógica do H2 antigo.
- **Aceite:** AUC Site-22 ≥ o próprio modelo ajustado (o SVM não pode piorar o extrator).

### H6. AudioProtoPNet como extrator alternativo
- **Como:** o cache está em `cache/protopnet/*.npz` (1024 dimensões). É o mesmo procedimento do H3.
- **Interesse:** um segundo modelo de fundação, para testar se a escolha do extrator importa.
- **Requisito, se for re-extrair:** `transformers>=4.45,<5`, porque o código remoto quebra na 5.x.

### H7. Classificador: de LinearSVC multiclasse para OvR probabilístico multirrótulo
- **Como:**
  - manter o LinearSVC, mas com saída por classe calibrada (`CalibratedClassifierCV`, sigmoide);
  - secundários com peso 0,5;
  - testar também **regressão logística OvR** (já dá probabilidade) e um **MLP raso** (1 camada
    oculta), que é quase a "cabeça MLP" do vencedor.

  O backend GPU (L-BFGS) do `cnn_svm.py` serve para a logística: troque o hinge² pela
  log-verossimilhança.
- **Aceite:** AUC Site-22 ≥ +0,01 sobre o LinearSVC sem calibração.

### H8. Treino com LSS e PL (igual a C4 e C5, mais fácil aqui)
- **Como:**
  - somar ao treino do SVM os embeddings das janelas LSS de treino (`lss.npz`, `valid=False`);
  - somar também as janelas USS com PL do ensemble (`uss.npz` mais `pseudo_rotulos.npz`, pareados
    por `caminho`+`inicio`), selecionadas por confiança.

  Como o embedding já está em cache, isso custa só o tempo do SVM.
- **Aceite:** AUC Site-22 ≥ +0,02 sobre o H3. Reportar o AUC de Insecta.

### H9. Fusão e pós-processamento
- Aplicar o T6 (suavização, máximo do arquivo e prior de site com o LSS de treino).
- Fazer o **rank blend com o Perch nativo** (0,8/0,2).
- Fazer o **ensemble** H3 + H4 + H6: média das probabilidades por classe, com máscara para classes
  não cobertas, como no `predicao.py` do lider.

**Entregáveis do cenário H:**
- `H3_perch`;
- `H4_dest_nfnet`;
- `H5_ns2_nfnet` (só soundscape);
- `H6_protopnet`;
- `H3_lss_pl` (H8);
- `H_ensemble+Perch` (H9).

Para cada um, a mesma tabela do C.

---

## 4. Cenário E: CNN ponta a ponta (mais curto)

**Estado atual:**
- **E1:** convnext_base sobre PNG RGB, CE de um rótulo, AdamW 1e-4 e 25–30 épocas.
- **E206:** 206 classes com aumento.
- **E206_campo:** multirrótulo, mistura de focais e fundo de campo.

O cenário E **já está implementado de forma moderna em `lider_comp/`**. Por isso, a recomendação
principal é **adotar a replicação como E2** em vez de reescrever o E1.

### E1'. Ajustes baratos no E1/E206 existente
- Aplicar T1, T2 e T3: banda cheia, janelas de 5 s e mel em vez de PNG RGB.
- Usar **MixUp 0,5** e **CE com alvo normalizado**, mais os secundários com 0,5.
- Usar **backbone menor:** `eca_nfnet_l0` ou `efficientnet_b3`. Treina ~3× mais rápido que o
  convnext_base, cabe em 3–5 GB e libera tempo para sementes.
- Usar **cabeça SED** (attention pooling por quadro), que permite o delta TTA (±2 quadros) e a
  suavização temporal. Ver `lider_comp/modelo.py` e `predicao.py: _pool_deslocado`.

### E2. A replicação do vencedor como cenário E
- **Pipeline:** destilação do Perch → ajuste supervisionado com injetor LSS → Noisy Student
  (2–3 iterações) → ensemble mascarado de 9 modelos → pós-processamento → fusão com o Perch.
- **Números:**
  - nfnet único, ns2: 0,924 nas 203 classes;
  - fusão: 0,932;
  - ensemble: ver `saidas/logs/site22/ensemble.log`.
- **Para o 5-fold focal (opcional):** retreinar o sup por fold (sem o LSS de validação) e prever os
  focais de teste. O `treino_supervisionado.py` aceita `--divisao`, e é preciso uma divisão nova por
  fold focal.

### E3. Ensemble de dobras e sementes
O antigo já tem 5 checkpoints por fold. Usar o comitê das 5 dobras no soundscape (já é feito) mais
2 sementes. É o padrão do writeup.

**Entregáveis do cenário E:**
- `E1_5s_full` (E1');
- `E2_lider_nfnet`;
- `E2_lider_ensemble`;
- `E2+Perch`.

---

## 5. Ordem sugerida (custo × ganho) e checklist

| # | Item | Custo | Ganho esperado | Depende de |
|---|---|---|---|---|
| 1 | **H3** (Perch + SVM), com o cache pronto | horas, sem GPU de treino | alto | — |
| 2 | **T6** no C2/H/E existentes (suavização e fusão com o Perch) | minutos | médio | — |
| 3 | **H7 + H8** (SVM calibrado, LSS e PL) | horas | médio-alto | 1 |
| 4 | **H4/H6** (extrator destilado e AudioProtoPNet) | ~1 dia | médio | 1 |
| 5 | **T1 + T2 + T3** e re-extração do **C2** em 5 s e banda cheia | 1–2 dias de CPU | alto para C | — |
| 6 | **C3 + C4 + C5** (mistura, LSS e PL no handcraft) | 1–2 dias | médio | 5 |
| 7 | **C6** (fusão handcraft + Perch) e análise de complementaridade | horas | resposta científica | 1, 5 |
| 8 | **E1'** / **E2** | dias de GPU | alto | fila do lider livre |

**Checklist para o agente:**
- [ ] Ler `lider_comp/AGENT.md`, `lider_comp/RESUMO_CONVERSA.md` e `details_antigo.md` §2.1.
- [ ] Confirmar com `ps aux | grep lider_comp` que a GPU está livre antes de treinar.
- [ ] Criar o código novo numa pasta própria (ex.: `/workspace/pasta_mae/tcc_v2/`), sem editar o
  `lider_comp/` e importando os módulos dele (`python3 -m ...` a partir de `/workspace/pasta_mae`).
- [ ] Escrever um utilitário único de avaliação no soundscape (Site-22) que receba
  `probs[N, 234]` e imprima: todas as classes, as 203 cobertas, por grupo taxonômico e com IC95%.
  Reaproveitar `metricas.auc_macro` e a parte de validação do `inferencia.py`.
- [ ] Para cada entregável, salvar as probabilidades (`.npz`) e um `resumo.md` com as duas
  métricas.
- [ ] Atualizar este PLANO.md marcando o que foi feito e os números obtidos.

---

## 6. Riscos e armadilhas conhecidos

- **Validação pequena:** a Site-22 tem 262 janelas e ~61 classes com positivo. Diferenças < 0,01
  costumam ser ruído; use o IC por bootstrap de arquivos.
- **Divisão por autor:** o 5-fold antigo é por arquivo, e o mesmo autor pode cair em treino e
  teste. Os números focais são otimistas para todos os cenários igualmente.
- **Greedy:** treino e validação compartilham arquivos e sites, então o pós-processamento (máximo
  do arquivo, prior de site) infla o AUC. Prefira a Site-22.
- **Modelos do lider viram todos os focais:** não use os checkpoints `sup`/`ns` do lider como
  extrator no **5-fold focal** (H5). Só o `dest.pt` não viu rótulos.
- **Especialista effb3 do lider:** foi treinado com só 650 focais e ficou com AUC 0,61. Em fusões,
  teste com e sem ele.
- **Insetos:** 25 das 28 espécies sem áudio focal. Nada que treine só com focal vai aprendê-las;
  a cobertura vem do LSS (C4/H8) ou do PL. Reporte o grupo à parte.
- **Ambiente:**
  - torch 2.8 está no `python3` do sistema;
  - o `rodar_vps.sh` do lider usa `.venv_lider` por padrão, então passe `PY=python3`;
  - `transformers<5`;
  - **nunca edite um `.sh` enquanto ele roda.** Grave com outro nome e troque com `mv`; isso
    já causou um erro de sintaxe no fim de uma execução.
