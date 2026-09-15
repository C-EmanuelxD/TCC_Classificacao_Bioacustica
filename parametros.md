# Mapeamento de Parâmetros do Projeto

Documento de referência com **todos** os parâmetros ajustáveis do pipeline
(identificação de espécies de aves por espectrograma) e o que muda em cada um.

## Legenda de impacto

| Símbolo | Significado |
|---|---|
| 🔴 **Re-extrair** | Muda o **vetor de características** (valores ou dimensionalidade) → refazer a extração + normalização (`python src/main.py`) e re-treinar depois. |
| 🟡 **Re-treinar** | Muda só o **classificador** → re-rodar o CV/classificação. |
| 🟢 **Só performance/IO** | Não altera resultados. |

---

## 1. Pré-processamento (áudio → espectrograma → janelas)

### `src/pre_processamento/helpers.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `SR_PADRAO` | 32000 | 🔴 | Taxa de amostragem fixa. Afeta tudo (n_fft, tempo, janelas). **Duplicado** em `espectrograma_gen.py` — mudar nos dois juntos. |
| `TEMPO_PADRAO_AUDIO` | 40 | 🔴 | Duração alvo → muda a largura do espectrograma e das janelas. **Duplicado** também. |
| `TAPER_SEG` | 0.05 | 🔴 | Duração do fade-in/fade-out (s) aplicado antes do `np.tile`. Só atenua as bordas (não muda shape). `0` desativa o taper. |
| `MODO_NAO_BLOQUEANTE` | auto | 🟢 | Controla exibição de janelas (headless). Não afeta features. |
| `LIMITE_MIN_FREQ` / `LIMITE_MAX_FREQ` | 0 / 15999 | 🟢 | **Legado, não usados** no fluxo atual (os válidos estão em `espectrograma_gen.py`). |

### `src/pre_processamento/espectrograma_gen.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `LIMITE_MIN_FREQ` | 300 | 🔴 | Cutoff do passa-alta Butterworth (remove graves). Muda o espectrograma. |
| `LIMITE_MAX_FREQ` | 6000 | 🔴 | Cutoff do passa-baixa (remove agudos). Muda o espectrograma. |
| `LIMITE_DB` | 120 | 🔴 | Faixa dinâmica do `power_to_db`. **Deve casar com `DB_MIN = -120` em `extrator.py`.** |
| `DB_MIN_COMP` / `DB_MAX_COMP` | -120 / 0 | 🔴 | Faixa fixa dB→uint8 para a composição RGB (CNN). **Deve casar com `DB_MIN`/`DB_MAX` em `extrator.py`.** |
| `SR_PADRAO` / `TEMPO_PADRAO_AUDIO` | 32000 / 40 | 🔴 | Idem `helpers.py` (duplicados). |
| `n_fft`, `fmin`, `fmax` | 2048 / 0 / 16000 | 🔴 | **Hardcoded na função** (não são constantes de módulo). `n_fft` muda resolução freq/tempo; `fmax` muda o nº de bandas mel. |

### `src/pre_processamento/segmentacao.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `N_JANELAS` | 5 | 🔴 | Nº de janelas fixas. Não muda a contagem de features, mas muda o conteúdo agregado. |
| `FRACAO_JANELA` | 1/3 | 🔴 | Largura de cada janela (contexto temporal). |
| `LIMIAR_MASCARA` | 10 | 🔴 | Sensibilidade da máscara binária → muda as janelas `mascara`/`roi`. |
| `TIPO_MASCARA` | 'ROI' | 🔴 | `'ROI'` → 4º tipo = ROI (mel mascarado em cinza). Outro valor → máscara binária. |
| `MOSTRAR_IMAGEM` / `SALVAR_JANELAS` / `NOME_BASE_JANELA` | — | 🟢 | Só exibição/IO (demo). |

### Módulos legados (não usados no fluxo atual)

| Arquivo | Parâmetros | Impacto |
|---|---|---|
| `limpeza_janelas.py` | `KERNEL_VERTICAL=(120,1)`, `ITERACOES_MORFOLOGIA=10`, `LIMIAR_RUIDO=5`, `PERCENTUAL_ENERGIA=0.80` | 🟢 Não afetam o pipeline. |
| `remocao_ruido_img.py` | `TRESHOLD_CORTE=20`, kernel vertical `(60,1)` | 🟢 Não afetam o pipeline. |
| `pipeline_lote.py` | `TAMANHO_LOTE=30`, `NOME_ARQUIVO_ESPECTROGRAMAS`, `NOME_ARQUIVO_JANELAS` | 🟢 Batch de soundscapes (fora do fluxo). |

---

## 2. Extração de características

### `src/extracao/glcm.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `DISTANCIAS` | [1, 3, 5] | 🔴 | Dimensionalidade (60 = 5 prop × 3 dist × 4 ang). |
| `ANGULOS_GRAUS` | [0, 45, 90, 135] | 🔴 | Idem (dimensionalidade). |
| `PROPRIEDADES` | contrast, dissimilarity, homogeneity, energy, correlation | 🔴 | Idem. |
| `NIVEIS_CINZA` | 256 | 🔴 | Tamanho da matriz de co-ocorrência (custo O(levels²)). Não muda contagem, muda valores/custo. |
| `SIMETRICO` | True | 🔴 | `False` → pares direcionados (a direção passa a importar). |
| `NORMALIZADO` | True | 🔴 | `False` → contagens brutas em vez de probabilidades. |

### `src/extracao/lbp.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `RAIO` | 3 | 🔴 | Como `PONTOS = 8 * RAIO`, muda o nº de bins (P+2). |
| `PONTOS` | 24 | 🔴 | Bins = P + 2 (26). Muda dimensionalidade. **Acoplado a `RAIO`.** |
| `METODO` | 'uniform' | 🔴 | Trocar para 'default' → bins explodem para 2^P (muda drasticamente a dimensionalidade). |
| `NORMALIZAR_HISTOGRAMA` | False | 🔴 | `True` → histograma vira probabilidade. |

### `src/extracao/gabor.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `THETAS_GRAUS` | [0, 45, 90, 135] | 🔴 | Nº de filtros = θ × σ × λ → 2 × n_filtros features. |
| `SIGMAS` | [3.0, 5.0] | 🔴 | Idem (dimensionalidade). |
| `LAMBDAS` | [0.78, 1.57] | 🔴 | Idem. |
| `GAMMA` | 0.5 | 🔴 | Não muda contagem; muda a resposta (valores). |
| `KSIZE` | (21, 21) | 🔴 | Não muda contagem; muda a resposta. |
| `PSI` | 0.5π | 🔴 | Não muda contagem; muda a resposta. |
| `USAR_GPU` | True | 🟢 | Só GPU vs CPU (valores equivalentes). |

### `src/extracao/bsif.py` — **mantido no repo, porém fora do fluxo atual (reativável)**

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `N_BITS` | 8 | — | (não usado agora) Bins = 2^N; exige `.mat` compatível. |
| `TAMANHO_FILTRO` | 5 | — | (não usado agora) Exige o `.mat` correspondente. |
| `LIMIAR` | 0.0 | — | (não usado agora) Limiar de binarização. |
| `N_BINS` | 256 | — | Derivado de `N_BITS` (não editar manualmente). |

### `src/extracao/agregacao.py` e `src/extracao/extrator.py`

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `ESTATISTICAS` | [maximo, media, desvio] | 🔴 | Add/remove → dimensionalidade × n_estat. |
| `TIPOS` | [mel, harmonic, percussive, NOME_TIPO_MASCARA] | 🔴 | Add/remove → dimensionalidade × n_tipos. Atualmente `NOME_TIPO_MASCARA='roi'` (ROI em cinza). |
| `DB_MIN` / `DB_MAX` | -120 / 0 | 🔴 | Faixa fixa dB→uint8. **Deve casar com `LIMITE_DB = 120`.** |

### `src/extracao/lpq_rlbp.py` — vetor alternativo (LPQ + RLBP)

> Extração **independente**, vetor próprio de **3384 features**. Histogramas
> normalizados para **somar 1** (frequência relativa) — **sem StandardScaler**.
> **GPU**: `torch conv2d` batcheado (kernels pré-computados compartilhados CPU/GPU →
> consistência bit a bit).

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `LPQ_M` | 7 | 🔴 | Janela M×M do LPQ (recalcula base STFT/whitening). |
| `LPQ_RHO` | 0.9 | 🔴 | Correlação p/ covariância do whitening do LPQ. |
| `LPQ_N_BINS` | 256 | 🔴 | Bins = 2^8 (4 frequências STFT). Não editar manualmente. |
| `RLBP_P` | 24 | 🔴 | Vizinhos do RLBP → bins = P + 2. |
| `RLBP_R` | 3 | 🔴 | Raio do círculo do RLBP. |
| `RLBP_LIMIAR` | 3 | 🔴 | Limiar T: ignora diferenças < T (robustez a ruído). |
| `RLBP_N_BINS` | 26 | 🔴 | P + 2 (uniforme). Derivado. |
| `N_LABELS` | 206 | 🟢 | Escopo do batch (quantas labels processar). |

---

## 3. Extração em lote / normalização

| Arquivo | Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|---|
| `main.py` | `N_LABELS` | 206 | 🟢 | Escopo do pipeline (quantas labels processar). |
| `extracao_lote.py` | `N_LABELS` | 5 | 🟢 | Escopo standalone (≠ do `main.py`). |
| `extracao_lote.py` | `MAX_WORKERS` | `os.cpu_count()` | 🟢 | Threads para extração de imagens (performance/memória). Não confundir com `MAX_WORKERS=16` na extração de áudio. |
| `normalizacao.py` | `NOME_SCALER` | 'scaler.joblib' | 🟢 | Só nome do arquivo do scaler. |
| `cnn_ponto_ponto/gerar_dataset_comp.py` | `N_LABELS` | 206 | 🟢 | Escopo do batch (quantas labels processar). |
| `cnn_ponto_ponto/gerar_dataset_comp.py` | `MAX_WORKERS` | 16 | 🟢 | **Processos** (ProcessPoolExecutor) para gerar PNGs. O gargalo (filtros + STFT/HPSS) é CPU-bound e segue o GIL → threads não escalam; processos sim. Não afeta resultado. |
| `cnn_ponto_ponto/estratificacao.py` | `SEED` | 42 | 🟡 | Semente da divisão (reproduzível). Mudar → splits diferentes. |
| `cnn_ponto_ponto/estratificacao.py` | `FRACAO_TESTE` | 0.15 | 🟡 | Fração de teste por classe (validação recebe o mesmo). Mudar → proporções diferentes. |
| `cnn_ponto_ponto/estratificacao.py` | `MIN_AMOSTRAS_POR_CLASSE` | 5 | 🔴 | Classes com < N amostras são **removidas** do dataset (evita split vazio). Muda nº de classes/amostras e exige re-treinar. |
| `cnn_ponto_ponto/dataset_cnn.py` | `TAMANHO_ALVO_COLUNAS` | 512 | 🟡 | Largura alvo (colunas) após resize. Afeta input da CNN. |
| `cnn_ponto_ponto/dataset_cnn.py` | `LARGURA_MIN` | 0.30 | 🟡 | Fração mínima da largura p/ random crop (treino). Mudar → augmentation diferente. |
| `cnn_ponto_ponto/dataset_cnn.py` | `LARGURA_MAX` | 1.00 | 🟡 | Fração máxima da largura p/ random crop (treino). |
| `cnn_ponto_ponto/dataset_cnn.py` | `N_JANELAS_TESTE` | 5 | 🟡 | Nº de janelas fixas no modo teste (inferência multi-crop). |
| `cnn_ponto_ponto/dataset_cnn.py` | `MEDIA_IMAGENET` / `DESVIO_IMAGENET` | (0.485,0.456,0.406) / (0.229,0.224,0.225) | 🟡 | Normalização ImageNet (aplicada sempre, após /255). |
| `cnn_ponto_ponto/modelo.py` | `NOME_MODELO` | 'convnext_tiny' | 🟡 | Modelo do timm (trocar p/ resnet50, efficientnet_b0...). |
| `cnn_ponto_ponto/modelo.py` | `NUM_CLASSES` | 206 (default) | 🟡 | **Default/fallback.** No treino e na inferência é sobrescrito pelo nº REAL de classes do dataset (após `estratificacao.py` remover classes < `MIN_AMOSTRAS_POR_CLASSE`). |
| `cnn_ponto_ponto/modelo.py` | `PRETRAINED` | True | 🟡 | True baixa pesos ImageNet; False inicia do zero. |
| `cnn_ponto_ponto/modelo.py` | `IN_CHANS` | 3 | 🟡 | Canais de entrada (3: mel/harmônica/percussiva). |
| `cnn_ponto_ponto/modelo.py` | `DEVICE` | auto (cuda/cpu) | 🟢 | GPU se disponível, senão CPU. |
| `cnn_ponto_ponto/treino_utils.py` | `LR` | 1e-4 | 🟡 | Learning rate do AdamW. |
| `cnn_ponto_ponto/treino_utils.py` | `WEIGHT_DECAY` | 1e-2 | 🟡 | Weight decay (L2) do AdamW. |
| `cnn_ponto_ponto/treino_utils.py` | `ETA_MIN` | 0.0 | 🟡 | LR mínimo do CosineAnnealingLR. |
| `cnn_ponto_ponto/treino_cnn.py` | `N_EPOCHS` | 25 | 🟡 | Nº de épocas do treino. |
| `cnn_ponto_ponto/treino_cnn.py` | `WARMUP_EPOCHS` | 3 | 🟡 | Épocas de warmup do LR (0 → LR) antes do cosseno. Elimina o burn-in inicial. |
| `cnn_ponto_ponto/treino_cnn.py` | `BATCH_SIZE` | 128 | 🟡 | Lote (otimizado p/ ~20 GB VRAM). Reduzir se OOM. |
| `cnn_ponto_ponto/treino_cnn.py` | `NUM_WORKERS` | 12 | 🟢 | Workers do DataLoader (performance/IO). |
| `cnn_ponto_ponto/treino_cnn.py` | `CSV_TREINO` / `CSV_VAL` | `rotulos_cnn/treino.csv` / `val.csv` | 🟢 | Splits usados no treino/val. |
| `cnn_ponto_ponto/treino_cnn.py` | `CHECKPOINT_DIR` | `avaliacoes/checkpoints_cnn/` | 🟢 | Pasta do checkpoint do melhor modelo (por F1-macro de val). |
| `cnn_ponto_ponto/treino_cnn.py` | `NOME_CHECKPOINT` | 'melhor_modelo_f1.pt' | 🟢 | Nome do arquivo de checkpoint. |
| `cnn_ponto_ponto/inferencia.py` | `CSV_TESTE` | `rotulos_cnn/test.csv` | 🟢 | Split de teste avaliado. |
| `cnn_ponto_ponto/inferencia.py` | `CHECKPOINT` | `avaliacoes/checkpoints_cnn/melhor_modelo_f1.pt` | 🟢 | Checkpoint carregado para inferência. |
| `cnn_ponto_ponto/inferencia.py` | `BATCH_SIZE_INF` | 64 | 🟢 | Lote da inferência (sem backward — pode ser maior que treino). |
| `cnn_ponto_ponto/inferencia.py` | `NUM_WORKERS` | 12 | 🟢 | Workers do DataLoader (performance/IO). |

---

## 4. Classificação

### `src/classificador/dados.py`, `treino.py`, `metricas.py`

| Arquivo | Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|---|
| `dados.py` | `MIN_AMOSTRAS_POR_CLASSE` | 20 | 🟡 | Filtra classes raras → muda nº de classes/amostras (sem re-extrair features). |
| `dados.py` | `N_LABELS_TREINO` | None | 🟡 | Se int, subsample N labels aleatórias para treino. None = todas (após filtro de min amostras). |
| `dados.py` | `SUBSAMPLE_SEED` | 42 | 🟡 | Semente para reprodutibilidade do subsampling. |
| `treino.py` | `K_FOLDS` | 5 | 🟡 | Mais/menos folds → acurácia/variância/tempo/memória. |
| `treino.py` | `RANDOM_STATE` | 42 | 🟡 | Semente → resultados mudam levemente. |
| `treino.py` | `N_JOBS_FOLDS` | -1 | 🟢 | Processos paralelos do CV (memória/tempo). |
| `treino.py` | `N_COMPONENTES_PCA` | 300 | 🟢 | **Mantido, porém não usado** nos classificadores atuais (removido do pipeline). Reativável via `envolver_pca()`. |
| `metricas.py` | `TOP_N_FEATURES` | 20 | 🟢 | Só relatório de importância. |

### `src/classificador/separados_classificador.py` (SVM e RF separados)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `CLASSIFICADORES` | 'ambos' | 🟢 | Escopo ('svm' / 'rf' / 'ambos'). |
| `SVM_KERNEL` | 'rbf' | 🟡 | Hiperparâmetro do SVM. |
| `SVM_C` | 1.0 | 🟡 | Idem. |
| `SVM_GAMMA` | 'scale' | 🟡 | Idem. |
| `SVM_CLASS_WEIGHT` | 'balanced' | 🟡 | Pondera classes pelo inverso da frequência. |
| `RF_N_ESTIMATORS` | 200 | 🟡 | Nº de árvores (acurácia/tempo/memória). |
| `RF_MAX_DEPTH` | 30 | 🟡 | Profundidade máx (acurácia/memória). |
| `RF_MIN_SAMPLES_LEAF` | 10 | 🟡 | Min amostras/folha (acurácia/memória — o cap de folhas). |
| `RF_N_JOBS` | 3 | 🟢 | Threads do RF (5 folds × 3 = 15 núcleos). |

### `src/classificador/svm_rf.py` (VotingClassifier SVM + RF)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `VOTING` | 'hard' | 🟡 | 'soft' → usa `predict_proba` (SVM passa por `CalibratedClassifierCV`). Muda resultado. |
| `CALIB_CV` | 3 | 🟡 | Folds da calibração (só relevante se `VOTING='soft'`). |
| `SVM_KERNEL` / `SVM_C` / `SVM_GAMMA` | rbf / 1.0 / scale | 🟡 | Idem aos acima. |
| `SVM_CLASS_WEIGHT` | 'balanced' | 🟡 | Pondera classes pelo inverso da frequência (melhora recall nas raras). |
| `RF_N_ESTIMATORS` / `RF_MAX_DEPTH` / `RF_MIN_SAMPLES_LEAF` / `RF_N_JOBS` | 200 / 30 / 10 / 3 | 🟡 / 🟢 | Idem. |

### `src/classificador/xg_rf.py` (VotingClassifier XGBoost + RF, soft)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `VOTING` | 'soft' | 🟡 | Fixo soft (necessário p/ XGBoost + RF). |
| `XGB_N_ESTIMATORS` | 200 | 🟡 | Nº de rounds (acurácia/tempo). |
| `XGB_MAX_DEPTH` | 6 | 🟡 | Profundidade das árvores (acurácia/memória). |
| `XGB_LEARNING_RATE` | 0.3 | 🟡 | `eta` (menor → mais rounds necessários). |
| `XGB_TREE_METHOD` | 'hist' | 🟡 | **Não trocar** — `hist` é exigido pela GPU. |
| `XGB_OBJECTIVE` | 'multi:softprob' | 🟡 | **Não trocar** — é o que dá probabilidades p/ soft voting; `multi:softmax` quebraria. |
| `XGB_N_JOBS` | 1 | 🟢 | Threads CPU (a GPU faz o pesado). |
| `XGB_EVAL_METRIC` | 'mlogloss' | 🟢 | Só log/warning. |
| `XGB_DEVICE` | 'cuda' | 🟢 | 'cpu' → perde GPU. A detecção automática já cai p/ cpu se CUDA falhar. |
| `XGB_BALANCEAR_CLASSES` | True | 🟡 | Balanceia classes via `sample_weight` (XGBoost não tem `class_weight` nativo). |
| `N_JOBS_FOLDS` | 1 | 🟢 | Folds em série (limita VRAM). `-1` → 5 folds paralelos (mais rápido, mais VRAM). |
| `RF_*` | idem | 🟡 / 🟢 | Idem. |

### `src/classificador/svm_chi2.py` (SVM chi² por espectrograma)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `SVM_C` | 1.0 | 🟡 | Regularização do LinearSVC (acurácia/tempo). |
| `CHI2_SAMPLE_STEPS` | 2 | 🔴 | Dim de saída: `n_features × (2×steps + 1)` (846→4230 por tipo). Mudar requer re-treinar. |
| `CALIB_CV` | 3 | 🟡 | Folds da calibração (概率). |
| `N_THREADS_SVM` | 4 | 🟢 | Threads paralelas para treinar as 4 visões (ThreadPoolExecutor). |
| `N_JOBS_FOLDS` | 1 | 🟢 | Folds em série (limita VRAM). |

### `src/classificador/svm_chi2_audio.py` (Híbrido multimodal)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `PESO_IMAGEM` | 0.5 | 🔴 | Peso do ensemble de imagem no voting final. |
| `PESO_AUDIO` | 0.5 | 🔴 | Peso do XGBoost no voting final. |
| `N_JOBS_FOLDS` | 5 | 🟡 | Folds em paralelo via joblib loky. Cada fold: SVM chi² (4 threads) **sequencial** + XGBoost (GPU). |
| `MAX_N_JOBS_XGB_CPU` | 16 | 🟡 | Teto de threads do XGBoost no fallback CPU (`os.cpu_count()` retorna 128 na VPS). |
| SVM chi² params | idem `svm_chi2.py` | — | Reusados (AdditiveChi2Sampler + LinearSVC). |
| XGB params | idem `xg_rf.py` | — | Reusados (GPU, n_estimators=200). |

### `src/audio_carac/todacpu_extracao_audio.py` (Extração de áudio — ProcessPoolExecutor)

| Parâmetro | Valor | Impacto | O que muda |
|---|---|---|---|
| `N_MFCC` | 13 | 🔴 | Nº de coeficientes MFCC → dimensionalidade. |
| `N_BANDAS_CONTRASTE` | 6 | 🔴 | Bandas do contraste espectral → dimensionalidade. |
| `N_FFT` | 2048 | 🟡 | Tamanho da janela FFT (resolução/tempo). |
| `HOP_LENGTH` | 512 | 🟡 | Passo da STFT (temporal resolution). |
| `PYIN_HOP_LENGTH` | 1024 | 🟡 | Passo do pyin (maior → mais rápido). |
| `F0_FMIN` / `F0_FMAX` | 250 / 10000 | 🟡 | Faixa de frequência fundamental. |
| `MAX_WORKERS` | 16 | 🟢 | Processos (fixo; `os.cpu_count()` retornava 128 na VPS). |
| `n_fft_ajustado` | dinâmico | 🟡 | `min(2048, 2**floor(log2(len(audio))))` — ajusta para áudios curtos. |

---

## 5. Dados / ambiente

| Local | Parâmetro | Valor | Impacto |
|---|---|---|---|
| `src/dataset_path.py` | `TCC_DATASET_PATH` (env var) | `/workspace/dataset` (VPS) | 🟢 Só de onde lê os áudios (não muda features). |
| `src/dataset_path.py` | `TCC_SAIDA_CNN_COMP` (env var) | `/dataset_cnn_comp` (fora do repo, raiz da VPS) | 🟢 Onde salva os PNGs da composição RGB (CNN). |

---

## Regras de ouro

1. **Qualquer parâmetro 🔴 exige re-extrair o dataset inteiro** (`python src/main.py`) e re-treinar. Não dá para reaproveitar os `.npz` antigos (o vetor muda).
2. **Constantes duplicadas** que precisam mudar em sincronia:
   - `SR_PADRAO`, `TEMPO_PADRAO_AUDIO` → `helpers.py` ↔ `espectrograma_gen.py`;
   - `LIMITE_DB = 120` (`espectrograma_gen.py`) ↔ `DB_MIN = -120` (`extrator.py`).
3. **`PONTOS = 8 * RAIO`** no LBP é acoplado — mexer em um muda o outro.
4. **BSIF (mantido, não usado)** — `N_BINS = 2^N_BITS` e o `.mat` (`ICAtextureFilters_5x5_8bit.mat`) estão acoplados a `N_BITS`/`TAMANHO_FILTRO`; se reativar, mantê-los em sincronia.

---

## Dimensionamento (resumo numérico atual)

| Descritor | por janela | agregado por tipo (×3) | 4 tipos |
|---|---|---|---|
| GLCM | 60 | 180 | 720 |
| LBP | 26 | 78 | 312 |
| Gabor | 32 | 96 | 384 |
| **Total (GLCM+LBP+Gabor)** | **118** | **354** | **1416** |

## Dimensionamento — vetor alternativo LPQ + RLBP (`lpq_rlbp.py`)

| Descritor | bins/janela | agregado por tipo (×3) | 4 tipos |
|---|---|---|---|
| LPQ | 256 | 768 | 3072 |
| RLBP | 26 | 78 | 312 |
| **Total (LPQ+RLBP)** | **282** | **846** | **3384** |
