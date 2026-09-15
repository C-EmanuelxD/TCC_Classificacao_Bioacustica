# Detalhes do Projeto — Identificação de Espécies de Pássaros por Áudio (TCC)

Documento descritivo do repositório, elaborado para transmitir a outras IAs (ou pessoas) o contexto, as técnicas, bibliotecas e o fluxo de dados do projeto. Inclui todos os parâmetros dos métodos utilizados.

## 1. Visão Geral

Este é um projeto de **Trabalho de Conclusão de Curso (TCC)** em computação cujo objetivo é **identificar automaticamente espécies de aves a partir de gravações de áudio**, utilizando uma abordagem **visual**: o áudio é transformado em imagens de espectrograma e, sobre essas imagens, são aplicadas técnicas de processamento de imagem para isolamento do canto, seguido de extração de características e classificação.

A premissa central é tratar o problema de classificação de áudio como um problema de classificação de imagem, aproveitando técnicas consolidadas de visão computacional e aprendizado de máquina.

### Contexto científico
A motivação vem da literatura de bioacústica, que trata a detecção e classificação de cantos de aves em ambientes acústicos complexos (com ruído de fundo, outras espécies e sons naturais). Referências-base do projeto:
- PRIYADARSHANI, N. et al. *Automated birdsong recognition in complex acoustic environments: a review*. J. Avian Biology, 2018.
- NANNI, L. et al. *Bird and whale species identification using sound images*. IET Computer Vision, 2017.
- Zottesso et al. *Automatic segmentation of audio signal in birdspecies identification*. IEEE/ACM TASLP, 2014.

## 2. Cenários de Experimentação (plano.txt)

O trabalho planeja comparar **três cenários de classificação**, variando técnica e framework:

1. **Cenário Clássico**: extração manual de textura (LBP, GLCM, filtros de Gabor) + classificador tradicional (SVM).
2. **Cenário Híbrido**: extração de características profundas via CNN pré-treinada (deep features sem o topo) + classificador tradicional (SVM).
3. **Cenário Profundo**: CNN completa de ponta a ponta (end-to-end, ex.: DenseNet fine-tuned).

Avaliação planejada: **K-fold cross validation** com métricas de classificação.

> **Status atual**: o cenário 1 está **implementado** — extração de imagens (GLCM+LBP+Gabor → 1416 features; LPQ+RLBP → 3384 features por espectrograma) e de áudio (MFCC+ZCR+RMS+F0+contraste → 150 features). Classificadores: SVM(RBF), RF, SVM+RF, XGBoost+RF, SVM chi² por visão, e híbrido multimodal SVM chi² + XGBoost. Os cenários 2 e 3 (CNN) ainda não são executáveis.

## 3. Dados de Entrada

- **Dataset de áudio** (FORA do repositório): raiz resolvida pela env var `TCC_DATASET_PATH` (fallback `~/dataset`; senão `/workspace/dataset` na VPS).
  - `train_audio/`: áudios `.ogg` organizados em pastas enumeradas (ex.: `23158/`), cada pasta é uma espécie (taxon id do iNaturalist) e contém vários arquivos `iNat<id>.ogg`. **Total: 206 labels, 35.549 áudios** (média ~172 áudios/label, máx. 499).
  - `train_soundscapes/`: gravações contínuas de paisagens sonoras (ambientes naturais sem animal isolado). **Atualmente não utilizados** no fluxo principal.
  - Estrutura estilo **Kaggle BirdCLEF**.
- **Metadados (dentro do repositório, em `dataset_caracteristicas/`)**:
  - `train.csv`: metadados por áudio — `primary_label` (= iNaturalist taxon id, usado como rótulo/classe), `secondary_labels`, `type`, coordenadas, nomes científico/comum, `filename`, etc.
  - `taxonomy.csv`, `train_soundscapes_labels.csv`, `sample_submission.csv`.
- A raiz do dataset é resolvida em `src/dataset_path.py` a partir da env var `TCC_DATASET_PATH` (fallback `~/dataset`); as pastas de saída ficam dentro do repositório.

## 4. Fluxo do Pipeline (estado atual)

O pipeline atual é **em memória e headless** (sem janelas/bloqueio). O ponto de entrada é `src/main.py`, que processa as `N_LABELS` primeiras labels (alfabéticas) de `train_audio` e salva os vetores brutos (sem normalização).

```
Áudio .ogg
  → [1] Carregamento (librosa, sr=32000) + padronização temporal (40 s)
  → [2] Filtragem Butterworth passa-banda (300 Hz – 6000 Hz)
  → [3] Espectrogramas mel-log + HPSS (harmônica/percussiva) + matriz 3 canais
  → [4] Segmentação em 5 janelas fixas (1/3 da largura, ~50% sobreposição)
  → [5] Máscara binária + recorte das janelas da máscara
  → [6] Extração por janela: GLCM + LBP + Gabor
  → [7] Agregação estatística por bloco (máx/média/desvio)
  → [8] Vetor final (1416 características, bruto, sem normalização)
  → Salvar <saida>/<rotulo>_<stem>.npz   (saida = TCC_SAIDA_EXTRACAO, padrão dataset_extracao/)
```

As etapas 1–5 são do pacote `pre_processamento/`; as etapas 6–8 do pacote `extracao/`. A normalização (StandardScaler) **não é mais aplicada na extração** — ela é feita por fold no cross-validation (`treino.py`, constante `APLICAR_SCALER`).

## 5. Etapas do pré-processamento (parâmetros)

### 5.1 Carregamento e padronização temporal (`helpers.py`)
- `librosa.load(..., sr=SR_PADRAO)` — **taxa de amostragem fixa em 32 kHz** (`SR_PADRAO = 32000`).
- `_padronizar_tempo_audio`: padroniza o áudio em **40 segundos** (`TEMPO_PADRAO_AUDIO = 40`):
  - Se mais longo → corta (`audio[:target_samples]`).
  - Se mais curto → **replica (concatena) o áudio em si mesmo** via `np.tile` até atingir 40 s.

### 5.2 Filtragem de frequência (`espectrograma_gen.py`)
- Filtros **Butterworth** (ordem 5) com `scipy.signal.butter` + `filtfilt` (zerophase):
  - **Passa-alta** com cutoff em `LIMITE_MIN_FREQ = 300 Hz` (remove ruído de baixa frequência).
  - **Passa-baixa** com cutoff em `LIMITE_MAX_FREQ = 6000 Hz`.
- Após a filtragem, o áudio é convertido para `float32` (`audio_filtrado.astype(np.float32)`) para reduzir memória (STFT passa a `complex64`, espectrogramas `float32`).

### 5.3 Espectrogramas (`espectrograma_gen.py`, `gerar_espectrogramas`)
- **Mel-spectrogram**: `librosa.feature.melspectrogram(y=audio_filtrado, sr=32000, n_fft=2048, fmin=0, fmax=16000)`.
- Conversão para dB: `librosa.power_to_db(S, ref=np.max, top_db=LIMITE_DB=120)` → espectrograma **mel-log** (range ≈ [-120, 0] dB).
- **HPSS** (`librosa.decompose.hpss` sobre a STFT): separação em componentes **harmônica** e **percussiva**, cada uma também convertida em mel-spectrogram em dB.
- `matriz_espectrogramas = np.stack([mel, harmonic, percussive], axis=-1)` → shape `(128, 2501, 3)`, `float32` (3 canais, análogo a RGB).

### 5.4 Segmentação em janelas fixas (`segmentacao.py`)
- Substitui a antiga segmentação por energia (picos). Agora são **5 janelas fixas**:
  - `N_JANELAS = 5`, `FRACAO_JANELA = 1/3`.
  - Largura de cada janela = `round(largura * 1/3)`; passo = `(largura - largura_janela) // (N_JANELAS - 1)` → sobreposição de ~50% entre consecutivas, cobrindo `[0, largura-1]`.
  - Exemplo (mel de 2501 colunas): `[0-833]`, `[416-1249]`, `[832-1665]`, `[1248-2081]`, `[1664-2500]`.
- `segmentar_janelas_np(matriz_espectrogramas)` recorta as 5 janelas de **cada canal** (mel, harmonic, percussive) + a composição 3-canais (`composicao`). Retorna `(janelas_por_tipo, colunas)`.
- O recorte é **fatiamento cru** do espectrograma (sem máscara aplicada aos espectrogramas).

### 5.5 Máscara binária / ROI (`segmentacao.py`)
- `_gerar_mascara_binaria(mel_db)`:
  1. Normaliza o `mel_db` (dB) para `uint8` [0,255] via min-max (`_normalizar_para_uint8`).
  2. `helpers._criar_mascara_binaria(img_uint8, LIMIAR_MASCARA=10)`: subtração de fundo por **mediana** ao longo da frequência (por linha) e ao longo do tempo (por coluna), clampa a 0, `cv2.threshold` (THRESH_TOZERO com limiar) e depois THRESH_BINARY → máscara binária estrita (0/255).
- `recortar_mascara(mascara)` recorta as **5 janelas da máscara** (mesmas colunas das janelas).
- **Modo ROI** (`TIPO_MASCARA = 'ROI'`, `NOME_TIPO_MASCARA = 'roi'`): quando ativado, o 4º tipo não é a máscara binária, mas sim o **mel em escala de cinza mascarado pela ROI** (`_aplicar_mascara_colorida`). O fundo é zerado (0) e o restante mantém o valor original (0–255 após uint8). A máscara binária continua sendo usada internamente para gerar essa composição, mas é apenas um estágio intermediário.

## 6. Extração de características (`src/extracao/`)

A extração é aplicada sobre as janelas **em tons de cinza (uint8)** de 4 tipos: `TIPOS = ['mel', 'harmonic', 'percussive', NOME_TIPO_MASCARA]` (atualmente `NOME_TIPO_MASCARA = 'roi'`). A composição (3 canais) **não** é usada na extração por enquanto.

As janelas de mel/harmonic/percussive são `float32` em dB e são convertidas para `uint8` com **faixa fixa**: `DB_MIN = -120.0`, `DB_MAX = 0.0` → `(x - DB_MIN)/(DB_MAX - DB_MIN) * 255`, com `clip` [0,255]. A máscara já é `uint8`.

### 6.1 GLCM — Gray-Level Co-occurrence Matrix (`glcm.py`, scikit-image)
- `DISTANCIAS = [1, 3, 5]`, `ANGULOS_GRAUS = [0, 45, 90, 135]`, `NIVEIS_CINZA = 256`.
- `SIMETRICO = True`, `NORMALIZADO = True` (`graycomatrix`).
- Propriedades (`graycoprops`): `['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']`.
- **60 características/janela** (3 distâncias × 4 ângulos × 5 propriedades).

### 6.2 LBP — Local Binary Pattern (`lbp.py`, scikit-image)
- `RAIO = 3`, `PONTOS = 8 * RAIO = 24`.
- `METODO = 'uniform'` → LBP **uniforme e invariante à rotação** → `P + 2 = 26` bins.
- `NORMALIZAR_HISTOGRAMA = False` (contagens brutas).
- **26 características/janela** (histograma `np.bincount(..., minlength=P+2)`).

### 6.3 Filtros de Gabor (`gabor.py`, OpenCV/torch)
- `THETAS_GRAUS = [0, 45, 90, 135]`, `SIGMAS = [3.0, 5.0]`, `LAMBDAS = [0.78, 1.57]`.
- `GAMMA = 0.5`, `KSIZE = (21, 21)`, `PSI = 0.5π`.
- 16 filtros (4 θ × 2 σ × 2 λ); **pooling espacial** de cada resposta com **média e variância** → **32 características/janela**.
- Implementação: `cv2.getGaborKernel` + `cv2.filter2D` (CPU) ou `torch.nn.functional.conv2d` batcheado (GPU, ver §8).

### 6.4 Vetor por janela
- `[GLCM(60), LBP(26), Gabor(32)]` = **118 características/janela**.

### 6.5 LPQ + RLBP — extração alternativa (`lpq_rlbp.py`, vetor separado)

Conjunto **independente** de descritores, com **próprio vetor** (não concatenado ao
GLCM+LBP+Gabor). **Não usa StandardScaler**: cada histograma é normalizado para
**somar 1** (frequência relativa) por janela, antes da agregação.

- **LPQ** (Ojansivu & Heikkilä, 2008) — `LPQ_M = 7`, `LPQ_RHO = 0.9`:
  - STFT 2D sobre janela 7×7 com 4 frequências baixas **uniformes** `(a,0), (0,a), (a,a), (a,-a)`, `a = 1/M`.
  - Base de 8 filtros (real+imag dos 4 coeficientes) **decorrelacionada** (whitening) via covariância Markov com `ρ = 0.9`.
  - Correlaciona cada filtro, binariza o sinal (`≥ 0`), empacota em código de 8 bits → **histograma de 256 bins**.
- **RLBP** (Robust LBP simplificado) — `RLBP_P = 24`, `RLBP_R = 3`, `RLBP_LIMIAR = 3`:
  - Mesmos P/R do LBP atual; amostra os vizinhos no círculo (bilinear) e binariza por `(g_p − g_c ≥ T)` (ignora diferenças < T → robustez a ruído).
  - Mapeamento **uniforme** (≤2 transições circulares) → **P + 2 = 26 bins**.
- **Normalização**: `histograma / soma` → cada janela vira distribuição de probabilidade.
- **Agregação**: as 5 janelas → `max/media/desvio` (reusa `agregacao.agregar`).
- **Vetor final**: por janela `[LPQ(256), RLBP(26)] = 282`; por tipo 282×3 = **846**; 4 tipos = **3384 características** (`float32`).

**GPU**: ambos os descritores são convoluções → rodam via **`torch.nn.functional.conv2d` batcheado** (as 5 janelas de um tipo de uma vez). Os kernels LPQ (8 filtros whitened 7×7) e RLBP (24 kernels 7×7 "vizinho−centro") são **pré-computados uma vez** (numpy float32) e compartilhados pelo CPU e GPU — garantindo **consistência bit a bit (CPU==GPU)**, pois o CPU usa o mesmo `torch conv2d` (fallback quando CUDA ausente). Histograma via `scatter_add_` (`torch.bincount` é CPU-only). Só se o `torch` não existir no ambiente é que se usa `scipy` (pode divergir levemente). Medido ~3 s/áudio na GTX 1050 Ti (vs ~17 s só CPU).

**Execução** (limpa a pasta de extração antes — a VPS tem pouco espaço):
```
python src/extracao/lpq_rlbp.py
```
Grava `/extracao/<rotulo>_<stem>.npz` (ou onde apontar `TCC_SAIDA_EXTRACAO`) com `vetor` (3384), `nomes` (3384), `rotulo`, `audio`. Depois, rode um classificador (`separados`/`svm_rf`/`xg_rf`) — **não** rode `main.py` (que aplica StandardScaler ao vetor antigo).

## 7. Agregação e vetor final (`agregacao.py`, `extrator.py`)

- Para cada tipo, monta-se a matriz **5 janelas × 118 características** e agrega-se por coluna em:
  - `ESTATISTICAS = ['maximo', 'media', 'desvio']` (ordem do bloco: max → média → desvio).
- **Por tipo**: GLCM 60×3 = **180** + LBP 26×3 = **78** + Gabor 32×3 = **96** → **354**.
- **Vetor final**: 4 tipos × 354 = **1416 características**, `float32`.
- Ordem das colunas (nominal): para cada tipo → para cada bloco (glcm, lbp, gabor) → para cada estatística (maximo, media, desvio) → para cada feature.
  - Ex.: `mel_glcm_contrast_d1_a0_maximo`, `mel_glcm_contrast_d1_a45_maximo`, ..., `mel_glcm_contrast_d1_a0_media`, ...
  - `nomes_colunas()` gera os 1416 nomes nessa ordem (casado com a ordem do vetor).

## 8. Normalização (`normalizacao.py`) — ⚠️ LEGADO

> **Este módulo não é mais chamado pelo pipeline.** A normalização StandardScaler agora é aplicada **por fold** no cross-validation (`treino.py`, constante `APLICAR_SCALER`). O módulo abaixo é mantido apenas para referência.

- `ajustar_e_normalizar(diretorio)`:
  1. Lê **todos** os `.npz` de `PATH_SAIDA_EXTRACAO` e empilha os `vetor` em uma matriz `(N, 1416)`.
  2. `StandardScaler().fit_transform(...)` — **Z-score entre amostras** (por característica): `(x - média)/desvio`.
  3. Reescreve cada `.npz` com o vetor **normalizado** (substitui o bruto).
  4. Persiste o scaler em `PATH_SAIDA_EXTRACAO/scaler.joblib`.

## 9. Aceleração (multithreading + GPU)

- **Multithreading**: `extracao_lote.processar_labels` usa `ThreadPoolExecutor` com `MAX_WORKERS = os.cpu_count()` (= 8) no **nível de áudio** (cada tarefa = 1 áudio). Não há pools aninhados (evita oversubscription).
- **GPU no Gabor**: `USAR_GPU = True` em `gabor.py`. Quando CUDA está disponível, `extrair_gabor_lote` usa `torch.nn.functional.conv2d` batcheado (as 5 janelas de um tipo de uma vez), com padding `reflect` (≈ `cv2.BORDER_REFLECT_101`). Os kernels são os mesmos do `cv2.getGaborKernel`, convertidos para tensor `(16, 1, 21, 21)`.
- `cv2.cuda` está **indisponível** (build `opencv-python` CPU-only — erro "compiled without CUDA support").
- **Ganhos medidos**: multithreading ~3,3–3,6× (31 áudios em ~49–54 s vs 178 s sequencial); Gabor GPU ~8,2× no estado estável vs CPU; equivalência GPU≈CPU (diff relativa ~5,6e-6%).

### Hardware/ambiente
- GPU: **NVIDIA GeForce GTX 1050 Ti** (Pascal, compute capability 6.1, 4 GB), driver 582.66.
- PyTorch build **CUDA 12.6** (obrigatório: builds CUDA 12.8+/13.0 removem suporte a Pascal/Maxwell).

## 9. Extração de áudio — Visão 5 (`src/audio_carac/`)

### 9.1 Características extraídas (150 features)

| Grupo | Qtd | Detalhe |
|---|---|---|
| MFCC | 13×3 = 39 | 13 coeficientes, max/média/desvio |
| Delta MFCC | 13×3 = 39 | 1ª derivada |
| Deltadelta MFCC | 13×3 = 39 | 2ª derivada |
| Centroide espectral | 1×3 = 3 | max/média/desvio |
| Zero-crossing rate | 1×3 = 3 | max/média/desvio |
| RMS energy | 1×3 = 3 | max/média/desvio |
| F0 (pyin) | 1×3 = 3 | frequência fundamental (ignora NaN → 0) |
| Contraste espectral | 7×3 = 21 | 6 bandas + sub-banda, max/média/desvio |
| **Total** | **150** | |

### 9.2 Parâmetros de extração

- `SR_PADRAO = 32000` (librosa.load).
- Sem padronização temporal — usa a duração natural do áudio (sem `TEMPO_PADRAO_AUDIO`).
- `N_FFT = 2048`, `HOP_LENGTH = 512`.
- **Dynamic n_fft**: `n_fft_ajustado = min(N_FFT, 2 ** int(np.floor(np.log2(len(audio)))))` — ajusta automaticamente para áudios curtos (elimina warning "n_fft too large").
- `PYIN_HOP_LENGTH = 1024` (hop próprio do pyin, maior que HOP_LENGTH → mais rápido).
- `pyin(frame_length=n_fft_ajustado, hop_length=min(PYIN_HOP_LENGTH, n_fft_ajustado))`.
- `N_MFCC = 13`, `N_BANDAS_CONTRASTE = 6`.
- `F0_FMIN = 250`, `F0_FMAX = 10000`.

### 9.3 Implementações

| Script | Executor | `MAX_WORKERS` | Observação |
|---|---|---|---|
| `extracao_audio.py` | ThreadPoolExecutor | 14 | Legado; pyin GIL-bound → não paraleliza bem |
| `todacpu_extracao_audio.py` | ProcessPoolExecutor | 16 (fixo) | Recomendado na VPS |

- `todacpu_extracao_audio.py` bloqueia BLAS 1 thread por processo (`OMP_NUM_THREADS=1` etc.) no início do módulo.
- Saída: `extracao_carac_audio/<label>/<stem>.npz` (`PATH_SAIDA_EXTRACAO_AUDIO`), mesmas chaves do image (.npz).
- **Tempo estimado na VPS**: ~0.65 s/s de áudio com pyin → ~15–18 h para 35.549 áudios (338 h).

## 9.5 Classificação (`src/classificador/`)

### Classificadores disponíveis

| Script | Descrição | Dataset lido | Scaler |
|---|---|---|---|
| `separados_classificador.py` | SVM(RBF) e/ou RF isoladamente | `dataset_extracao/` | `APLICAR_SCALER=True` (default) |
| `svm_rf.py` | VotingClassifier (SVM+RF) | `dataset_extracao/` | `APLICAR_SCALER=True` |
| `xg_rf.py` | VotingClassifier (XGBoost GPU + RF) | `dataset_extracao/` | `APLICAR_SCALER=True` |
| `svm_chi2.py` | SVM chi² por visão + soft voting | `dataset_extracao/` (LPQ+RLBP) | `APLICAR_SCALER=False` (override) |
| `svm_chi2_audio.py` | Híbrido: imagem (SVM chi²) + áudio (XGBoost) | `dataset_extracao/` + `extracao_carac_audio/` | False (imagem) / True (áudio) |

### svm_chi2.py — SVM chi² por espectrograma

- `AdditiveChi2Sampler(sample_steps=2)` → dim de saída: `n_features × (2×sample_steps + 1)` (846 → 4230 por tipo).
- `LinearSVC(C=SVM_C=1.0)` + `CalibratedClassifierCV(cv=CALIB_CV=3)`.
- ThreadPoolExecutor(N_THREADS_SVM=4): treina 4 visões em paralelo.
- Soft voting (média das probabilidades calibradas).

### svm_chi2_audio.py — Híbrido multimodal

- Imagem: 4 × SVM chi² (LPQ+RLBP, `svm_chi2.SVMChi2PorEspectrograma`) → soft voting intermediário → probabilidade 4 classes.
- Áudio: `XGBBalanceado` (xg_rf, n_estimators=200, GPU) → probabilidade 1 classe.
- **Soft voting final**: `P = PESO_IMAGEM × P_img + PESO_AUDIO × P_audio` (padrão 0.5/0.5).
- **Folds em paralelo** via `joblib.Parallel` (backend `loky`, `N_JOBS_FOLDS=5`). Dentro de cada fold: **SVM chi² primeiro (CPU, 4 threads), depois XGBoost (GPU)** — sequencial, sem `ThreadPoolExecutor` aninhado.
- **Device fork-safe**: `_detectar_device()` é chamado **dentro de cada worker** (não no pai), evitando CUDA-before-fork.
- **Instrumentação**: loga `t_svm`, `t_xgb` por fold e `t_carga` no carregamento.
- `gc.collect()` por fold para liberar VRAM.

### Subsampling (`dados.py`)

- `MIN_AMOSTRAS_POR_CLASSE = 20` — filtra classes com menos de 20 áudios.
- `N_LABELS_TREINO = None` — se int, subsample N labels aleatórias.
- `SUBSAMPLE_SEED = 42` — reprodutibilidade.

## 10. Saídas

- `<PATH_SAIDA_EXTRACAO>/<rotulo>_<stem_audio>.npz` — um por áudio (padrão `dataset_extracao/`), com:
  - `vetor`: `(1416,)` `float32` (bruto, sem normalização — o scaler é aplicado por fold no CV).
  - `nomes`: `(1416,)` nomes das colunas.
  - `rotulo`: taxon id (string).
  - `audio`: caminho completo do `.ogg` de origem.
- `<PATH_SAIDA_EXTRACAO>/scaler.joblib` — scaler StandardScaler persistido (média `mean_` e escala `scale_` de 1416 dimensões).
- `<PATH_SAIDA_CNN_COMP>/<rotulo>/<stem>.png` — composição RGB (3 canais: mel→R, harmônica→G, percussiva→B) como PNG uint8, uma imagem por áudio inteiro (sem recorte), organizado em subpastas por rótulo (pronto p/ `ImageFolder`). Padrão: `/dataset_cnn_comp` (fora do repo, raiz da VPS).
- `rotulos_cnn/treino.csv`, `rotulos_cnn/val.csv`, `rotulos_cnn/test.csv` — divisão estratificada intra-classe (70/15/15) do dataset CNN. Colunas: `caminho_arq` (relativo a `/dataset_cnn_comp`), `rotulo` (taxon_id), `rotulo_id` (int **contíguo 0..M-1**, re-mapeado após remover classes pequenas). Seed fixo 42. Classes com < `MIN_AMOSTRAS_POR_CLASSE=5` amostras são **removidas** do dataset (evita split vazio no `train_test_split`).
- A pasta de saída fica **dentro do repositório**: `TCC_SAIDA_EXTRACAO` (padrão `dataset_extracao/`). As avaliações ficam em `TCC_SAIDA_AVALIACOES` (padrão `avaliacoes/`).

## 11. Como executar

### Setup

```bash
bash setup_ubuntu.sh   # Ubuntu headless: venv + deps + torch (CPU por padrão)
```

### Extração (gera .npz)

| Comando | Descrição | Saída |
|---|---|---|
| `python src/main.py` | GLCM+LBP+Gabor (1416, bruto) | `dataset_extracao/` |
| `python src/extracao/lpq_rlbp.py` | LPQ+RLBP (3384, sem scaler) — **limpa** dataset_extracao/ antes | `dataset_extracao/` |
| `python src/audio_carac/todacpu_extracao_audio.py` | Áudio (150), ProcessPoolExecutor 16 procs | `extracao_carac_audio/` |
| `python src/audio_carac/extracao_audio.py` | Áudio (150), ThreadPoolExecutor (legado) | `extracao_carac_audio/` |
| `python src/cnn_ponto_ponto/gerar_dataset_comp.py` | Composição RGB (3 canais), PNG inteiro por áudio + estratificação 70/15/15 intra-classe. **ProcessPoolExecutor (16 procs)** | `/dataset_cnn_comp/` + `rotulos_cnn/` |
| `python src/cnn_ponto_ponto/estratificacao.py` | Estratificação standalone (SEM regenerar PNGs): re-lê os PNGs em `/dataset_cnn_comp/` e regrava os CSVs. Remove classes com < `MIN_AMOSTRAS_POR_CLASSE` (5) amostras | `rotulos_cnn/` |
| `python src/cnn_ponto_ponto/treino_cnn.py` | Treino CNN (AMP, F1-macro de val, checkpoint do melhor) | `gerar_dataset_comp.py` |
| `python src/cnn_ponto_ponto/inferencia.py` | Inferência multi-crop no teste (média de softmax das 5 janelas) + avaliação detalhada | `treino_cnn.py` |

> **Tempos estimados (VPS, RTX A4000, 16 GB, com ~24.430 treino / ~5.247 val / ~191 classes):**
> - `treino_cnn.py` (25 épocas, batch 128, AMP, warmup 3): **~5–12 h** (medido ~95–100 s/época → ~25 épocas ≈ ~2,5–4,2 h de GPU; conservador até ~12 h com validação/I-O).
> - `inferencia.py` (teste multi-crop): **~20–40 min**.

### Classificação (lê os .npz)

| Comando | Descrição | Depende de |
|---|---|---|
| `python src/classificador/separados_classificador.py [ambos\|svm\|rf]` | SVM e/ou RF isolados | `lpq_rlbp.py` ou `main.py` |
| `python src/classificador/svm_rf.py` | VotingClassifier SVM+RF | `lpq_rlbp.py` ou `main.py` |
| `python src/classificador/xg_rf.py` | VotingClassifier XGBoost(GPU)+RF | `lpq_rlbp.py` ou `main.py` |
| `python src/classificador/svm_chi2.py` | SVM chi² por visão + soft voting | `lpq_rlbp.py` (LPQ+RLBP) |
| `python src/classificador/svm_chi2_audio.py` | Híbrido: imagem (SVM chi²) + áudio (XGBoost) | `lpq_rlbp.py` + `todacpu_extracao_audio.py` |

### Conferência

```bash
python src/verificar_caracteristicas.py [nome_do_arquivo.npz]  # checa shape, NaN, nomes
```

### Dependências entre pipelines

- `svm_chi2.py` e `svm_chi2_audio.py` leem **LPQ+RLBP** → exigem `lpq_rlbp.py` rodado antes (que limpa `dataset_extracao/`).
- `svm_chi2_audio.py` exige **também** `todacpu_extracao_audio.py` completo (áudio em `extracao_carac_audio/`).
- `separados`/`svm_rf`/`xg_rf` leem `dataset_extracao/` (contém LPQ+RLBP após `lpq_rlbp.py`, ou GLCM+LBP+Gabor após `main.py`).
- `svm_chi2.py`/`svm_chi2_audio.py` usam `APLICAR_SCALER=False`; os demais usam o default `True` (scaler por fold no CV).

## 12. Bibliotecas Utilizadas

| Biblioteca | Versão | Uso | Status |
|---|---|---|---|
| **librosa** | 0.11.0 | Carregamento de áudio, STFT, mel-spectrogram, HPSS | Instalada |
| **numpy** | 2.4.6 | Álgebra de vetores/matrizes | Instalada |
| **scipy** | 1.17.1 | Filtros Butterworth | Instalada |
| **opencv-python** | 4.13.0.92 | Kernels de Gabor, `filter2D`, máscaras (build CPU-only — `cv2.cuda` indisponível) | Instalada |
| **matplotlib** | — | Visualização (testes) | Instalada |
| **soundfile** | — | Leitura/escrita de áudio (`.wav`) | Instalada |
| **scikit-learn** | 1.9.0 | `StandardScaler` (Z-score) | Instalada |
| **scikit-image** | 0.26.0 | `graycomatrix`/`graycoprops` (GLCM), `local_binary_pattern` (LBP) | Instalada |
| **torch** | 2.9.0+cu126 (local/Windows, GTX 1050 Ti Pascal) / **2.6.0+cu124 (VPS RTX A4000)** | Gabor na GPU (`conv2d`); cenários CNN (ponto-a-ponto) | Instalada (VPS usa `cu124` para casar com o driver CUDA 12.4 do sistema, sem root p/ atualizar driver) |
| **timm** | 1.0.29 | Modelos pré-treinados (`timm.create_model`, ex.: convnext_tiny) | Instalada (puxa `torchvision` como dependência — manter build casando com o `torch` de cada máquina) |
| **xgboost** | — | Classificador (XGBoost GPU, `tree_method='hist'`) | Instalada |
| **numba** | 0.65.1 | (presente no ambiente; sem uso ativo no fluxo atual) | Instalada |
| **joblib** | — | Persistência do scaler | Instalada |

## 13. Estrutura do Repositório (relevante)

- `src/main.py` — **ponto de entrada** para extração GLCM+LBP+Gabor (1416, bruto, sem normalização).
- `src/dataset_path.py` — caminhos (dataset, metadados, saídas). Saídas dentro do repo via env vars `TCC_SAIDA_EXTRACAO`/`TCC_SAIDA_AVALIACOES`/`TCC_SAIDA_EXTRACAO_AUDIO` (padrões `dataset_extracao/`, `avaliacoes/`, `extracao_carac_audio/`). Composição CNN fica fora do repo em `/dataset_cnn_comp` (env var `TCC_SAIDA_CNN_COMP`).
- `src/pre_processamento/` — pré-processamento (carregamento, filtros, espectrogramas, janelas, ROI):
  - `helpers.py`, `espectrograma_gen.py`, `segmentacao.py` (ROI), `remocao_ruido_img.py` (legado), `limpeza_janelas.py` (legado), `pre_proc.md`.
- `src/extracao/` — extração de imagens:
  - `glcm.py`, `lbp.py`, `gabor.py`, `agregacao.py`, `extrator.py`, `extracao_lote.py`, `lpq_rlbp.py`, `normalizacao.py` (**legado** — não chamado pelo pipeline).
  - `bsif.py` (com `filtros_bsif/`) — **mantido no repo, porém fora do fluxo atual** (reativável).
- `src/audio_carac/` — extração de características de áudio (150 features):
  - `extracao_audio.py` (ThreadPoolExecutor, legado).
  - `todacpu_extracao_audio.py` (ProcessPoolExecutor, recomendado na VPS).
- `src/classificador/` — classificadores:
  - `separados_classificador.py` (SVM/RF isolados), `svm_rf.py` (Voting SVM+RF), `xg_rf.py` (XGBoost+RF).
  - `svm_chi2.py` (SVM chi² por visão), `svm_chi2_audio.py` (híbrido multimodal).
  - `dados.py` (carregamento, filtering, subsampling), `treino.py` (CV), `avaliacao.py`, `metricas.py`.
- `src/cnn_ponto_ponto/` — cenário 3 (CNN ponto-a-ponto):
  - `gerar_dataset_comp.py` — gera composição RGB (3 canais) como PNG por áudio.
  - `estratificacao.py` — divisão intra-classe 70/15/15 → CSVs (treino/val/test).
  - `dataset_cnn.py` — Dataset PyTorch (treino: random crop + resize 512; val: crop central fixo; teste: 5 janelas empilhadas).
  - `modelo.py` — carrega modelo pré-treinado via `timm.create_model` (convnext_tiny, 3 canais). `num_classes` é **derivado do dataset** (nº real de classes após a estratificação), não fixo em 206.
  - `treino_utils.py` — pesos balanced (inverso da frequência, CrossEntropyLoss) + AdamW + CosineAnnealingLR.
  - `treino_cnn.py` — loop de treino com mixed precision (AMP, `torch.amp`): treina por época + avalia val (F1-macro); salva checkpoint em `avaliacoes/checkpoints_cnn/` só quando o F1-macro melhora.
  - `inferencia.py` — inferência multi-crop no teste: média das probabilidades softmax entre as 5 janelas → classe final; salva avaliação detalhada em `avaliacoes/` (modelo, parâmetros, técnica e CNN usada).
- `src/verificar_caracteristicas.py` — leitor de um `.npz` de características.
- `dataset_extracao/` — saída dos vetores de imagem (`*.npz`).
- `extracao_carac_audio/` — saída dos vetores de áudio (`*.npz`).
- `/dataset_cnn_comp/` — saída das composições RGB (PNGs organizados por rótulo, para CNN). **Fora do repositório** (raiz da VPS).
- `rotulos_cnn/` — CSVs de estratificação intra-classe (treino/val/test.csv) para o cenário CNN.
- `backup_code/pre_processamento_v1/` — versão arquivada do pipeline (somente leitura).

## 14. Status dos módulos legados

- `remocao_ruido_img.py` (remoção de ruído visual, `cv2.imshow` bloqueante) — **não usado** no fluxo atual; mantido como referência.
- `segmentacao.executar_segmentacao` (demo visual baseado em PNG) — **não usado** no fluxo atual; o fluxo usa `segmentar_janelas_np`, `_gerar_mascara_binaria` e `recortar_mascara` em memória.
- `pipeline_lote.py` (batch de soundscapes → `dataset_images/ruido/soundscape`) — **fora do fluxo atual**; os soundscapes não são utilizados por enquanto.
- `limpeza_janelas.py` — legado (classificação de janelas por energia).

## 15. Convenções Importantes

- **Idioma**: código, comentários e documentação em **português do Brasil**.
- **Execução**: rodar os scripts a partir da **raiz do repositório** (os imports `import dataset_path` e `import pre_processamento.*` só resolvem com a raiz no `sys.path`). Python venv em `.venv/bin/python` (Linux) ou `.venv\Scripts\python.exe` (Windows).
- **Taxa de amostragem**: sempre `sr=32000`.
- **Headless**: `main.py` define `helpers.MODO_NAO_BLOQUEANTE = True`; o pipeline atual não abre janelas.
- **Constantes duplicadas**: `SR_PADRAO = 32000` e `TEMPO_PADRAO_AUDIO = 40` existem em `helpers.py` e `espectrograma_gen.py` — manter em sincronia ao alterar.
- **Parâmetros fáceis de alterar**: todos os parâmetros de extração (GLCM/LBP/Gabor), `N_LABELS`, `MAX_WORKERS`, `USAR_GPU` e faixas de dB são constantes no topo dos respectivos arquivos.
- **Sem testes automatizados, linter ou CI**; a verificação é por execução e inspeção dos prints/arquivos gerados.