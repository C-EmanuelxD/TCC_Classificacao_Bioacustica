# Detalhes do Projeto — Identificação de Espécies de Pássaros por Áudio (TCC)

Documento descritivo do repositório, elaborado para transmitir a outras IAs (ou pessoas) o contexto, as técnicas, bibliotecas e o fluxo de dados do projeto.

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

1. **Cenário Clássico**: extração manual de textura (ex.: LBP — Local Binary Pattern) + classificador tradicional (SVM).
2. **Cenário Híbrido**: extração de características profundas via CNN pré-treinada (deep features sem o topo) + classificador tradicional (SVM).
3. **Cenário Profundo**: CNN completa de ponta a ponta (end-to-end, ex.: DenseNet fine-tuned).

Avaliação planejada: **K-fold cross validation** com métricas de classificação.

> **Status atual**: os cenários 2 e 3 **ainda não são executáveis**

## 3. Dados de Entrada

- **Dataset de áudio** (FORA do repositório): `C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset`
  - `train_audio/`: áudios `.ogg` organizados em pastas enumeradas (ex.: `23158/`), cada pasta é uma espécie (taxon id do iNaturalist) e contém vários arquivos `iNat<id>.ogg`.
  - `train_soundscapes/`: gravações contínuas de paisagens sonoras (ambientes naturais sem animal isolado).
  - Estrutura estilo **Kaggle BirdCLEF**.
- **Metadados (dentro do repositório, em `dataset_caracteristicas/`)**:
  - `train.csv`: metadados por áudio — `primary_label` (= iNaturalist taxon id, usado como rótulo/classe), `secondary_labels`, `type`, coordenadas, nomes científico/comum, `filename`, etc.
  - `taxonomy.csv`, `train_soundscapes_labels.csv`, `sample_submission.csv`.
- Os caminhos absolutos do dataset estão **hardcoded** em `src/dataset_path.py`.

## 4. Fluxo do Pipeline (estado atual)

```
Áudio .ogg ──► [1] Carregamento e padronização temporal (40 s @ 32 kHz)
          ──► [2] Filtragem de frequência (Butterworth passa-banda)
          ──► [3] Espectrogramas mel-log + separação HPSS (harmônica/percussiva)
          ──► [4] Salvamento dos espectrogramas como imagens .png
          ──► [5] Remoção de ruído no domínio da imagem (morfologia + mediana)
          ──► [6] Máscara binária + filtragem colorida (bitwise AND)
          ──► (planejado) Segmentação em janelas (VAD) → extração de características → classificação
```

### Etapa 1 — Carregamento e Padronização Temporal (`helpers.py`)
- `librosa.load(..., sr=32000)` — **taxa de amostragem fixa em 32 kHz** (constante `SR_PADRAO`).
- `_padronizar_tempo_audio`: padroniza o áudio em **40 segundos** (`TEMPO_PADRAO_AUDIO`):
  - Se mais longo → corta (`audio[:target_samples]`).
  - Se mais curto → **replica (concatena) o áudio em si mesmo** via `np.tile` até atingir 40 s.

### Etapa 2 — Filtragem de Frequência (`espectrograma_gen.py`)
- Filtros **Butterworth** (ordem 5) com `scipy.signal.butter` + `filtfilt` (zerophase):
  - **Passa-alta** com cutoff em `LIMITE_MIN_FREQ = 300 Hz` (remove ruído de baixa frequência).
  - **Passa-baixa** com cutoff em `LIMITE_MAX_FREQ = 6000 Hz`.

### Etapa 3 — Espectrogramas (`espectrograma_gen.py`, `criar_espectrogramas`)
- **Mel-spectrogram**: `librosa.feature.melspectrogram(n_fft=2048, fmin=0, fmax=16000)`, convertido a escala de dB via `librosa.power_to_db(ref=np.max)` — espectrograma **mel-log**.
- **HPSS** (`librosa.decompose.hpss` sobre a STFT): separação em componentes **harmônica** e **percussiva**, cada uma também convertida em mel-spectrogram em dB.
- Geração e salvamento de 3 imagens: mel-log, harmônica, percussiva (além de uma matriz empilhada RGB dos três).
- Saída gravada como `.png` via `matplotlib.pyplot.savefig` (cmap `magma`, dpi 300) em `dataset_images/` (constante `PATH_SAIDA`).

### Etapa 5/6 — Remoção de Ruído na Imagem (`remocao_ruido_img.py`)
Abordagem **puramente no domínio da imagem** (a entrada é a imagem do espectrograma já salva):
- `remover_fundo_mediana`:
  1. Lê a imagem `mel_spectrograma.png` em tons de cinza.
  2. Subtração de fundo: calcula a **mediana ao longo da frequência** (por linha) e **ao longo do tempo** (por coluna), removendo o "ruído de fundo" estático.
  3. Limiarização (`cv2.threshold`, THRESH_TOZERO) e conversão para `uint8`.
- `remover_ruido_vertical`: **morfologia matemática vertical** — abertura morfológica (`cv2.morphologyEx`, MORPH_OPEN) com kernel vertical 60×1 para estimar o ruído; subtrai do original e aplica threshold.
- `aplicar_mascara_colorida_bitwise`: converte a imagem limpa em **máscara binária** e aplica **AND lógico** (`cv2.bitwise_and`) sobre a imagem colorida original, mantendo apenas os pixels do canto e zerando o fundo. Dilatação 3×3 para conectar regiões.
- ⚠️ **Bloqueante**: usa `cv2.imshow` + `cv2.waitKey(0)` (janelas modais) — não adequado para execução headless/automática.

### Segmentação planejada (anotacoes_pratico.txt)
- Ainda em planejamento. São aceitas recomendações de acordo com fontes **concretas** e consolidadas.

## 5. Bibliotecas Utilizadas

| Biblioteca | Uso | Status |
|---|---|---|
| **librosa 0.11.0** | Carregamento de áudio, STFT, mel-spectrogram, HPSS, características | Instalada |
| **numpy** | Álgebra de vetores/matrizes | Instalada |
| **scipy** | Filtros Butterworth, gaussian_filter1d, find_peaks, histograma | Instalada |
| **opencv-python 4.13** | Morfologia, thresholds, máscaras, exibição | Instalada |
| **matplotlib** | Salvamento/exibição de imagens de espectrograma | Instalada |
| **soundfile** | Leitura/escrita de áudio (`.wav`) | Instalada |
| **scikit-learn 1.9** | Futuros classificadores (SVM) e validação cruzada | Instalada |
| **pytorch** | Futuros cenários CNN (híbrido e end-to-end) | **NÃO instalado** |

## 6. Entradas e Saídas (resumo)

- **Entrada**: arquivos `.ogg` de canto de aves (dataset BirdCLEF fora do repositório).
- **Saídas**: imagens `.png` de espectrograma (mel-log, harmônica, percussiva) e versões com ruído removido, gravadas em `dataset_images/` (`PATH_SAIDA`).
- **Formato interno**: vetores `numpy.ndarray` de áudio (float, sr=32000) e imagens (uint8/float32) trocados entre funções; áudio padronizado em 40 s.

## 7. Estrutura do Repositório

- `src/main.py` — script demo/entrypoint: carrega 1 áudio teste, padroniza, gera espectrogramas e aplica remoção de ruído.
- `src/dataset_path.py` — caminhos absolutos (dataset de áudio, metadados, pasta de saída de imagens).
- `src/pre_processamento/` — pacote atual de pré-processamento (visual):
  - `helpers.py` (padronização temporal, salvar/exibir espectrograma)
  - `espectrograma_gen.py` (filtros + mel-log + HPSS)
  - `remocao_ruido_img.py` (remoção de ruído morfológica)
  - `pre_proc.md` (documentação de design do pré-processamento)
- `backup_code/pre_processamento_v1/` — versão arquivada do pipeline (inclui segmentação de sinal por Giannakopoulos). Referência somente-leitura.
- `dataset_caracteristicas/` — CSVs de metadados (BirdCLEF).
- `dataset_images/` — saída de imagens geradas.
- `plano.txt` — planejamento dos 3 cenários de comparação.
- `anotacoes_pratico.txt` — anotações sobre segmentação VAD planejada.

## 8. Convenções Importantes

- **Idioma**: código, comentários e documentação em **português do Brasil**.
- **Execução**: rodar os scripts a partir da **raiz do repositório** (os imports `import dataset_path` e `import pre_processamento.*` só resolvem com a raiz no `sys.path`). Python venv em `.venv\Scripts\python.exe`.
- **Taxa de amostragem**: sempre `sr=32000`.
- **Constantes duplicadas**: `SR_PADRAO = 32000` e `TEMPO_PADRAO_AUDIO = 40` existem em `helpers.py` e `espectrograma_gen.py` — manter em sincronia ao alterar.
- **Sem testes automatizados, linter ou CI**; a verificação é por execução e inspeção das imagens/prints gerados.