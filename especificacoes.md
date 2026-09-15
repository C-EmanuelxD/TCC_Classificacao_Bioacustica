# Especificações Técnicas — Dimensionamento de Hardware/VPS

Documento de apoio para escolher a máquina/VPS onde rodar o pipeline
(identificação de espécies de aves por espectrograma). Dados medidos no
projeto real (2026).

## 1. Baseline (máquina local atual)
| Item | Valor |
|---|---|
| SO / shell | Windows + PowerShell |
| CPU | Intel Core i7-7700K @ 4.20 GHz — **4 núcleos / 8 threads** |
| RAM | **16 GB** |
| GPU | NVIDIA GTX 1050 Ti (Pascal, compute capability 6.1, **4 GB VRAM**) |
| CUDA build do torch | **2.9.0+cu126 (CUDA 12.6)** |

> **VPS** (RTX A4000, Ampere): build do torch é **2.6.0+cu124** — instalado assim porque o **driver do sistema suporta apenas CUDA 12.4** (sem acesso root p/ atualizar). O requisito `cu126` vale só para a GTX 1050 Ti local (Pascal).

## 2. Escala do problema
- Dataset de áudio: 206 rótulos, **35.549 arquivos `.ogg`**.
- Após filtrar classes com <20 amostras: **35.297 amostras / 170 classes**.
- Vetor de características por amostra: **1416 features (float32)** (GLCM+LBP+Gabor).
- **Vetor alternativo LPQ+RLBP**: **3384 features (float32)** (sem StandardScaler; histogramas normalizados p/ soma 1).
- Matriz `X` em memória: ~**201 MB** (35.549 × 1416 × 4 bytes) — ou ~**480 MB** com o vetor de 3384.

## 3. Paralelismo usado pelo código (o que consome CPU/GPU)
| Etapa | Mecanismo | Núcleos/recursos |
|---|---|---|
| Extração de features | `ThreadPoolExecutor` (multithreading) | `os.cpu_count()` = 8 threads |
| Gabor | `torch conv2d` na **GPU** (`USAR_GPU=True`) | 1 GPU; ~8× mais rápido que CPU |
| **LPQ + RLBP** (extração alternativa) | **GPU**: `torch conv2d` batcheado (kernels pré-computados) | ~3 s/áudio na GTX 1050 Ti (vs ~17 s só CPU) |
| Random Forest | `RandomForestClassifier(n_jobs=3)` | 3 threads/fold (5 folds × 3 = 15) |
| Validação cruzada (5-fold) | `joblib.Parallel(backend='loky')` | **5 processos simultâneos** |
| Carregamento dos `.npz` | `ThreadPoolExecutor` | threads de I/O |
| SVM (RBF) | libsvm | **single-thread** (não usa mais de 1 núcleo) |

Conclusões:
- **SVM-RBF é single-thread** → é o gargalo dominante; depende de **clock single-core alto**, não de mais núcleos.
- **RF, folds paralelos e extração** escalam com **mais núcleos** (8–16 vCPUs).
- `cv2.cuda` é **indisponível** (opencv-python build CPU-only); GPU é usada apenas via torch.

## 4. Memória (RAM) — ponto crítico
- Carga completa dos vetores: ~201 MB.
- Com **5 folds paralelos**, cada processo treina um RF (200 árvores, `max_depth=30`, `min_samples_leaf=10`) que ocupa **centenas de MB** → 5 processos exigem **alguns GB**.
- O RF foi ajustado para caber em VPS (antes estourava memória: árvores sem limite de profundidade + serialização do modelo). Correções: `min_samples_leaf=10`, `max_depth=30`, `RF_N_JOBS=3`, e o CV devolve só `feature_importances_` (não o modelo).
- Recomendação: **16 GB no mínimo; 32 GB para rodar os 5 folds paralelos com folga**.

## 5. GPU / CUDA
- **Local (GTX 1050 Ti, Pascal):** build **torch 2.9.0+cu126 → exige CUDA 12.6**.
- **VPS (RTX A4000, Ampere):** build **torch 2.6.0+cu124** — casado com o driver do sistema (CUDA 12.4, sem root p/ atualizar). Validado: `torch.cuda.is_available() = True`, `device=cuda:0`.
- ⚠️ Builds **CUDA 12.8+ / 13.0 removem suporte a Pascal/Maxwell**. A GTX 1050 Ti (Pascal) só funciona com **CUDA ≤ 12.6**. (Ampere da VPS não sofre essa restrição.)
- Para o **cenário clássico** (LBP/GLCM/Gabor + SVM/RF), GPU é **opcional** (só o Gabor usa); 4 GB bastam.
- Na **VPS atual** (RTX A4000, 16 GB VRAM, 66 GB RAM), o Gabor e o treino CNN rodam na GPU.
- Para **cenários futuros CNN** (DenseNet fine-tuned / deep features), recomendável GPU NVIDIA com **≥ 8 GB VRAM** e CUDA 12.x.

## 6. Dependências (versões instaladas)
| Biblioteca | Versão | Uso |
|---|---|---|
| librosa | 0.11.0 | carregamento/STFT/mel/HPSS |
| numpy | 2.4.6 | vetores/matrizes |
| scipy | 1.17.1 | filtros Butterworth |
| scikit-learn | 1.9.0 | StandardScaler, SVC, RandomForest, LabelEncoder, StratifiedKFold |
| scikit-image | 0.26.0 | GLCM, LBP |
| opencv-python | 4.13.0.92 | kernels Gabor (build CPU-only) |
| torch | 2.9.0+cu126 (local) / 2.6.0+cu124 (VPS) | Gabor na GPU + CNN (ponto-a-ponto) |
| joblib | 1.5.3 | persistência + paralelismo de folds |
| numba | 0.65.1 | presente, sem uso ativo |
| matplotlib / soundfile | — | visualização / E/S |

## 7. Disco
- `train_audio`: **10 GB** (`.ogg`).
- `train_soundscapes`: **5 GB**.
- `PATH_SAIDA_EXTRACAO` (`dataset_extracao/`, dentro do repo): ~**434 MB** de `.npz` (vetores de 1416 features).
- Recomendação: **≥ 50 GB SSD** (100 GB para folga + futuros datasets).

## 8. Recomendação de VPS (resumo)
- **CPU**: 8–16 vCPUs com **clock alto** (≥ ~3.5 GHz single-core) — por causa do SVM-RBF single-thread.
- **RAM**: **32 GB** (ideal) ou 16 GB se limitar os folds paralelos.
- **GPU**: opcional no cenário clássico; para CNN futuro, NVIDIA com **≥ 8 GB VRAM**, CUDA 12.x.
- **Disco**: 50–100 GB SSD.
- **Observação**: o projeto roda no **Linux (Ubuntu, headless)** via `setup_ubuntu.sh`; também funciona no Windows (caminhos via env var `TCC_DATASET_PATH` em `dataset_path.py`; fallback `~/dataset`).