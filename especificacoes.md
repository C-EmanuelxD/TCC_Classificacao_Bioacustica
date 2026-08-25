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

## 2. Escala do problema
- Dataset de áudio: 206 rótulos, **35.549 arquivos `.ogg`**.
- Após filtrar classes com <20 amostras: **35.297 amostras / 170 classes**.
- Vetor de características por amostra: **1416 features (float32)**.
- Matriz `X` em memória: ~**201 MB** (35.549 × 1416 × 4 bytes).

## 3. Paralelismo usado pelo código (o que consome CPU/GPU)
| Etapa | Mecanismo | Núcleos/recursos |
|---|---|---|
| Extração de features | `ThreadPoolExecutor` (multithreading) | `os.cpu_count()` = 8 threads |
| Gabor | `torch conv2d` na **GPU** (`USAR_GPU=True`) | 1 GPU; ~8× mais rápido que CPU |
| Random Forest | `RandomForestClassifier(n_jobs=-1)` | usa todos os núcleos (threads) |
| Validação cruzada (5-fold) | `joblib.Parallel(backend='loky')` | **5 processos simultâneos** |
| Carregamento dos `.npz` | `ThreadPoolExecutor` | threads de I/O |
| SVM (RBF) | libsvm | **single-thread** (não usa mais de 1 núcleo) |

Conclusões:
- **SVM-RBF é single-thread** → é o gargalo dominante; depende de **clock single-core alto**, não de mais núcleos.
- **RF, folds paralelos e extração** escalam com **mais núcleos** (8–16 vCPUs).
- `cv2.cuda` é **indisponível** (opencv-python build CPU-only); GPU é usada apenas via torch.

## 4. Memória (RAM) — ponto crítico
- Carga completa dos vetores: ~201 MB.
- Com **5 folds paralelos**, cada processo treina um RF (200 árvores, `max_depth=None`) que pode ocupar **centenas de MB a ~1 GB** → 5 processos podem exigir **vários GB só de modelos**.
- Na máquina local (16 GB) isso **estourou memória** (MemoryError ao devolver o modelo). Mitigações: reduzir folds simultâneos ou limitar `max_depth`.
- Recomendação: **16 GB no mínimo; 32 GB para rodar os 5 folds paralelos com folga**.

## 5. GPU / CUDA
- Build atual: **torch 2.9.0+cu126 → exige CUDA 12.6**.
- ⚠️ Builds **CUDA 12.8+ / 13.0 removem suporte a Pascal/Maxwell**. A GTX 1050 Ti (Pascal) só funciona com **CUDA ≤ 12.6**.
- Para o **cenário clássico** (LBP/GLCM/Gabor + SVM/RF), GPU é **opcional** — só o Gabor usa; 4 GB bastam.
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
| torch | 2.9.0+cu126 | Gabor GPU + futuros CNN |
| joblib | 1.5.3 | persistência + paralelismo de folds |
| numba | 0.65.1 | presente, sem uso ativo |
| matplotlib / soundfile | — | visualização / E/S |

## 7. Disco
- `train_audio`: **10 GB** (`.ogg`).
- `train_soundscapes`: **5 GB**.
- `dataset_extracao/` (`.npz` gerados): **~434 MB**.
- Recomendação: **≥ 50 GB SSD** (100 GB para folga + futuros datasets).

## 8. Recomendação de VPS (resumo)
- **CPU**: 8–16 vCPUs com **clock alto** (≥ ~3.5 GHz single-core) — por causa do SVM-RBF single-thread.
- **RAM**: **32 GB** (ideal) ou 16 GB se limitar os folds paralelos.
- **GPU**: opcional no cenário clássico; para CNN futuro, NVIDIA com **≥ 8 GB VRAM**, CUDA 12.x.
- **Disco**: 50–100 GB SSD.
- **Observação**: código é Windows/PowerShell (caminhos absolutos em `dataset_path.py`); VPS Linux exigiria adaptar caminhos e shell.