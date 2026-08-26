# AGENTS.md

TCC (undergrad thesis) research repo: species identification from audio via spectrogram images. Code, comments and docs are in Brazilian Portuguese.

## Environment
- Target platform: **Linux (Ubuntu), headless/SSH** (can also run on Windows). Python venv lives at `.venv/` (Linux: use `.venv/bin/python`; Windows: `.venv\Scripts\python.exe`).
- Setup the Linux environment with `bash setup_ubuntu.sh` (system deps + venv + deps + torch).
- Run scripts from the **repo root**, never from inside `src/`: `src/main.py` and the `pre_processamento` package use root-relative imports (`import dataset_path`, `import pre_processamento.*`) that only resolve with the root on `sys.path`.
- No tests, linter, CI, or git repo here. There is nothing to "run to verify" beyond executing the script and checking printed output / saved images.

## Data layout
- Audio dataset (`train_audio/`, `train_soundscapes/`, `.ogg` files) is **outside the repo**. Its root is resolved in `src/dataset_path.py` from the env var `TCC_DATASET_PATH`; fallback: `/workspace/dataset` (VPS) if it exists, else `~/Documents/UEM/TCC/dataset`. Never re-derive or assume these paths.
- Kaggle BirdCLEF-style metadata CSVs live in `dataset_caracteristicas/` (`train.csv` keyed by `primary_label` = iNaturalist taxon id).
- Generated spectrogram images are written to `dataset_images/` (`PATH_SAIDA` in `dataset_path.py`).
- **Saídas de extração e avaliações ficam FORA do repositório**, no disco da VPS: `TCC_SAIDA_EXTRACAO` (padrão `/extracao`) e `TCC_SAIDA_AVALIACOES` (padrão `/avaliacoes`). Antes de rodar, o código verifica se essas pastas são graváveis (`dataset_path.verificar_dirs_saida()`); se não, para com instruções.

## Codebase structure
- `src/` - Source code, this is where the code will be mainly writen, read or manipulated.
- `src/main.py` — pipeline entrypoint: extracts feature vectors from N labels and normalizes them (`N_LABELS` constant; headless).
- `src/pre_processamento/` — current preprocessing package (visual-only by design; see `pre_proc.md`):
  - `helpers.py` — pad audio to 40 s @ 32 kHz (`_padronizar_tempo_audio`), save/show spectrograms.
  - `espectrograma_gen.py` — butterworth high/low-pass, mel-log spectrogram + HPSS harmonic/percussive.
  - `remocao_ruido_img.py` — median background subtraction + vertical morphology + `bitwise_and` color mask. **Blocks**: uses `cv2.imshow`/`cv2.waitKey(0)` modal windows; not safe for headless/automated runs.
  - `segmentacao.py` — column-sum energy peaks (`np.sum` + `scipy.signal.find_peaks`) over the **color-masked grayscale image** (`helpers._aplicar_mascara_colorida`, so background is zeroed) to define crop windows; saves the crops to `DIRETORIO_JANELAS` (`dataset_images/teste/janelas`, wiped and rewritten each run) and draws boundary lines on that same image. The binary mask is only an intermediate input to the color-mask step. Has a `sys.path` bootstrap at the top, so it runs standalone via `python src/pre_processamento/segmentacao.py` from anywhere. Parameters are module-level constants (`DISTANCIA_PICOS`, `PERCENTUAL_ALTURA`, `PIXELS_ESQ`/`PIXELS_DIR`, `SALVAR_JANELAS`, `CAMINHO_IMAGEM_COLORIDA`). **Blocks** at the end (`cv2.waitKey(0)`).
  - `limpeza_janelas.py` — reads the cropped windows from `DIRETORIO_JANELAS` (`dataset_images/teste/janelas`), applies N iterations of vertical morphology (`KERNEL_VERTICAL`, `ITERACOES_MORFOLOGIA`) and classifies each window as MANTIDA/REMOVIDA by energy against a percentual threshold (`PERCENTUAL_ENERGIA` × global max). Runs standalone (own `sys.path` bootstrap). **Blocks** in `cv2.waitKey(0)` while displaying the labeled windows.
- `backup_code/pre_processamento_v1/` — archived older pipeline (incl. Giannakopoulos audio segmentation). Read-only reference; do not edit.
- Constants `SR_PADRAO = 32000`, `TEMPO_PADRAO_AUDIO = 40` are duplicated in `helpers.py` and `espectrograma_gen.py` — keep them in sync when changing.
- Design docs (read before extending): `plano.txt` (3 comparison scenarios: LBP+SVM, CNN-features+SVM, end-to-end CNN), `anotacoes_pratico.txt` (planned VAD windowing via the noise mask), `toaz.info-silence-removal-*.pdf` (silence-removal reference).

## Gotchas
- `requirements.txt` lists the core deps; `torch` is installed separately by `setup_ubuntu.sh` (CPU build by default; switch to CUDA cu126 for the GTX 1050 Ti). CNN scenarios (hybrid/deep) need torch + GPU.
- `helpers.py` auto-detects a headless Linux env (no `DISPLAY`) and sets `MODO_NAO_BLOQUEANTE = True` + matplotlib `Agg`. On Windows it keeps the visual behavior.
- Always `librosa.load(..., sr=32000)` — the pipeline assumes a fixed 32 kHz sample rate.

## Comunicação e Entrega
- **Explique antes de codar:** descreva em tópicos o que vai implementar, depois gere o código.
- **Código completo:** inclua todos os imports e anotações, pronto para copiar.
- Se eu disser **"apenas código"**, forneça somente o código, sem explicações.

## Insight
- Para o **Plan**: Você está planejando para o modelo *Deepseek-v4-Flash*. Otimize susas instruções para que o modelo entenda de forma mais óptima na hora de construir.
- Para o **Build**: Você deve sempre deixar escrito em uma linha como executar o código que pedi. Sempre execute testes simples de compilação, building e run.
- Para qualquer informação extra leia **details.md**