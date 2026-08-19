# AGENTS.md

TCC (undergrad thesis) research repo: bird species identification from audio via spectrogram images. Code, comments and docs are in Brazilian Portuguese.

## Environment
- Windows + PowerShell. Python venv lives at `.venv/` (use `.venv\Scripts\python.exe`).
- Run scripts from the **repo root**, never from inside `src/`: `src/main.py` and the `pre_processamento` package use root-relative imports (`import dataset_path`, `import pre_processamento.*`) that only resolve with the root on `sys.path`.
- No tests, linter, CI, or git repo here. There is nothing to "run to verify" beyond executing the script and checking printed output / saved images.

## Data layout
- Audio dataset (`train_audio/`, `train_soundscapes/`, `.ogg` files) is **outside the repo** at `C:\Users\Emanuel Barbosa\Documents\UEM\TCC\dataset`, referenced via hardcoded absolute paths in `src/dataset_path.py`. Never re-derive or assume these paths.
- Kaggle BirdCLEF-style metadata CSVs live in `dataset_caracteristicas/` (`train.csv` keyed by `primary_label` = iNaturalist taxon id).
- Generated spectrogram images are written to `dataset_images/` (`PATH_SAIDA` in `dataset_path.py`).

## Codebase structure
- `src/` - Source code, this is where the code will be mainly writen, read or manipulated.
- `src/main.py` — **centralized pipeline entrypoint**: loads one test audio, pads it, generates spectrograms, applies noise removal, computes the Giannakopoulos global thresholds over the final grayscale image, segments the image into windows and classifies each one (gate + morphology + energy), sharing variables in memory across stages. It is the main flow to run/verify.
- `src/pre_processamento/` — current preprocessing package (visual-only by design; see `pre_proc.md`):
  - `helpers.py` — pad audio to 40 s @ 32 kHz (`_padronizar_tempo_audio`), save/show spectrograms.
  - `espectrograma_gen.py` — butterworth high/low-pass, mel-log spectrogram + HPSS harmonic/percussive.
  - `remocao_ruido_img.py` — median background subtraction + vertical morphology + `bitwise_and` color mask. **Blocks**: uses `cv2.imshow`/`cv2.waitKey(0)` modal windows; not safe for headless/automated runs.
  - `segmentacao.py` — column-sum energy peaks (`np.sum` + `scipy.signal.find_peaks`) over the **color-masked grayscale image** (`helpers._aplicar_mascara_colorida`, so background is zeroed) to define crop windows; `recortar_janelas` returns the crops in memory and `recortar_e_salvar_janelas` saves them to `DIRETORIO_JANELAS` (`dataset_images/teste/janelas`, wiped and rewritten each run); draws boundary lines on that same image. The binary mask is only an intermediate input to the color-mask step. Has a `sys.path` bootstrap at the top, so it runs standalone via `python src/pre_processamento/segmentacao.py` from anywhere. Parameters are module-level constants (`DISTANCIA_PICOS`, `PERCENTUAL_ALTURA`, `PIXELS_ESQ`/`PIXELS_DIR`, `SALVAR_JANELAS`, `CAMINHO_IMAGEM_COLORIDA`). **Blocks** at the end (`cv2.waitKey(0)`).
  - `limpeza_janelas.py` — classifies windows (`classificar_janelas(janelas, L1, L2)`) in 3 steps: **Giannakopoulos gate** (window kept only if mean column energy > L1 AND mean column centroid > L2, else `REMOVIDA_GIANNA` and the flow moves to the next window), then N iterations of vertical morphology (`KERNEL_VERTICAL`, `ITERACOES_MORFOLOGIA`) and finally energy classification (`PERCENTUAL_ENERGIA` × max energy of approved windows) → `MANTIDA`/`REMOVIDA_ENERGIA`. Reads the cropped windows from `DIRETORIO_JANELAS`. Runs standalone (own `sys.path` bootstrap): reconstructs the final grayscale image via `remocao_ruido_img` and computes L1/L2. **Blocks** in `cv2.waitKey(0)` while displaying the labeled windows.
  - `gianna_segmentation.py` — port of the Giannakopoulos audio-segmentation method (`backup_code/pre_processamento_v1/segmentacao_sinal_aud.py`) adapted to images, **classifier-only** (no window cutting): per-column energy (`np.sum`) + frequency centroid (row-weighted mean), bimodal histogram thresholds (Freedman–Diaconis bins + gaussian smoothing + `find_peaks`) and `_equacao_gianna`. `calcular_limiares_globais(img)` computes the global L1/L2 over the whole final grayscale image; `classificar_janela(img, L1, L2)` returns whether a window passes both thresholds. Constants (`SIGMA_HISTOGRAMA`, `CONSTANTE_TRESHOLD`). Guards against empty histograms and zero-division centroids.
- `backup_code/pre_processamento_v1/` — archived older pipeline (incl. Giannakopoulos audio segmentation). Read-only reference; do not edit.
- Constants `SR_PADRAO = 32000`, `TEMPO_PADRAO_AUDIO = 40` are duplicated in `helpers.py` and `espectrograma_gen.py` — keep them in sync when changing.
- Design docs (read before extending): `plano.txt` (3 comparison scenarios: LBP+SVM, CNN-features+SVM, end-to-end CNN), `anotacoes_pratico.txt` (planned VAD windowing via the noise mask), `toaz.info-silence-removal-*.pdf` (silence-removal reference).

## Gotchas
- `requirements_meu.txt` lists `pytorch`, but torch is **not installed** in `.venv` (only librosa 0.11, opencv, scipy, scikit-learn are). CNN scenarios (hybrid/deep) are not runnable yet.
- Always `librosa.load(..., sr=32000)` — the pipeline assumes a fixed 32 kHz sample rate.

## Comunicação e Entrega
- **Explique antes de codar:** descreva em tópicos o que vai implementar, depois gere o código.
- **Código completo:** inclua todos os imports e anotações, pronto para copiar.
- Se eu disser **"apenas código"**, forneça somente o código, sem explicações.

## Github e Versionamento
- Nunca tente subir algo no Github. Apenas se eu disser para enviar.