# Arquitetura — Classificação de espécies por áudio

## Visões (modalidades de entrada)

| # | Visão | Entrada | Descritores | Dim. | Classificador |
|---|---|---|---|---|---|
| 1 | Mel | espectrograma mel-log | LPQ+RLBP | 846 | SVM chi² (AdditiveChi2Sampler + LinearSVC) |
| 2 | Harmônica | separação HPSS (harmônica) | LPQ+RLBP | 846 | SVM chi² |
| 3 | Percussiva | separação HPSS (percussiva) | LPQ+RLBP | 846 | SVM chi² |
| 4 | ROI | mel mascarado (ROI, escala de cinza) | LPQ+RLBP | 846 | SVM chi² |
| 5 | Áudio | .ogg bruto (sem padronização temporal) | MFCC+deltas, centroide, ZCR, RMS, F0, contraste | 150 | XGBoost (GPU) |

> As visões 1–4 usam LPQ+RLBP (3384 features por espectrograma, sem StandardScaler).
> A visão 5 usa 150 features de áudio (com StandardScaler por fold).

## Fluxo do pipeline

```
                          ┌─── Mel ────── LPQ+RLBP ──── SVM chi² ──┐
                          │                                         │
                          ├─── Harmônica ── LPQ+RLBP ──── SVM chi² ──┤─── soft voting (4 imagens) ──┐
                          │                                         │                                │
                          ├─── Percussiva ─ LPQ+RLBP ──── SVM chi² ──┤                                ├─── soft voting final ── predição
                          │                                         │                                │
    .ogg ── pré-processamento ──┤                                    │                                │
                          ├─── ROI ──────── LPQ+RLBP ──── SVM chi² ──┘                                │
                          │                                                                          │
                          └─── Áudio bruto ── MFCC/… (150) ──── XGBoost ─────────────────────────────┘
```

- **Soft voting intermediário** (visões 1–4): média das probabilidades calibradas do SVM chi² por visão.
- **Soft voting final**: média ponderada entre ensemble de imagem (50%) e XGBoost de áudio (50%).

## Classificadores disponíveis

| Script | Descrição | Lê |
|---|---|---|
| `separados_classificador.py` | SVM(RBF) e/ou RF isoladamente | dataset_extracao/ |
| `svm_rf.py` | VotingClassifier (SVM+RF) | dataset_extracao/ |
| `xg_rf.py` | VotingClassifier (XGBoost GPU + RF) | dataset_extracao/ |
| `svm_chi2.py` | SVM chi² por visão + soft voting | dataset_extracao/ (LPQ+RLBP) |
| `svm_chi2_audio.py` | Híbrido: imagem (SVM chi²) + áudio (XGBoost) | dataset_extracao/ + extracao_carac_audio/ |
