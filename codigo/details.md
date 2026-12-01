# Detalhes do Projeto — Identificação de Espécies por Áudio (Bioacústica, TCC)

Documento descritivo do repositório, elaborado para transmitir a outras IAs (ou pessoas) o contexto, as técnicas, bibliotecas e o fluxo de dados do projeto. Inclui todos os parâmetros dos métodos utilizados.

## 1. Visão Geral

Este é um projeto de **Trabalho de Conclusão de Curso (TCC)** em computação cujo objetivo é **identificar automaticamente espécies animais (majoritariamente aves, além de anfíbios, mamíferos e insetos) a partir de gravações de áudio**, utilizando uma abordagem **visual**: o áudio é transformado em imagens de espectrograma e, sobre essas imagens, são aplicadas técnicas de processamento de imagem para isolamento do canto, seguido de extração de características e classificação.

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

> **Status atual**: o cenário 1 está **implementado** — extração de imagens (GLCM+LBP+Gabor → 1416 features; LPQ+RLBP → 3384 features por espectrograma) e de áudio (MFCC+ZCR+RMS+F0+contraste → 150 features). Classificadores: SVM(RBF), RF, SVM+RF, XGBoost+RF, SVM chi² por visão, e híbrido multimodal SVM chi² + XGBoost. O cenário 2 (**híbrido**) está **implementado**: deep features da CNN sem o topo (`convnext_base`, 1024 features/janela × 3 estatísticas = 3072; ImageNet congelado = H1, fine-tuned no fold = H2) + `LinearSVC` balanceado (`extrair_deep_features.py` + `classificador/cnn_hibrido/cnn_svm.py`). O cenário 3 (**CNN ponto-a-ponto**, `convnext_base`) está implementado em `src/cnn_ponto_ponto/`. A comparação final usa o **protocolo unificado de 5 folds** (§2.1) — os resultados antigos em `avaliacoes/avaliacao_*` usam protocolos/classes diferentes e **não são comparáveis entre si**.

## 2.1 Protocolo de avaliação unificado (análise comparativa)

Todos os cenários são avaliados nos **mesmos 5 folds**, com as **mesmas classes e amostras** — condição para comparar os números e aplicar testes pareados.

- **Folds**: `python src/cnn_ponto_ponto/gerar_folds.py` → `rotulos_cv/` (`todos.csv`, `folds.csv`, `fold_<k>/{treino,val,teste}.csv`). `StratifiedKFold(5, seed=42)`; classes com < 20 amostras removidas (**170 classes**, todas as 5 classes taxonômicas: aves, anfíbios, mamíferos, insetos); `rotulo_id` contíguo 0..169. Interseção: só amostras com PNG **e** `.npz` em `dataset_extracao_glcm/` e `dataset_extracao_lpq/`. **Rode depois das extrações.**
- **Equidade**: todos os modelos treinam em `fold_<k>/treino.csv` (≈72%) e testam em `fold_<k>/teste.csv` (20%). Só a CNN usa `val.csv` (≈8%) — para escolher o checkpoint.
- **Modelos** (IDs em `avaliacoes/cv/<ID>/fold_<k>/`, cada um com `resumo.txt`, `metricas.json`, `predicoes.csv`):

| ID | Cenário | Modelo | Comando (por fold) |
|---|---|---|---|
| B0_maioria / B0_estratificado | Baseline | `DummyClassifier` | gerado pelo `comparar.py` |
| C1 | Clássico | GLCM+LBP+Gabor (1416) + XGB+RF | `TCC_SAIDA_EXTRACAO=dataset_extracao_glcm python src/classificador/xg_rf.py --fold k` |
| C2 (+ C2_mel/_harmonic/_percussive/_roi) | Clássico (+ ablação por visão) | LPQ+RLBP (3384) + SVM χ² soft voting | `TCC_SAIDA_EXTRACAO=dataset_extracao_lpq python src/classificador/svm_chi2.py --fold k` |
| H1 | Híbrido | `convnext_base` ImageNet congelado (3072) + LinearSVC | `python src/classificador/cnn_hibrido/cnn_svm.py --fold k --id H1 --deep-dir deep_extracao_base` |
| H2 | Híbrido | `convnext_base` **fine-tuned no fold k** (3072) + LinearSVC | `python src/cnn_ponto_ponto/extrair_deep_features.py --checkpoint avaliacoes/checkpoints_cnn/fold_k/melhor_modelo_f1.pt --saida deep_extracao_ft/fold_k` e `cnn_svm.py --fold k --id H2 --deep-dir deep_extracao_ft/fold_k` |
| E1 | Ponta-a-ponta | `convnext_base` fine-tuned, multi-crop | `python src/cnn_ponto_ponto/treino_cnn.py --fold k` e `python src/cnn_ponto_ponto/inferencia.py --fold k` |

- **Consolidação**: `python src/comparacao/comparar.py` → `avaliacoes/comparacao/`: `tabela_final.{csv,md}` (acurácia, **F1-macro = métrica principal**, recall-macro, top-5: média ± desvio nos folds; IC95% bootstrap do OOF; tempo de treino/inferência por fold e custo total — o H2 soma o treino do E1, do qual reaproveita a CNN), `mcnemar.csv` (McNemar exato pareado + Holm — compara **acurácia**), `f1_pareado.csv` (bootstrap pareado do ΔF1-macro + IC95% + Holm — compara a **métrica principal**), `f1_por_taxon.csv` (Aves × não-Aves), `f1_por_modelo.png`.
- **H2 sem vazamento**: no fold k, as features vêm do checkpoint treinado no fold k (que nunca viu `fold_k/teste.csv`).
- **Limitação**: a divisão é por arquivo, não por autor/local de gravação (`author` existe no `train.csv`) — gravações do mesmo autor podem cair em treino e teste, deixando os números otimistas para todos os cenários igualmente. Trabalho futuro: `StratifiedGroupKFold` por `author`.
- **Teste de fumaça** (10 classes, pastas isoladas): `TCC_ROTULOS_CV=rotulos_cv_debug TCC_SAIDA_AVALIACOES=avaliacoes_debug` + `gerar_folds.py --n-labels 10 --saida rotulos_cv_debug`, depois os comandos acima com `--fold 0`.

### Ordem de execução (VPS)

Rodar da raiz do repositório, nesta ordem. Cada linha diz o que o comando gera e para que serve.

> **Extrações clássicas (passos 1–2): CPU x GPU e tempo.** Só uma parte usa a GPU (Gabor no passo 1; LPQ+RLBP no passo 2, via torch). O gargalo é CPU: carregar o áudio, Butterworth, STFT/HPSS/mel (librosa) e GLCM/LBP (scikit-image), em `ThreadPoolExecutor` com no máximo 16 threads. Medido no PC local: ~1,6 s/áudio com 8 threads → **~16 h por extração** (35.549 áudios). Na VPS ainda não há medição; expectativa ~5–10 h cada. **Meça antes** com um piloto (10 labels ≈ 146 áudios, pasta separada):
> `TCC_SAIDA_EXTRACAO=dataset_extracao_piloto python src/main.py --n-labels 10`
> e leia a linha final `média X s/áudio` → tempo total ≈ X × 35.549 s. Idem para `src/extracao/lpq_rlbp.py --n-labels 10`. Os `.npz` GLCM antigos (`dataset_extracao/`, visão `mascara`, sem `TAPER_SEG`) **não servem**: re-extrair.

**Etapas únicas (rodar uma vez):**

| # | Comando | O que gera / salva | Para que serve | Conferir |
|---|---|---|---|---|
| 0 | `python src/cnn_ponto_ponto/gerar_dataset_comp.py` | `/workspace/dataset/dataset_cnn_comp/<rotulo>/<stem>.png` (composição RGB mel/harmônica/percussiva, 1 por áudio) e, **no fim**, `rotulos_cnn/{treino,val,test}.csv` | Entrada da **CNN (E1)** e do **híbrido (H1/H2)**; o `rotulos_cnn/` é a fonte da lista de amostras do `gerar_folds.py` | 206 pastas e 35.549 PNGs; `rotulos_cnn/` existe. Se cair no meio, faltam as **últimas labels** (ordem alfabética) e o `rotulos_cnn/` — veja a nota abaixo |
| 1 | `TCC_SAIDA_EXTRACAO=dataset_extracao_glcm python src/main.py` | `dataset_extracao_glcm/<rotulo>_<stem>.npz` (1 por áudio, vetor 1416) | Entrada do **C1** | ~35,5 mil arquivos |
| 2 | `TCC_SAIDA_EXTRACAO=dataset_extracao_lpq python src/extracao/lpq_rlbp.py` | `dataset_extracao_lpq/*.npz` (vetor 3384). **Apaga a pasta antes** | Entrada do **C2** e da ablação por visão | ~35,5 mil arquivos |
| 3 | `python src/cnn_ponto_ponto/gerar_folds.py` | `rotulos_cv/todos.csv`, `folds.csv`, `fold_<k>/{treino,val,teste}.csv`; imprime as contagens por fold | Garante **as mesmas amostras, classes e folds** para todos os modelos (base dos testes pareados). **Para com erro** se faltar PNG (listando as labels e o comando para gerá-las); `--ignorar-png-faltantes` descarta essas amostras | `Fonte: rotulos_cnn/*.csv`, "PNGs: todas as … amostras têm imagem", "OK: 5 testes disjuntos…" e 170 classes |
| 4 | `python src/cnn_ponto_ponto/extrair_deep_features.py` | `deep_extracao_base/*.npz` (vetor 3072, ImageNet congelado) | Entrada do **H1** (uma vez só: não depende do fold) | `features/janela=1024` no log |

**Laço por fold (k = 0..4):**

| # | Comando | O que gera / salva | Para que serve |
|---|---|---|---|
| 5 | `TCC_SAIDA_EXTRACAO=dataset_extracao_glcm python src/classificador/xg_rf.py --fold $k` | `avaliacoes/cv/C1/fold_k/` → `resumo.txt`, `metricas.json`, `predicoes.csv`; acurácia/F1 no terminal | Resultado do **clássico GLCM+LBP+Gabor** |
| 6 | `TCC_SAIDA_EXTRACAO=dataset_extracao_lpq python src/classificador/svm_chi2.py --fold $k` | `avaliacoes/cv/C2/fold_k/` + `cv/C2_mel`, `C2_harmonic`, `C2_percussive`, `C2_roi` | **Clássico LPQ+RLBP** e a **ablação por visão** (justifica as 4 visões + soft voting) |
| 7 | `python src/classificador/cnn_hibrido/cnn_svm.py --fold $k --id H1 --deep-dir deep_extracao_base` | `avaliacoes/cv/H1/fold_k/` | **Híbrido com features genéricas** (ImageNet) |
| 8 | `python src/cnn_ponto_ponto/treino_cnn.py --fold $k` | `avaliacoes/checkpoints_cnn/fold_k/melhor_modelo_f1.pt` (~1 GB: pesos + otimizador da convnext_base) e `historico.csv` (loss/acurácia/F1 de validação e tempo por época) | Modelo treinado do fold (usado em 9 e 10) + **curva de aprendizado** para o texto; a soma dos tempos é o custo de treino da CNN |
| 9 | `python src/cnn_ponto_ponto/inferencia.py --fold $k` | `avaliacoes/cv/E1/fold_k/` (registra também a época escolhida e o F1 de validação) | Resultado da **CNN ponta-a-ponta** |
| 10 | `python src/cnn_ponto_ponto/extrair_deep_features.py --checkpoint avaliacoes/checkpoints_cnn/fold_$k/melhor_modelo_f1.pt --saida deep_extracao_ft/fold_$k` | `deep_extracao_ft/fold_k/*.npz` (vetor 3072, ~35 mil arquivos por fold) | Features **adaptadas ao domínio** para o H2, sem vazamento (checkpoint do próprio fold) |
| 11 | `python src/classificador/cnn_hibrido/cnn_svm.py --fold $k --id H2 --deep-dir deep_extracao_ft/fold_$k` | `avaliacoes/cv/H2/fold_k/` | **Híbrido com features fine-tuned**: separa o ganho do ajuste fino do efeito do classificador final |

**Etapa final:**

| # | Comando | O que gera / salva | Para que serve |
|---|---|---|---|
| 12 | `python src/comparacao/comparar.py` | `avaliacoes/cv/B0_maioria/` e `B0_estratificado/` (baselines) + `avaliacoes/comparacao/`: `tabela_final.md` (pronta para colar no TCC), `tabela_final.csv`, `mcnemar.csv`, `f1_pareado.csv`, `f1_por_taxon.csv`, `f1_por_modelo.png` | **A resposta da análise comparativa**: média ± desvio, IC95%, top-5, custo (por fold e total), significância pareada (McNemar + Holm na acurácia; bootstrap pareado + Holm no F1-macro), Aves × não-Aves e a figura |
| 13 | `python src/comparacao/graficos_monografia.py` | `avaliacoes/comparacao/monografia/`: `resumo_dataset.md`, `distribuicao_classes.{png,csv}`, `curvas_treino_e1.png`, `f1_por_fold.png`, `f1_por_classe.csv`, `f1_vs_amostras.png`, `melhores_piores_e1.md`, `confusao_e1.png`, `pares_confundidos_e1.md`, `custo_vs_f1.png`, `delta_f1_pareado.png`, `vazamento_autor.{md,csv}`, `complementaridade.md` | **Material da monografia**: dataset/desbalanceamento, convergência do E1, estabilidade entre folds, efeito das classes raras, erros do melhor modelo, custo × desempenho, ΔF1 pareado, limitação por autor da gravação e complementaridade entre modelos. Só lê saídas existentes (não precisa de `rotulos_cv/`) |
| 14 | `python src/soundscapes/gerar_soundscapes.py` | `<PATH_SAIDA_SOUNDSCAPES>/<stem>/<início_s>.png` (padrão `/workspace/dataset/dataset_soundscapes_comp`) + `rotulos_soundscapes/todos.csv` | Imagens dos 739 trechos rotulados de 5 s, pelo mesmo pipeline do treino. Remove as linhas duplicadas do CSV de rótulos (1478 → 739) |
| 15 | `python src/soundscapes/avaliar_soundscapes.py` | `avaliacoes/soundscapes/`: `resumo.md`, `auc_por_especie.{csv,png}`, `probs_fold_k.npy` | **Cenário real**: AUC-ROC do E1 (treinado só em `train_audio`) nos soundscapes, sem treino novo. Usa os 5 checkpoints; precisa de `rotulos_cv/todos.csv`. Só 35 das 75 espécies dos soundscapes existem no modelo |
| 16 | `python src/soundscapes/avaliar_focais.py` | `avaliacoes/auc_focal/`: `resumo.md`, `auc_por_especie.csv`, `probs_fold_k.npy`, `y_true_fold_k.npy` | **Referência**: AUC-ROC do E1 nos áudios focais (cada fold no checkpoint que não o viu), sem treino novo (~93 s por fold). Com o passo 15 feito, compara focal × soundscape nas mesmas espécies; se rodar antes, rode de novo depois |
| 17 | `python src/aumento/gerar_aumentados.py` | `<PATH_SAIDA_AUMENTADOS>/audio/<rotulo>/<stem>__aug<NN>.{flac,json}`, `<PATH_SAIDA_AUMENTADOS>/png/<rotulo>/<stem>__aug<NN>.png` (padrão `/workspace/dataset/dataset_aumentado`) + `rotulos_aumentados/catalogo.csv`, `resumo.md` | **Preparação para as 206 classes**: 1.479 variações em 52 classes (até 50 áudios por classe, no máximo 10 por original), com receitas A (pitch, filtro, deslocamento), B (fundo de campo) e A+B. Os 66 soundscapes rotulados ficam fora do banco de ruído. Use `--amostras 12` para conferir antes e `--dry-run` para só planejar |
| 18 | `python src/cnn_ponto_ponto/gerar_folds_206.py` | `rotulos_cv_206/`: `todos.csv`, `folds.csv`, `fold_k/{treino,val,teste}.csv` (com a coluna `aumentado`) | **Folds do E206**: as 170 classes copiam os folds de `rotulos_cv/` (testes idênticos ao E1); as 36 novas entram em rodízio, e as 4 com 1 áudio ficam sempre no treino. Variações só no treino, e só se a `origem` também estiver |
| 19 | `export TCC_ROTULOS_CV=rotulos_cv_206 TCC_SAIDA_AVALIACOES=avaliacoes_206`, depois, para cada fold, `python src/cnn_ponto_ponto/treino_cnn.py --fold $k` e `python src/cnn_ponto_ponto/inferencia.py --fold $k --id E206` | `avaliacoes_206/checkpoints_cnn/fold_k/`, `avaliacoes_206/cv/E206/fold_k/` | **Treino do E206**, com os hiperparâmetros do E1 (~2 h por fold). As variáveis mantêm `rotulos_cv/` e `avaliacoes/` intactos. Comece pelo fold 0 e confira `Classes: 206` no log |
| 20 | `python src/comparacao/comparar_206.py` (com as mesmas variáveis) | `avaliacoes_206/comparacao_206/`: `resumo.md`, `f1_por_classe.csv` | **E206 × E1**: F1 nas 202 classes com teste, ΔF1 pareado nas mesmas 170 classes e amostras, e F1 por faixa de áudios. O `avaliar_soundscapes.py` também funciona com essas variáveis |
| 21 | `python src/comparacao/comparar_soundscapes_206.py` | `avaliacoes_206/folds_completos/comparacao_soundscapes/`: `resumo.md`, `auc_por_especie.csv` | **E206 × E1 nos soundscapes**: AUC pareado, sorteando arquivos, com Holm. Roda sem GPU, a partir dos `probs_fold_*.npy` |
| 22 | `python src/soundscapes/pos_processar_soundscapes.py` | `avaliacoes_206/folds_completos/pos_processamento/`: `resumo.md`, `auc_por_especie.csv`, `divisao_arquivos.csv` | **Pontuações sem treino**: atual, CLR (log da probabilidade recentrado por trecho) e CLR + máximo da espécie no arquivo. Roda sem GPU e fixa a divisão dos arquivos em desenvolvimento e teste |
| 23 | `python src/soundscapes/inferir_logits_soundscapes.py` (com as variáveis do modelo), depois `python src/soundscapes/pos_processar_soundscapes.py --logits <TCC_SAIDA_AVALIACOES>/soundscapes_logits --dir-saida <pasta>` | `<TCC_SAIDA_AVALIACOES>/soundscapes_logits/logits_fold_k_n<janelas>_f<fração>.npy` e `<pasta>/resumo_logits.md` | **Logits e janelas de inferência**: escolhe a configuração só em desenvolvimento, com ganho mínimo de 0,01, e depois lê o teste. Em modelos com BCE, use `--multirrotulo` no segundo comando |
| 24 | `python src/soundscapes/gerar_fundos_campo.py` | `<PATH_SAIDA_FUNDOS>/*.png` (padrão `/workspace/dataset/dataset_fundos_campo`) | **Fundos do treino voltado ao campo**: trechos de 5 s de soundscapes sem rótulo |
| 25 | `export TCC_ROTULOS_CV=rotulos_cv_206 TCC_SAIDA_AVALIACOES=avaliacoes_206_campo`, depois `python src/cnn_ponto_ponto/treino_cnn.py --fold 0 --multirrotulo --mistura --fundo-campo` e `python src/cnn_ponto_ponto/inferencia.py --fold 0 --id E206` | `avaliacoes_206_campo/checkpoints_cnn/fold_k/`, `avaliacoes_206_campo/cv/E206/fold_k/` | **E206_campo**: treino multirrótulo, mistura de áudios e fundo de campo em todas as classes. O `--id E206` mantém a pasta lida pelo `comparar_206.py`. Nos soundscapes, use o passo 23 com `--multirrotulo`: o `avaliar_soundscapes.py` aplica softmax |

- **Não use o F1 do `metricas.json` do E206**: ele conta como 0 as classes sem teste naquele fold. O número válido é o do `comparar_206.py`.
- **Separar os efeitos do E206**: ele muda classes e aumento ao mesmo tempo. Para separar, use `gerar_folds_206.py --sem-aumento --saida rotulos_cv_206_sem` e treine com `TCC_ROTULOS_CV=rotulos_cv_206_sem TCC_SAIDA_AVALIACOES=avaliacoes_206_sem`.

- **Vazamento nos áudios aumentados**: a coluna `origem` do `catalogo.csv` indica o original de cada variação. Uma variação só pode entrar no **treino** de um fold em que `origem` esteja no treino; validação e teste usam só áudios originais.
- **Limitação do banco de ruído**: ele exclui os arquivos rotulados, mas pode ter arquivos dos mesmos locais (o script imprime quantos). Declare isso ao comparar o AUC em campo.

- **Arquivos de cada modelo/fold**: `resumo.txt` (leitura humana), `metricas.json` (métricas + parâmetros + tempos de treino/inferência) e `predicoes.csv` (uma linha por amostra: classe real, predita e top-5 — base do McNemar).
- **Disco**: checkpoints ~1 GB × 5; `deep_extracao_ft/` ~5 × centenas de MB. Dá para apagar `deep_extracao_ft/fold_k` depois que o passo 11 daquele fold rodar.
- **Retomada**: cada fold é independente; se algo cair, rode de novo só aquele passo/fold (a pasta `cv/<ID>/fold_k/` é sobrescrita). O `comparar.py` pode rodar a qualquer momento: modelos incompletos aparecem com aviso e ficam fora do McNemar.
- **Desvio e McNemar só valem com os 5 folds**: com 1 fold a `tabela_final.md` mostra `± —` (coluna `Folds`) e o `mcnemar.csv` só compara modelos com OOF completo.
- **McNemar × F1 pareado**: o McNemar mede acerto/erro (acurácia) e pode discordar do F1-macro — ex.: C2 × H1 empatam na acurácia (p = 0,53), mas o H1 tem F1 maior (SVM com class_weight balanced favorece classes raras). Para afirmar diferença no F1-macro, use o `f1_pareado.csv` (mesmas reamostragens bootstrap em todos os modelos; p pela aproximação normal Δ/desvio bootstrap).
- **Avisos do SVM na GPU (H1/H2)**: "classes sem atingir a tolerância" com `GPU_MAX_ITER=5000` é esperado. Sensibilidade testada no fold 4 do H1: liblinear 0,3161 · GPU 5000 it 0,3138 · GPU 15000 it 0,3099 — diferença desprezível.
- **Val × teste do E1**: o F1 de validação (~0,69) é menor que o de teste (~0,79) porque a validação usa 1 recorte central e o teste usa multi-crop (5 janelas). Nas 30 épocas a curva de validação estabiliza.
- **SVM de H1/H2 (passos 7 e 11)**: `SVM_BACKEND = 'gpu'` em `cnn_svm.py` resolve **o mesmo objetivo do `LinearSVC`** (L2 + hinge², bias penalizado, `class_weight='balanced'`, C=1, mesmo critério de parada do liblinear com `tol=1e-4`) por L-BFGS em PyTorch, com as 170 classes do OvR de uma vez. Testado contra o liblinear: mesmo valor do objetivo e ≥99,8% das predições iguais (as diferenças são empates numéricos). O liblinear levava ~29 h (H1) e ~22 h (H2) por fold na VPS; `SVM_BACKEND = 'liblinear'` volta a ele (OvR em `N_JOBS_SVM` processos). Refaça H1/H2 do fold 4 para a coluna de custo ficar coerente.

- **Passo 0 interrompido** (faltam PNGs e/ou `rotulos_cnn/`): não precisa refazer tudo. Gere só as labels que faltam e depois a estratificação:
  `python -c "import sys; sys.path.insert(0,'src'); import pre_processamento.helpers as h; h.MODO_NAO_BLOQUEANTE=True; from cnn_ponto_ponto.gerar_dataset_comp import processar_labels; processar_labels(['yeofly1'])"`
  `python src/cnn_ponto_ponto/estratificacao.py`
  Se os folds já tinham sido gerados sem os PNGs, apague `rotulos_cv/` e `avaliacoes/cv/` e rode de novo a partir do passo 3.

Bloco completo para copiar e colar:

```bash
python src/cnn_ponto_ponto/gerar_dataset_comp.py              # PNGs + rotulos_cnn/
TCC_SAIDA_EXTRACAO=dataset_extracao_glcm python src/main.py
TCC_SAIDA_EXTRACAO=dataset_extracao_lpq  python src/extracao/lpq_rlbp.py
python src/cnn_ponto_ponto/gerar_folds.py
python src/cnn_ponto_ponto/extrair_deep_features.py          # H1 -> deep_extracao_base/
for k in 0 1 2 3 4; do
  TCC_SAIDA_EXTRACAO=dataset_extracao_glcm python src/classificador/xg_rf.py --fold $k
  TCC_SAIDA_EXTRACAO=dataset_extracao_lpq  python src/classificador/svm_chi2.py --fold $k
  python src/classificador/cnn_hibrido/cnn_svm.py --fold $k --id H1 --deep-dir deep_extracao_base
  python src/cnn_ponto_ponto/treino_cnn.py --fold $k
  python src/cnn_ponto_ponto/inferencia.py --fold $k
  python src/cnn_ponto_ponto/extrair_deep_features.py --checkpoint avaliacoes/checkpoints_cnn/fold_$k/melhor_modelo_f1.pt --saida deep_extracao_ft/fold_$k
  python src/classificador/cnn_hibrido/cnn_svm.py --fold $k --id H2 --deep-dir deep_extracao_ft/fold_$k
done
python src/comparacao/comparar.py
python src/comparacao/graficos_monografia.py
```

> Gargalo: E1 (`convnext_base`, 30 épocas) — estimado ~2–3 h/fold na RTX A4000 (~3× o `convnext_tiny` medido em ~100 s/época); conferir VRAM no 1º fold (`BATCH_SIZE=64`, `GRAD_CHECKPOINTING=True`).

## 2.2 Protocolo Site-22 (TCC v2, `src/tcc_v2/`)

O protocolo b do TCC v2 avalia em **soundscape**: são as 262 janelas LSS fora do site S22
(26 arquivos, 61 classes com positivo), com AUC-ROC macro e IC95% por bootstrap de arquivos. É o
mesmo protocolo da replicação do vencedor (`lider_comp/`). O 5-fold focal (§2.1) continua valendo
para H3, C5s e CP.

**Regras:**
- Nada é escolhido nas 262 janelas.
- Os hiperparâmetros (W do LSS, N do PL, n do PCA, w da fusão tardia) são escolhidos só em
  **dev**: OOF por arquivo, com `GroupKFold(5)`, nas 477 janelas `valid=False` do S22.
- O prior de site usa só o LSS de treino.

**Variáveis de ambiente** (todas opcionais na VPS, onde o `dataset_path.py` acha a pasta irmã
`../lider_comp` sozinho): `TCC_LIDER_PATH`, `TCC_LIDER_SAIDAS` e `TCC_SAIDA_V2` (padrão
`avaliacoes_v2/`).

**Unidade:** o `inicio` dos caches e PLs do lider está em amostras a 32 kHz. O `dados_v2.py`
converte para segundos.

| # | Comando (raiz do repo) | Gera | Para quê |
|---|---|---|---|
| 1 | `python src/tcc_v2/dados_v2.py --resumo` | — | sanidade: 152.198 / 739 / 127.104 janelas, 262 válidas |
| 2 | `python src/tcc_v2/avaliar_site22.py --perch-nativo` | `avaliacoes_v2/perch_nativo*/` | sanidade do avaliador: ≈ 0,911 nas 203 (deu 0,9121) |
| 3 | `python src/tcc_v2/pos_proc_v2.py --importar-e1 --importar-e206` | `avaliacoes_v2/E1*`, `E206*` | modelos antigos no protocolo b (bruto, `_pp`, `_pp_perch`) |
| 4 | `python src/tcc_v2/h_perch.py --protocolo site22 --perda {logistica,hinge2}` | `avaliacoes_v2/H3_{log,svm}*` | H3: Perch + linear |
| 5 | `python src/tcc_v2/h_perch.py --protocolo focal --perda ...` | `avaliacoes/cv/H3_*/fold_k/` | H3 no 5-fold focal |
| 6 | `python src/tcc_v2/h_perch.py --dev --perda ...` | `avaliacoes_v2/H8_dev_*.csv`, `H8_*` | escolhe W e N em dev e roda o H8 |
| 7 | `python src/tcc_v2/textura_5s.py --conjunto {focal,lss,uss}` (piloto: `--n-labels 10`) | `dataset_extracao/textura_5s/*.npz` | textura LPQ+RLBP em 5 s, banda cheia, 4 faixas (1128) |
| 8 | `python src/tcc_v2/c_perch.py --variante {C5s,CP_precoce,CP_tardio} --perda ...` | `avaliacoes_v2/C5s_*`, `CP_*` | cenário C sozinho e com o Perch |
| 9 | `python src/tcc_v2/tabela_v2.py` | `avaliacoes_v2/tabela_monografia.md` | tabela única + diferenças pareadas |

Detalhes, limitações e decisões: `INSTRUCOES_VPS_tcc_v2.md` §6 e o docstring de cada script.

Resultados na VPS em 07/11/2026 (AUC nas 203 classes, com pós + fusão Perch; detalhes em
`INSTRUCOES_VPS_tcc_v2.md` §3.1 e em `avaliacoes_v2/tabela_monografia.md`):

| Cenário | AUC 203 |
|---|---|
| Perch nativo (só pós) | 0,912 |
| E206 | 0,878 |
| H8 SVM | **0,943** |
| C + Perch precoce SVM | 0,942 |
| C + Perch tardio SVM | 0,934 |
| C5s (só textura) | 0,822–0,834 |

## 3. Dados de Entrada

- **Dataset de áudio** (FORA do repositório): raiz resolvida pela env var `TCC_DATASET_PATH` (fallback `~/dataset`; senão `/workspace/dataset` na VPS).
  - `train_audio/`: áudios `.ogg` organizados em pastas enumeradas (ex.: `23158/`), cada pasta é uma espécie (taxon id do iNaturalist) e contém vários arquivos `iNat<id>.ogg`. **Total: 206 labels, 35.549 áudios** (média ~172 áudios/label, máx. 499).
  - `train_soundscapes/`: gravações contínuas de paisagens sonoras (ambientes naturais sem animal isolado). Fora do treino; os 739 trechos rotulados (`train_soundscapes_labels.csv`) são usados só para avaliar o E1 no cenário real (passos 14 e 15).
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

- **Multithreading**: `extracao_lote.processar_labels` usa `ThreadPoolExecutor` com `MAX_WORKERS = min(os.cpu_count(), 16)` (8 no PC local; 16 na VPS, que reporta 128 CPUs) no **nível de áudio** (cada tarefa = 1 áudio). Não há pools aninhados (evita oversubscription).
- **GPU no Gabor**: `USAR_GPU = True` em `gabor.py`. Quando CUDA está disponível, `extrair_gabor_lote` usa `torch.nn.functional.conv2d` batcheado (as 5 janelas de um tipo de uma vez), com padding `reflect` (≈ `cv2.BORDER_REFLECT_101`). Os kernels são os mesmos do `cv2.getGaborKernel`, convertidos para tensor `(16, 1, 21, 21)`.
- `cv2.cuda` está **indisponível** (build `opencv-python` CPU-only — erro "compiled without CUDA support").
- **Ganhos medidos**: multithreading ~3,3–3,6× (31 áudios em ~49–54 s vs 178 s sequencial); Gabor GPU ~8,2× no estado estável vs CPU; equivalência GPU≈CPU (diff relativa ~5,6e-6%).

### Hardware/ambiente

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
- `<PATH_SAIDA_CNN_COMP>/<rotulo>/<stem>.png` — composição RGB (3 canais: mel→R, harmônica→G, percussiva→B) como PNG uint8, uma imagem por áudio inteiro (sem recorte), organizado em subpastas por rótulo (pronto p/ `ImageFolder`). Padrão: `/workspace/dataset/dataset_cnn_comp` (dentro do dataset, na VPS).
- `rotulos_cnn/treino.csv`, `rotulos_cnn/val.csv`, `rotulos_cnn/test.csv` — divisão estratificada intra-classe (70/15/15) do dataset CNN. Colunas: `caminho_arq` (relativo a `/workspace/dataset/dataset_cnn_comp`), `rotulo` (taxon_id), `rotulo_id` (int **contíguo 0..M-1**, re-mapeado após remover classes pequenas). Seed fixo 42. Classes com < `MIN_AMOSTRAS_POR_CLASSE=5` amostras são **removidas** do dataset (evita split vazio no `train_test_split`).
- `<PATH_SAIDA_EXTRACAO_DEEP>/<rotulo>_<stem>.npz` — deep features do cenário híbrido, um por áudio (padrão `deep_extracao/`), com:
  - `vetor`: `(3072,)` `float32` — `convnext_base` sem cabeça (`num_classes=0`), 5 janelas agregadas por max/média/desvio (1024×3). Bruto, **sem normalização** (o scaler é aplicado no classificador, só no treino). Padrão `deep_extracao_base/` (H1); com `--checkpoint`, `deep_extracao_ft/fold_<k>/` (H2).
  - `nomes`: `(3072,)` nomes `deep_{i}_{maximo|media|desvio}`.
  - `rotulo`: taxon id (string). `audio`: caminho do `.ogg` de origem.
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
| `python src/cnn_ponto_ponto/gerar_dataset_comp.py` | Composição RGB (3 canais), PNG inteiro por áudio + estratificação 70/15/15 intra-classe. **ProcessPoolExecutor (16 procs)** | `/workspace/dataset/dataset_cnn_comp/` + `rotulos_cnn/` |
| `python src/cnn_ponto_ponto/estratificacao.py` | Estratificação standalone (SEM regenerar PNGs): re-lê os PNGs em `/workspace/dataset/dataset_cnn_comp/` e regrava os CSVs. Remove classes com < `MIN_AMOSTRAS_POR_CLASSE` (5) amostras | `rotulos_cnn/` |
| `python src/cnn_ponto_ponto/extrair_deep_features.py [--checkpoint <pt> --saida <dir>]` | Deep features (3072) — `convnext_base` sem cabeça (backbone de `modelo.py`), 5 janelas agregadas (max/média/desvio). Lê `rotulos_cv/todos.csv` se existir. **Exige PNGs** | `deep_extracao_base/` |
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
| `python src/classificador/cnn_hibrido/cnn_svm.py` | Deep features + `LinearSVC` balanceado (StandardScaler só no treino), split de teste 70/15/15 | `extrair_deep_features.py` |

### Conferência

```bash
python src/verificar_caracteristicas.py [nome_do_arquivo.npz]  # checa shape, NaN, nomes
```

### Dependências entre pipelines

- `svm_chi2.py` e `svm_chi2_audio.py` leem **LPQ+RLBP** → exigem `lpq_rlbp.py` rodado antes (que limpa `dataset_extracao/`).
- `svm_chi2_audio.py` exige **também** `todacpu_extracao_audio.py` completo (áudio em `extracao_carac_audio/`).
- `separados`/`svm_rf`/`xg_rf` leem `dataset_extracao/` (contém LPQ+RLBP após `lpq_rlbp.py`, ou GLCM+LBP+Gabor após `main.py`).
- `svm_chi2.py`/`svm_chi2_audio.py` usam `APLICAR_SCALER=False`; os demais usam o default `True` (scaler por fold no CV).
- `cnn_svm.py` (híbrido) lê os deep features de `deep_extracao/` → exige `extrair_deep_features.py` (que, por sua vez, exige `gerar_dataset_comp.py` + `estratificacao.py`). O StandardScaler é aplicado **somente no treino** e a avaliação é feita no split de teste (por enquanto; CV fica para depois).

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
| **timm** | 1.0.29 | Modelos pré-treinados (`timm.create_model`, ex.: convnext_base) | Instalada (puxa `torchvision` como dependência — manter build casando com o `torch` de cada máquina) |
| **xgboost** | — | Classificador (XGBoost GPU, `tree_method='hist'`) | Instalada |
| **numba** | 0.65.1 | (presente no ambiente; sem uso ativo no fluxo atual) | Instalada |
| **joblib** | — | Persistência do scaler | Instalada |

## 13. Estrutura do Repositório (relevante)

- `src/main.py` — **ponto de entrada** para extração GLCM+LBP+Gabor (1416, bruto, sem normalização).
- `src/dataset_path.py` — caminhos (dataset, metadados, saídas). Saídas dentro do repo via env vars `TCC_SAIDA_EXTRACAO`/`TCC_SAIDA_EXTRACAO_DEEP`/`TCC_SAIDA_AVALIACOES`/`TCC_SAIDA_EXTRACAO_AUDIO` (padrões `dataset_extracao/`, `deep_extracao/`, `avaliacoes/`, `extracao_carac_audio/`). Composição CNN fica em `/workspace/dataset/dataset_cnn_comp` (env var `TCC_SAIDA_CNN_COMP`).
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
  - `cnn_hibrido/` — cenário 2 (híbrido): `cnn_svm.py` (deep features + `LinearSVC` balanceado, StandardScaler no treino).
  - `dados.py` (carregamento, filtering, subsampling), `treino.py` (CV), `avaliacao.py`, `metricas.py`.
- `src/cnn_ponto_ponto/` — cenário 3 (CNN ponto-a-ponto):
  - `gerar_dataset_comp.py` — gera composição RGB (3 canais) como PNG por áudio.
  - `estratificacao.py` — divisão intra-classe 70/15/15 → CSVs (treino/val/test).
  - `dataset_cnn.py` — Dataset PyTorch (treino: random crop + resize 512; val: crop central fixo; teste: 5 janelas empilhadas).
  - `modelo.py` — carrega modelo pré-treinado via `timm.create_model` (`convnext_base`, 3 canais, gradient checkpointing; fonte única do backbone, também usada pelo híbrido). `num_classes` é **derivado do dataset** (nº real de classes após a estratificação), não fixo em 206.
  - `treino_utils.py` — pesos balanced (inverso da frequência, CrossEntropyLoss) + AdamW + CosineAnnealingLR.
  - `treino_cnn.py` — loop de treino com mixed precision (AMP, `torch.amp`): treina por época + avalia val (F1-macro); salva checkpoint em `avaliacoes/checkpoints_cnn/` só quando o F1-macro melhora.
  - `inferencia.py` — inferência multi-crop no teste: média das probabilidades softmax entre as 5 janelas → classe final; salva avaliação detalhada em `avaliacoes/` (modelo, parâmetros, técnica e CNN usada).
  - `extrair_deep_features.py` — cenário 2 (híbrido): extrai deep features (`convnext_base`, `num_classes=0`, 5 janelas agregadas por max/média/desvio → 3072) em `deep_extracao_base/` (H1) ou, com `--checkpoint`, do modelo fine-tuned de um fold (H2).
  - `gerar_folds.py` — folds únicos do protocolo unificado (`rotulos_cv/`).
- `src/classificador/protocolo_cv.py` — helpers do protocolo unificado (`--fold`, carga por CSV, gravação em `avaliacoes/cv/<ID>/fold_<k>/`).
- `src/comparacao/comparar.py` — tabela final (com custo total), IC95%, McNemar+Holm, bootstrap pareado do F1+Holm, F1 por táxon e gráfico.
- `src/comparacao/graficos_monografia.py` — figuras e tabelas de apoio à monografia (distribuição, curvas do E1, F1 por fold/classe, confusão, custo × F1, ΔF1 pareado, vazamento por autor, complementaridade).
- `src/soundscapes/gerar_soundscapes.py` — PNGs dos trechos rotulados de `train_soundscapes` e `rotulos_soundscapes/todos.csv`.
- `src/soundscapes/avaliar_soundscapes.py` — AUC-ROC do E1 nos soundscapes (checkpoints, ensemble, IC95% por arquivo, táxon, local e cobertura).
- `src/soundscapes/avaliar_focais.py` — AUC-ROC do E1 nos áudios focais e comparação focal × soundscape nas mesmas espécies.
- `src/aumento/gerar_aumentados.py` — áudios e imagens aumentados das classes raras, com catálogo por origem.
- `src/cnn_ponto_ponto/gerar_folds_206.py` — folds das 206 classes, preservando os testes das 170 e sem vazamento das variações.
- `src/comparacao/comparar_206.py` — comparação E206 × E1 por rótulo, com ΔF1 pareado e F1 por faixa de áudios.
- `src/comparacao/comparar_soundscapes_206.py` — comparação pareada E206 × E1 nos soundscapes, sem GPU.
- `src/soundscapes/pos_processar_soundscapes.py` — pontuações sem treino e comparação de janelas, com divisão fixa de arquivos.
- `src/soundscapes/inferir_logits_soundscapes.py` — logits dos checkpoints nos soundscapes, para uma grade de janelas.
- `src/soundscapes/gerar_fundos_campo.py` — PNGs de fundo de campo, a partir de soundscapes sem rótulo.
- `src/cnn_ponto_ponto/dataset_campo.py` — dataset de treino com alvo multi-hot, mistura de áudios e fundo de campo.
- `src/verificar_caracteristicas.py` — leitor de um `.npz` de características.
- `dataset_extracao/` — saída dos vetores de imagem (`*.npz`).
- `deep_extracao_base/` (H1) e `deep_extracao_ft/fold_<k>/` (H2) — deep features do cenário híbrido (`*.npz`, 3072 dims).
- `rotulos_cv/` — folds do protocolo unificado; `avaliacoes/cv/` — resultados por modelo/fold; `avaliacoes/comparacao/` — consolidação.
- `extracao_carac_audio/` — saída dos vetores de áudio (`*.npz`).
- `/workspace/dataset/dataset_cnn_comp/` — saída das composições RGB (PNGs organizados por rótulo, para CNN). **Fora do repositório** (dentro do dataset, na VPS).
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