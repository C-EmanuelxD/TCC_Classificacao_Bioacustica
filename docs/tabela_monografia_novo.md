# Tabela da monografia — protocolo Site-22 (TCC v2), versão revisada

Validação: 262 janelas de soundscape rotulado fora do site S22 (26 arquivos de 8 sites, 61 classes com positivo). AUC-ROC macro; IC95% por bootstrap de arquivos. Nenhum hiperparâmetro do TCC v2 foi escolhido nestas janelas (ver ressalvas no fim: há escolhas *herdadas* do vencedor que foram).

- **AUC Perch (n≈32)**: entre as 203 classes cobertas pelo Perch, só as que têm positivo na validação contam (31–32 classes; 25–26 quando o modelo não cobre todas). Nas versões anteriores a coluna se chamava "AUC 203".
- **AUC todas (conhecidas)**: só as classes que o modelo pontua; favorece quem cobre menos.
- **AUC todas (desc. = 0,5)**: as 61 classes; classe desconhecida vale acaso. É a comparação justa entre modelos de cobertura diferente.

## 1. Resultados

| ID | Cenário | Extrator | +LSS/PL | Usa PL | +pós | +Perch | AUC Perch (n≈32) [IC95%] | AUC todas (conhecidas) | AUC todas (desc.=0,5) | cobertura | Insecta | Amphibia | Aves |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `perch_nativo` | Perch v2 nativo | Perch (cabeça própria) | — | não | sim | não | 0.912 [0.8666, 0.948] | 0.912 | 0.716 | 0.525 | — | 0.846 | 0.949 |
| `perch_nativo_bruto` | Perch v2 nativo | Perch (cabeça própria) | — | não | não | não | 0.896 [0.8524, 0.9347] | 0.896 | 0.708 | 0.525 | — | 0.799 | 0.952 |
| `E1` | E1 (TCC original) | convnext_base FT, 170 cl. | não | não | não | não | 0.734 [0.6599, 0.8079] | 0.734 | 0.596 | 0.410 | — | 0.786 | 0.718 |
| `E1_pp` | E1 (TCC original) | convnext_base FT, 170 cl. | não | não | sim | não | 0.785 [0.7027, 0.8641] | 0.785 | 0.617 | 0.410 | — | 0.825 | 0.772 |
| `E1_pp_perch` | E1 (TCC original) | convnext_base FT, 170 cl. | não | não | sim | sim | 0.835 [0.768, 0.898] | 0.835 | 0.637 | 0.410 | — | 0.872 | 0.823 |
| `E206` | E206 (TCC original) | convnext_base FT, 206 cl. | não | não | não | não | 0.727 [0.6533, 0.8033] | 0.714 | 0.616 | 0.541 | — | 0.744 | 0.702 |
| `E206_pp` | E206 (TCC original) | convnext_base FT, 206 cl. | não | não | sim | não | 0.846 [0.7876, 0.8928] | 0.821 | 0.673 | 0.541 | — | 0.911 | 0.800 |
| `E206_pp_perch` | E206 (TCC original) | convnext_base FT, 206 cl. | não | não | sim | sim | 0.878 [0.8231, 0.9188] | 0.851 | 0.690 | 0.541 | — | 0.912 | 0.852 |
| `C5s_log` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS (N=0 em dev) | não | não | não | 0.744 [0.6738, 0.7913] | 0.731 | 0.633 | 0.574 | — | 0.790 | 0.708 |
| `C5s_log_pp` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS (N=0 em dev) | não | sim | não | 0.778 [0.6921, 0.8368] | 0.759 | 0.649 | 0.574 | — | 0.858 | 0.722 |
| `C5s_log_pp_perch` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS (N=0 em dev) | não | sim | sim | 0.834 [0.7627, 0.8868] | 0.811 | 0.678 | 0.574 | — | 0.868 | 0.809 |
| `C5s_svm` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (N=20k em dev) | sim | não | não | 0.740 [0.6667, 0.7944] | 0.728 | 0.631 | 0.574 | — | 0.801 | 0.694 |
| `C5s_svm_pp` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (N=20k em dev) | sim | sim | não | 0.760 [0.6797, 0.8238] | 0.746 | 0.641 | 0.574 | — | 0.829 | 0.712 |
| `C5s_svm_pp_perch` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (N=20k em dev) | sim | sim | sim | 0.822 [0.7519, 0.8812] | 0.803 | 0.674 | 0.574 | — | 0.853 | 0.799 |
| `CP_precoce_log` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS (N=0 em dev) | não | não | não | 0.872 [0.8343, 0.9088] | 0.860 | 0.706 | 0.574 | — | 0.802 | 0.911 |
| `CP_precoce_log_pp` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS (N=0 em dev) | não | sim | não | 0.893 [0.8402, 0.938] | 0.880 | 0.718 | 0.574 | — | 0.850 | 0.915 |
| `CP_precoce_log_pp_perch` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS (N=0 em dev) | não | sim | sim | 0.918 [0.8757, 0.9603] | 0.904 | 0.732 | 0.574 | — | 0.864 | 0.949 |
| `CP_precoce_svm` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (N=20k em dev) | sim | não | não | 0.928 [0.8954, 0.9539] | 0.910 | 0.735 | 0.574 | — | 0.898 | 0.945 |
| `CP_precoce_svm_pp` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (N=20k em dev) | sim | sim | não | 0.929 [0.892, 0.9594] | 0.910 | 0.735 | 0.574 | — | 0.905 | 0.941 |
| `CP_precoce_svm_pp_perch` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (N=20k em dev) | sim | sim | sim | 0.942 [0.9087, 0.9739] | 0.921 | 0.742 | 0.574 | — | 0.908 | 0.961 |
| `CP_tardio_log` | C + Perch (tardio) (logística) | rank blend C5s/H8 | LSS (N=0 em dev) | não | não | não | 0.885 [0.8483, 0.9159] | 0.867 | 0.711 | 0.574 | — | 0.845 | 0.902 |
| `CP_tardio_log_pp` | C + Perch (tardio)† (logística) | rank blend C5s/H8 | LSS (N=0 em dev) | não | sim | não | 0.873 [0.8339, 0.9135] | 0.857 | 0.705 | 0.574 | — | 0.843 | 0.885 |
| `CP_tardio_log_pp_perch` | C + Perch (tardio)† (logística) | rank blend C5s/H8 | LSS (N=0 em dev) | não | sim | sim | 0.913 [0.8761, 0.9511] | 0.894 | 0.726 | 0.574 | — | 0.871 | 0.934 |
| `CP_tardio_svm` | C + Perch (tardio) (SVM) | rank blend C5s/H8 | LSS+PL (N=20k em dev) | sim | não | não | 0.920 [0.8886, 0.948] | 0.898 | 0.728 | 0.574 | — | 0.909 | 0.923 |
| `CP_tardio_svm_pp` | C + Perch (tardio)† (SVM) | rank blend C5s/H8 | LSS+PL (N=20k em dev) | sim | sim | não | 0.910 [0.8683, 0.9447] | 0.889 | 0.723 | 0.574 | — | 0.916 | 0.903 |
| `CP_tardio_svm_pp_perch` | C + Perch (tardio)† (SVM) | rank blend C5s/H8 | LSS+PL (N=20k em dev) | sim | sim | sim | 0.934 [0.8972, 0.9669] | 0.910 | 0.735 | 0.574 | — | 0.915 | 0.942 |
| `H3_log` | H3 (logística) | Perch 1536 | não | não | não | não | 0.858 [0.8064, 0.908] | 0.833 | 0.680 | 0.541 | — | 0.783 | 0.893 |
| `H3_log_pp` | H3 (logística) | Perch 1536 | não | não | sim | não | 0.878 [0.8152, 0.9261] | 0.853 | 0.691 | 0.541 | — | 0.840 | 0.894 |
| `H3_log_pp_perch` | H3 (logística) | Perch 1536 | não | não | sim | sim | 0.906 [0.8535, 0.9524] | 0.879 | 0.705 | 0.541 | — | 0.857 | 0.930 |
| `H3_svm` | H3 (SVM) | Perch 1536 | não | não | não | não | 0.888 [0.8482, 0.9401] | 0.862 | 0.696 | 0.541 | — | 0.815 | 0.925 |
| `H3_svm_pp` | H3 (SVM) | Perch 1536 | não | não | sim | não | 0.893 [0.8466, 0.9457] | 0.866 | 0.698 | 0.541 | — | 0.853 | 0.911 |
| `H3_svm_pp_perch` | H3 (SVM) | Perch 1536 | não | não | sim | sim | 0.915 [0.8717, 0.9634] | 0.886 | 0.709 | 0.541 | — | 0.865 | 0.939 |
| `H8_log` | H8 (logística) | Perch 1536 | LSS (N=0 em dev) | não | não | não | 0.885 [0.8483, 0.9159] | 0.867 | 0.711 | 0.574 | — | 0.845 | 0.902 |
| `H8_log_pp` | H8 (logística) | Perch 1536 | LSS (N=0 em dev) | não | sim | não | 0.907 [0.8546, 0.9438] | 0.887 | 0.722 | 0.574 | — | 0.891 | 0.909 |
| `H8_log_pp_perch` | H8 (logística) | Perch 1536 | LSS (N=0 em dev) | não | sim | sim | 0.932 [0.8906, 0.9666] | 0.910 | 0.735 | 0.574 | — | 0.896 | 0.948 |
| `H8_svm` | H8 (SVM) | Perch 1536 | LSS+PL (N=20k em dev) | sim | não | não | 0.926 [0.8947, 0.9508] | 0.903 | 0.731 | 0.574 | — | 0.908 | 0.933 |
| `H8_svm_pp` | H8 (SVM) | Perch 1536 | LSS+PL (N=20k em dev) | sim | sim | não | 0.929 [0.8917, 0.9588] | 0.906 | 0.733 | 0.574 | — | 0.920 | 0.931 |
| `H8_svm_pp_perch` | H8 (SVM) | Perch 1536 | LSS+PL (N=20k em dev) | sim | sim | sim | 0.943 [0.9088, 0.9737] | 0.918 | 0.740 | 0.574 | — | 0.915 | 0.957 |
| `H8_svm_semPL` | H8 (SVM) | Perch 1536 | LSS (sem PL) | não | não | não | 0.906 [0.8768, 0.9422] | 0.891 | 0.725 | 0.574 | — | 0.859 | 0.933 |
| `H8_svm_semPL_pp` | H8 (SVM) | Perch 1536 | LSS (sem PL) | não | sim | não | 0.917 [0.8832, 0.9513] | 0.901 | 0.730 | 0.574 | — | 0.894 | 0.927 |
| `H8_svm_semPL_pp_perch` | H8 (SVM) | Perch 1536 | LSS (sem PL) | não | sim | sim | 0.937 [0.9039, 0.971] | 0.919 | 0.740 | 0.574 | — | 0.900 | 0.956 |
| `E2_lider` | E2: replicação do vencedor (ensemble de 7) | CNNs destiladas + NS | LSS+PL | sim | sim | não | 0.946 (fixo) | 0.828 | 0.828 | 1.000 | 0.704 | 0.940 | 0.937 |
| `E2_lider_perch` | E2 + fusão Perch | CNNs destiladas + NS | LSS+PL | sim | sim | sim | 0.949 (fixo) | — | — | 1.000 | — | — | — |

Notas da tabela 1:
- **†** O CP_tardio devolve postos (`rank_blend`), não probabilidades. O pós (prior do site em logit, máximo do arquivo) supõe probabilidade, por isso as linhas `CP_tardio_*_pp` pioram. Isso não diz nada sobre o pós em si; num uso real, o pós viria antes do blend.
- **+LSS/PL**: N é o número de janelas de PL escolhido em dev. Com N=0, o modelo usa só o LSS do S22.
- **E2_lider / E2_lider_perch**: valores fixos da replicação. Os grupos taxonômicos só foram medidos sem a fusão Perch. O E2 fica fora do recorte de classes comuns (seção 3) porque as probabilidades de validação do ensemble não foram salvas; para incluí-lo, é preciso rodar de novo a inferência dos 7 modelos nas 739 janelas.

## 2. Diferenças pareadas (mesmas classes, bootstrap de arquivos)

| Comparação | classes | ΔAUC Perch (n≈32) | IC95% | p |
|---|---|---|---|---|
| H3 (logística) × Perch nativo | 31 | -0.062 | [-0.0955, -0.0246] | 0.004 |
| H3 (SVM) × Perch nativo | 31 | -0.032 | [-0.0556, 0.0063] | 0.112 |
| H8 × H3 (logística) | 31 | +0.025 | [0.0022, 0.0429] | 0.024 |
| H8 × H3 (SVM) | 31 | +0.037 | [0.0055, 0.0533] | 0.002 |
| C+Perch precoce × H8 (logística) | 32 | -0.013 | [-0.03, 0.01] | 0.246 |
| C+Perch tardio × H8 (logística) | 32 | idêntico (w=0 escolhido em dev) | — | — |
| pós × bruto (H8 log) | 32 | +0.022 | [-0.0003, 0.0345] | 0.056 |
| pós × bruto (E206) | 31 | +0.119 | [0.0502, 0.1779] | 0.0 |
| H8 log (pós+Perch) × E206 (pós+Perch) | 31 | +0.054 | [0.011, 0.0906] | 0.018 |
| H8 (SVM) × Perch nativo | 32 | +0.014 | [-0.011, 0.0458] | 0.214 |
| H8 SVM (pós+Perch) × Perch nativo | 32 | +0.030 | [0.0126, 0.0558] | 0.004 |
| H8 SVM (pós+Perch) × E206 (pós+Perch) | 31 | +0.065 | [0.0285, 0.1021] | 0.004 |
| SVM × logística (H8) | 32 | +0.041 | [0.024, 0.0575] | 0.0 |
| C5s × H8 (SVM) | 32 | -0.186 | [-0.2409, -0.1442] | 0.0 |
| C+Perch precoce × H8 (SVM) | 32 | +0.002 | [-0.0098, 0.0115] | 0.674 |
| C+Perch tardio × H8 (SVM) | 32 | -0.006 | [-0.0135, 0.0028] | 0.188 |
| H8 SVM com PL × sem PL (teto do efeito do PL) | 32 | +0.020 | [-0.0018, 0.0309] | 0.078 |
| H8 SVM (pós+Perch) com PL × sem PL | 32 | +0.006 | [-0.0015, 0.0123] | 0.114 |
| H8 SVM sem PL × H3 SVM (ganho só do LSS S22) | 31 | +0.016 | [-0.0022, 0.0326] | 0.088 |
| H8 SVM sem PL (pós+Perch) × Perch nativo | 32 | +0.025 | [0.0096, 0.0502] | 0.004 |

## 3. Recorte de classes comuns (25 classes pontuadas por todos os modelos abaixo)

Mesmo conjunto de classes para todos: elimina o efeito da cobertura.

| ID | AUC (classes comuns) |
|---|---|
| `perch_nativo` | 0.955 |
| `E1_pp_perch` | 0.835 |
| `E206_pp_perch` | 0.880 |
| `H3_svm` | 0.927 |
| `H3_svm_pp_perch` | 0.946 |
| `H8_log_pp_perch` | 0.949 |
| `H8_svm` | 0.938 |
| `H8_svm_semPL` | 0.926 |
| `H8_svm_pp_perch` | 0.962 |
| `H8_svm_semPL_pp_perch` | 0.960 |
| `CP_precoce_svm_pp_perch` | 0.963 |

## 4. Riscos de vazamento e ressalvas (auditoria de 08/11/2026)

### Verificado como limpo
- Divisão Site-22: treino = 40 arquivos do S22 (477 janelas); validação = 26 arquivos de outros 8 sites. Nenhum arquivo nos dois lados.
- O PL (USS) não contém nenhum arquivo do LSS.
- O prior de site do pós usa só o LSS de treino (os sites da validação ficam sem prior).
- C, peso do LSS (W), tamanho do PL (N), PCA e peso do tardio foram escolhidos só em OOF por arquivo no S22. A preferência por SVM também aparece no dev (0,886 × 0,871).
- Scaler ajustado só no treino; folds focais disjuntos por arquivo; Perch nativo reproduz o lider (0,912 × 0,9112).

### Riscos e impacto
1. **Pseudo-rótulos com seleção na validação (vazamento indireto).** Os professores que geraram o PL tiveram a época escolhida pelo AUC nestas 262 janelas. Afeta os modelos com "Usa PL = sim". Teto medido (ablação `H8_svm_semPL`): +0,020 no bruto e +0,006 com pós+Perch, ICs incluindo 0. A ordem dos modelos não muda, mas o ganho atribuído ao PL deve ser tratado como incerto. Só 5,4% das janelas do PL vêm de sites da validação.
2. **Pós-processamento e fusão 0,8/0,2 ajustados pelo vencedor** nas divisões de validação dele, que incluem estas janelas. Afeta igualmente todos os modelos (inclusive o Perch nativo): as comparações relativas ficam de pé, o ganho absoluto do pós (ex.: E206 +0,119) é otimista. O bruto é o número mais limpo.
3. **Cobertura.** H/C/E cobrem 41–57% das 61 classes e nenhum inseto. Em "AUC todas (conhecidas)" o H8 parece superar o E2 (0,918 × 0,828); com desconhecidas = 0,5 o E2 é melhor (0,828 × ~0,74). Comparações com o E2 devem usar a coluna "desc. = 0,5" ou o recorte de classes comuns.
4. **E2_lider é otimista:** época, composição do ensemble e pós foram escolhidos nestas 262 janelas (RESULTADOS_REPLICACAO.md §8). É referência, não teto justo.
5. **Protocolo focal (5-fold):** 63–65% dos arquivos de teste têm a mesma (classe, autor) no treino, o que infla o F1 de todos os cenários; o Perch foi pré-treinado em Xeno-canto/iNat (provável sobreposição com os focais), favorecendo H3/CP. No CP focal o PCA vê todos os focais (sem rótulos).
6. **Ruído da validação:** 26 arquivos e 31–32 classes no recorte 203; ICs de ±0,03–0,04. Diferenças < ~0,02 não são conclusivas. ~40 variantes foram avaliadas no mesmo conjunto; destacar a melhor sem ressalva é otimista.
7. **Leves:** dev do H8 otimista para N > 0 (professores viram o LSS do S22); rank blend calculado sobre as 739 janelas; C do SVM (1e-5) no limite da grade.

### Números conservadores recomendados
- Modelo principal sem risco de PL: `H8_svm_semPL` (bruto) e `H8_svm_semPL_pp_perch` (pós+Perch).
- Reportar o bruto ao lado de `_pp`/`_pp_perch`, e "AUC todas (desc. = 0,5)" ao lado de "todas (conhecidas)".
- Tratar o E2 como referência otimista e o F1 focal como limite superior.
