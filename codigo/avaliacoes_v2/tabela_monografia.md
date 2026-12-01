# Tabela da monografia — protocolo Site-22 (TCC v2)

Validação: 262 janelas de soundscape rotulado fora do site S22 (26 arquivos, 61 classes com positivo). AUC-ROC macro; IC95% por bootstrap de arquivos. "todas" = classes com positivo que o modelo conhece (ver cobertura). Nada foi escolhido nestas janelas.

| ID | Cenário | Extrator | +LSS/PL | +pós | +Perch | AUC 203 [IC95%] | AUC todas | cobertura | Insecta | Amphibia | Aves |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `perch_nativo` | Perch v2 nativo | Perch (cabeça própria) | — | sim | não | 0.912 [0.8666, 0.948] | 0.912 | 0.525 | — | 0.846 | 0.949 |
| `perch_nativo_bruto` | Perch v2 nativo | Perch (cabeça própria) | — | não | não | 0.896 [0.8524, 0.9347] | 0.896 | 0.525 | — | 0.799 | 0.952 |
| `E1` | E1 (TCC original) | convnext_base FT, 170 cl. | não | não | não | 0.734 [0.6599, 0.8079] | 0.734 | 0.410 | — | 0.786 | 0.718 |
| `E1_pp` | E1 (TCC original) | convnext_base FT, 170 cl. | não | sim | não | 0.785 [0.7027, 0.8641] | 0.785 | 0.410 | — | 0.825 | 0.772 |
| `E1_pp_perch` | E1 (TCC original) | convnext_base FT, 170 cl. | não | sim | sim | 0.835 [0.768, 0.898] | 0.835 | 0.410 | — | 0.872 | 0.823 |
| `E206` | E206 (TCC original) | convnext_base FT, 206 cl. | não | não | não | 0.727 [0.6533, 0.8033] | 0.714 | 0.541 | — | 0.744 | 0.702 |
| `E206_pp` | E206 (TCC original) | convnext_base FT, 206 cl. | não | sim | não | 0.846 [0.7876, 0.8928] | 0.821 | 0.541 | — | 0.911 | 0.800 |
| `E206_pp_perch` | E206 (TCC original) | convnext_base FT, 206 cl. | não | sim | sim | 0.878 [0.8231, 0.9188] | 0.851 | 0.541 | — | 0.912 | 0.852 |
| `C5s_log` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | não | não | 0.744 [0.6738, 0.7913] | 0.731 | 0.574 | — | 0.790 | 0.708 |
| `C5s_log_pp` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | sim | não | 0.778 [0.6921, 0.8368] | 0.759 | 0.574 | — | 0.858 | 0.722 |
| `C5s_log_pp_perch` | C5s (logística) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | sim | sim | 0.834 [0.7627, 0.8868] | 0.811 | 0.574 | — | 0.868 | 0.809 |
| `C5s_svm` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | não | não | 0.740 [0.6667, 0.7944] | 0.728 | 0.574 | — | 0.801 | 0.694 |
| `C5s_svm_pp` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | sim | não | 0.760 [0.6797, 0.8238] | 0.746 | 0.574 | — | 0.829 | 0.712 |
| `C5s_svm_pp_perch` | C5s (SVM) | LPQ+RLBP 5 s (4 faixas) | LSS+PL (dev) | sim | sim | 0.822 [0.7519, 0.8812] | 0.803 | 0.574 | — | 0.853 | 0.799 |
| `CP_precoce_log` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS+PL (dev) | não | não | 0.872 [0.8343, 0.9088] | 0.860 | 0.574 | — | 0.802 | 0.911 |
| `CP_precoce_log_pp` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS+PL (dev) | sim | não | 0.893 [0.8402, 0.938] | 0.880 | 0.574 | — | 0.850 | 0.915 |
| `CP_precoce_log_pp_perch` | C + Perch (precoce) (logística) | PCA(textura) + Perch | LSS+PL (dev) | sim | sim | 0.918 [0.8757, 0.9603] | 0.904 | 0.574 | — | 0.864 | 0.949 |
| `CP_precoce_svm` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (dev) | não | não | 0.928 [0.8954, 0.9539] | 0.910 | 0.574 | — | 0.898 | 0.945 |
| `CP_precoce_svm_pp` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (dev) | sim | não | 0.929 [0.892, 0.9594] | 0.910 | 0.574 | — | 0.905 | 0.941 |
| `CP_precoce_svm_pp_perch` | C + Perch (precoce) (SVM) | PCA(textura) + Perch | LSS+PL (dev) | sim | sim | 0.942 [0.9087, 0.9739] | 0.921 | 0.574 | — | 0.908 | 0.961 |
| `CP_tardio_log` | C + Perch (tardio) (logística) | rank blend C5s/H8 | LSS+PL (dev) | não | não | 0.885 [0.8483, 0.9159] | 0.867 | 0.574 | — | 0.845 | 0.902 |
| `CP_tardio_log_pp` | C + Perch (tardio) (logística) | rank blend C5s/H8 | LSS+PL (dev) | sim | não | 0.873 [0.8339, 0.9135] | 0.857 | 0.574 | — | 0.843 | 0.885 |
| `CP_tardio_log_pp_perch` | C + Perch (tardio) (logística) | rank blend C5s/H8 | LSS+PL (dev) | sim | sim | 0.913 [0.8761, 0.9511] | 0.894 | 0.574 | — | 0.871 | 0.934 |
| `CP_tardio_svm` | C + Perch (tardio) (SVM) | rank blend C5s/H8 | LSS+PL (dev) | não | não | 0.920 [0.8886, 0.948] | 0.898 | 0.574 | — | 0.909 | 0.923 |
| `CP_tardio_svm_pp` | C + Perch (tardio) (SVM) | rank blend C5s/H8 | LSS+PL (dev) | sim | não | 0.910 [0.8683, 0.9447] | 0.889 | 0.574 | — | 0.916 | 0.903 |
| `CP_tardio_svm_pp_perch` | C + Perch (tardio) (SVM) | rank blend C5s/H8 | LSS+PL (dev) | sim | sim | 0.934 [0.8972, 0.9669] | 0.910 | 0.574 | — | 0.915 | 0.942 |
| `H3_log` | H3 (logística) | Perch 1536 | não | não | não | 0.858 [0.8064, 0.908] | 0.833 | 0.541 | — | 0.783 | 0.893 |
| `H3_log_pp` | H3 (logística) | Perch 1536 | não | sim | não | 0.878 [0.8152, 0.9261] | 0.853 | 0.541 | — | 0.840 | 0.894 |
| `H3_log_pp_perch` | H3 (logística) | Perch 1536 | não | sim | sim | 0.906 [0.8535, 0.9524] | 0.879 | 0.541 | — | 0.857 | 0.930 |
| `H3_svm` | H3 (SVM) | Perch 1536 | não | não | não | 0.888 [0.8482, 0.9401] | 0.862 | 0.541 | — | 0.815 | 0.925 |
| `H3_svm_pp` | H3 (SVM) | Perch 1536 | não | sim | não | 0.893 [0.8466, 0.9457] | 0.866 | 0.541 | — | 0.853 | 0.911 |
| `H3_svm_pp_perch` | H3 (SVM) | Perch 1536 | não | sim | sim | 0.915 [0.8717, 0.9634] | 0.886 | 0.541 | — | 0.865 | 0.939 |
| `H8_log` | H8 (logística) | Perch 1536 | LSS+PL (dev) | não | não | 0.885 [0.8483, 0.9159] | 0.867 | 0.574 | — | 0.845 | 0.902 |
| `H8_log_pp` | H8 (logística) | Perch 1536 | LSS+PL (dev) | sim | não | 0.907 [0.8546, 0.9438] | 0.887 | 0.574 | — | 0.891 | 0.909 |
| `H8_log_pp_perch` | H8 (logística) | Perch 1536 | LSS+PL (dev) | sim | sim | 0.932 [0.8906, 0.9666] | 0.910 | 0.574 | — | 0.896 | 0.948 |
| `H8_svm` | H8 (SVM) | Perch 1536 | LSS+PL (dev) | não | não | 0.926 [0.8947, 0.9508] | 0.903 | 0.574 | — | 0.908 | 0.933 |
| `H8_svm_pp` | H8 (SVM) | Perch 1536 | LSS+PL (dev) | sim | não | 0.929 [0.8917, 0.9588] | 0.906 | 0.574 | — | 0.920 | 0.931 |
| `H8_svm_pp_perch` | H8 (SVM) | Perch 1536 | LSS+PL (dev) | sim | sim | 0.943 [0.9088, 0.9737] | 0.918 | 0.574 | — | 0.915 | 0.957 |
| `E2_lider` | E2: replicação do vencedor (ensemble de 7) | CNNs destiladas + NS | LSS+PL | sim | não | 0.946 (fixo) | 0.828 | 1.000 | 0.704 | 0.940 | 0.937 |
| `E2_lider_perch` | E2 + fusão Perch | CNNs destiladas + NS | LSS+PL | sim | sim | 0.949 (fixo) | — | 1.000 | 0.704 | 0.940 | 0.937 |

## Diferenças pareadas (mesmas classes, bootstrap de arquivos)

| Comparação | classes | ΔAUC 203 | IC95% | p |
|---|---|---|---|---|
| H3 (logística) × Perch nativo | 31 | -0.062 | [-0.0955, -0.0246] | 0.004 |
| H3 (SVM) × Perch nativo | 31 | -0.032 | [-0.0556, 0.0063] | 0.112 |
| H8 × H3 (logística) | 31 | +0.025 | [0.0022, 0.0429] | 0.024 |
| H8 × H3 (SVM) | 31 | +0.037 | [0.0055, 0.0533] | 0.002 |
| C+Perch precoce × H8 (logística) | 32 | -0.013 | [-0.03, 0.01] | 0.246 |
| C+Perch tardio × H8 (logística) | 32 | +0.000 | [0.0, 0.0] | 1.0 |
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
