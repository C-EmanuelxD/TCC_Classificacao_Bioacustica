"""Replicação da solução 1º lugar do BirdCLEF+ 2026 (Nikita Babych).

"Noisy Student Meets Distillation": destilação de embeddings (Perch v2 /
AudioProtoPNet) em CNNs SED + ajuste supervisionado + injeção de soundscapes
rotulados (LSS) + Noisy Student multi-iterativo em soundscapes sem rótulo (USS)
+ pós-processamento + rank blending com o Perch nativo.

Rode os módulos a partir de D:/TCC_inovado/codigo:  python -m lider_comp.<modulo>
"""
