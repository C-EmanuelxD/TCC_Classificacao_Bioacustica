# Identificação acústica de espécies silvestres

Código, resultados, monografia e apresentação do Trabalho de Conclusão de Curso *Identificação acústica de espécies silvestres: uma análise comparativa de modelos computacionais de aprendizado de máquina*, de Carlos Emanuel Izidoro Barbosa, orientado pelo Prof. Dr. Yandre Maldonado e Gomes da Costa (Bacharelado em Ciência da Computação, Universidade Estadual de Maringá, 2026).

O trabalho usa a base do desafio [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026), com gravações do Pantanal, e foi feito em duas fases. A primeira compara três cenários em gravações focais, com validação cruzada em 170 espécies. A segunda reimplementa do zero a solução vencedora do desafio, leva seus componentes aos três cenários e passa a avaliar em trechos de paisagem sonora de locais não vistos no treino.

## Organização

| Pasta | Conteúdo |
|---|---|
| `codigo/src/` | Código das duas fases. As subpastas `pre_processamento`, `extracao`, `classificador`, `cnn_ponto_ponto`, `comparacao` e `soundscapes` são da Fase 1; `tcc_v2` é a Fase 2. |
| `codigo/avaliacoes*/` | Métricas salvas pelos experimentos (JSON, CSV e relatórios). `avaliacoes/cv` tem os 5 folds focais; `avaliacoes_v2` tem o protocolo de campo Site-22. |
| `codigo/rotulos_cv/` | Divisão dos 5 folds focais, para reproduzir a validação cruzada. |
| `lider_comp/` | Reimplementação da solução vencedora (destilação do Perch v2 e *Noisy Student*). O `README.md` da pasta descreve cada arquivo. |
| `lider_comp/saidas/` | Divisões de validação e logs de treino dos nove modelos do comitê. |
| `docs/` | Resultados consolidados usados na monografia e a descrição da arquitetura e dos parâmetros da Fase 1 (`arquitetura_antigo.md`, `parametros_antigo.md`). |
| `monografia/` | PDF final, fonte LaTeX, figuras e os scripts que geram figuras e tabelas. |
| `apresentacao/` | Slides da defesa (PDF e PPTX) e o script que os gera. |

As pastas `codigo/` e `lider_comp/` precisam ficar lado a lado: a Fase 2 importa a replicação a partir dessa posição (`codigo/src/dataset_path.py`).

## Fases e principais números

| Fase | Cenário | Código | Resultado |
|---|---|---|---|
| 1 | Clássico: textura (GLCM, LBP, Gabor, LPQ, RLBP) com SVM e Random Forest | `codigo/src/extracao`, `codigo/src/classificador` | F1-macro de 0,269 (focal, 5 folds) |
| 1 | Ponta a ponta: ConvNeXt ajustada | `codigo/src/cnn_ponto_ponto` | F1-macro de 0,787 (focal, 5 folds) |
| 2 | Rede da Fase 1 no protocolo de campo | `codigo/src/tcc_v2` | AUC de 0,734 |
| 2 | Classificador linear sobre o *embedding* do Perch, com pós-processamento e fusão | `codigo/src/tcc_v2/h_perch.py` | AUC de 0,943 |
| 2 | Comitê reimplementado do vencedor, com a mesma fusão | `lider_comp/` | AUC de 0,949 |

As AUCs da Fase 2 são macro, nas classes cobertas pelo Perch, em 262 janelas de oito locais fora do site S22. A tabela completa, com intervalos de confiança e as ressalvas de vazamento, está em `docs/tabela_monografia_novo.md`. Os detalhes da replicação estão em `docs/RESULTADOS_MONOGRAFIA.md` e `codigo/RESULTADOS_REPLICACAO.md`.

## Como rodar

O código foi executado em Python 3.12. A Fase 1 usa numpy, scipy, pandas, scikit-learn, scikit-image, opencv-python, librosa, soundfile, matplotlib, joblib e torch; a lista da replicação está em `lider_comp/requirements.txt`. O Perch v2 roda em TensorFlow, num ambiente separado.

Os caminhos vêm de variáveis de ambiente lidas em `codigo/src/dataset_path.py` e `lider_comp/config.py`:

| Variável | Aponta para |
|---|---|
| `TCC_DATASET_PATH` | Pasta com `train_audio/`, `train_soundscapes/` e os CSVs do BirdCLEF+ 2026 |
| `TCC_LIDER_SAIDAS` | Pasta `saidas/` da replicação vista pela Fase 2 (caches do Perch, modelos e pseudo-rótulos); padrão `lider_comp/saidas` |
| `LIDER_SAIDAS` | A mesma pasta, vista pela própria replicação em `lider_comp/config.py` |

As filas usadas na máquina de treino estão em `codigo/fila_v2.sh`, `codigo/fila_c.sh` e `lider_comp/rodar_vps.sh`. O passo a passo da Fase 2 está em `codigo/INSTRUCOES_VPS_tcc_v2.md`.

## O que não está no repositório

O áudio da competição (cerca de 45 GB) deve ser baixado do Kaggle. Também ficaram de fora os pesos dos modelos treinados (`.pt`), os caches de *embeddings* e de pseudo-rótulos (`.npz`, de 100 MB a 1 GB cada), as características extraídas em `codigo/dataset_extracao/` e o SavedModel do Perch v2, que é distribuído pelo Google no Kaggle Models. Todos podem ser regerados pelo código; os logs em `lider_comp/saidas/logs/` registram cada execução.
