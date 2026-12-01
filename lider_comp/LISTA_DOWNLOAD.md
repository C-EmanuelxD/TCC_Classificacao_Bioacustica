# Lista de download — `backup_tcc_v2.7z`

O pacote foi gerado na VPS em 08/11/2026 a partir de `/workspace/pasta_mae` e mantém a mesma
estrutura de pastas. Ele substitui o `replicacao_lider.7z` (de 06/11, já apagado).

- **Extrair:** `7z x backup_tcc_v2.7z`.
- **Hash:** está em `backup_tcc_v2.7z.sha256`, ao lado do pacote.
- **Lista exata dos arquivos:** `lista_backup.txt`.

São 580 arquivos, ~5,35 GB brutos. O pacote reúne tudo o que leva tempo para refazer:
- a replicação do vencedor do BirdCLEF+ 2026 (dias de GPU);
- o TCC v2 (cenários C, H e E no protocolo Site-22).

## 1. Documentação e código

| Item | Uso |
|---|---|
| `*.md` da raiz: `PLANO`, `RESULTADOS_REPLICACAO`, `RESULTADOS_MONOGRAFIA`, `INSTRUCOES_VPS_tcc_v2`, `LISTA_DOWNLOAD` e os `*_antigo` | plano, resultados para a monografia e pipeline antigo |
| `dataset_caracteristicas/` e `codigo/dataset_caracteristicas/` | `train.csv`, `taxonomy.csv`, `train_soundscapes_labels.csv` e as 234 classes |
| `lider_comp/*.py`, `*.sh`, `*.md`, `requirements.txt` | código da replicação (`transformers<5`) |
| `codigo/src/` (inclui o `src/tcc_v2/`), `codigo/*.md`, `codigo/fila_v2.sh`, `codigo/fila_c.sh` | pipeline do TCC e scripts do v2 (passos 0–9) |
| `codigo/rotulos_cv/`, `codigo/rotulos_soundscapes/` | 5-fold focal (35.297 amostras, 170 classes) e as 739 janelas LSS |

## 2. Resultados do TCC v2

| Item | Tamanho | Conteúdo |
|---|---|---|
| `codigo/avaliacoes_v2/` | 19 MB | `tabela_monografia.md`, `tabela_site22.csv`, os `<ID>/{resumo.md, metricas.json, probs_lss.npz}` de cada cenário, as escolhas em dev (`C_escolhido_*`, `H8_dev_*`, `CP_*_dev_*`) e os logs |
| `codigo/avaliacoes/`, `codigo/avaliacoes_206/` | 88 MB | saídas do E1/E206 que o v2 importa |
| `codigo/dataset_extracao/textura_5s/{focal,lss,uss}.npz` | 182 MB | textura LPQ+RLBP em 5 s (4 faixas, 1128 dimensões) do cenário C. Leva ~15 min para refazer, mas fica no pacote junto com o resto |

## 3. Dados caros da replicação (`lider_comp/saidas/`)

| Item | Tamanho | Uso |
|---|---|---|
| `cache/perch/{focal,lss,uss}.npz` | 1,0 GB | **o mais importante.** Embedding Perch v2 (1536) + logits nativos (234) de cada janela de 5 s. É a base de H3, H8, CP e da fusão Perch |
| `cache/protopnet/{focal,lss,uss}.npz` | 0,6 GB | embedding AudioProtoPNet (1024) |
| `pl/site22/ensemble/{1,2,3}/pseudo_rotulos.npz` | 0,29 GB | pseudo-rótulos dos USS (a iteração 3 é a final); usados no H8 e no C |
| `divisoes/{site22,greedy}.csv` | 80 KB | protocolo Site-22 (`valid=True` = teste) |
| `logs/`, `encadeado.log`, `extracao.log` | 8 MB | evidência dos números da replicação |
| `modelos_externos/perch_v2/` | 392 MB | SavedModel do Perch v2, para gerar embeddings de áudio novo (TensorFlow) |
| `modelos/site22/<modelo>/{dest.pt, sup.pt, último NS}` (9 modelos) | ~2,9 GB | backbones destilados, supervisionados e finais do Noisy Student |

O último NS de cada modelo é:

| Modelo | Último NS |
|---|---|
| regnety s2 | `ns3.pt` |
| effv2s s1 | `ns1.pt` |
| effb3 | nenhum (só `sup.pt`) |
| demais | `ns2.pt` |

**Formato dos `.npz` de cache:**
- `caminho` é o caminho absoluto na VPS (`/workspace/dataset/...`);
- `inicio` é o início da janela **em amostras a 32 kHz**: divida por 32000 para ter segundos;
- `emb` está em float16;
- `logits_comp` (só no Perch) tem N×234, com NaN nas 31 classes que o Perch não cobre.

## 4. O que ficou de fora

| Item | Tamanho | Por quê |
|---|---|---|
| `ns1.pt` intermediários, `solo/`, `vazado/` | ~0,9 GB | histórico; os números estão nos logs |
| `pl/site22/nfnet_solo`, `pl/site22_vazado` | 0,4 GB | histórico (o PL vazado é inválido) |
| `textura_5s/partes/`, `focal_piloto10.npz` | 0,5 GB | redundantes com os `.npz` finais |
| `/workspace/venv_perch` | 7,7 GB | recriar com `pip` (torch, `tensorflow[and-cuda]`, `transformers<5`) |
| `/workspace/dataset` | 16 GB | você já tem |

## 5. Para usar no PC

- **`lider_comp`:** rode do diretório que contém a pasta, com `python -m lider_comp.<módulo>`.
  Ajuste os caminhos em `lider_comp/config.py`.
- **`codigo/`:** o `src/dataset_path.py` acha o `lider_comp` ao lado do repositório
  (`../lider_comp`) ou pela variável `TCC_LIDER_PATH`. Aponte o dataset com `TCC_DATASET_PATH`.
- **Caminhos dentro dos `.npz`:** troque o prefixo ao carregar. Exemplo:
  `np.char.replace(z['caminho'].astype(str), '/workspace/dataset', 'D:/dataset')`.
- **Checkpoints:** `lider_comp/modelo.py: carregar_modelo(caminho, device)` (precisa de torch e
  timm).
- **Tabela final da monografia:** `codigo/avaliacoes_v2/tabela_monografia.md`.
