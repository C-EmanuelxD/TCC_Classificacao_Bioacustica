# AGENT.md — lider_comp

Replicação da solução do 1º lugar do BirdCLEF+ 2026 ("Noisy Student Meets Distillation"), feita
para um TCC. **Antes de qualquer coisa, leia `RESUMO_CONVERSA.md`** (o estado atual e os
próximos passos) e o `README.md` (o pipeline e os comandos).

## Ambiente (VPS)
- **Pastas:** código em `/workspace/pasta_mae/lider_comp/`, dataset em `/workspace/dataset`. Os
  CSVs de metadados ficam em `/workspace/pasta_mae/dataset_caracteristicas/` e o código os
  encontra sozinho.
- **Python:** o `python3` do sistema, sem venv (torch 2.8.0+cu128).
  - O `rodar_vps.sh` usa por padrão `PY=python3`.
  - O TensorFlow do Perch (com GPU) fica isolado em `/workspace/venv_perch`, que é o `PYPERCH`
    padrão.
  - Os antigos `.venv_lider` e `.venv_perch` foram apagados em 07/11 para liberar espaço.
- **Hardware:** uma GPU RTX 4000 Ada (20 GB) e 128 CPUs (16 workers).
- **Saídas:** em `lider_comp/saidas/`:
  - `cache/`: embeddings do Perch;
  - `modelos/<div>/<modelo>/`: checkpoints;
  - `pl/`: pseudo-rótulos;
  - `logs/`.

## Como rodar
Sempre a partir de `/workspace/pasta_mae`:
- um módulo: `python3 -m lider_comp.<módulo>`;
- as etapas de um modelo: `PY=python3 DIV=site22 bash lider_comp/rodar_vps.sh <etapas>`;
- o ensemble completo: `nohup bash lider_comp/fila_ensemble.sh > lider_comp/saidas/logs/fila_ensemble.out 2>&1 &`.

## Regras
- **Tudo na VPS, nada de scp.** Edite, teste e rode aqui mesmo.
- **Comandos para o usuário colar vão em uma linha só,** porque o terminal junta ou quebra
  linhas coladas.
- **Uma GPU, um treino por vez:** confira com `ps aux | grep lider_comp` antes de disparar.
- **Treinos longos** sempre com `nohup ... &` e log em `saidas/logs/`.
- **Não apague checkpoints nem pastas de PL durante a fila:** o `rodar_vps.sh` refaz toda etapa
  cujo arquivo sumiu.
- **Não sobrescreva o `rodar_vps.sh` enquanto ele roda:** grave com outro nome e troque com `mv`.

## Convenções
- Código, comentários e textos em português.
- Hiperparâmetros em `config.py`, marcados `[writeup]`, `[repro]` ou `[escolha]`.
- A métrica é o ROC-AUC macro (`metricas.py`). Compare o modelo ajustado com o Perch nativo nas
  **mesmas 203 classes** (o `inferencia --validar` já mostra isso).
- O score do writeup é a média das divisões Site-22 e Greedy. O ensemble atual usa só
  `site22`.

## Verificar mudanças
`bash -n` nos `.sh`, `python3 -m py_compile` nos `.py` e `SECO=1 bash lider_comp/fila_ensemble.sh`
para conferir a fila sem rodar.
