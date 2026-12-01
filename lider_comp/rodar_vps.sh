#!/usr/bin/env bash
# Orquestra o pipeline de UM modelo na VPS, etapa por etapa, com logs e retomada.
# Rode da pasta que CONTÉM lider_comp/:
#
#   bash lider_comp/rodar_vps.sh divisoes embeddings          # uma vez
#   bash lider_comp/rodar_vps.sh destilar sup                 # por modelo
#   bash lider_comp/rodar_vps.sh pl1 ns1 pl2 ns2 validar      # depois que TODOS os modelos fizeram 'sup'
#   bash lider_comp/rodar_vps.sh pl3 ns3                      # plN/nsN valem para qualquer N (1-9)
#   bash lider_comp/rodar_vps.sh ensemble                     # valida o ensemble de todos os modelos da DIV
#   (fila completa dos 9 modelos do writeup: lider_comp/fila_ensemble.sh)
#   bash lider_comp/rodar_vps.sh tudo                         # destilar sup pl1 ns1 pl2 ns2 validar
#   nohup bash lider_comp/rodar_vps.sh tudo > lider_comp/saidas/logs/run.out 2>&1 &
#
# Etapa com checkpoint já existente é pulada (apague o arquivo para refazer).
#
# Variáveis (padrão entre parênteses):
#   BACKBONE (nfnet)  CABECA (sed)  ESPACO (especie)  SEED (1)  PROFESSOR (perch)
#   DIV (site22 | greedy | nenhuma = modelo final)
#   BATCH (64)  ACUMULAR (1)  -> se faltar VRAM: BATCH=32 ACUMULAR=2
#   EPOCAS_SUP (12)  EXTRA_ARGS ("")  ex.: ESPACO=estendido EPOCAS_SUP=40 EXTRA_ARGS="--extra-csv x.csv"
#   PL_PROFESSORES (ensemble) -> 'ensemble' = todos os modelos da DIV na etapa anterior; 'proprio' = só este
#   PERCH_DIR (lider_comp/saidas/modelos_externos/perch_v2)
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE"
PY="${PY:-python3}"
PYPERCH="${PYPERCH:-/workspace/venv_perch/bin/python}"

BACKBONE="${BACKBONE:-nfnet}"; CABECA="${CABECA:-sed}"; ESPACO="${ESPACO:-especie}"
SEED="${SEED:-1}"; PROFESSOR="${PROFESSOR:-perch}"; DIV="${DIV:-site22}"
BATCH="${BATCH:-64}"; ACUMULAR="${ACUMULAR:-1}"; EPOCAS_SUP="${EPOCAS_SUP:-12}"
EXTRA_ARGS="${EXTRA_ARGS:-}"; PL_PROFESSORES="${PL_PROFESSORES:-ensemble}"
PERCH_DIR="${PERCH_DIR:-$BASE/lider_comp/saidas/modelos_externos/perch_v2}"

S="$BASE/lider_comp/saidas"
NOME="${BACKBONE}_${CABECA}_${ESPACO}_${PROFESSOR}_s${SEED}"
M="$S/modelos/$DIV/$NOME"
LOGS="$S/logs/$DIV/$NOME"
mkdir -p "$M" "$LOGS"
COMUM="--backbone $BACKBONE --cabeca $CABECA --espaco $ESPACO --seed $SEED --batch $BATCH --acumular $ACUMULAR --divisao $DIV --professor $PROFESSOR"

log() { echo "[$(date '+%F %T')] $*"; }

rodar() {  # rodar <etapa> <arquivo-resultado> <comando...>
  local etapa="$1" alvo="$2"; shift 2
  if [ -n "$alvo" ] && [ -e "$alvo" ]; then log "$etapa: já existe ($alvo), pulando"; return; fi
  log "$etapa: iniciando -> $LOGS/$etapa.log"
  "$@" 2>&1 | tee "$LOGS/$etapa.log"
  log "$etapa: concluída"
}

ultimo_ckpt() {  # ultimo_ckpt <pasta do modelo> <etapa máxima N>: o mais avançado entre ns<N>..ns1, sup
  local d="$1" n="$2" k
  for ((k = n; k >= 1; k--)); do [ -f "$d/ns$k.pt" ] && { echo "$d/ns$k.pt"; return; }; done
  [ -f "$d/sup.pt" ] && echo "$d/sup.pt"
  return 0
}

ckpts_divisao() {  # ckpts_divisao <N>: último checkpoint (até ns<N>) de cada modelo da divisão
  local d
  for d in "$S/modelos/$DIV"/*/; do ultimo_ckpt "${d%/}" "$1"; done
}

professores_pl() {  # checkpoints que geram o PL da iteração N ($1 = N): etapa N-1 de cada modelo
  local n=$(( $1 - 1 ))
  if [ "$PL_PROFESSORES" = "proprio" ]; then
    ultimo_ckpt "$M" "$n"
  else
    # o especialista (só sup) e modelos com menos iterações continuam ensinando com o que têm
    ckpts_divisao "$n"
  fi
}

etapa() {
  case "$1" in
    divisoes)
      rodar divisoes "$S/divisoes/greedy.csv" "$PY" -m lider_comp.divisoes ;;
    embeddings)
      rodar embeddings "$S/cache/perch/uss.npz" "$PYPERCH" -m lider_comp.extrair_embeddings \
        --professor perch --perch "$PERCH_DIR" --fontes focal lss uss ;;
    embeddings_protopnet)
      rodar embeddings_protopnet "$S/cache/protopnet/uss.npz" "$PY" -m lider_comp.extrair_embeddings \
        --professor protopnet --device cuda --fontes focal lss uss ;;
    destilar)
      rodar destilar "$M/dest.pt" "$PY" -m lider_comp.treino_destilacao --backbone "$BACKBONE" \
        --professor "$PROFESSOR" --seed "$SEED" --batch "$BATCH" --acumular "$ACUMULAR" --saida "$M/dest.pt" ;;
    sup)
      # shellcheck disable=SC2086
      rodar sup "$M/sup.pt" "$PY" -m lider_comp.treino_supervisionado $COMUM \
        --init-destilado "$M/dest.pt" --razao-lss 0.25 --epocas "$EPOCAS_SUP" $EXTRA_ARGS --saida "$M/sup.pt" ;;
    pl[1-9])
      local pasta="$S/pl/$DIV/$PL_PROFESSORES/${1#pl}"
      [ "$PL_PROFESSORES" = proprio ] && pasta="$S/pl/$DIV/$NOME/${1#pl}"
      local profs; profs=$(professores_pl "${1#pl}")
      [ -z "$profs" ] && { log "$1: nenhum checkpoint professor em $S/modelos/$DIV"; return 1; }
      [ -e "$pasta/pseudo_rotulos.npz" ] || log "$1: professores -> $(echo $profs | tr ' ' '\n' | sed "s|$S/modelos/$DIV/||" | tr '\n' ' ')"
      # shellcheck disable=SC2086
      rodar "$1" "$pasta/pseudo_rotulos.npz" "$PY" -m lider_comp.gerar_pseudo_rotulos \
        --checkpoints $profs --divisao "$DIV" --saida "$pasta" ;;
    ns[1-9])
      local n="${1#ns}"
      local pasta="$S/pl/$DIV/$PL_PROFESSORES/$n"
      [ "$PL_PROFESSORES" = proprio ] && pasta="$S/pl/$DIV/$NOME/$n"
      # shellcheck disable=SC2086
      rodar "$1" "$M/$1.pt" "$PY" -m lider_comp.treino_supervisionado $COMUM \
        --init-destilado "$M/dest.pt" --pl "$pasta" --razao-lss 0.1875 --drop-path 0.15 \
        --epocas "$EPOCAS_SUP" $EXTRA_ARGS --saida "$M/$1.pt" ;;
    validar)
      [ "$DIV" = nenhuma ] && { log "validar: DIV=nenhuma não tem validação, pulando"; return; }
      # Etapa mais avançada que existe (ns9..ns1, sup); CK=<arquivo.pt> valida um checkpoint específico.
      local ck="${CK:-}"
      [ -z "$ck" ] && ck=$(ultimo_ckpt "$M" 9)
      [ -z "$ck" ] && { log "validar: nenhum checkpoint em $M"; return 1; }
      log "validar: checkpoint $ck"
      local pc=""; [ -f "$S/cache/perch/lss.npz" ] && pc="--perch-cache $S/cache/perch/lss.npz"
      # shellcheck disable=SC2086
      rodar validar "" "$PY" -m lider_comp.inferencia --checkpoints "$ck" --validar "$DIV" $pc ;;
    ensemble)
      # Validação do ensemble: último checkpoint de CADA modelo da divisão (independe de BACKBONE/SEED).
      [ "$DIV" = nenhuma ] && { log "ensemble: DIV=nenhuma não tem validação, pulando"; return; }
      local cks; cks=$(ckpts_divisao 9)
      [ -z "$cks" ] && { log "ensemble: nenhum checkpoint em $S/modelos/$DIV"; return 1; }
      log "ensemble: $(echo $cks | wc -w) modelos"
      local pc=""; [ -f "$S/cache/perch/lss.npz" ] && pc="--perch-cache $S/cache/perch/lss.npz"
      local LOGS="$S/logs/$DIV"
      # shellcheck disable=SC2086
      rodar ensemble "" "$PY" -m lider_comp.inferencia --checkpoints $cks --validar "$DIV" $pc ;;
    tudo)
      for e in destilar sup pl1 ns1 pl2 ns2 validar; do etapa "$e"; done ;;
    *)
      echo "etapa desconhecida: $1"; exit 1 ;;
  esac
}

[ $# -eq 0 ] && { sed -n '2,22p' "$0"; exit 1; }
log "modelo $NOME | divisão $DIV | batch $BATCH x $ACUMULAR"
for e in "$@"; do etapa "$e"; done
