#!/usr/bin/env bash
# Fila completa do ensemble do writeup (9 modelos fine-tuned) numa divisão, um modelo por vez.
# Rode da pasta que CONTÉM lider_comp/, com UM comando:
#
#   nohup bash lider_comp/fila_ensemble.sh > lider_comp/saidas/logs/fila_ensemble.out 2>&1 &
#   SECO=1 bash lider_comp/fila_ensemble.sh        # só mostra os comandos, não roda nada
#
# Fases:
#   0  espera o rodar_vps.sh que estiver rodando; guarda o NS "solo" do nfnet (PL de 1 modelo)
#   A  cache de embeddings do AudioProtoPNet (só o modelo nfnet/protopnet depende dele)
#   B  destilar + sup de cada modelo
#   C/D/E  pl1 -> ns1, pl2 -> ns2, pl3 -> ns3 (PL = ensemble da etapa anterior de TODOS os modelos)
#   F  validar cada modelo + validar o ensemble
#
# Retomada: etapa com checkpoint pronto é pulada, então basta rodar a fila de novo.
# Um modelo que falhar é registrado e a fila segue sem ele (resumo no fim).
#
# Variáveis: DIV (site22)  PY (python3)  SECO (0)
set -uo pipefail   # sem -e: a falha de um modelo não derruba a fila

BASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE"
export PY="${PY:-python3}"
export DIV="${DIV:-site22}"
SECO="${SECO:-0}"
S="$BASE/lider_comp/saidas"

# nome | variáveis do rodar_vps.sh | iterações de Noisy Student   [writeup, tabela do ensemble final]
MODELOS=(
  "nfnet_sed_especie_perch_s1|BACKBONE=nfnet SEED=1|2"
  "nfnet_sed_especie_protopnet_s2|BACKBONE=nfnet PROFESSOR=protopnet SEED=2|2"
  "nfnet_mlp_especie_perch_s3|BACKBONE=nfnet CABECA=mlp SEED=3|2"
  "nfnet_sed_genero_perch_s4|BACKBONE=nfnet ESPACO=genero SEED=4|2"
  "regnety032_sed_especie_perch_s1|BACKBONE=regnety032 SEED=1|2"
  "regnety032_sed_especie_perch_s2|BACKBONE=regnety032 SEED=2|3"
  "effv2s_sed_especie_perch_s1|BACKBONE=effv2s SEED=1|1"
  "effv2s_sed_especie_perch_s2|BACKBONE=effv2s SEED=2|2"
  "effb3_sed_estendido_perch_s1|BACKBONE=effb3 ESPACO=estendido EPOCAS_SUP=40 SEED=1|0"
)
MAX_ITER=3
FALHAS=()

log() { echo "[$(date '+%F %T')] $*"; }
fase() { echo; log "===== $* ====="; [ "$SECO" = 1 ] || df -h "$S" | tail -1; }

rv() {  # rv <variáveis> <etapas...>: chama o rodar_vps.sh com as variáveis do modelo
  local vars="$1"; shift
  if [ "$SECO" = 1 ]; then echo "  env $vars DIV=$DIV bash lider_comp/rodar_vps.sh $*"; return 0; fi
  # shellcheck disable=SC2086
  if ! env $vars bash lider_comp/rodar_vps.sh "$@"; then
    log "FALHOU: [$vars] $*"
    FALHAS+=("[$vars] $*")
    return 1
  fi
}

campo() { echo "$1" | cut -d'|' -f"$2"; }

# --- 0. espera o pipeline em andamento e guarda o NS "solo" do nfnet ------------------------
fase "0: espera e resultado solo do nfnet"
if [ "$SECO" != 1 ]; then
  while pgrep -f "rodar_vps.sh" > /dev/null; do
    log "há um rodar_vps.sh rodando; esperando 5 min"; sleep 300
  done
fi
M1="$S/modelos/$DIV/nfnet_sed_especie_perch_s1"
MARCA="$S/pl/$DIV/.solo_guardado"
if [ -e "$MARCA" ]; then
  log "resultado solo já guardado antes"
elif [ "$SECO" = 1 ]; then
  echo "  mv $S/pl/$DIV/ensemble -> $S/pl/$DIV/nfnet_solo ; mv $M1/ns*.pt -> $M1/solo/"
else
  mkdir -p "$S/pl/$DIV" "$M1/solo"
  [ -d "$S/pl/$DIV/ensemble" ] && mv "$S/pl/$DIV/ensemble" "$S/pl/$DIV/nfnet_solo"
  for f in "$M1"/ns*.pt; do [ -f "$f" ] && mv "$f" "$M1/solo/"; done
  v="$S/logs/$DIV/nfnet_sed_especie_perch_s1/validar.log"
  [ -f "$v" ] && cp "$v" "$M1/solo/validar_solo.log"
  touch "$MARCA"
  log "NS solo do nfnet guardado em $M1/solo e $S/pl/$DIV/nfnet_solo"
fi

# --- A. embeddings do AudioProtoPNet ---------------------------------------------------------
fase "A: embeddings do AudioProtoPNet"
if [ "$SECO" != 1 ] && ! "$PY" -c "import transformers" 2> /dev/null; then
  log "FALHOU: transformers não instalado (pip install transformers); o modelo protopnet vai falhar"
  FALHAS+=("embeddings_protopnet: sem transformers")
else
  rv "" embeddings_protopnet
fi

# --- B. destilação + supervisionado ------------------------------------------------------------
fase "B: destilar + sup (${#MODELOS[@]} modelos)"
for m in "${MODELOS[@]}"; do
  log "modelo $(campo "$m" 1)"
  rv "$(campo "$m" 2)" destilar sup
done

# --- C/D/E. Noisy Student com PL do ensemble ----------------------------------------------------
for ((n = 1; n <= MAX_ITER; n++)); do
  fase "NS iteração $n: pl$n (ensemble) -> ns$n"
  precisa=0
  for m in "${MODELOS[@]}"; do [ "$(campo "$m" 3)" -ge "$n" ] && precisa=1; done
  [ "$precisa" = 1 ] || { log "nenhum modelo usa a iteração $n"; continue; }
  # o PL é um só para a divisão; as variáveis do 1º modelo só definem onde fica o log
  if ! rv "$(campo "${MODELOS[0]}" 2)" "pl$n"; then
    log "pl$n falhou: interrompendo o Noisy Student"; break
  fi
  for m in "${MODELOS[@]}"; do
    [ "$(campo "$m" 3)" -ge "$n" ] || continue
    log "modelo $(campo "$m" 1)"
    rv "$(campo "$m" 2)" "ns$n"
  done
done

# --- F. validação ----------------------------------------------------------------------------
fase "F: validação de cada modelo e do ensemble"
for m in "${MODELOS[@]}"; do
  rv "$(campo "$m" 2)" validar
done
rv "" ensemble

echo
if [ ${#FALHAS[@]} -eq 0 ]; then
  log "fila concluída sem falhas"
else
  log "fila concluída com ${#FALHAS[@]} falha(s):"
  printf '  - %s\n' "${FALHAS[@]}"
fi
log "resumo: grep -E 'checkpoint|AUC' $S/logs/$DIV/ensemble.log"
