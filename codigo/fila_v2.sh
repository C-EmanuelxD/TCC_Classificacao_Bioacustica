#!/usr/bin/env bash
# Fila do TCC v2 (H3/H8 + 5-fold focal do H3), um processo por vez na GPU.
# Rode da raiz do repo:  nohup bash fila_v2.sh > avaliacoes_v2/logs/fila_v2.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p avaliacoes_v2/logs
log() { echo "[$(date '+%F %T')] $*"; }
etapa() {  # etapa <nome> <comando...>
  local nome="$1"; shift
  log "$nome: iniciando"
  if "$@" > "avaliacoes_v2/logs/$nome.out" 2>&1; then log "$nome: ok"; else log "$nome: FALHOU (ver avaliacoes_v2/logs/$nome.out)"; fi
}
for perda in logistica hinge2; do
  s=$([ "$perda" = logistica ] && echo log || echo svm)
  etapa "H3_${s}_site22" python3 -u src/tcc_v2/h_perch.py --protocolo site22 --perda "$perda"
  etapa "H8_${s}_dev"    python3 -u src/tcc_v2/h_perch.py --dev --perda "$perda"
  etapa "H3_${s}_focal"  python3 -u src/tcc_v2/h_perch.py --protocolo focal --perda "$perda"
done
etapa tabela python3 -u src/tcc_v2/tabela_v2.py
log "fila concluída"
