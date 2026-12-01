#!/usr/bin/env bash
# Fila do cenário C (TCC v2): textura 5 s + C5s / CP_precoce / CP_tardio, um processo por vez.
# Rode da raiz do repo:  nohup bash fila_c.sh > avaliacoes_v2/logs/fila_c.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p avaliacoes_v2/logs
log() { echo "[$(date '+%F %T')] $*"; }
etapa() {
  local nome="$1"; shift
  log "$nome: iniciando"
  if "$@" > "avaliacoes_v2/logs/$nome.out" 2>&1; then log "$nome: ok"; else log "$nome: FALHOU (ver avaliacoes_v2/logs/$nome.out)"; fi
}
etapa textura_focal python3 -u src/tcc_v2/textura_5s.py --conjunto focal
etapa textura_lss   python3 -u src/tcc_v2/textura_5s.py --conjunto lss
etapa textura_uss   python3 -u src/tcc_v2/textura_5s.py --conjunto uss --pl-top 20000
for perda in hinge2 logistica; do
  s=$([ "$perda" = logistica ] && echo log || echo svm)
  etapa "C5s_${s}_site22"        python3 -u src/tcc_v2/c_perch.py --variante C5s --perda "$perda"
  etapa "CP_precoce_${s}_site22" python3 -u src/tcc_v2/c_perch.py --variante CP_precoce --perda "$perda" --dev
  etapa "CP_tardio_${s}"         python3 -u src/tcc_v2/c_perch.py --variante CP_tardio --perda "$perda"
  etapa "C5s_${s}_focal"         python3 -u src/tcc_v2/c_perch.py --variante C5s --perda "$perda" --protocolo focal
  etapa "CP_${s}_focal"          python3 -u src/tcc_v2/c_perch.py --variante CP_precoce --perda "$perda" --protocolo focal
done
etapa tabela python3 -u src/tcc_v2/tabela_v2.py
log "fila concluída"
