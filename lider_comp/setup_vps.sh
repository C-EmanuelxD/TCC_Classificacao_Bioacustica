#!/usr/bin/env bash
# Prepara a VPS para o lider_comp. Rode da pasta que CONTÉM lider_comp/:
#   bash lider_comp/setup_vps.sh
#
# Cria dois ambientes:
#   .venv_lider  torch 2.6.0 + cu124 (casa com o driver CUDA 12.4 da VPS) + dependências de treino
#   .venv_perch  TensorFlow (CPU por padrão) para o Perch v2 + torch CPU (o código importa torch)
# e baixa o Perch v2 do Kaggle Models (precisa de ~/.kaggle/kaggle.json).
#
# Variáveis opcionais:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu124   (troque se o driver for outro)
#   PERCH_GPU=1        instala tensorflow[and-cuda] em vez de tensorflow-cpu
#   PULAR_PERCH=1      não cria o .venv_perch nem baixa o Perch
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
PERCH_DIR="$BASE/lider_comp/saidas/modelos_externos/perch_v2"

echo "== Pasta base: $BASE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "AVISO: nvidia-smi indisponível"

# --- ambiente de treino ------------------------------------------------------------
if [ ! -d .venv_lider ]; then
  python3 -m venv .venv_lider
fi
.venv_lider/bin/pip install --upgrade pip
.venv_lider/bin/pip install torch==2.6.0 --index-url "$TORCH_INDEX"
.venv_lider/bin/pip install -r lider_comp/requirements.txt
.venv_lider/bin/python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"

# --- ambiente do Perch v2 --------------------------------------------------------------
if [ "${PULAR_PERCH:-0}" != "1" ]; then
  if [ ! -d .venv_perch ]; then
    python3 -m venv .venv_perch
  fi
  .venv_perch/bin/pip install --upgrade pip
  .venv_perch/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  if [ "${PERCH_GPU:-0}" = "1" ]; then
    .venv_perch/bin/pip install "tensorflow[and-cuda]"
  else
    .venv_perch/bin/pip install tensorflow-cpu
  fi
  .venv_perch/bin/pip install kagglehub numpy pandas scipy scikit-learn soundfile librosa tqdm

  if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_USERNAME:-}" ]; then
    echo "AVISO: sem ~/.kaggle/kaggle.json -> o Perch v2 não será baixado."
    echo "       Crie o token em kaggle.com/settings (API), copie para ~/.kaggle/kaggle.json (chmod 600)"
    echo "       e rode este script de novo (o que já está instalado é reaproveitado)."
  elif [ ! -d "$PERCH_DIR" ]; then
    mkdir -p "$(dirname "$PERCH_DIR")"
    .venv_perch/bin/python - "$PERCH_DIR" <<'EOF'
import shutil, sys, kagglehub
origem = kagglehub.model_download('google/bird-vocalization-classifier/tensorFlow2/perch_v2')
shutil.copytree(origem, sys.argv[1])
print('Perch v2 em', sys.argv[1])
EOF
  fi
  .venv_perch/bin/python -c "import tensorflow as tf; print('tensorflow', tf.__version__)"
fi

echo
echo "== Próximo passo:"
echo "   source .venv_lider/bin/activate && python -m lider_comp.verificar_ambiente --vram"
