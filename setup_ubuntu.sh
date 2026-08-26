#!/usr/bin/env bash
# ============================================================================
# Configura o ambiente do projeto para rodar no Ubuntu (Linux, headless/SSH).
# Uso:  bash setup_ubuntu.sh
#
# Faz:
#   1. Instala dependências de sistema (libsndfile1, ffmpeg, python3-venv, pip).
#      - Detecta se você já é root na VPS (não usa sudo nesse caso).
#   2. Cria o venv em .venv/ e instala as dependências Python (requirements.txt).
#   3. Instala o PyTorch (padrão: CPU; troque para CUDA descomentando a linha).
#   4. Mostra como apontar a raiz do dataset (TCC_DATASET_PATH).
# ============================================================================
set -euo pipefail

# --------------------------- 1. Dependências de sistema ----------------------
echo ">>> Instalando dependências de sistema..."

# Detecta root: se EUID=0 roda apt-get direto; senão usa sudo.
if [ "$(id -u)" -eq 0 ]; then
    echo "    (rodando como root — sem sudo)"
    apt-get update
    apt-get install -y python3-venv python3-pip libsndfile1 ffmpeg
elif command -v sudo >/dev/null 2>&1; then
    echo "    (usando sudo)"
    sudo DEBIAN_FRONTEND=noninteractive apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv python3-pip libsndfile1 ffmpeg
else
    echo "ERRO: você não é root e o comando 'sudo' não está instalado na VPS." >&2
    exit 1
fi

# --------------------------- 2. Ambiente virtual -----------------------------
echo ">>> Criando ambiente virtual em .venv/ ..."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# --------------------------- 3. Dependências Python --------------------------
echo ">>> Instalando dependências Python (requirements.txt)..."
pip install -r requirements.txt

# --------------------------- 4. PyTorch --------------------------------------
echo ">>> Instalando PyTorch (build CPU)..."
pip install torch --index-url https://download.pytorch.org/whl/cpu
# Se houver GPU NVIDIA CUDA (ex.: GTX 1050 Ti / Pascal), troque pela linha:
# pip install torch --index-url https://download.pytorch.org/whl/cu126

# --------------------------- 5. Dataset ---------------------------------------
# Por padrão o código procura o dataset em /workspace/dataset (VPS).
# Se estiver em outro lugar, exporte antes de rodar o pipeline:
#   export TCC_DATASET_PATH=/caminho/para/o/dataset

echo
echo ">>> Setup concluído."
echo "    Ative o ambiente com:  source .venv/bin/activate"
echo "    E rode o pipeline com:  python src/main.py"